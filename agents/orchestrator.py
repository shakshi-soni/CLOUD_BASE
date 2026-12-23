# agents/orchestrator.py - connects the agents: guardrail -> retrieval -> triage -> agent -> handover
from datetime import datetime, timezone

from agents import billing, escalation, technical, triage
from agents.base import (NAMES, ConversationState, apply_output_guardrail, check_input_guardrail,
                         log_event, query_vector_kb, rewrite_query)

AGENTS = {"technical_support": technical.run, "billing": billing.run, "escalation": escalation.run}
MAX_HOPS = 3


def _handover(state, source, target, reason):
    state.handover_logs.append({"timestamp": datetime.now(timezone.utc).strftime("%H:%M"),
                                "source": source, "target": NAMES[target], "reason": reason})
    log_event("AGENT_HANDOVER", state.trace_id, {"source": source, "target": target})


def run_orchestration_loop(state: ConversationState, user_message: str, client):
    state.guardrail_alerts = []
    if not check_input_guardrail(user_message):
        state.guardrail_alerts.append("Security Override Triggered: Malicious instructions blocked.")
        state.history.append({"role": "user", "content": user_message})
        state.history.append({"role": "assistant", "content": "⚠️ **Security Flag:** Request rejected."})
        return

    query = rewrite_query(client, state.history, user_message)
    state.history.append({"role": "user", "content": user_message})
    matches = query_vector_kb(query)
    log_event("KB_RETRIEVAL", state.trace_id, {"query": query, "result": [m["id"] for m in matches]})
    for m in matches:
        if m not in state.active_kb_citations:
            state.active_kb_citations.append(m)
    context = "\n\n[GROUNDING CONTEXT]\n" + "\n".join(f"[{m['id']}] {m['content']}" for m in matches)

    # Triage runs on every turn, so one escalation does not trap the whole chat
    agent = triage.run(state, client, user_message)
    if agent != state.current_agent:
        _handover(state, "Triage Agent", agent, f"Intent: {state.issue_type or 'General Inquiry'}")
    state.current_agent = agent

    for _ in range(MAX_HOPS):
        agent = state.current_agent
        log_event("AGENT_INVOCATION", state.trace_id, {"agent": agent})
        try:
            reply, next_agent = AGENTS[agent](state, client, context)
        except Exception as e:
            log_event("LLM_ERROR", state.trace_id, {"agent": agent, "error": str(e)})
            state.history.append({"role": "assistant", "content": "Sorry, the assistant is temporarily unavailable. Please try again."})
            return
        if next_agent:
            _handover(state, NAMES[agent], next_agent, "Agent requested handover")
            state.current_agent = next_agent
            continue
        state.history.append({"role": "assistant", "content": apply_output_guardrail(reply)})
        return
