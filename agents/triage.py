# agents/triage.py - router: picks which agent handles the message
import json

from agents.base import NAMES, call_llm, log_event

PROMPT = 'You are a triage router. Reply ONLY as JSON: {"next_agent": "technical_support" | "billing" | "escalation", "customer_id": "string or null", "issue_type": "string"}'


def run(state, client, user_message: str) -> str:
    try:
        data = json.loads(call_llm(client, [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": user_message}], json_mode=True))
        state.customer_id = str(data.get("customer_id") or state.customer_id or "") or None
        state.issue_type = data.get("issue_type") or state.issue_type
        if data.get("next_agent") in NAMES:
            return data["next_agent"]
    except Exception as e:
        log_event("TRIAGE_ERROR", state.trace_id, {"error": str(e)})
    return "technical_support"
