# agents/escalation.py - human escalation agent
from agents.base import call_llm

PROMPT = ("You are the escalation assistant. Briefly and kindly tell the customer a human will review their "
          "case. Do not promise timelines or refunds. No JSON or system flags.")


def run(state, client, context: str):
    """Returns (reply, next_agent). next_agent is None when this agent answered."""
    reply = call_llm(client, [{"role": "system", "content": PROMPT + context}, *state.history[-4:]])
    return reply, None
