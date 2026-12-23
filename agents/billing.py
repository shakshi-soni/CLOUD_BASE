# agents/billing.py - billing agent
from agents.base import GROUNDING, call_llm

PROMPT = ("You are Billing Support. Cite sources as [KB-XXX]. If the user demands a refund or a manager, "
          "reply exactly: [[ROUTE_TO_ESCALATION]]." + GROUNDING)


def run(state, client, context: str):
    """Returns (reply, next_agent). next_agent is None when this agent answered."""
    reply = call_llm(client, [{"role": "system", "content": PROMPT + context}, *state.history[-4:]])
    if "[[ROUTE_TO_ESCALATION]]" in reply:
        return "", "escalation"
    return reply, None
