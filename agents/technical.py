# agents/technical.py - technical support agent
from agents.base import GROUNDING, call_llm

PROMPT = ("You are Technical Support. Cite sources as [KB-XXX]. If the user asks about payments, plans or "
          "tier upgrades, reply exactly: [[ROUTE_TO_BILLING]]." + GROUNDING)


def run(state, client, context: str):
    """Returns (reply, next_agent). next_agent is None when this agent answered."""
    reply = call_llm(client, [{"role": "system", "content": PROMPT + context}, *state.history[-4:]])
    if "[[ROUTE_TO_BILLING]]" in reply:
        return "", "billing"
    return reply, None
