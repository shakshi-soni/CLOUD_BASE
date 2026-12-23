# CloudDash

A multi-agent customer support demo for CloudDash, a fictional cloud monitoring SaaS. Built for an AI Engineering Intern take-home.

[Live demo](https://cloudbase-envp6xbcxfvjnybalsb33h.streamlit.app/)

## How it works

1. A regex input guardrail blocks common prompt-injection phrases.
2. Follow-up questions are rewritten by the LLM into a standalone search query.
3. ChromaDB (all-MiniLM-L6-v2 embeddings) retrieves 2 articles from a 15-article knowledge base.
4. A triage agent routes each message to Technical Support, Billing or Escalation.
5. Agents can hand over to each other using `[[ROUTE_TO_...]]` signals.
6. An output guardrail strips routing flags and redacts secret-key patterns.

Model: `openai/gpt-oss-20b` on Groq.

## Structure

- `app.py`: Streamlit UI
- `agents/orchestrator.py`: connects the agents and handles handovers
- `agents/triage.py`, `technical.py`, `billing.py`, `escalation.py`: one file per agent
- `agents/base.py`: shared state, retrieval, guardrails
- `tests/test_core.py`: routing and guardrail tests (fake LLM and knowledge base)

## Run

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key
streamlit run app.py
pytest   # pip install pytest
```

## Limitations

- Small knowledge base; retrieval quality has not been measured.
- Retrieval has no relevance threshold; the prompts ask the model to admit when context does not answer.
- Routing flags are string matches, not structured tool calls.
- Guardrails are basic regex and do not cover PII.
- Sessions are in memory only. Refunds are not real.
