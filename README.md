# CloudDash AI Support Engine

[![Live Demo](https://img.shields.io/badge/🚀%20Live%20Demo-blue?style=for-the-badge)](https://cloudbase-c8kltimy6gampemxudydsm.streamlit.app/)

Describe a support problem, get routed to the right agent, and get an answer grounded in a knowledge base.

A multi-agent support system for CloudDash, a fictional cloud monitoring SaaS. The point of the design was to split support into focused roles that can hand a conversation to each other without the customer repeating themselves.

## What it does

- Classifies each new conversation and routes it to Technical Support, Billing or Escalation
- Retrieves a knowledge base article to ground the answer
- Hands over between agents mid-conversation, with recent history carried along
- Blocks common prompt injection phrases
- Shows the active agent, retrieved sources and handover feed in the UI

## How it works

| Agent | Role |
|---|---|
| Triage | Classifies intent, extracts customer ID and issue type, picks the first agent |
| Technical Support | Answers technical questions and cites knowledge base articles |
| Billing Support | Handles payments, invoices and plan changes |
| Escalation | Tells the customer that a senior team member will follow up (simulated) |

```mermaid
flowchart TD
    U[User message] --> G[Input guardrail]
    G --> R[Knowledge base retrieval]
    R --> T[Triage]
    T --> TS[Technical Support]
    T --> B[Billing Support]
    T --> E[Escalation]
    TS -->|billing intent| B
    B -->|refund or manager request| E
    TS --> O[Output guardrail]
    B --> O
    E --> O
    O --> A[Response]
```

- **Retrieval:** ChromaDB (in memory) with its default `all-MiniLM-L6-v2` embeddings. The single closest article is passed to the agent.
- **Handover:** an agent returns a routing flag such as `[[ROUTE_TO_BILLING]]`. The orchestrator switches agents and passes on recent history, with a limit of 3 hops.
- **Guardrails:** pattern-based blocking of prompt injection on input; removal of routing flags and `secret_key_` strings on output.

## Tech stack

Streamlit for the UI, ChromaDB with `all-MiniLM-L6-v2` embeddings for retrieval, Groq for LLM inference, Pydantic for conversation state.

## Running locally

You need Python 3.10 or later and a [Groq API key](https://console.groq.com/keys).

```bash
git clone <repo-url>
cd <repo-folder>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` (do not commit it):

```toml
GROQ_API_KEY = "your_key_here"
```

Start the app:

```bash
streamlit run app.py
```

It opens at `http://localhost:8501`. The embedding model downloads on first run.

## Try it

| Scenario | Example | Intended path |
|---|---|---|
| Technical issue | "My alerts stopped firing after updating AWS keys." | Triage → Technical |
| Plan upgrade | "I need to upgrade to Enterprise for SSO." | Triage → Billing (directly or via Technical) |
| Refund | "You charged me twice. I want a manager." | Triage → Billing → Escalation |
| Rate limits | "What are the Developer API rate limits?" | Triage → Technical |

Routing is decided by an LLM, so paths can vary.

## Project structure

```
clouddash/
├── agents/            # modular agents (not yet connected)
├── config/            # prompts and settings (not yet connected)
├── handover/          # handover trace protocol (not yet connected)
├── retrieval/         # query rewriting and search (not yet connected)
├── tests/             # tests for the modular version
├── app.py             # UI, agents, orchestration, knowledge base
├── requirements.txt
└── wake_up.py         # keep-alive ping
```

## Design notes

The running app lives in `app.py`, with the knowledge base held in an in-memory ChromaDB collection. That keeps deployment simple. The trade-off is that nothing persists, and articles are edited in code.

## Limitations

- The knowledge base has 15 short articles written into `app.py`.
- Retrieval has no relevance threshold, so unrelated questions still receive the closest article.
- Triage picks an agent only on the first turn. Later turns stay with the current agent unless it hands over.
- Routing relies on exact text flags rather than structured tool calls.
- Guardrails cover only a few patterns. There is no general PII redaction or fact checking.
- Escalation does not notify anyone, and refunds or plan changes are not executed.
- Sessions are held in memory and are lost when the session ends.
- Some dashboard figures (total sessions, resolution rate, KB hit percentage) are placeholders.
- The tests target the modular version and do not run against the current `app.py`.

## What I'd improve next

1. Connect the modular code to the app and fix the tests
2. Add a relevance threshold to retrieval
3. Replace text flags with structured tool calls
4. Build an evaluation set for routing and retrieval
5. Persist sessions

## Why I built this

I built this for an AI Engineering Intern take-home. I wanted to understand how multiple LLM agents can work together in a support workflow: routing a request, grounding answers in a knowledge base, and handing over when one agent is not enough.

## About

Shakshi Soni.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat&logo=linkedin)](https://www.linkedin.com/in/shakshi-soni-961048411/)
