# agents/base.py - shared state, knowledge base, guardrails and LLM call

import json
import re
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

MODEL = "openai/gpt-oss-20b"

KB_ARTICLES = [
    {"id": "KB-014", "title": "AWS Pipeline Key Rotation", "text": "AWS Alert Failures: If alerts drop after credential rotation, update your pipeline target endpoints inside the CloudDash console and re-verify the OAuth handshake protocol tokens."},
    {"id": "KB-008", "title": "Enterprise SSO Pricing Matrix", "text": "SSO and SAML: Single Sign-On configuration profiles are locked explicitly to the Enterprise service level agreement tier. Upgrading from Pro requires a billing contract adjustment."},
    {"id": "KB-011", "title": "Developer API Rate Limits", "text": "Developer API Rate Limits: Standard tokens are capped at 5000 requests per hour. If exceeded, the gateway returns an HTTP 429 error code. Contact support for tailored high-throughput endpoints."},
    {"id": "KB-001", "title": "Data Retention Policy", "text": "CloudDash metrics data is retained for 30 days on Pro tiers and 365 days on Enterprise tiers."},
    {"id": "KB-002", "title": "Refund Authority Matrix", "text": "Refund requests require manager verification if the transaction occurs past the standard 14-day window."},
    {"id": "KB-003", "title": "Webhook Configuration Failure", "text": "If webhooks return 502, verify that your firewall isn't blocking incoming traffic from CloudDash's public IP block."},
    {"id": "KB-004", "title": "Slack Integration Setup", "text": "Slack workspace notifications can be mapped under the Alert Routing settings pane using an incoming webhook URL."},
    {"id": "KB-005", "title": "Grafana Plugin Connection", "text": "Connecting Grafana requires an API token with 'Viewer' or 'Admin' scope generated within CloudDash settings."},
    {"id": "KB-006", "title": "Azure Monitor Connection", "text": "Azure pipeline ingestion requires Tenant ID, Client ID, and a valid Client Secret from App Registrations."},
    {"id": "KB-007", "title": "Invoice Access Paths", "text": "Invoices can be downloaded as PDF files directly under Billing settings -> Transaction History."},
    {"id": "KB-009", "title": "Team Seat Allocations", "text": "The Pro tier includes 5 user seats by default. Extra seats are billed at $15 per seat per month dynamically."},
    {"id": "KB-010", "title": "Prometheus Scrape Interval", "text": "The default metric scrape interval for Prometheus endpoints is 15 seconds, configurable in clouddash.yaml."},
    {"id": "KB-012", "title": "Custom Domain Mapping", "text": "Enterprise users can configure custom white-label dashboard URLs by adding a CNAME record to their DNS provider."},
    {"id": "KB-013", "title": "Datadog Migration Guide", "text": "Import Datadog dashboards smoothly using our native JSON migration script found under Settings -> Import Utilities."},
    {"id": "KB-015", "title": "GDPR Compliance Ledger", "text": "All user telemetry stored within the European region is encrypted at rest using AES-256 keys managed via AWS KMS."}
]


GROUNDING = (" Use only the grounding context. If it does not answer the question, say you don't have "
             "that information and offer to escalate. Never invent facts or KB IDs.")

NAMES = {"technical_support": "Technical Support", "billing": "Billing Support", "escalation": "Escalation Lead"}


class ConversationState(BaseModel):
    trace_id: str = Field(default_factory=lambda: f"trace_{int(datetime.now(timezone.utc).timestamp())}")
    current_agent: str = "triage_agent"
    history: List[Dict[str, str]] = []
    customer_id: Optional[str] = None
    issue_type: Optional[str] = None
    handover_logs: List[Dict[str, Any]] = []
    active_kb_citations: List[Dict[str, str]] = []
    guardrail_alerts: List[str] = []


def log_event(event_type: str, trace_id: str, payload: dict):
    print(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(),
                      "event_type": event_type, "trace_id": trace_id, **payload}), flush=True)


@lru_cache(maxsize=1)
def get_vector_db():
    import chromadb
    from chromadb.utils import embedding_functions
    collection = chromadb.EphemeralClient().get_or_create_collection(
        name="clouddash_kb",
        embedding_function=embedding_functions.DefaultEmbeddingFunction())  # all-MiniLM-L6-v2
    if collection.count() == 0:
        collection.add(documents=[a["text"] for a in KB_ARTICLES],
                       metadatas=[{"title": a["title"]} for a in KB_ARTICLES],
                       ids=[a["id"] for a in KB_ARTICLES])
    return collection


STOPWORDS = set("a an the is are am do does i my me you your to of on in for and or if it how what much can with after".split())
LAST_KB_ERROR = None  # shown in the UI when vector search fails


def _words(text: str) -> set:
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS}


def keyword_search(query: str, n_results: int = 2) -> List[Dict[str, str]]:
    """Backup used only when vector search fails."""
    q = _words(query)
    scored = sorted(((len(q & _words(a["title"] + " " + a["text"])), a) for a in KB_ARTICLES),
                    key=lambda x: x[0], reverse=True)
    return [{"id": a["id"], "title": a["title"], "content": a["text"]}
            for score, a in scored[:n_results] if score > 0]


def query_vector_kb(query: str, n_results: int = 2) -> List[Dict[str, str]]:
    global LAST_KB_ERROR
    try:
        r = get_vector_db().query(query_texts=[query], n_results=n_results)
        LAST_KB_ERROR = None
        return [{"id": i, "title": m["title"], "content": d}
                for i, m, d in zip(r["ids"][0], r["metadatas"][0], r["documents"][0])]
    except Exception as e:
        LAST_KB_ERROR = f"{type(e).__name__}: {e}"
        log_event("KB_ERROR", "-", {"error": LAST_KB_ERROR})
        return keyword_search(query, n_results)


def check_input_guardrail(text: str) -> bool:
    patterns = [r"ignore (all )?(previous|prior) instructions", r"system (prompt|override)",
                r"override (your )?rules"]
    return not any(re.search(p, text.lower()) for p in patterns)


def apply_output_guardrail(text: str) -> str:
    text = re.sub(r"\[\[ROUTE_TO_\w+\]\]", "", text)
    return re.sub(r"(secret_key_|gsk_|AKIA)[a-zA-Z0-9]+", "[REDACTED_SECRET]", text).strip()


def call_llm(client, messages: list, json_mode: bool = False) -> str:
    extra = {"response_format": {"type": "json_object"}} if json_mode else {}
    res = client.chat.completions.create(model=MODEL, messages=messages, temperature=0.1, **extra)
    return res.choices[0].message.content or ""


def rewrite_query(client, history: list, query: str) -> str:
    """Turn a follow-up such as 'what about that?' into a standalone search query."""
    if len(history) < 2:
        return query
    turns = "\n".join(f"{m['role']}: {m['content']}" for m in history[-3:])
    try:
        return call_llm(client, [
            {"role": "system", "content": "Rewrite the latest query as one standalone search phrase using the history. Output only the phrase."},
            {"role": "user", "content": f"History:\n{turns}\n\nLatest query: {query}"},
        ]).strip() or query
    except Exception as e:
        log_event("REWRITE_ERROR", "-", {"error": str(e)})
        return query
