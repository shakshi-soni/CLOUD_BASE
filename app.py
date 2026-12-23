# app.py - Streamlit UI only; agents live in agents/
import html
import os

import streamlit as st
from groq import Groq

from agents import base
from agents.orchestrator import ConversationState, run_orchestration_loop

GROQ_API_KEY = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")

st.set_page_config(page_title="CloudDash AI Support Engine", page_icon="⚡",
                   layout="wide", initial_sidebar_state="expanded")

if not GROQ_API_KEY:
    st.error("⚠️ GROQ_API_KEY missing. Add it to environment variables or Streamlit secrets.")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)

st.markdown("""
    <style>
    .stApp { background-color: #0A0F1C; color: #F3F4F6; }
    section[data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid #1F2937;
    }
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366F1 0%, #a855f7 50%, #10B981 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
        padding-bottom: 0px;
    }
    .hero-subtitle {
        font-size: 1.15rem;
        color: #9CA3AF;
        margin-top: 4px;
        margin-bottom: 4px;
        font-weight: 500;
    }
    .hero-badges {
        font-size: 0.85rem;
        color: #6366F1;
        font-weight: 600;
        letter-spacing: 0.05em;
        margin-bottom: 25px;
    }
    div.stButton > button:first-child {
        background: #111827;
        color: #E5E7EB;
        border: 1px solid #1F2937;
        border-radius: 8px;
        padding: 0.6rem;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    div.stButton > button:first-child:hover {
        border-color: #6366F1;
        color: #6366F1;
        background: #1E1B4B;
    }
    .kpi-box {
        background: #111827;
        border: 1px solid #1F2937;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .kpi-title {
        font-size: 0.75rem;
        color: #9CA3AF;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #F9FAFB;
    }
    .pipeline-container {
        background: #111827;
        border: 1px solid #1F2937;
        padding: 1.2rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
    }
    .pipeline-node {
        padding: 10px 12px;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
        text-align: center;
        margin: 6px 0;
        border: 1px solid transparent;
        opacity: 0.25;
        transition: all 0.3s ease;
    }
    .node-active { 
        opacity: 1.0 !important; 
        box-shadow: 0 0 15px rgba(99, 102, 241, 0.3);
        transform: scale(1.02);
    }
    .node-triage { background: #1E1B4B; color: #818CF8; border-color: #312E81; }
    .node-tech { background: #06282D; color: #22D3EE; border-color: #083344; }
    .node-billing { background: #062F21; color: #34D399; border-color: #064E3B; }
    .node-escalation { background: #450A0A; color: #F87171; border-color: #7F1D1D; }
    .timeline-card {
        background: #111827;
        border-left: 3px solid #6366F1;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.8rem;
        border-top: 1px solid #1F2937;
        border-right: 1px solid #1F2937;
        border-bottom: 1px solid #1F2937;
    }
    .guardrail-warning {
        background: #450A0A;
        border: 1px solid #EF4444;
        padding: 1rem;
        border-radius: 8px;
        color: #F87171;
        margin-bottom: 1rem;
        font-size: 0.9rem;
    }
    .clean-hr { border: 0; height: 1px; background: #1F2937; margin: 1.5rem 0; }
    </style>
""", unsafe_allow_html=True)

if "core_state" not in st.session_state:
    st.session_state.core_state = ConversationState()

current_state = st.session_state.core_state

st.markdown("<h1 class='hero-title'>CloudDash AI Support Engine</h1>", unsafe_allow_html=True)
st.markdown("<p class='hero-subtitle'>Multi-Agent Customer Support Platform</p>", unsafe_allow_html=True)
st.markdown("<p class='hero-badges'>POWERED BY RAG • AGENT ROUTING • HUMAN ESCALATION</p>", unsafe_allow_html=True)

user_messages = sum(m["role"] == "user" for m in current_state.history)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.markdown(f"<div class='kpi-box'><div class='kpi-title'>Messages This Session</div><div class='kpi-value'>{user_messages}</div></div>", unsafe_allow_html=True)
with kpi2:
    st.markdown("<div class='kpi-box'><div class='kpi-title'>Core Runtime Agents</div><div class='kpi-value' style='color:#6366F1;'>4 Active</div></div>", unsafe_allow_html=True)
with kpi3:
    st.markdown(f"<div class='kpi-box'><div class='kpi-title'>Inter-Agent Handovers</div><div class='kpi-value' style='color:#F59E0B;'>{len(current_state.handover_logs)}</div></div>", unsafe_allow_html=True)
with kpi4:
    st.markdown(f"<div class='kpi-box'><div class='kpi-title'>KB Articles Retrieved</div><div class='kpi-value' style='color:#10B981;'>{len(current_state.active_kb_citations)}</div></div>", unsafe_allow_html=True)

st.markdown("<div class='clean-hr'></div>", unsafe_allow_html=True)

for alert in current_state.guardrail_alerts:
    st.markdown(f"<div class='guardrail-warning'>{alert}</div>", unsafe_allow_html=True)

with st.sidebar:
    if base.LAST_KB_ERROR:
        st.warning(f"Vector search failed, using keyword backup. {base.LAST_KB_ERROR}")
    st.markdown("<h3 style='color:#F9FAFB; margin-bottom:1rem; font-size:1.1rem;'>🛰️ Operational Parameters</h3>", unsafe_allow_html=True)
    st.markdown(f"""
        <div style='background:#111827; border:1px solid #1F2937; padding:0.8rem; border-radius:6px; margin-bottom:10px;'>
            <div style='font-size:0.7rem; color:#9CA3AF; text-transform:uppercase;'>System Session Trace</div>
            <div style='font-family:monospace; color:#6366F1; font-weight:600; font-size:0.85rem;'>{current_state.trace_id}</div>
        </div>
        <div style='background:#111827; border:1px solid #1F2937; padding:0.8rem; border-radius:6px;'>
            <div style='font-size:0.7rem; color:#9CA3AF; text-transform:uppercase; margin-bottom:4px;'>Context Metadata Ledger</div>
            <div style='font-size:0.8rem; color:#E5E7EB;'><b>Customer ID:</b> {html.escape(current_state.customer_id or 'Unassigned')}</div>
            <div style='font-size:0.8rem; color:#E5E7EB; margin-top:2px;'><b>Focus Group:</b> {html.escape(str(current_state.issue_type or 'Pending input...'))}</div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<div style='margin-top:2rem;'></div>", unsafe_allow_html=True)
    if st.button("🔄 Clear System Session Core", key="clear_state_btn"):
        st.session_state.core_state = ConversationState()
        st.rerun()

st.markdown("<p style='font-size:0.75rem; font-weight:600; color:#9CA3AF; text-transform:uppercase; margin-bottom:0.6rem; letter-spacing:0.05em;'>Pre-seeded System Validation Scenarios</p>", unsafe_allow_html=True)
b1, b2, b3, b4 = st.columns(4)
faq_query = None
with b1:
    if st.button("📋 1. AWS Metrics Failure", key="faq_1"):
        faq_query = "My customer ID is CUST-901. My CloudDash alerts stopped firing after updating AWS keys."
with b2:
    if st.button("🔄 2. Cross-Domain Transfer", key="faq_2"):
        faq_query = "I am currently using your Pro tier, but I need to upgrade to Enterprise to check out SSO options."
with b3:
    if st.button("🚨 3. Refund Manager Path", key="faq_3"):
        faq_query = "You charged my card twice. I need an immediate refund and demand to talk to a manager."
with b4:
    if st.button("🔍 4. Rate Limit Verification", key="faq_4"):
        faq_query = "What are the standard Rate limits for making queries against the Developer API?"

if faq_query:
    run_orchestration_loop(current_state, faq_query, client)
    st.rerun()

st.markdown("<div class='clean-hr'></div>", unsafe_allow_html=True)

chat_layout, telemetry_layout = st.columns([11, 9], gap="large")

with chat_layout:
    st.markdown("<h4 style='color:#F9FAFB; margin-bottom:1.2rem; font-size:1.1rem; font-weight:600;'>💬 Customer Conversation</h4>", unsafe_allow_html=True)
    
    for msg in current_state.history:
        if msg["role"] == "user":
            st.chat_message("user").markdown(msg["content"])
        else:
            st.chat_message("assistant").markdown(msg["content"])
            
    if user_prompt := st.chat_input("Ask CloudDash Support..."):
        run_orchestration_loop(current_state, user_prompt, client)
        st.rerun()

with telemetry_layout:

    st.markdown("<h4 style='color:#F9FAFB; margin-bottom:0.8rem; font-size:1.1rem; font-weight:600;'>🧬 Agent Pipeline State Matrix</h4>", unsafe_allow_html=True)
    c = current_state.current_agent
    triage_act = "node-active" if c == "triage_agent" else ""
    tech_act = "node-active" if c == "technical_support" else ""
    billing_act = "node-active" if c == "billing" else ""
    esc_act = "node-active" if c == "escalation" else ""
    
    st.markdown(f"""
        <div class='pipeline-container'>
            <div class='pipeline-node node-triage {triage_act}'>🟣 Triage Agent</div>
            <div style='text-align:center; color:#6366F1; margin:1px 0; font-size:0.75rem;'>↓</div>
            <div class='pipeline-node node-tech {tech_act}'>🔵 Technical Support Agent</div>
            <div style='text-align:center; color:#6366F1; margin:1px 0; font-size:0.75rem;'>↓</div>
            <div class='pipeline-node node-billing {billing_act}'>🟢 Billing Agent</div>
            <div style='text-align:center; color:#6366F1; margin:1px 0; font-size:0.75rem;'>↓</div>
            <div class='pipeline-node node-escalation {esc_act}'>🔴 Escalation Agent</div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<h4 style='color:#F9FAFB; margin-bottom:0.8rem; font-size:1.1rem; font-weight:600;'>📚 Retrieved Grounding Sources</h4>", unsafe_allow_html=True)
    if current_state.active_kb_citations:
        st.markdown("<div style='background:#111827; border:1px solid #1F2937; padding:1rem; border-radius:10px; margin-bottom:1.5rem;'>", unsafe_allow_html=True)
        for cite in current_state.active_kb_citations:
            st.markdown(f"""
                <div style='display:flex; justify-content:space-between; margin-bottom:8px;'>
                    <span style='background:#1E1B4B; color:#818CF8; font-size:0.75rem; font-weight:700; padding:2px 6px; border-radius:4px;'>{cite['id']}</span>
                    <span style='color:#9CA3AF; font-size:0.8rem; font-weight:500;'><b>{cite['title']}</b></span>
                </div>
                <div style='font-size:0.75rem; color:#9CA3AF; margin-bottom:10px;'>{cite['content']}</div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div style='color:#9CA3AF; font-size:0.85rem; font-style:italic; margin-bottom:1.5rem;'>No knowledge assets fetched yet.</div>", unsafe_allow_html=True)

    st.markdown("<h4 style='color:#F9FAFB; margin-bottom:0.8rem; font-size:1.1rem; font-weight:600;'>⏳ Handover Activity Feed</h4>", unsafe_allow_html=True)
    if current_state.handover_logs:
        for item in current_state.handover_logs:
            st.markdown(f"""
                <div class='timeline-card'>
                    <div style='display:flex; justify-content:space-between; font-size:0.75rem; margin-bottom:4px;'>
                        <span style='color:#6366F1; font-weight:700;'>{item.get('source')} ➔ {item.get('target')}</span>
                        <span style='color:#9CA3AF; font-weight:600;'>{item.get('timestamp')}</span>
                    </div>
                    <div style='font-size:0.85rem; color:#D1D5DB;'><b>Routing Exception Trigger:</b> {html.escape(str(item.get('reason')))}</div>
                </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("<div style='color:#9CA3AF; font-size:0.85rem; font-style:italic;'>Waiting for pipeline orchestration transitions...</div>", unsafe_allow_html=True)
