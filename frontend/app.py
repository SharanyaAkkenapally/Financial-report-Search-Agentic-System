"""Streamlit chat UI for the BMO MDA Insights Tool."""

import os
import uuid

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("BMO MDA Insights")
st.sidebar.markdown(
    "Ask questions about **BMO Financial Group's 2025 Annual Report** "
    "(Management's Discussion & Analysis)."
)

section_filter = None

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**How it works:**\n"
    "- An AI agent searches the BMO MDA document\n"
    "- Answers include page citations\n"
    "- Provide feedback with 👍 / 👎"
)

if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.session_state.session_id = str(uuid.uuid4())
    st.rerun()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _send_feedback(trace_id: str, rating: str):
    """Send feedback to the backend."""
    try:
        requests.post(
            f"{BACKEND_URL}/feedback",
            json={"trace_id": trace_id, "rating": rating},
            timeout=5,
        )
        st.toast(f"Feedback recorded: {'Helpful' if rating == 'positive' else 'Not helpful'}")
    except Exception:
        st.toast("Failed to send feedback")


def _dedupe_citations(citations: list[dict]) -> list[dict]:
    """Sort citations by relevance and return top 5, filtering out exact zeros."""
    filtered = [c for c in citations if c.get("relevance_score", 0) > 0]
    return sorted(filtered, key=lambda x: x.get("relevance_score", 0), reverse=True)[:5]


def _show_sources(citations: list[dict], expander_label: str = "View Sources"):
    """Render deduplicated, filtered citations in an expander."""
    deduped = _dedupe_citations(citations)
    if not deduped:
        return
    with st.expander(expander_label):
        for cite in deduped:
            score_pct = round(cite.get("relevance_score", 0) * 100, 1)
            st.markdown(
                f"- **Page {cite['page_num']}** | "
                f"Section: {cite.get('heading', 'N/A')} | "
                f"Relevance: {score_pct}%"
            )


def _show_feedback_buttons(trace_id: str):
    """Render 👍 / 👎 feedback buttons."""
    col1, col2, _ = st.columns([1, 1, 10])
    with col1:
        if st.button("👍", key=f"up_{trace_id}"):
            _send_feedback(trace_id, "positive")
    with col2:
        if st.button("👎", key=f"down_{trace_id}"):
            _send_feedback(trace_id, "negative")


# ---------------------------------------------------------------------------
# Chat interface
# ---------------------------------------------------------------------------

st.title("BMO 2025 MDA — Financial Insights")

# Display chat history
for msg in st.session_state.messages:
    avatar = "👤" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            if msg.get("citations"):
                _show_sources(msg["citations"], "Document Sources")
            if msg.get("trace_id"):
                _show_feedback_buttons(msg["trace_id"])

# Chat input
if prompt := st.chat_input("Ask about BMO's 2025 MDA..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # Get agent response
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Analyzing..."):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/chat",
                    json={
                        "session_id": st.session_state.session_id,
                        "message": prompt,
                        "section_filter": section_filter,
                    },
                    timeout=60,
                )

                if resp.ok:
                    data = resp.json()
                    answer = data["answer"]
                    citations = data.get("citations", [])
                    trace_id = data.get("trace_id")

                    st.markdown(answer)
                    _show_sources(citations)
                    if trace_id:
                        _show_feedback_buttons(trace_id)

                    # Save to session
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "citations": citations,
                        "trace_id": trace_id,
                    })
                    st.session_state.session_id = data["session_id"]

                else:
                    error_msg = f"Error: {resp.status_code} — {resp.text}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg,
                    })

            except requests.ConnectionError:
                st.error("Cannot connect to backend. Is the backend service running?")
            except requests.Timeout:
                st.error("Request timed out. The agent may need more time for complex queries.")
