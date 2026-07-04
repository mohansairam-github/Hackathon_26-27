"""Streamlit chat UI for the RAG assistant.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import uuid

import streamlit as st

import graph
import memory

st.set_page_config(page_title="Knowledge Assistant", page_icon="💬")

SOURCE_BADGES = {
    "snow": "🟢 ServiceNow",
    "servicenow": "🟢 ServiceNow",
    "confluence": "🔵 Confluence",
    "kibana": "🟣 Kibana",
}


def _badge(source: str) -> str:
    """Match a knowledge-source name (e.g. 'servicenow-ks') to a friendly badge."""
    s = (source or "").lower()
    for key, label in SOURCE_BADGES.items():
        if key in s:
            return label
    return source or "Source"


def _render_sources(citations: list[dict]) -> None:
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})"):
        for i, c in enumerate(citations, start=1):
            badge = _badge(c.get("source", ""))
            title = c.get("title") or "(untitled)"
            if c.get("url"):
                st.markdown(f'{i}. {badge} — [{title}]({c["url"]})')
            else:
                st.markdown(f"{i}. {badge} — {title}")


# --- Session bootstrap -----------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    # Rehydrate visible history from Cosmos for this session id.
    st.session_state.messages = memory.load_thread(st.session_state.session_id)

def _new_conversation() -> None:
    """Reset to a fresh thread. Runs as a callback (before widgets re-instantiate),
    which is the only place a widget-backed key like `session_id` may be reassigned."""
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = []


with st.sidebar:
    st.header("Knowledge Assistant")
    st.caption("Answers grounded in ServiceNow, Confluence & Kibana.")
    st.text_input("Session ID", key="session_id", help="Reuse an ID to resume a past thread.")
    st.button("New conversation", on_click=_new_conversation)

st.title("💬 Knowledge Assistant")

GREETING = (
    "👋 Hello, I'm **Nova**, your AI Knowledge Assistant. I'm ready to help — "
    "just ask a question and I'll search ServiceNow, Confluence, Kibana, and the "
    "web to bring you grounded answers."
)

# --- Greeting (shown only on an empty thread, never persisted) --------------

if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown(GREETING)

# --- Replay history --------------------------------------------------------

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            _render_sources(msg.get("citations", []))

# --- Handle a new turn -----------------------------------------------------

if prompt := st.chat_input("Ask a question..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        citations, error, token_stream = graph.answer(
            st.session_state.session_id, prompt
        )
        full = st.write_stream(token_stream)
        if error and not full:
            full = f"⚠️ Retrieval failed: {error}"
            st.warning(full)
        _render_sources(citations)

    st.session_state.messages.append(
        {"role": "assistant", "content": full, "citations": citations}
    )
