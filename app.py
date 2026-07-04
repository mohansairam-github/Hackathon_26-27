"""Streamlit chat UI for the RAG assistant — "Knowledge Hub".

Run with:  streamlit run app.py

The look is a warm, desktop-style knowledge assistant: a branded sidebar
(New chat, connected Sources, Recent conversations) and a main area with a
hero + suggestion cards on an empty thread, then the chat stream once a
conversation starts. Retrieval/branding are unchanged — this is presentation
plus a Recent-threads list.
"""
from __future__ import annotations

import uuid

import streamlit as st

import graph
import knowledge_base
import memory

st.set_page_config(
    page_title="Knowledge Hub",
    page_icon="🔶",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Source catalog --------------------------------------------------------
# Friendly label + colored badge for each connected knowledge source. Derived
# from the configured source names so the sidebar reflects reality; falls back
# to a sensible default trio when KNOWLEDGE_SOURCES isn't set.

_SOURCE_STYLES = [
    # (match substrings, label, badge letters, badge bg, badge fg)
    # Ordered specific -> general: the first matching rule wins, so the two
    # ServiceNow sources (MCP vs KB search index) get distinct toggles.
    (("confluence",), "Confluence", "C", "#dbe7fb", "#2c5fb8"),
    (("snow-mcp", "mcp"), "ServiceNow (MCP)", "SN", "#d8f0e3", "#1f7a4d"),
    (("snowkb", "kbsearch", "snow", "servicenow"), "ServiceNow KB", "SK", "#d3ecdd", "#146c46"),
    (("web",), "Web", "W", "#fde6cf", "#a5641a"),
    (("kibana",), "Kibana", "K", "#eadcf7", "#7b3fb0"),
]


def _catalog() -> list[dict]:
    # Source of truth is the knowledge base's own source list (falls back to the
    # KNOWLEDGE_SOURCES env var inside base_source_names()).
    names = list(knowledge_base.base_source_names())
    entries: list[dict] = []
    by_label: dict[str, dict] = {}

    def _style(name: str) -> dict:
        low = (name or "").lower()
        for subs, label, badge, bg, fg in _SOURCE_STYLES:
            if any(s in low for s in subs):
                return {"label": label, "badge": badge, "bg": bg, "fg": fg}
        # Unknown source name: show it as-is with a neutral badge.
        return {
            "label": name,
            "badge": (name[:1] or "?").upper(),
            "bg": "#e6e2da",
            "fg": "#6b6459",
        }

    # One entry per friendly label; `names` holds the raw KB source name(s) it
    # maps to, so toggling an entry restricts exactly those sources.
    if names:
        for n in names:
            s = _style(n)
            label = s["label"]
            if label in by_label:
                by_label[label]["names"].append(n)
            else:
                e = {"key": label, "label": label, "names": [n], **s}
                by_label[label] = e
                entries.append(e)
    if not entries:
        # Default trio matching the app's documented sources (no real names to
        # restrict by, so toggles are cosmetic in this demo state).
        for _subs, label, badge, bg, fg in _SOURCE_STYLES:
            entries.append(
                {"key": label, "label": label, "names": [], "badge": badge, "bg": bg, "fg": fg}
            )
    return entries


SOURCE_CATALOG = _catalog()

# --- Citation badges (per-answer sources) ----------------------------------

SOURCE_BADGES = {
    "confluence": "🔵 Confluence",
    "snow": "🟢 ServiceNow",
    "servicenow": "🟢 ServiceNow",
    "web": "🟠 Web",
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


# --- Styling ---------------------------------------------------------------

def _inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500&family=Inter:wght@400;500;600&display=swap');

        :root {
            --kh-bg: #f4f1ec;
            --kh-surface: #ffffff;
            --kh-accent: #b8532f;
            --kh-accent-soft: #f0e3dc;
            --kh-border: #e4ddd2;
            --kh-text: #2b2b2b;
            --kh-muted: #8a8378;
        }

        /* App canvas */
        .stApp { background: var(--kh-bg); }
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

        /* Hide default Streamlit chrome. NOTE: the collapsed-sidebar expand
           arrow lives INSIDE the toolbar, so we must NOT hide the whole
           toolbar — only the right-side clutter (menu / deploy / status). */
        footer { visibility: hidden; }
        [data-testid="stToolbarActions"],
        [data-testid="stMainMenu"],
        [data-testid="stAppDeployButton"],
        [data-testid="stStatusWidget"],
        [data-testid="stDecoration"] { display: none !important; }
        header[data-testid="stHeader"] { background: transparent; }
        /* Make the reopen-sidebar arrow clearly visible in our theme. */
        [data-testid="stExpandSidebarButton"] {
            visibility: visible !important;
            opacity: 1 !important;
            z-index: 1000000 !important;
        }
        [data-testid="stExpandSidebarButton"] svg {
            color: var(--kh-accent) !important;
            fill: var(--kh-accent) !important;
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background: #faf8f4;
            border-right: 1px solid var(--kh-border);
        }
        [data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }

        .kh-brand {
            display: flex; align-items: center; gap: .6rem;
            font-weight: 600; font-size: 1.15rem; color: var(--kh-text);
            margin-bottom: 1rem;
        }
        .kh-brand .kh-logo {
            width: 34px; height: 34px; border-radius: 9px;
            background: var(--kh-accent); color: #fff;
            display: flex; align-items: center; justify-content: center;
            font-size: 1rem;
        }
        .kh-section {
            text-transform: uppercase; letter-spacing: .08em;
            font-size: .7rem; font-weight: 600; color: var(--kh-muted);
            margin: 1.2rem 0 .4rem;
        }
        .kh-source-row { display: flex; align-items: center; gap: .55rem; }
        .kh-badge {
            width: 26px; height: 26px; border-radius: 7px;
            display: flex; align-items: center; justify-content: center;
            font-size: .72rem; font-weight: 700;
        }
        .kh-footer {
            border-top: 1px solid var(--kh-border);
            margin-top: 1.5rem; padding-top: .8rem;
            color: var(--kh-muted); font-size: .8rem;
        }
        .kh-footer b { color: var(--kh-text); }

        /* New chat button (primary) */
        [data-testid="stSidebar"] .stButton > button {
            width: 100%; text-align: left;
            border-radius: 9px; border: 1px solid var(--kh-border);
            background: var(--kh-surface); color: var(--kh-text);
            font-weight: 500;
        }
        [data-testid="stSidebar"] .stButton > button:hover {
            border-color: var(--kh-accent); color: var(--kh-accent);
        }

        /* Hero */
        .kh-hero { text-align: center; margin: 3.5rem auto 2rem; }
        .kh-hero .kh-diamond {
            width: 64px; height: 64px; border-radius: 16px;
            background: var(--kh-accent); color: #fff;
            display: inline-flex; align-items: center; justify-content: center;
            font-size: 1.7rem; margin-bottom: 1.2rem;
        }
        .kh-hero h1 {
            font-family: 'Newsreader', Georgia, serif;
            font-weight: 500; font-size: 2.6rem; color: var(--kh-text);
            margin: 0 0 .5rem;
        }
        .kh-hero p { color: var(--kh-muted); font-size: 1.05rem; margin: 0 auto; max-width: 560px; }

        /* Suggestion cards */
        .kh-cards .stButton > button {
            width: 100%; text-align: left; min-height: 74px;
            padding: 1rem 1.1rem; border-radius: 12px;
            border: 1px solid var(--kh-border); background: var(--kh-surface);
            color: var(--kh-text); font-weight: 500; font-size: .98rem;
            line-height: 1.35;
        }
        .kh-cards .stButton > button:hover {
            border-color: var(--kh-accent);
            box-shadow: 0 2px 10px rgba(184,83,47,.08);
        }

        .kh-searching {
            text-align: center; color: var(--kh-muted);
            font-size: .85rem; margin-top: .4rem;
        }

        /* Chat input */
        [data-testid="stChatInput"] textarea { font-size: 1rem; }
        [data-testid="stChatInput"] > div {
            border-radius: 14px; border: 1px solid var(--kh-border);
            background: var(--kh-surface);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# --- Session bootstrap -----------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    # Rehydrate visible history from Cosmos for this session id.
    st.session_state.messages = memory.load_thread(st.session_state.session_id)
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


def _new_conversation() -> None:
    """Reset to a fresh thread."""
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.pending_prompt = None


def _open_thread(session_id: str) -> None:
    """Load an existing thread from the Recent list."""
    st.session_state.session_id = session_id
    st.session_state.messages = memory.load_thread(session_id)
    st.session_state.pending_prompt = None


def _enabled_source_count() -> int:
    return sum(
        1 for e in SOURCE_CATALOG if st.session_state.get(f"src_{e['key']}", True)
    )


def _selected_sources() -> list[str] | None:
    """Raw KB source names for the enabled toggles, to pass to retrieval.

    Returns None when the catalog has no real source names (demo fallback), so
    retrieval queries every source the base owns. Otherwise returns exactly the
    enabled sources' raw names (possibly empty if the user disabled everything).
    """
    if not any(e["names"] for e in SOURCE_CATALOG):
        return None
    selected: list[str] = []
    for e in SOURCE_CATALOG:
        if st.session_state.get(f"src_{e['key']}", True):
            selected.extend(e["names"])
    return selected


_inject_css()

# --- Sidebar ---------------------------------------------------------------

with st.sidebar:
    st.markdown(
        '<div class="kh-brand"><span class="kh-logo">◆</span> Knowledge Hub</div>',
        unsafe_allow_html=True,
    )
    st.button("➕  New chat", on_click=_new_conversation, key="new_chat")

    st.markdown('<div class="kh-section">Sources</div>', unsafe_allow_html=True)
    for e in SOURCE_CATALOG:
        col_badge, col_toggle = st.columns([1, 4], vertical_alignment="center")
        with col_badge:
            st.markdown(
                f'<div class="kh-badge" style="background:{e["bg"]};color:{e["fg"]}">'
                f'{e["badge"]}</div>',
                unsafe_allow_html=True,
            )
        with col_toggle:
            st.toggle(e["label"], value=True, key=f"src_{e['key']}")

    st.markdown('<div class="kh-section">Recent</div>', unsafe_allow_html=True)
    recent = memory.list_recent(limit=8)
    if recent:
        for r in recent:
            st.button(
                f"💬  {r['title']}",
                key=f"recent_{r['session_id']}",
                on_click=_open_thread,
                args=(r["session_id"],),
            )
    else:
        st.caption("No conversations yet.")

    st.markdown(
        '<div class="kh-footer"><b>Nova</b><br>Grounded in your connected sources</div>',
        unsafe_allow_html=True,
    )

# --- Main area -------------------------------------------------------------

GREETING = (
    "👋 Hello, I'm **Nova**, your AI Knowledge Assistant. Ask a question and I'll "
    "search your connected sources to bring you grounded, cited answers."
)

# Resolve any prompt submitted this run: a clicked suggestion card, or the
# chat input at the bottom.
prompt = st.chat_input("Ask about IT procedures, access, incidents…")

if not st.session_state.messages and st.session_state.pending_prompt is None and not prompt:
    # Hero / empty state.
    n = _enabled_source_count()
    st.markdown(
        f"""
        <div class="kh-hero">
            <div class="kh-diamond">◆</div>
            <h1>How can I help you today?</h1>
            <p>Ask a question and Nova will search across your connected knowledge
            sources, then cite the articles it used.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="kh-searching">🔎 Searching {n} connected '
        f'source{"s" if n != 1 else ""}</div>',
        unsafe_allow_html=True,
    )
else:
    # Conversation state: greeting (empty thread only) + history + new turn.
    if not st.session_state.messages:
        with st.chat_message("assistant"):
            st.markdown(GREETING)

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_sources(msg.get("citations", []))

# A pending suggestion takes precedence over the (empty) chat input.
if st.session_state.pending_prompt:
    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

# --- Handle a new turn -----------------------------------------------------

if prompt:
    selected_sources = _selected_sources()
    if selected_sources is not None and not selected_sources:
        st.warning("Enable at least one source in the sidebar to search.")
        st.stop()

    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Nova is searching your sources…"):
            citations, error, token_stream, search_query = graph.answer(
                st.session_state.session_id, prompt, sources=selected_sources
            )
        if search_query:
            st.caption(f"🔎 Searched for: {search_query}")
        full = st.write_stream(token_stream)
        if error and not full:
            full = f"⚠️ Retrieval failed: {error}"
            st.warning(full)
        _render_sources(citations)

    st.session_state.messages.append(
        {"role": "assistant", "content": full, "citations": citations}
    )