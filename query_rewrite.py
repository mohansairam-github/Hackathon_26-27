"""App-side query rewriting for agentic retrieval.

The Knowledge base's own planner resolves follow-ups server-side, but that step
is an LLM call whose output varies run-to-run. To get more consistent, standalone
queries into retrieval — and to resolve follow-ups deterministically ourselves —
we optionally rewrite the user's latest message into a single standalone search
query BEFORE calling the base, using the Azure OpenAI client in ``llm.py`` at
temperature 0.

This is the one place the chatbot uses a generation LLM in the runtime path
(see CLAUDE.md); it is gated behind ``settings.enable_query_rewrite`` and always
degrades to the original question on any failure — rewriting must never break a
turn.
"""
from __future__ import annotations

import llm
from config import settings

try:  # optional; @traceable is a no-op passthrough when langsmith is absent
    from langsmith import traceable
except Exception:  # pragma: no cover
    def traceable(*d_args, **d_kwargs):
        def _wrap(fn):
            return fn

        return _wrap(d_args[0]) if d_args and callable(d_args[0]) else _wrap

_SYSTEM_PROMPT = (
    "You rewrite the user's latest message into a single, standalone search "
    "query for a knowledge base. Resolve pronouns and references like \"it\", "
    "\"that\", or \"the same one\" using the conversation. Expand obvious "
    "acronyms, and drop greetings/chit-chat. Preserve the user's intent and "
    "any specifics (names, IDs, statuses). Output ONLY the rewritten query, "
    "with no quotes, prefix, or explanation."
)


def _complete(messages: list[dict]) -> str:
    """Call the chat model, preferring temperature 0 for deterministic rewrites.

    Some newer deployments (gpt-5 / o-series style, e.g. `gpt-chat-latest`) reject
    any non-default temperature; on that specific error we retry without it so the
    rewrite still works (just less deterministic).
    """
    client = llm.client()
    try:
        resp = client.chat.completions.create(
            model=settings.chat_deployment, messages=messages, temperature=0.0
        )
    except Exception as exc:  # noqa: BLE001 - inspect then re-raise if unrelated
        if "temperature" not in str(exc).lower():
            raise
        resp = client.chat.completions.create(
            model=settings.chat_deployment, messages=messages
        )
    return (resp.choices[0].message.content or "").strip()


def _to_transcript(history: list[dict]) -> str:
    """Render prior turns as a compact transcript for the rewrite prompt."""
    lines = []
    window = history[-settings.history_window :]
    for m in window:
        content = (m.get("content") or "").strip()
        if content:
            lines.append(f"{m.get('role', 'user')}: {content}")
    return "\n".join(lines)


@traceable(run_type="chain", name="query-rewrite")
def rewrite(history: list[dict], question: str) -> str:
    """Return a standalone search query for ``question``.

    Uses the conversation ``history`` to resolve follow-ups. Falls back to the
    original ``question`` unchanged on any error (missing config, API failure,
    empty result) so a rewrite failure never breaks retrieval.
    """
    if not question.strip():
        return question
    try:
        transcript = _to_transcript(history)
        user_msg = (
            f"Conversation so far:\n{transcript}\n\n" if transcript else ""
        ) + f"Latest user message:\n{question}\n\nRewritten standalone query:"
        rewritten = _complete(
            [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
        )
        return rewritten or question
    except Exception:  # pragma: no cover - rewrite must never break a turn
        return question
