"""Azure AI Search agentic retrieval via a Knowledge base (nova-kb).

The Knowledge base does query planning, calls its knowledge sources (MCP servers
for ServiceNow / Confluence), and — because it's configured with answer
synthesis (gpt-5.4-nano) — returns a fully synthesized answer with inline
[ref_id:N] citations plus a references array. We use that answer directly.

Passing the conversation history as `messages` lets the base's planner resolve
follow-up questions.

Requires the preview SDK (azure.search.documents.knowledgebases), e.g.
azure-search-documents==12.1.0b1.
"""
from __future__ import annotations

from functools import lru_cache

from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError
from azure.search.documents.knowledgebases import KnowledgeBaseRetrievalClient
from azure.search.documents.knowledgebases.models import (
    KnowledgeBaseMessage,
    KnowledgeBaseMessageTextContent,
    KnowledgeBaseRetrievalRequest,
    SearchIndexKnowledgeSourceParams,
)

from config import settings
from tracing import emit_activity_runs

try:  # optional; @traceable is a no-op passthrough when langsmith is absent
    from langsmith import traceable
except Exception:  # pragma: no cover
    def traceable(*d_args, **d_kwargs):
        def _wrap(fn):
            return fn

        return _wrap(d_args[0]) if d_args and callable(d_args[0]) else _wrap


def _credential():
    if settings.use_identity:
        from azure.identity import DefaultAzureCredential

        return DefaultAzureCredential()
    return AzureKeyCredential(settings.search_key)


@lru_cache(maxsize=1)
def _client() -> KnowledgeBaseRetrievalClient:
    kwargs = {}
    if settings.search_api_version:
        kwargs["api_version"] = settings.search_api_version
    return KnowledgeBaseRetrievalClient(
        endpoint=settings.search_endpoint,
        knowledge_base_name=settings.knowledge_base_name,
        credential=_credential(),
        **kwargs,
    )


def _to_kb_messages(messages: list[dict]) -> list[KnowledgeBaseMessage]:
    window = messages[-settings.history_window :]
    return [
        KnowledgeBaseMessage(
            role=m["role"],
            content=[KnowledgeBaseMessageTextContent(text=m["content"])],
        )
        for m in window
        if m.get("content")
    ]


def _source_by_activity(activity) -> dict:
    """Map activity record id -> knowledge source name (for citation labels)."""
    labels: dict = {}
    for a in activity or []:
        aid = getattr(a, "id", None)
        name = getattr(a, "knowledge_source_name", None)
        if aid is not None and name:
            labels[aid] = name
    return labels


def _extract_answer(result) -> str:
    if getattr(result, "response", None):
        content = result.response[0].content
        if content:
            return getattr(content[0], "text", "") or ""
    return ""


def _activity_records(result) -> list[dict]:
    """Return the KB's step-by-step activity as plain dicts (query planning,
    each MCP tool call, answer synthesis) for tracing/inspection."""
    records: list[dict] = []
    for a in getattr(result, "activity", None) or []:
        data = getattr(a, "_data", None)
        records.append(dict(data) if isinstance(data, dict) else {})
    return records


def _extract_citations(result) -> list[dict]:
    source_by_activity = _source_by_activity(getattr(result, "activity", None))
    citations: list[dict] = []
    for ref in getattr(result, "references", None) or []:
        activity_source = getattr(ref, "activity_source", None)
        citations.append(
            {
                "ref_id": str(getattr(ref, "id", "")),
                "title": getattr(ref, "title", "") or "",
                "source": source_by_activity.get(activity_source, "") or getattr(ref, "type", ""),
                "tool_name": getattr(ref, "tool_name", "") or "",
                "score": getattr(ref, "reranker_score", None),
            }
        )
    return citations


@traceable(run_type="retriever", name="nova-kb")
def retrieve(messages: list[dict]) -> dict:
    """Run agentic retrieval + synthesis for a conversation.

    `messages` is the running conversation (oldest first), ending with the new
    user question. Returns:
        {"answer": <str>, "citations": [...], "activity": [...], "error": <str|None>}
    On total retrieval failure (e.g. a misconfigured knowledge source) we return
    a friendly error string rather than raising, so the UI stays usable.

    When LangSmith tracing is enabled, the KB's server-side steps (query
    planning, each MCP tool call, answer synthesis) are replayed as child runs
    under this span so they show up in the trace tree.
    """
    ks_params = [
        SearchIndexKnowledgeSourceParams(knowledge_source_name=name)
        for name in settings.knowledge_sources
    ] or None

    request = KnowledgeBaseRetrievalRequest(
        messages=_to_kb_messages(messages),
        knowledge_source_params=ks_params,
        include_activity=True,
    )

    retrieve_kwargs = {}
    if settings.kb_retrieve_headers:
        retrieve_kwargs["headers"] = settings.kb_retrieve_headers

    try:
        result = _client().retrieve(request, **retrieve_kwargs)
    except HttpResponseError as exc:
        return {
            "answer": "",
            "citations": [],
            "activity": [],
            "error": getattr(exc, "message", None) or str(exc),
        }

    activity = _activity_records(result)
    emit_activity_runs(activity)
    return {
        "answer": _extract_answer(result),
        "citations": _extract_citations(result),
        "activity": activity,
        "error": None,
    }
