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

from collections import OrderedDict
from functools import lru_cache

from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.knowledgebases import KnowledgeBaseRetrievalClient
from azure.search.documents.knowledgebases.models import (
    KnowledgeBaseMessage,
    KnowledgeBaseMessageTextContent,
    KnowledgeBaseRetrievalRequest,
    KnowledgeRetrievalSemanticIntent,
    McpServerKnowledgeSourceParams,
    SearchIndexKnowledgeSourceParams,
    WebKnowledgeSourceParams,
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


#@lru_cache(maxsize=1)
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


# Each source declares a "kind" (searchIndex / mcpServer / web / ...) and the
# retrieve request must send params of the MATCHING kind, else the service
# rejects it with InvalidRequestParameter. Map kind -> params class.
_PARAMS_BY_KIND = {
    "searchIndex": SearchIndexKnowledgeSourceParams,
    "mcpServer": McpServerKnowledgeSourceParams,
    "web": WebKnowledgeSourceParams,
}


@lru_cache(maxsize=1)
def base_source_names() -> tuple[str, ...]:
    """Names of the sources attached to the configured knowledge base.

    Read from the base definition itself (authoritative), so the UI can't drift
    from what the base actually owns. Falls back to the configured
    KNOWLEDGE_SOURCES env list if the base can't be read.
    """
    kwargs = {}
    if settings.search_api_version:
        kwargs["api_version"] = settings.search_api_version
    try:
        client = SearchIndexClient(
            endpoint=settings.search_endpoint, credential=_credential(), **kwargs
        )
        kb = client.get_knowledge_base(settings.knowledge_base_name)
        names = tuple(
            n for s in (kb.knowledge_sources or []) if (n := getattr(s, "name", None))
        )
        return names or tuple(settings.knowledge_sources)
    except Exception:  # pragma: no cover - best-effort discovery
        return tuple(settings.knowledge_sources)


@lru_cache(maxsize=1)
def _source_kinds() -> dict:
    """Map knowledge-source name -> kind, discovered from the service.

    Cached for the process. On any failure (e.g. the key lacks list rights) we
    return an empty map and callers fall back to searchIndex params.
    """
    kwargs = {}
    if settings.search_api_version:
        kwargs["api_version"] = settings.search_api_version
    try:
        client = SearchIndexClient(
            endpoint=settings.search_endpoint, credential=_credential(), **kwargs
        )
        return {
            ks.name: ks.kind
            for ks in client.list_knowledge_sources()
            if getattr(ks, "name", None)
        }
    except Exception:  # pragma: no cover - best-effort discovery
        return {}


def _relevance_kwargs() -> dict:
    """Optional per-source relevance knobs, included only when configured.

    These live on the shared KnowledgeSourceParams base, so every kind in
    _PARAMS_BY_KIND accepts them. Unset (0 / False) knobs are omitted so the
    request stays identical to the original bare call.
    """
    kwargs: dict = {}
    if settings.reranker_threshold:
        kwargs["reranker_threshold"] = settings.reranker_threshold
    if settings.max_output_documents:
        kwargs["max_output_documents"] = settings.max_output_documents
    if settings.always_query_source:
        kwargs["always_query_source"] = True
    return kwargs


def _build_ks_params(source_names) -> list | None:
    """Build one params object per source, using the class matching its kind."""
    if not source_names:
        return None
    kinds = _source_kinds()
    relevance = _relevance_kwargs()
    params = []
    for name in source_names:
        cls = _PARAMS_BY_KIND.get(kinds.get(name), SearchIndexKnowledgeSourceParams)
        params.append(cls(knowledge_source_name=name, **relevance))
    return params or None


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


def _confidence(citations: list[dict], activity: list[dict]) -> dict:
    """Summarize retrieval confidence for app-side gating.

    - top_score:  the best reranker score across all citations (None if none)
    - passed:     total docs that passed the reranker threshold (sum of each
                  search activity's `count`)
    - warning:    first activity warning surfaced (e.g. threshold-drop / truncation)
    """
    scores = [c["score"] for c in citations if isinstance(c.get("score"), (int, float))]
    passed = 0
    warning = None
    for a in activity or []:
        count = a.get("count")
        if isinstance(count, (int, float)):
            passed += int(count)
        if warning is None and a.get("warning"):
            warning = a.get("warning")
    return {
        "top_score": max(scores) if scores else None,
        "passed": passed,
        "warning": warning,
    }


# --- Answer cache -----------------------------------------------------------
# Identical (normalized) questions return identical answers, giving true
# determinism for repeats. In-process LRU, matching the @lru_cache singletons
# used elsewhere in this module. Only populated when ENABLE_ANSWER_CACHE is on.
_ANSWER_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()


def _normalize_query(text: str) -> str:
    return " ".join((text or "").lower().split())


def _cache_key(messages, source_names, intent_query) -> tuple | None:
    """Cache key from the last user message + sources (+ intent). None = no cache."""
    if not settings.enable_answer_cache:
        return None
    last = messages[-1]["content"] if messages else ""
    query = intent_query or last
    return (_normalize_query(query), tuple(sorted(source_names or [])))


def _is_cacheable(out: dict) -> bool:
    """Don't cache errors, empty answers, or low-confidence results."""
    if out.get("error") or not out.get("answer"):
        return False
    if settings.min_reranker_score:
        top = (out.get("confidence") or {}).get("top_score")
        if top is None or top < settings.min_reranker_score:
            return False
    return True


def _cache_get(key: tuple) -> dict | None:
    if key in _ANSWER_CACHE:
        _ANSWER_CACHE.move_to_end(key)
        return _ANSWER_CACHE[key]
    return None


def _cache_put(key: tuple, out: dict) -> None:
    _ANSWER_CACHE[key] = out
    _ANSWER_CACHE.move_to_end(key)
    while len(_ANSWER_CACHE) > max(1, settings.answer_cache_size):
        _ANSWER_CACHE.popitem(last=False)


@traceable(run_type="retriever", name="nova-kb")
def retrieve(
    messages: list[dict],
    sources: list[str] | None = None,
    intent_query: str | None = None,
) -> dict:
    """Run agentic retrieval + synthesis for a conversation.

    `messages` is the running conversation (oldest first), ending with the new
    user question. `sources` optionally restricts the query to a subset of the
    knowledge base's sources (by name); pass None to fall back to the configured
    `KNOWLEDGE_SOURCES` (empty = every source the base owns). `intent_query`, when
    given and `SEND_QUERY_AS_INTENT` is on, is sent as an explicit `intents` entry
    so the base runs that exact query without model query planning. Returns:
        {"answer": str, "citations": [...], "activity": [...],
         "confidence": {...}, "error": str | None}
    On total retrieval failure (e.g. a misconfigured knowledge source) we return
    a friendly error string rather than raising, so the UI stays usable.

    When LangSmith tracing is enabled, the KB's server-side steps (query
    planning, each MCP tool call, answer synthesis) are replayed as child runs
    under this span so they show up in the trace tree.
    """
    source_names = sources if sources is not None else settings.knowledge_sources

    cache_key = _cache_key(messages, source_names, intent_query)
    if cache_key is not None:
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

    ks_params = _build_ks_params(source_names)

    request_kwargs: dict = {
        "messages": _to_kb_messages(messages),
        "knowledge_source_params": ks_params,
        "include_activity": True,
    }
    if settings.max_output_documents:
        request_kwargs["max_output_documents"] = settings.max_output_documents
    if intent_query and settings.send_query_as_intent:
        request_kwargs["intents"] = [KnowledgeRetrievalSemanticIntent(search=intent_query)]

    request = KnowledgeBaseRetrievalRequest(**request_kwargs)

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
            "confidence": {"top_score": None, "passed": 0, "warning": None},
            "error": getattr(exc, "message", None) or str(exc),
        }

    activity = _activity_records(result)
    emit_activity_runs(activity)
    citations = _extract_citations(result)
    confidence = _confidence(citations, activity)
    out = {
        "answer": _extract_answer(result),
        "citations": citations,
        "activity": activity,
        "confidence": confidence,
        "error": None,
    }
    if cache_key is not None and _is_cacheable(out):
        _cache_put(cache_key, out)
    return out
