"""Optional LangSmith tracing for Azure AI Search agentic retrieval.

The Knowledge base does query planning, per-tool MCP calls, and answer
synthesis *server-side*, so LangSmith can't see inside the single retrieve REST
call. But the response carries an ``activity`` breakdown of exactly those steps.
:func:`emit_activity_runs` replays that breakdown as child runs under the
current trace, so the query plan, each MCP tool call, and the synthesis show up
as a proper tree in LangSmith.

Everything here is a safe no-op when LangSmith isn't installed or tracing is
disabled (``LANGSMITH_TRACING`` unset), and tracing failures never propagate —
observability must not break retrieval.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

try:  # LangSmith is optional; degrade gracefully if absent.
    from langsmith.run_helpers import get_current_run_tree

    _HAVE_LANGSMITH = True
except Exception:  # pragma: no cover - only when langsmith missing
    _HAVE_LANGSMITH = False

    def get_current_run_tree():  # type: ignore
        return None


# Azure activity "type" -> LangSmith run_type.
_RUN_TYPE = {
    "modelQueryPlanning": "llm",
    "modelAnswerSynthesis": "llm",
    "agenticReasoning": "chain",
    "mcpServer": "tool",
}

_TOKEN_FIELDS = ("inputTokens", "outputTokens", "reasoningTokens")


def emit_activity_runs(activity: list[dict] | None) -> None:
    """Attach the KB ``activity`` records to the current trace as child runs.

    No-ops if LangSmith is unavailable, tracing is off (no current run tree),
    or ``activity`` is empty. Never raises.
    """
    if not activity or not _HAVE_LANGSMITH:
        return
    parent = get_current_run_tree()
    if parent is None:  # tracing disabled or no active run
        return
    base = datetime.now(timezone.utc)
    for entry in activity:
        try:
            _emit_one(parent, entry, base)
        except Exception:  # pragma: no cover - tracing must not break retrieval
            continue


def _emit_one(parent, entry: dict, base: datetime) -> None:
    a_type = entry.get("type") or "activity"
    run_type = _RUN_TYPE.get(a_type, "chain")
    elapsed = entry.get("elapsedMs") or 0
    end = base + timedelta(milliseconds=elapsed)

    inputs: dict = {}
    outputs: dict = {}
    error_str: str | None = None
    metadata: dict = {"activityType": a_type, "elapsedMs": elapsed}

    if a_type == "mcpServer":
        args = entry.get("mcpServerArguments") or {}
        name = args.get("toolName") or entry.get("knowledgeSourceName") or "mcpServer"
        source = entry.get("knowledgeSourceName")
        inputs = {"toolArguments": args.get("toolArguments"), "knowledgeSource": source}
        outputs = {"count": entry.get("count")}
        if source:
            metadata["knowledgeSourceName"] = source
        err = entry.get("error")
        if err:
            error_str = err.get("message") if isinstance(err, dict) else str(err)
    usage_metadata: dict | None = None
    if a_type != "mcpServer":
        name = a_type
        if entry.get("modelName"):
            metadata["modelName"] = entry["modelName"]
        tokens = {k: entry[k] for k in _TOKEN_FIELDS if entry.get(k) is not None}
        outputs = dict(tokens)
        metadata.update(tokens)
        usage_metadata = _usage_metadata(entry)

    child = parent.create_child(
        name=name,
        run_type=run_type,
        inputs=inputs,
        start_time=base,
        extra={"metadata": metadata},
    )
    # LangSmith only counts tokens/cost when supplied as ``usage_metadata`` with
    # the canonical input_tokens/output_tokens/total_tokens keys — Azure's raw
    # camelCase fields in outputs/metadata are ignored for aggregation.
    if usage_metadata:
        child.set(usage_metadata=usage_metadata)
    child.post()
    child.end(outputs=outputs, error=error_str, end_time=end)
    child.patch()


def _usage_metadata(entry: dict) -> dict | None:
    """Translate Azure's token fields into LangSmith's ``usage_metadata`` shape.

    Returns None when no token counts are present (e.g. non-LLM steps), so we
    only stamp usage on runs that actually report it.
    """
    input_tokens = entry.get("inputTokens")
    output_tokens = entry.get("outputTokens")
    reasoning = entry.get("reasoningTokens")
    if input_tokens is None and output_tokens is None and reasoning is None:
        return None
    input_tokens = input_tokens or 0
    output_tokens = output_tokens or 0
    if reasoning is not None:
        # agenticReasoning records carry reasoningTokens with no output_tokens;
        # reasoning is a category of output tokens, so fold it in rather than
        # lose it (planning/synthesis records have no reasoningTokens field).
        output_tokens = output_tokens or reasoning
    usage: dict = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    if reasoning is not None:
        usage["output_token_details"] = {"reasoning": reasoning}
    return usage
