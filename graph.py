"""LangGraph orchestration of the RAG flow (nova-kb agentic retrieval).

The Knowledge base does planning + retrieval + answer synthesis, so the graph
is thin:

    load_history -> retrieve -> persist

`retrieve` calls the base with the conversation history and gets back a
synthesized answer + citations. There's no separate generation LLM step.

Entry points:
  * run_once()  -> full run, returns final state (used by eval).
  * answer()    -> UI helper: returns citations + a generator that "streams"
                   the already-synthesized answer in chunks, then persists.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Iterator, TypedDict

from langgraph.graph import END, StateGraph

from config import settings

import knowledge_base
import memory
import query_rewrite


class State(TypedDict, total=False):
    session_id: str
    question: str
    query: str  # rewritten standalone query (== question when rewrite is off)
    history: list
    sources: list  # optional subset of KB sources to query; None = all configured
    answer: str
    citations: list
    confidence: dict
    low_confidence: bool
    error: str


# Shown when confidence gating suppresses a weak answer.
_LOW_CONFIDENCE_MSG = (
    "I couldn't find a confident match for that in the connected sources. "
    "Could you rephrase or add a detail (e.g. an ID, system, or timeframe)?"
)


def load_history(state: State) -> State:
    return {"history": memory.load_thread(state["session_id"])}


def rewrite_query(state: State) -> State:
    """Resolve follow-ups / normalize the question into a standalone query.

    No-op passthrough (query = question) unless ENABLE_QUERY_REWRITE is set.
    """
    question = state["question"]
    if settings.enable_query_rewrite:
        return {"query": query_rewrite.rewrite(state.get("history", []), question)}
    return {"query": question}


def retrieve(state: State) -> State:
    query = state.get("query") or state["question"]
    messages = list(state.get("history", [])) + [{"role": "user", "content": query}]
    result = knowledge_base.retrieve(
        messages, sources=state.get("sources"), intent_query=query
    )
    return {
        "answer": result["answer"],
        "citations": result["citations"],
        "error": result["error"],
        # carry confidence forward for the gate node
        "confidence": result.get("confidence") or {},
    }


def gate(state: State) -> State:
    """Suppress low-confidence answers when MIN_RERANKER_SCORE is set.

    An answer is low-confidence when there are no citations, or the best
    reranker score is below the configured floor. We replace the answer with a
    clarifying prompt (keeping citations for transparency) and flag the turn so
    `persist` doesn't store it as an authoritative answer.
    """
    if state.get("error") or not settings.min_reranker_score:
        return {}
    conf = state.get("confidence") or {}
    top = conf.get("top_score")
    if not state.get("citations") or top is None or top < settings.min_reranker_score:
        return {"answer": _LOW_CONFIDENCE_MSG, "low_confidence": True}
    return {}


def persist(state: State) -> State:
    # Only persist a successful, confident turn.
    if state.get("answer") and not state.get("low_confidence"):
        memory.save_message(state["session_id"], "user", state["question"])
        memory.save_message(
            state["session_id"], "assistant", state["answer"], state["citations"]
        )
    return {}


def _assemble(include_persist: bool) -> StateGraph:
    g = StateGraph(State)
    g.add_node("load_history", load_history)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("retrieve", retrieve)
    g.add_node("gate", gate)
    g.set_entry_point("load_history")
    g.add_edge("load_history", "rewrite_query")
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("retrieve", "gate")
    if include_persist:
        g.add_node("persist", persist)
        g.add_edge("gate", "persist")
        g.add_edge("persist", END)
    else:
        g.add_edge("gate", END)
    return g


@lru_cache(maxsize=1)
def build_graph():
    return _assemble(include_persist=True).compile()


@lru_cache(maxsize=1)
def _retrieval_graph():
    return _assemble(include_persist=False).compile()


def run_once(
    session_id: str, question: str, sources: list[str] | None = None
) -> State:
    """Run the whole flow. Returns the final state (answer, citations, error)."""
    return build_graph().invoke(
        {"session_id": session_id, "question": question, "sources": sources}
    )


def _chunk(text: str, size: int = 24) -> Iterator[str]:
    """Yield the answer in small chunks so the UI renders progressively.

    (The base returns the full synthesized answer in one response; there's no
    server-side token stream to forward.)
    """
    for i in range(0, len(text), size):
        yield text[i : i + size]


def answer(
    session_id: str, question: str, sources: list[str] | None = None
) -> tuple[list[dict], str | None, Iterator[str], str | None]:
    """UI path. Returns (citations, error, answer_chunk_generator, search_query).

    `sources` optionally restricts retrieval to a subset of the KB's sources.
    The generator yields the synthesized answer progressively and persists the
    turn to Cosmos once fully emitted. `search_query` is the (possibly rewritten)
    query actually sent to retrieval — None when it's identical to `question`, so
    the UI can show it only when query rewriting changed the question.
    """
    state = _retrieval_graph().invoke(
        {"session_id": session_id, "question": question, "sources": sources}
    )
    citations = state["citations"]
    error = state.get("error")
    full = state.get("answer", "")
    low_confidence = state.get("low_confidence", False)
    query = state.get("query")
    search_query = query if query and query != question else None

    def gen() -> Iterator[str]:
        for piece in _chunk(full):
            yield piece
        # Don't persist low-confidence (clarifying) turns as authoritative.
        if full and not low_confidence:
            memory.save_message(session_id, "user", question)
            memory.save_message(session_id, "assistant", full, citations)

    return citations, error, gen(), search_query
