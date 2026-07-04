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

import knowledge_base
import memory


class State(TypedDict, total=False):
    session_id: str
    question: str
    history: list
    sources: list  # optional subset of KB sources to query; None = all configured
    answer: str
    citations: list
    error: str


def load_history(state: State) -> State:
    return {"history": memory.load_thread(state["session_id"])}


def retrieve(state: State) -> State:
    messages = list(state.get("history", [])) + [
        {"role": "user", "content": state["question"]}
    ]
    result = knowledge_base.retrieve(messages, sources=state.get("sources"))
    return {
        "answer": result["answer"],
        "citations": result["citations"],
        "error": result["error"],
    }


def persist(state: State) -> State:
    # Only persist a successful turn.
    if state.get("answer"):
        memory.save_message(state["session_id"], "user", state["question"])
        memory.save_message(
            state["session_id"], "assistant", state["answer"], state["citations"]
        )
    return {}


def _assemble(include_persist: bool) -> StateGraph:
    g = StateGraph(State)
    g.add_node("load_history", load_history)
    g.add_node("retrieve", retrieve)
    g.set_entry_point("load_history")
    g.add_edge("load_history", "retrieve")
    if include_persist:
        g.add_node("persist", persist)
        g.add_edge("retrieve", "persist")
        g.add_edge("persist", END)
    else:
        g.add_edge("retrieve", END)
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
) -> tuple[list[dict], str | None, Iterator[str]]:
    """UI path. Returns (citations, error, answer_chunk_generator).

    `sources` optionally restricts retrieval to a subset of the KB's sources.
    The generator yields the synthesized answer progressively and persists the
    turn to Cosmos once fully emitted.
    """
    state = _retrieval_graph().invoke(
        {"session_id": session_id, "question": question, "sources": sources}
    )
    citations = state["citations"]
    error = state.get("error")
    full = state.get("answer", "")

    def gen() -> Iterator[str]:
        for piece in _chunk(full):
            yield piece
        if full:
            memory.save_message(session_id, "user", question)
            memory.save_message(session_id, "assistant", full, citations)

    return citations, error, gen()
