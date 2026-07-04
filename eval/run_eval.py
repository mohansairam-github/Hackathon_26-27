"""Offline evaluation harness for the RAG pipeline.

For each question in dataset.jsonl we run retrieval + generation (standalone,
no conversation history, no Cosmos writes), then score with RAGAS. If RAGAS
isn't installed/wired, we fall back to a lightweight LLM-as-judge scoring
groundedness + relevance on a 1-5 scale.

Usage:
    python eval/run_eval.py [path/to/dataset.jsonl] [--out results.csv]
"""
from __future__ import annotations

import csv
import json
import os
import sys

# Allow running as `python eval/run_eval.py` from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import knowledge_base  # noqa: E402
import llm  # noqa: E402

DEFAULT_DATASET = os.path.join(os.path.dirname(__file__), "dataset.jsonl")


def load_dataset(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_pipeline(question: str) -> dict:
    """Retrieve + synthesize via the Knowledge base for one question.

    The base returns the synthesized answer directly. For RAGAS context metrics
    we use the citation titles as the (thin) context signal, since MCP sources
    don't return raw document chunks by default.
    """
    result = knowledge_base.retrieve([{"role": "user", "content": question}])
    contexts = [c["title"] for c in result["citations"] if c.get("title")]
    return {
        "question": question,
        "answer": result["answer"] or (result.get("error") or ""),
        "contexts": contexts or [result["answer"] or ""],
    }


# --- Scoring ---------------------------------------------------------------

def score_with_ragas(records: list[dict]) -> list[dict] | None:
    """Return per-row RAGAS scores, or None if RAGAS can't be wired up."""
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            faithfulness,
        )
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

        from config import settings

        judge_llm = LangchainLLMWrapper(
            AzureChatOpenAI(
                azure_endpoint=settings.aoai_endpoint,
                api_key=settings.aoai_key or None,
                api_version=settings.aoai_api_version,
                azure_deployment=settings.chat_deployment,
            )
        )
        judge_emb = LangchainEmbeddingsWrapper(
            AzureOpenAIEmbeddings(
                azure_endpoint=settings.aoai_endpoint,
                api_key=settings.aoai_key or None,
                api_version=settings.aoai_api_version,
                azure_deployment=settings.embed_deployment,
            )
        )

        ds = Dataset.from_list(
            [
                {
                    "question": r["question"],
                    "answer": r["answer"],
                    "contexts": r["contexts"],
                    "ground_truth": r.get("ground_truth", ""),
                }
                for r in records
            ]
        )
        result = evaluate(
            ds,
            metrics=[faithfulness, answer_relevancy, context_precision],
            llm=judge_llm,
            embeddings=judge_emb,
        )
        return result.to_pandas().to_dict("records")
    except Exception as exc:
        print(f"[eval] RAGAS unavailable ({exc}); using LLM-as-judge fallback.")
        return None


JUDGE_PROMPT = (
    "You are grading a RAG answer. Given the QUESTION, the CONTEXT the model "
    "was given, and its ANSWER, score two things from 1 (poor) to 5 (excellent):\n"
    "- groundedness: is the answer supported by the context (no hallucination)?\n"
    "- relevance: does the answer address the question?\n"
    'Respond ONLY as JSON: {"groundedness": <1-5>, "relevance": <1-5>}'
)


def score_with_judge(records: list[dict]) -> list[dict]:
    from config import settings

    client = llm.client()  # reuse llm's configured AzureOpenAI client
    scored = []
    for r in records:
        context = "\n\n".join(r["contexts"])[:6000]
        msg = (
            f"QUESTION:\n{r['question']}\n\nCONTEXT:\n{context}\n\n"
            f"ANSWER:\n{r['answer']}"
        )
        resp = client.chat.completions.create(
            model=settings.chat_deployment,
            messages=[
                {"role": "system", "content": JUDGE_PROMPT},
                {"role": "user", "content": msg},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        try:
            verdict = json.loads(resp.choices[0].message.content)
        except Exception:
            verdict = {"groundedness": None, "relevance": None}
        scored.append({"question": r["question"], **verdict})
    return scored


def print_summary(rows: list[dict]) -> None:
    if not rows:
        print("No results.")
        return
    keys = [k for k in rows[0].keys() if k != "question"]
    print("\n=== Per-question scores ===")
    for r in rows:
        scores = "  ".join(f"{k}={r.get(k)}" for k in keys)
        print(f"- {r['question'][:60]:60}  {scores}")
    print("\n=== Averages ===")
    for k in keys:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        if vals:
            print(f"{k}: {sum(vals) / len(vals):.3f}")


def main() -> None:
    args = [a for a in sys.argv[1:]]
    out_path = None
    if "--out" in args:
        i = args.index("--out")
        out_path = args[i + 1]
        del args[i : i + 2]
    dataset_path = args[0] if args else DEFAULT_DATASET

    dataset = load_dataset(dataset_path)
    print(f"[eval] running {len(dataset)} questions through the pipeline...")
    records = [run_pipeline(row["question"]) for row in dataset]
    for rec, row in zip(records, dataset):
        rec["ground_truth"] = row.get("ground_truth", "")

    rows = score_with_ragas(records) or score_with_judge(records)
    print_summary(rows)

    if out_path:
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n[eval] wrote {out_path}")


if __name__ == "__main__":
    main()
