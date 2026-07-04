"""Quick Knowledge base smoke test (no UI, no Cosmos).

Usage:
    python smoke_test.py "a question you know is answerable"
"""
import sys

import knowledge_base


def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else "Show me open ServiceNow incidents"
    print(f"[smoke] question: {question!r}\n")
    result = knowledge_base.retrieve([{"role": "user", "content": question}])

    if result["error"]:
        print(f"[smoke] ERROR: {result['error']}")
        return

    print("[smoke] ANSWER:\n")
    print(result["answer"])

    citations = result["citations"]
    print(f"\n[smoke] {len(citations)} references:")
    for c in citations:
        score = f"{c['score']:.2f}" if isinstance(c["score"], (int, float)) else "?"
        print(f"  [{c['ref_id']}] ({c['source']}) {c['title']}  tool={c['tool_name']} score={score}")


if __name__ == "__main__":
    main()
