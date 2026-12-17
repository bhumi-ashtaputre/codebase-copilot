import json
import sys
from pathlib import Path

from copilot.retriever import Retriever, reciprocal_rank_fusion

QUESTIONS_PATH = Path(__file__).parent / (
    sys.argv[1] if len(sys.argv) > 1 else "questions.json"
)
RESULTS_PATH = Path(__file__).parent / "results.json"
POOL = 10
K = 5


def vector_only(r, question):
    return r.vector_search(question, K)


def keyword_only(r, question):
    return r.keyword_search(question, K)


def hybrid(r, question):
    fused = reciprocal_rank_fusion(
        [r.vector_search(question, POOL), r.keyword_search(question, POOL)]
    )
    return fused[:K]


def hybrid_graph(r, question):
    return [item["chunk"].id for item in r.search(question, top_k=K)]


METHODS = {
    "vector only": vector_only,
    "keyword (BM25)": keyword_only,
    "hybrid (RRF)": hybrid,
    "hybrid + graph": hybrid_graph,
}


def rank_of(expected, ids):
    return ids.index(expected) + 1 if expected in ids else None


def score(method, retriever, questions):
    ranks, sizes = [], []
    for item in questions:
        ids = method(retriever, item["question"])
        ranks.append(rank_of(item["expected_id"], ids))
        sizes.append(len(ids))
    n = len(questions)
    return {
        "hit@1": sum(1 for r in ranks if r == 1) / n,
        "hit@3": sum(1 for r in ranks if r is not None and r <= 3) / n,
        "hit@5": sum(1 for r in ranks if r is not None and r <= 5) / n,
        "in_context": sum(1 for r in ranks if r is not None) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "avg_context": sum(sizes) / n,
    }


def print_table(table):
    header = (
        f"{'method':<16}{'hit@1':>7}{'hit@3':>7}{'hit@5':>7}"
        f"{'in ctx':>8}{'MRR':>7}{'ctx size':>10}"
    )
    print(header)
    print("-" * len(header))
    for name, s in table.items():
        print(
            f"{name:<16}{s['hit@1']:>7.0%}{s['hit@3']:>7.0%}{s['hit@5']:>7.0%}"
            f"{s['in_context']:>8.0%}{s['mrr']:>7.2f}{s['avg_context']:>10.1f}"
        )


def main():
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    retriever = Retriever()

    table = {}
    for name, method in METHODS.items():
        table[name] = score(method, retriever, questions)

    print(f"\n{len(questions)} questions\n")
    print_table(table)

    print("\nQuestions the full system missed:")
    missed = 0
    for item in questions:
        ids = hybrid_graph(retriever, item["question"])
        if item["expected_id"] not in ids:
            missed += 1
            print(f"  - {item['question']}")
            print(f"    expected: {item['expected_id']}")
            print(f"    got:      {', '.join(ids[:3])}")
    if missed == 0:
        print("  none")

    RESULTS_PATH.write_text(json.dumps(table, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()