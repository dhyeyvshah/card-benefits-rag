"""Score retrieval on the test set: does search find the right sections?

For every test question with gold sections, run the search and measure:
- hit@k:    1 if ANY gold section is in the top k results, else 0
- recall@k: fraction of the gold sections found in the top k
            (comparison questions have several gold sections)
- MRR:      1 / rank of the first gold result (1st -> 1, 2nd -> 0.5, ...; 0 if none)
- context:  fraction of the question's key facts that appear in the retrieved chunks'
            text. Stricter than hit@k: finding the right SECTION isn't enough if the
            chunk holding the fact wasn't retrieved. (Comparison questions are skipped:
            their key facts are card names, which chunk text doesn't contain.)

Results are judged per section: a chunk counts if it belongs to a gold section.
Questions with no gold sections (not covered / unanswerable) are skipped here;
they are judged later, on the LLM's answers.

Run:  uv run python -m card_benefits_rag.eval_retrieval
      uv run python -m card_benefits_rag.eval_retrieval --k 10 --filter-cards
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

from card_benefits_rag.facts import missing_facts, split_facts
from card_benefits_rag.search import index_info, retrieve

TEST_SET_PATH = Path("eval/test_set.csv")
RESULTS_DIR = Path("eval/results")


def score_question(row: dict, k: int, filter_cards: bool) -> dict:
    gold = set(row["gold_sections"].split(";"))
    cards = row["cards"].split(";") if filter_cards else None

    hits = retrieve(row["question"], k=k, cards=cards)
    retrieved = [h["section_id"] for h in hits]  # may repeat: several chunks per section

    first_rank = next((i for i, s in enumerate(retrieved, start=1) if s in gold), None)
    found = gold & set(retrieved)

    facts = split_facts(row["key_facts"]) if row["type"] != "comparison" else []
    missing = missing_facts(" ".join(h["text"] for h in hits), facts)
    return {
        "id": row["id"],
        "type": row["type"],
        "question": row["question"],
        "hit": int(first_rank is not None),
        "recall": len(found) / len(gold),
        "rr": 1 / first_rank if first_rank else 0.0,
        "context": "" if not facts else 1 - len(missing) / len(facts),
        "facts_not_retrieved": ";".join(missing),
        "first_gold_rank": first_rank or "",
        "missed": ";".join(sorted(gold - found)),
        "retrieved": ";".join(retrieved),
    }


def mean(values: list) -> float | None:
    values = [v for v in values if v != ""]
    return sum(values) / len(values) if values else None


def fmt(x: float | None, width: int) -> str:
    return f"{'-':>{width}}" if x is None else f"{x:>{width}.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval on the test set.")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--filter-cards", action="store_true",
                        help="only search the cards each question is about")
    args = parser.parse_args()

    with TEST_SET_PATH.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["gold_sections"]]

    results = [score_question(r, args.k, args.filter_cards) for r in rows]

    # Overall and per question type
    chunking = index_info().get("chunking", "fixed")
    print(f"\nRetrieval on {len(results)} questions  (chunking={chunking}, k={args.k}, "
          f"filter_cards={args.filter_cards})\n")
    print(f"{'type':<12} {'n':>3}  {'hit@k':>6}  {'recall@k':>8}  {'MRR':>5}  {'context':>7}")
    for qtype in sorted({r["type"] for r in results}) + ["ALL"]:
        group = [r for r in results if qtype in ("ALL", r["type"])]
        print(f"{qtype:<12} {len(group):>3}  "
              f"{fmt(mean([r['hit'] for r in group]), 6)}  "
              f"{fmt(mean([r['recall'] for r in group]), 8)}  "
              f"{fmt(mean([r['rr'] for r in group]), 5)}  "
              f"{fmt(mean([r['context'] for r in group]), 7)}")

    misses = [r for r in results if r["recall"] < 1]
    if misses:
        print("\nMissed gold sections:")
        for r in misses:
            print(f"  {r['id']}  missed: {r['missed']}")

    not_retrieved = [r for r in results if r["facts_not_retrieved"]]
    if not_retrieved:
        print("\nKey facts missing from the retrieved chunks:")
        for r in not_retrieved:
            print(f"  {r['id']}  missing: {r['facts_not_retrieved']}")

    # Save per-question details for error analysis
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = f"{chunking}_k{args.k}" + ("_filtered" if args.filter_cards else "")
    out = RESULTS_DIR / f"retrieval_{tag}_{stamp}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nPer-question results saved to {out}")


if __name__ == "__main__":
    main()