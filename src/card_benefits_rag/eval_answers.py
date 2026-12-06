"""Score the full pipeline's answers on the test set.

For every question, run answer_question() and measure:
- valid:        the model returned JSON matching the Answer schema
- verdict:      the verdict is one of the accepted labels in expected_verdict
                (rows marked 'any' are not scored on verdict)
- fact recall:  fraction of key_facts (numbers or terms) found in the answer + conditions
- citation ok:  every cited chunk comes from a gold section (only rows with gold sections)
- seconds:      time per question

Numbers are compared after normalizing: "$1,500.00" and "1500" both become 1500.
Every answer is saved to a CSV for reading by hand, which matters more than any score.

Run:  uv run python -m card_benefits_rag.eval_answers
      uv run python -m card_benefits_rag.eval_answers --limit 5     (quick check)
"""

import argparse
import csv
import re
from datetime import datetime
from pathlib import Path

from card_benefits_rag.answer import MODEL, answer_question, get_client

TEST_SET_PATH = Path("eval/test_set.csv")
RESULTS_DIR = Path("eval/results")


def normalize(text: str) -> str:
    """Lowercase, and turn '$1,500.00' into '1500' so numbers compare cleanly."""
    text = text.lower().replace("$", "")
    text = re.sub(r"(\d),(\d{3})", r"\1\2", text)   # 1,500 -> 1500
    text = re.sub(r"(\d+)\.00\b", r"\1", text)       # 500.00 -> 500
    return text


def has_fact(text: str, fact: str) -> bool:
    """Numbers must match as whole numbers ('5' doesn't match '500'); terms as substrings."""
    if fact.isdigit():
        return re.search(rf"(?<![\d.]){fact}(?![\d])", text) is not None
    return fact.lower() in text


def score(row: dict, result: dict) -> dict:
    a = result["answer"]
    accepted = row["expected_verdict"].split("|")
    gold = set(filter(None, row["gold_sections"].split(";")))
    facts = list(filter(None, row["key_facts"].split(";")))

    out = {"id": row["id"], "type": row["type"], "question": row["question"],
           "expected_verdict": row["expected_verdict"], "valid": int(a is not None)}

    if a is None:
        return {**out, "verdict": "", "verdict_ok": 0 if accepted != ["any"] else "",
                "fact_recall": 0.0 if facts else "", "citations_ok": "", "answer": "",
                "conditions": "", "missing_facts": ";".join(facts),
                "cited": "", "seconds": result["seconds"], "error": result["error"]}

    text = normalize(a["answer"] + " " + " ".join(a["conditions"]))
    missing = [f for f in facts if not has_fact(text, normalize(f))]
    cited_sections = {c.rsplit("::", 1)[0] for c in result["cited_chunks"]}

    return {**out,
            "verdict": a["verdict"],
            "verdict_ok": "" if accepted == ["any"] else int(a["verdict"] in accepted),
            "fact_recall": "" if not facts else 1 - len(missing) / len(facts),
            "citations_ok": "" if not gold else int(bool(cited_sections) and cited_sections <= gold),
            "answer": a["answer"],
            "conditions": " | ".join(a["conditions"]),
            "missing_facts": ";".join(missing),
            "cited": ";".join(result["cited_chunks"]),
            "seconds": result["seconds"],
            "error": ""}


def mean(values) -> float | None:
    values = [v for v in values if v != ""]
    return sum(values) / len(values) if values else None


def fmt(x) -> str:
    return "  -  " if x is None else f"{x:5.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate generated answers on the test set.")
    parser.add_argument("--limit", type=int, help="only run the first N questions")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    with TEST_SET_PATH.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[: args.limit]

    client = get_client()
    results = []
    for row in rows:
        print(f"{row['id']}  ...", end="\r", flush=True)  # show which question is running
        cards = row["cards"].split(";")
        result = answer_question(row["question"], cards=cards, k=args.k, client=client)
        r = score(row, result)
        results.append(r)
        print(f"{r['id']}  verdict={r['verdict'] or 'INVALID':<16} "
              f"ok={r['verdict_ok']!s:<2} facts={r['fact_recall'] if r['fact_recall'] == '' else round(r['fact_recall'], 2)!s:<5} "
              f"{r['seconds']}s")

    print(f"\nAnswers on {len(results)} questions  (model={MODEL}, k={args.k})\n")
    print(f"{'type':<13} {'n':>3}  {'valid':>5}  {'verdict':>7}  {'facts':>5}  {'cites':>5}")
    for qtype in sorted({r["type"] for r in results}) + ["ALL"]:
        g = [r for r in results if qtype in ("ALL", r["type"])]
        print(f"{qtype:<13} {len(g):>3}  {fmt(mean([r['valid'] for r in g]))}  "
              f"{fmt(mean([r['verdict_ok'] for r in g]))}    {fmt(mean([r['fact_recall'] for r in g]))}  "
              f"{fmt(mean([r['citations_ok'] for r in g]))}")
    print(f"\naverage {mean([r['seconds'] for r in results]):.1f} s per question")

    wrong = [r for r in results if r["verdict_ok"] == 0]
    if wrong:
        print("\nWrong verdicts:")
        for r in wrong:
            print(f"  {r['id']}  expected {r['expected_verdict']}, got {r['verdict'] or 'INVALID'}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"answers_{MODEL.replace(':', '-')}_{stamp}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nAll answers saved to {out}  <- read these")


if __name__ == "__main__":
    main()