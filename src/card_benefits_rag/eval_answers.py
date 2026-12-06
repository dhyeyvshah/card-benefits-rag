"""Score the full pipeline's answers on the test set.

For every question, run answer_question() and measure:
- valid:        the model returned JSON matching the Answer schema
- verdict:      the verdict is one of the accepted labels in expected_verdict
                (rows marked 'any' are not scored on verdict)
- fact recall:  fraction of key_facts (numbers or terms) found in the answer + conditions
- context:      fraction of key_facts present in the retrieved chunks. Comparing this
                with fact recall shows WHERE a fact got lost: never retrieved
                (retrieval problem) or retrieved but left out (generation problem).
- citation ok:  every cited chunk comes from a gold section (only rows with gold sections)
- false covered: the answer says "covered" when the correct answer is not covered.
                 The most costly error, so it gets its own count.
- seconds:      time per question

Facts are checked with card_benefits_rag.facts ("$1,500.00" and "1500" match).
Every answer is saved to a CSV for reading by hand, which matters more than any score.

Run:  uv run python -m card_benefits_rag.eval_answers
      uv run python -m card_benefits_rag.eval_answers --limit 5     (quick check)
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

from card_benefits_rag.answer import MODEL, PROMPT_VERSION, THINKING, answer_question, get_client
from card_benefits_rag.facts import missing_facts, split_facts
from card_benefits_rag.search import index_info, load_index

TEST_SET_PATH = Path("eval/test_set.csv")
RESULTS_DIR = Path("eval/results")


def chunk_texts(chunk_ids: list[str]) -> str:
    _, chunks = load_index()
    by_id = {c["chunk_id"]: c for c in chunks}
    return " ".join(by_id[i]["text"] for i in chunk_ids if i in by_id)


def score(row: dict, result: dict) -> dict:
    a = result["answer"]
    accepted = row["expected_verdict"].split("|")
    gold = set(filter(None, row["gold_sections"].split(";")))
    facts = split_facts(row["key_facts"])
    # Card names aren't in chunk text, so the context check skips comparisons
    ctx_facts = facts if row["type"] != "comparison" else []
    not_in_context = missing_facts(chunk_texts(result["retrieved_chunks"]), ctx_facts)
    context = "" if not ctx_facts else 1 - len(not_in_context) / len(ctx_facts)

    out = {"id": row["id"], "type": row["type"], "question": row["question"],
           "expected_verdict": row["expected_verdict"], "valid": int(a is not None),
           "context": context, "facts_not_retrieved": ";".join(not_in_context)}

    if a is None:
        return {**out, "verdict": "", "verdict_ok": 0 if accepted != ["any"] else "",
                "false_covered": 0, "fact_recall": 0.0 if facts else "", "citations_ok": "",
                "checks": "", "answer": "", "conditions": "", "missing_facts": ";".join(facts),
                "cited": "", "seconds": result["seconds"], "error": result["error"]}

    missing = missing_facts(a["answer"] + " " + " ".join(a["conditions"]), facts)
    cited_sections = {c.rsplit("::", 1)[0] for c in result["cited_chunks"]}

    return {**out,
            "verdict": a["verdict"],
            "verdict_ok": "" if accepted == ["any"] else int(a["verdict"] in accepted),
            "false_covered": int(a["verdict"] == "covered" and accepted != ["any"]
                                 and "covered" not in accepted),
            "fact_recall": "" if not facts else 1 - len(missing) / len(facts),
            "citations_ok": "" if not gold else int(bool(cited_sections) and cited_sections <= gold),
            "checks": " | ".join(f"[{c['met']}] {c['requirement']} <- {c['user_situation']}"
                                  for c in a.get("checks", [])),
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
    parser.add_argument("--ids", nargs="*", help="only these questions, e.g. Q24 Q25 Q27")
    parser.add_argument("--type", help="only this question type, e.g. scenario")
    args = parser.parse_args()

    with TEST_SET_PATH.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.ids:
        rows = [r for r in rows if r["id"] in args.ids]
    if args.type:
        rows = [r for r in rows if r["type"] == args.type]
    rows = rows[: args.limit]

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

    chunking = index_info().get("chunking", "fixed")
    print(f"\nAnswers on {len(results)} questions  (model={MODEL}, prompt={PROMPT_VERSION}, "
          f"thinking={'on' if THINKING else 'off'}, chunking={chunking}, k={args.k})\n")
    print(f"{'type':<13} {'n':>3}  {'valid':>5}  {'verdict':>7}  {'context':>7}  {'facts':>5}  {'cites':>5}")
    for qtype in sorted({r["type"] for r in results}) + ["ALL"]:
        g = [r for r in results if qtype in ("ALL", r["type"])]
        print(f"{qtype:<13} {len(g):>3}  {fmt(mean([r['valid'] for r in g]))}  "
              f"{fmt(mean([r['verdict_ok'] for r in g]))}    {fmt(mean([r['context'] for r in g]))}  "
              f"  {fmt(mean([r['fact_recall'] for r in g]))}  {fmt(mean([r['citations_ok'] for r in g]))}")
    print("(context = key facts present in the retrieved chunks; facts = key facts in the answer)")
    print(f"\naverage {mean([r['seconds'] for r in results]):.1f} s per question")

    false_covered = [r for r in results if r["false_covered"] == 1]
    print(f"\nFALSE 'COVERED' (says covered when it isn't): {len(false_covered)}"
          + (f"  -> {', '.join(r['id'] for r in false_covered)}" if false_covered else ""))

    lost = [r for r in results if r["missing_facts"]]
    if lost:
        print("\nMissing key facts (R = never retrieved, G = retrieved but left out of the answer, "
              "? = not checked, e.g. card names in comparisons):")
        for r in lost:
            def tag(f: str) -> str:
                if r["context"] == "":
                    return "?"
                return "R" if f in r["facts_not_retrieved"].split(";") else "G"
            tags = [f"{f}({tag(f)})" for f in r["missing_facts"].split(";")]
            print(f"  {r['id']}  {' '.join(tags)}")

    wrong = [r for r in results if r["verdict_ok"] == 0]
    if wrong:
        print("\nWrong verdicts:")
        for r in wrong:
            print(f"  {r['id']}  expected {r['expected_verdict']}, got {r['verdict'] or 'INVALID'}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"answers_{MODEL.replace(':', '-')}_prompt-{PROMPT_VERSION}{'_think' if THINKING else ''}_{chunking}_{stamp}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nAll answers saved to {out}  <- read these")


if __name__ == "__main__":
    main()