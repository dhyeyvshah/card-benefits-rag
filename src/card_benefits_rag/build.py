"""Rebuild everything from the PDFs: check -> parse -> chunk -> index.

Run this after adding, removing or replacing any PDF, or after editing data/cards.csv.

To add a card:
  1. Put its PDF(s) in data/raw/ named <card>__<benefit>__<YYYY-MM>.pdf
     (one combined guide: <card>__guide-to-benefits__<YYYY-MM>.pdf)
  2. Add a row to data/cards.csv:      <card>,<Display Name>,<Network>
  3. Optional: add rows to data/manifest.csv for benefits the card does NOT have:
                                        <card>,<benefit>,not_eligible
  4. uv run python -m card_benefits_rag.build

Run:  uv run python -m card_benefits_rag.build
"""

import csv

from card_benefits_rag import chunk, index, parse
from card_benefits_rag.cards import CARDS_PATH, load_cards

# The setup chosen by the evaluation (see README): fixed 300-word windows with
# "Card | Benefit" headers.
CHUNK_STRATEGY = "fixed"
CHUNK_HEADERS = True
MANIFEST_PATH = "data/manifest.csv"


def check_files() -> None:
    """Stop early, with a clear message, if the PDFs and the CSVs don't match up."""
    cards = load_cards()
    pdf_cards = {parse.parse_filename(p)[0] for p in parse.RAW_DIR.glob("*.pdf")}
    problems = []

    for card in sorted(pdf_cards - cards.keys()):
        problems.append(f"PDF for '{card}' but no row in {CARDS_PATH}")
    for card in sorted(cards.keys() - pdf_cards):
        problems.append(f"'{card}' is in {CARDS_PATH} but has no PDF in {parse.RAW_DIR}")
    with open(MANIFEST_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["card"] not in cards:
                problems.append(f"{MANIFEST_PATH} mentions '{row['card']}', "
                                f"which is not in {CARDS_PATH}")

    if problems:
        raise SystemExit("Fix these first:\n  " + "\n  ".join(problems))
    print(f"Found {len(pdf_cards)} cards: {', '.join(sorted(pdf_cards))}\n")


def main() -> None:
    check_files()
    print("== 1/3 Parse ==")
    parse.main()
    print("\n== 2/3 Chunk ==")
    chunk.run(CHUNK_STRATEGY, CHUNK_HEADERS)
    print("\n== 3/3 Index ==")
    index.main()
    print("\nDone. Try: uv run python -m card_benefits_rag.answer \"...\" --cards <card>")


if __name__ == "__main__":
    main()