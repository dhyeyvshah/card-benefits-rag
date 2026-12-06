"""Search the index: find the chunks most similar to a question.

How it works: the question becomes a vector, and every chunk already is one.
Because all vectors have length 1, the dot product of two vectors is their cosine
similarity (1 = same meaning, 0 = unrelated). One matrix multiplication scores
every chunk at once; we return the top k.

Run:  uv run python -m card_benefits_rag.search "Is my delayed flight covered?"
      uv run python -m card_benefits_rag.search "Is my delayed flight covered?" --k 3 --cards venture-x amex-gold
"""

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from card_benefits_rag.embed import embed_query

INDEX_DIR = Path("data/index")


@lru_cache(maxsize=1)
def load_index() -> tuple[np.ndarray, list[dict]]:
    vectors = np.load(INDEX_DIR / "embeddings.npy")
    chunks = [json.loads(line) for line in (INDEX_DIR / "chunks.jsonl").open(encoding="utf-8")]
    return vectors, chunks


def index_info() -> dict:
    """What built the current index (model, chunking strategy, ...)."""
    return json.loads((INDEX_DIR / "info.json").read_text())


def search(question: str, k: int = 5, cards: list[str] | None = None) -> list[dict]:
    """Return the k most similar chunks, each with a 'score' added.

    cards: if given, only search chunks from these cards (e.g. ["venture-x"]).
    """
    vectors, chunks = load_index()
    scores = vectors @ embed_query(question)  # cosine similarity with every chunk

    if cards:
        allowed = np.array([c["card"] in cards for c in chunks])
        scores = np.where(allowed, scores, -np.inf)  # never pick other cards

    top = np.argsort(-scores)[:k]  # indices of the highest scores
    return [{**chunks[i], "score": float(scores[i])} for i in top if np.isfinite(scores[i])]


# "Which of my cards...", "compare my cards", "any of my cards": questions that need
# every card represented in the context, not just the best-matching chunks overall.
COMPARISON_PATTERN = re.compile(
    r"\b(which (of )?(my )?cards?|compare|comparison|any of my cards|all (of )?my cards)\b",
    re.IGNORECASE)


def is_comparison(question: str, cards: list[str] | None) -> bool:
    return bool(cards) and len(cards) > 1 and bool(COMPARISON_PATTERN.search(question))


def retrieve(question: str, k: int = 5, cards: list[str] | None = None) -> list[dict]:
    """Search, routing comparison questions to a per-card search.

    A single search across 5 cards lets one card fill every slot (e.g. "shortest
    trip delay" returned only Sapphire and Amex chunks, so the model claimed Venture X
    had no threshold). For comparisons, take the best chunk(s) from EACH card instead.
    k stays the same total, so the prompt doesn't grow.
    """
    if is_comparison(question, cards):
        per_card = max(1, k // len(cards))
        hits = [h for card in cards for h in search(question, per_card, [card])]
        return sorted(hits, key=lambda h: -h["score"])
    return search(question, k, cards)


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the benefit guides.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=5, help="number of results")
    parser.add_argument("--cards", nargs="*", help="only search these cards")
    args = parser.parse_args()

    for rank, hit in enumerate(retrieve(args.question, args.k, args.cards), start=1):
        print(f"\n#{rank}  score {hit['score']:.3f}  {hit['chunk_id']}  (pages {hit['page_start']}-{hit['page_end']})")
        print("    " + hit["text"][:300].replace("\n", " ") + "...")


if __name__ == "__main__":
    main()