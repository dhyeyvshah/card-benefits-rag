"""The list of supported cards, read from data/cards.csv.

data/cards.csv has one row per card:
    card      the slug used in PDF file names, e.g. venture-x
    name      the display name, e.g. Capital One Venture X
    network   e.g. Visa Infinite

Everything that needs a card's name or network (parse, chunk, the app) reads it from
here, so adding a card never means editing code.
"""

import csv
from functools import lru_cache
from pathlib import Path

CARDS_PATH = Path("data/cards.csv")


@lru_cache(maxsize=1)
def load_cards() -> dict[str, dict]:
    """Map card slug -> {"name": ..., "network": ...}."""
    with CARDS_PATH.open(newline="", encoding="utf-8") as f:
        return {row["card"]: {"name": row["name"], "network": row["network"]}
                for row in csv.DictReader(f)}


def card_info(slug: str) -> dict:
    """Look up one card, with a clear message if it hasn't been added to cards.csv."""
    cards = load_cards()
    if slug not in cards:
        raise SystemExit(
            f"Card '{slug}' is not in {CARDS_PATH}. Add a row like:\n"
            f"  {slug},<Display Name>,<Network>")
    return cards[slug]


def card_name(slug: str) -> str:
    return card_info(slug)["name"]