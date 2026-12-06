"""Check whether key facts (numbers or terms) appear in a piece of text.

Shared by the retrieval and answer evaluations, so both judge facts the same way.
"""

import re


def normalize(text: str) -> str:
    """Lowercase, and turn '$1,500.00' into '1500' so numbers compare cleanly."""
    text = text.lower().replace("$", "")
    text = re.sub(r"(\d),(\d{3})", r"\1\2", text)   # 1,500 -> 1500
    text = re.sub(r"(\d+)\.00\b", r"\1", text)       # 500.00 -> 500
    return text


def has_fact(text: str, fact: str) -> bool:
    """Numbers must match as whole numbers ('5' doesn't match '500'); terms as substrings.

    Both arguments should already be normalized.
    """
    if fact.isdigit():
        return re.search(rf"(?<![\d.]){fact}(?![\d])", text) is not None
    return fact in text


def split_facts(key_facts: str) -> list[str]:
    """'12;500' -> ['12', '500'] (normalized)."""
    return [normalize(f) for f in key_facts.split(";") if f]


def missing_facts(text: str, facts: list[str]) -> list[str]:
    """Which of the facts do not appear in the text."""
    text = normalize(text)
    return [f for f in facts if not has_fact(text, f)]