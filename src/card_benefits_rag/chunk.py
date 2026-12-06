"""Split parsed benefit sections into chunks.

Input:  data/processed/sections.jsonl  (from parse.py; subheadings start with '## ')
Output: data/processed/chunks.jsonl    (one JSON record per chunk)

Two strategies, so they can be compared on the test set:
- fixed:   windows of CHUNK_WORDS words, overlapping by OVERLAP_WORDS, ignoring structure.
- section: split at subheadings ("What's Covered?", "A. To get coverage:", ...), merge
           neighbouring small subsections up to CHUNK_WORDS, and only cut a subsection
           with fixed windows if it is longer than CHUNK_WORDS on its own.
           A requirement like "To get coverage" is never cut in half.

Option --headers starts every chunk with "Card | Benefit" (e.g. "Sapphire Preferred |
Purchase Protection"), so a piece like "What's Covered? ... $500 per item" still says
which card and benefit it belongs to. Without it, chunks from different benefits that
share boilerplate wording look almost identical to the embedding model.

Run:  uv run python -m card_benefits_rag.chunk                     (section, the default)
      uv run python -m card_benefits_rag.chunk --strategy fixed
      uv run python -m card_benefits_rag.chunk --headers
"""

import argparse
import json
from pathlib import Path

from card_benefits_rag.parse import SUBHEADING_MARK

SECTIONS_PATH = Path("data/processed/sections.jsonl")
CHUNKS_PATH = Path("data/processed/chunks.jsonl")

CHUNK_WORDS = 300   # ~400 tokens: fits a 512-token embedding model with room to spare
OVERLAP_WORDS = 50
MIN_WORDS = 40      # section strategy: smaller pieces (e.g. a lone heading) join their neighbour


def split_words(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    """Split text into windows of `size` words that overlap by `overlap` words."""
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)]
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):  # this window reached the end
            break
    return chunks


def split_subsections(text: str) -> list[str]:
    """Split a section's text at its '## ' subheadings (the marks are removed)."""
    parts, current = [], []
    for line in text.split("\n"):
        if line.startswith(SUBHEADING_MARK) and current:
            parts.append("\n".join(current))
            current = []
        current.append(line.removeprefix(SUBHEADING_MARK))
    if current:
        parts.append("\n".join(current))
    return [p.strip() for p in parts if p.strip()]


def chunk_by_section(text: str) -> list[str]:
    """Greedily merge subsections up to CHUNK_WORDS; window any that are too long alone."""
    chunks, buffer = [], ""
    for sub in split_subsections(text):
        if len(sub.split()) > CHUNK_WORDS:          # too big on its own
            if buffer and len(buffer.split()) < MIN_WORDS:
                sub = f"{buffer}\n{sub}"            # keep a lone heading with its text
            elif buffer:
                chunks.append(buffer)
            buffer = ""
            chunks.extend(split_words(sub))
        elif len((buffer + " " + sub).split()) <= CHUNK_WORDS:
            buffer = f"{buffer}\n{sub}" if buffer else sub
        else:                                        # buffer is full: start a new chunk
            chunks.append(buffer)
            buffer = sub
    if buffer:
        if chunks and len(buffer.split()) < MIN_WORDS:
            chunks[-1] = f"{chunks[-1]}\n{buffer}"  # don't leave a tiny last chunk
        else:
            chunks.append(buffer)
    return chunks


def chunk_fixed(text: str) -> list[str]:
    return split_words(text.replace(SUBHEADING_MARK, ""))


STRATEGIES = {"section": chunk_by_section, "fixed": chunk_fixed}

CARD_NAMES = {
    "sapphire-preferred": "Chase Sapphire Preferred",
    "freedom-unlimited": "Chase Freedom Unlimited",
    "freedom-flex": "Chase Freedom Flex",
    "venture-x": "Capital One Venture X",
    "amex-gold": "American Express Gold Card",
}


def header(section: dict) -> str:
    card = CARD_NAMES.get(section["card"], section["card"].replace("-", " ").title())
    return f"{card} | {section['benefit']}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk the parsed sections.")
    parser.add_argument("--strategy", choices=STRATEGIES, default="section")
    parser.add_argument("--headers", action="store_true",
                        help='start each chunk with "Card | Benefit"')
    args = parser.parse_args()
    make_chunks = STRATEGIES[args.strategy]
    label = args.strategy + ("+headers" if args.headers else "")

    sections = [json.loads(line) for line in SECTIONS_PATH.open(encoding="utf-8")]

    chunks = []
    for section in sections:
        for i, piece in enumerate(make_chunks(section["text"])):
            if args.headers:
                piece = f"{header(section)}\n{piece}"
            chunks.append({
                "chunk_id": f"{section['id']}::{i}",
                "section_id": section["id"],
                "card": section["card"],
                "network": section["network"],
                "benefit": section["benefit"],
                "source_file": section["source_file"],
                "version": section["version"],
                "page_start": section["page_start"],  # pages of the whole section
                "page_end": section["page_end"],
                "chunk_index": i,
                "chunking": label,
                "text": piece,
            })

    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    sizes = [len(c["text"].split()) for c in chunks]
    print(f"Strategy '{label}': {len(sections)} sections -> {len(chunks)} chunks")
    print(f"words per chunk: min {min(sizes)}, max {max(sizes)}, "
          f"avg {sum(sizes) / len(sizes):.0f}")
    print(f"Wrote {CHUNKS_PATH}  (now rebuild the index: python -m card_benefits_rag.index)")


if __name__ == "__main__":
    main()