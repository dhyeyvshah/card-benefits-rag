"""Split parsed benefit sections into fixed-size, overlapping chunks.

Input:  data/processed/sections.jsonl  (from parse.py)
Output: data/processed/chunks.jsonl    (one JSON record per chunk)

Baseline strategy: fixed windows of CHUNK_WORDS words, each overlapping the
previous one by OVERLAP_WORDS words, so a sentence cut at a boundary still
appears whole in one of the two chunks. Every chunk keeps its section's metadata.

Run:  uv run python -m card_benefits_rag.chunk
"""

import json
from pathlib import Path

SECTIONS_PATH = Path("data/processed/sections.jsonl")
CHUNKS_PATH = Path("data/processed/chunks.jsonl")

CHUNK_WORDS = 300   # ~400 tokens: fits a 512-token embedding model with room to spare
OVERLAP_WORDS = 50


def split_words(text: str, size: int, overlap: int) -> list[str]:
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


def main() -> None:
    sections = [json.loads(line) for line in SECTIONS_PATH.open(encoding="utf-8")]

    chunks = []
    for section in sections:
        pieces = split_words(section["text"], CHUNK_WORDS, OVERLAP_WORDS)
        for i, piece in enumerate(pieces):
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
                "text": piece,
            })

    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    sizes = [len(c["text"].split()) for c in chunks]
    print(f"{len(sections)} sections -> {len(chunks)} chunks")
    print(f"words per chunk: min {min(sizes)}, max {max(sizes)}, "
          f"avg {sum(sizes) / len(sizes):.0f}")
    print(f"Wrote {CHUNKS_PATH}")


if __name__ == "__main__":
    main()