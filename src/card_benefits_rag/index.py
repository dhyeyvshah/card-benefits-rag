"""Build the search index: embed every chunk and save the vectors to disk.

Input:  data/processed/chunks.jsonl
Output: data/index/embeddings.npy  (one row of 384 numbers per chunk)
        data/index/chunks.jsonl    (the chunks, in the same order as the rows)
        data/index/info.json       (which model built the index, and when)

Run:  uv run python -m card_benefits_rag.index
"""

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from card_benefits_rag.embed import MODEL_NAME, embed_passages

CHUNKS_PATH = Path("data/processed/chunks.jsonl")
INDEX_DIR = Path("data/index")


def main() -> None:
    chunks = [json.loads(line) for line in CHUNKS_PATH.open(encoding="utf-8")]
    print(f"Embedding {len(chunks)} chunks with {MODEL_NAME}...")

    vectors = embed_passages([c["text"] for c in chunks])

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(INDEX_DIR / "embeddings.npy", vectors)
    shutil.copy(CHUNKS_PATH, INDEX_DIR / "chunks.jsonl")  # row i <-> chunk i
    (INDEX_DIR / "info.json").write_text(json.dumps({
        "model": MODEL_NAME,
        "chunking": chunks[0].get("chunking", "fixed"),
        "num_chunks": len(chunks),
        "dimensions": int(vectors.shape[1]),
        "built_at": datetime.now().isoformat(timespec="seconds"),
    }, indent=2))

    print(f"Saved {vectors.shape[0]} vectors of {vectors.shape[1]} numbers to {INDEX_DIR}")


if __name__ == "__main__":
    main()