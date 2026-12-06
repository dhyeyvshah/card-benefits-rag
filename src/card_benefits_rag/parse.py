"""Parse benefit-guide PDFs into one clean text record per benefit.

Input:  data/raw/<card>__<benefit>__<YYYY-MM>.pdf  and  data/manifest.csv
Output: data/processed/sections.jsonl  (one JSON record per benefit)

Two kinds of files:
- Multi-benefit guides (Chase, Capital One): benefit == "guide-to-benefits".
  Each benefit starts at a ~12pt bold title line.
- Single-benefit files (Amex): the whole file is one benefit, named from the file.

Run:  uv run python -m card_benefits_rag.parse
"""

import csv
import json
import re
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path

import pymupdf

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/sections.jsonl")
MANIFEST_PATH = Path("data/manifest.csv")

# A benefit title in the multi-benefit guides is bold and about 12pt.
TITLE_MIN_SIZE = 11.5
TITLE_MAX_SIZE = 12.3  # Capital One page numbers are 12.4pt bold, so stay below that

# Lines that are layout noise, not content.
NOISE_PATTERNS = [
    re.compile(r"^\d{1,3}$"),                         # page numbers
    re.compile(r"^\*$"),                              # lone footnote markers
    re.compile(r"^Confidential \\ Non Personal Data$"),  # Amex footer
    re.compile(r"^FORM #"),                           # Capital One form codes
    re.compile(r"^[A-Z](?: [A-Z])+(?: ?- ?[A-Z])?$"), # spaced codes like "A R C D W-I"
    re.compile(r"^[A-Z][A-Z0-9 _$.]*_\d{7,8}$"),      # Chase codes like "TD_CON_12 HRS_$500_20240311"
    re.compile(r"^\d+ \| P a g e$"),                  # Amex "1 | P a g e"
]


@dataclass
class Line:
    page: int
    size: float
    bold: bool
    text: str


@dataclass
class Section:
    id: str
    card: str
    network: str
    benefit: str
    source_file: str
    version: str
    page_start: int
    page_end: int
    text: str


def load_networks(path: Path) -> dict[str, str]:
    """Map card slug -> network name, from the manifest."""
    with path.open(newline="", encoding="utf-8") as f:
        return {row["card"]: row["network"] for row in csv.DictReader(f)}


def parse_filename(path: Path) -> tuple[str, str, str]:
    """'amex-gold__trip-delay__2024-04.pdf' -> ('amex-gold', 'trip-delay', '2024-04')."""
    card, benefit, version = path.stem.split("__")
    return card, benefit, version


def clean_text(text: str) -> str:
    """Fix extraction artifacts in a single line."""
    text = text.replace(" ", " ")
    # Bullets and numbers followed by a broken glyph: "•   ?" / "1.   ?"
    text = re.sub(r"^(•|\d+\.)\s*\?\s*", r"\1 ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_noise(text: str) -> bool:
    return any(p.match(text) for p in NOISE_PATTERNS)


def extract_lines(doc: pymupdf.Document) -> list[Line]:
    """Every non-empty, non-noise line with its page, font size and bold flag."""
    lines = []
    for page_num, page in enumerate(doc, start=1):
        blocks = [b for b in page.get_text("dict")["blocks"] if "lines" in b]
        # Read top-to-bottom, left column before right column. Some PDFs store
        # blocks out of visual order (e.g. Sapphire Preferred page 17).
        half = page.rect.width / 2
        blocks.sort(key=lambda b: (b["bbox"][0] >= half, round(b["bbox"][1])))
        for block in blocks:
            for raw in block.get("lines", []):
                spans = [s for s in raw["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = clean_text("".join(s["text"] for s in raw["spans"]))
                if not text or is_noise(text):
                    continue
                lines.append(Line(
                    page=page_num,
                    size=round(spans[0]["size"], 1),
                    bold=all(s["flags"] & 16 for s in spans),  # whole line bold
                    text=text,
                ))
    return lines


def is_title(line: Line) -> bool:
    return line.bold and TITLE_MIN_SIZE <= line.size <= TITLE_MAX_SIZE


# Subheadings, used later for section-aware chunking. One rule per layout:
# - Chase: bold, ~8.5pt (their body text is 7pt), e.g. "What's Covered?"
# - Amex and Capital One: subheadings are the same size as body text, so use shape:
#   a short, fully bold line that starts with a capital, has no comma or sentence-ending
#   punctuation, and isn't continued on the next line (which would start lowercase).
#   E.g. "A. To get coverage:", "Key Terms", "Filing a claim".
SUBHEADING_MIN_SIZE, SUBHEADING_MAX_SIZE = 8.0, 9.5
SUBHEADING_MAX_WORDS = 9
SUBHEADING_MARK = "## "


def is_subheading(line: Line, next_line: Line | None) -> bool:
    if not line.bold or is_title(line):
        return False
    if SUBHEADING_MIN_SIZE <= line.size <= SUBHEADING_MAX_SIZE:
        return True  # Chase
    text = line.text
    continues = next_line is not None and next_line.text[:1].islower()
    return (len(text.split()) <= SUBHEADING_MAX_WORDS
            and text[:1].isupper()
            and not re.search(r"[,.;]$|,", text)
            and not re.search(r"\d{3}-\d{4}", text)   # phone numbers
            and not continues)


def mark_subheadings(lines: list[Line]) -> list[Line]:
    """Prefix subheading lines with '## ' so the chunker can split on them."""
    out = []
    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        if is_subheading(line, nxt):
            line = Line(line.page, line.size, line.bold, SUBHEADING_MARK + line.text)
        out.append(line)
    return out


def join_lines(lines: list[Line]) -> str:
    """Join wrapped PDF lines back into paragraphs.

    New line before bullets, numbered steps and bold lines (usually subheadings);
    otherwise a wrapped line continues the previous one.
    """
    out = ""
    for line in lines:
        if line.text == "•":  # bullet glyph on its own line: start a new bullet
            out += "\n•"
            continue
        text = line.text
        starts_block = line.bold or re.match(r"^(•|\d+\.|[A-Z]\.)\s", text)
        if not out:
            out = text
        elif out.endswith("•"):
            # Text that belongs to a bullet started above; drop a broken bullet glyph
            out += " " + re.sub(r"^\?\s*", "", text)
        elif out.endswith("-") and text[:1].islower():
            out = out + text  # re-join a hyphenated word split across lines
        elif starts_block:
            out += "\n" + text
        else:
            out += " " + text
    # Broken glyph after bullets and numbered steps, e.g. "• ?Any" -> "• Any"
    out = re.sub(r"(•|\b\d+\.)[ \t]*\?[ \t]*", r"\1 ", out)
    return out.strip()


def make_section(card, network, benefit, path, version, lines) -> Section:
    slug = re.sub(r"[^a-z0-9]+", "-", benefit.lower()).strip("-")
    return Section(
        id=f"{card}::{slug}",
        card=card,
        network=network,
        benefit=benefit,
        source_file=path.name,
        version=version,
        page_start=lines[0].page,
        page_end=lines[-1].page,
        text=join_lines(lines),
    )


def split_multi_benefit(lines: list[Line]) -> list[tuple[str, list[Line]]]:
    """Split a full guide into (benefit title, body lines) pairs.

    Everything before the first title (cover, table of contents) is dropped.
    Consecutive title lines are merged, since some titles wrap onto two lines.
    """
    sections: list[tuple[str, list[Line]]] = []
    title_parts: list[str] = []
    body: list[Line] = []
    for line in lines:
        if is_title(line):
            if body:  # a new title ends the previous section
                sections.append((" ".join(title_parts), body))
                title_parts, body = [], []
            title_parts.append(line.text)
        elif title_parts:
            body.append(line)
    if title_parts and body:
        sections.append((" ".join(title_parts), body))
    return sections


def parse_pdf(path: Path, networks: dict[str, str]) -> list[Section]:
    card, benefit, version = parse_filename(path)
    network = networks.get(card, "")
    lines = extract_lines(pymupdf.open(path))

    if benefit == "guide-to-benefits":
        # Mark subheadings within each benefit (after splitting, so titles aren't marked)
        return [make_section(card, network, title, path, version, mark_subheadings(body))
                for title, body in split_multi_benefit(lines)]

    # Single-benefit file: name it from the file, e.g. 'trip-delay' -> 'Trip Delay'
    name = benefit.replace("-", " ").title()
    return [make_section(card, network, name, path, version, mark_subheadings(lines))]


def repair_broken_glyphs(sections: list[Section]) -> int:
    """Fix two font problems, deciding each case from the documents' own words.

    1. A '?' before a lowercase word is either a broken 'fi' ('?ve' -> 'five')
       or a broken list marker ('A) ?at' -> 'A) at'). Pick whichever reading
       gives the more common word.
    2. A dropped 'fi' ligature: 'beneft' -> 'benefit'. A word is repaired only
       if adding an 'i' after one of its 'f's gives a word that appears more
       often elsewhere in the documents.
    Returns the number of words changed.
    """
    vocab = Counter(w.lower() for s in sections for w in re.findall(r"[A-Za-z]+", s.text))

    def fix_question_mark(match: re.Match) -> str:
        rest = match.group(1)
        return "fi" + rest if vocab["fi" + rest.lower()] > vocab[rest.lower()] else rest

    def fix_dropped_fi(match: re.Match) -> str:
        word = match.group(0)
        for i, ch in enumerate(word):
            if ch in "fF":
                candidate = word[: i + 1] + "i" + word[i + 1 :]
                if vocab[candidate.lower()] > vocab[word.lower()]:
                    return candidate
        return word

    fixes = 0
    for s in sections:
        new_text = re.sub(r"\?([a-z]+)", fix_question_mark, s.text)
        new_text = re.sub(r"[A-Za-z]*[fF][A-Za-z]*", fix_dropped_fi, new_text)
        fixes += sum(a != b for a, b in zip(s.text.split(), new_text.split()))
        s.text = new_text
    return fixes


def main() -> None:
    networks = load_networks(MANIFEST_PATH)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    sections = []
    for path in sorted(RAW_DIR.glob("*.pdf")):
        found = parse_pdf(path, networks)
        print(f"{path.name}: {len(found)} sections")
        sections.extend(found)

    print(f"Repaired {repair_broken_glyphs(sections)} words with broken characters")

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for s in sections:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
    print(f"\nWrote {len(sections)} sections to {OUT_PATH}")


if __name__ == "__main__":
    main()