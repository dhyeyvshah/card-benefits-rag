"""Answer a question from the benefit guides: retrieve, then generate.

1. Retrieve: search the index for the top-k chunks (optionally only the user's cards).
2. Build a prompt: instructions + the numbered passages + the question.
3. Generate: the LLM must reply as JSON matching the Answer schema below.
4. Validate: Pydantic checks the JSON; citation numbers are mapped back to chunks.

Settings come from .env (defaults shown):
    LLM_BASE_URL=http://localhost:11434/v1   (Ollama on this PC)
    LLM_MODEL=qwen3:8b
    LLM_REASONING_EFFORT=none                (turn "thinking" off; leave empty to let the model think)
    LLM_MAX_TOKENS=800                       (raise to ~4000 when thinking is on)
    LLM_PROMPT=v2                            (which prompt version: v2 or v3)

Run:  uv run python -m card_benefits_rag.answer "My flight was delayed 7 hours" --cards venture-x
"""

import argparse
import csv
import os
import re
import time
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field, ValidationError

from card_benefits_rag.search import load_index, retrieve

load_dotenv()
BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
# An answer is ~150-300 tokens; with thinking on, the reasoning needs ~1,000-3,000 more.
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "800"))   # stops runaway generation
TIMEOUT_SECONDS = 300   # give up on a single request after 5 minutes
# Qwen3 "thinks" before answering unless told not to. "none" turns thinking off in
# Ollama; set LLM_REASONING_EFFORT= (empty) in .env to let it think, and raise
# LLM_MAX_TOKENS (e.g. 4000) so the thinking doesn't use up the whole budget.
REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "none") or None
THINKING = REASONING_EFFORT != "none"
PROMPT_VERSION = os.getenv("LLM_PROMPT", "v2")   # which prompt to use: v2 or v3 (below)
MANIFEST_PATH = "data/manifest.csv"


class AnswerV2(BaseModel):
    """Prompt v2: the verdict comes first."""
    verdict: Literal["covered", "not_covered", "depends", "not_in_documents"] = Field(
        description="See the verdict definitions in the instructions.")
    answer: str = Field(description="A short, direct answer in plain English (2-4 sentences)")
    conditions: list[str] = Field(
        description="Requirements and limits from the passages, written out as plain "
                    "statements, e.g. 'The item must be bought with the card'. "
                    "Never just a passage number. Empty if none.")
    citations: list[int] = Field(
        description="Numbers of the passages the answer is based on, e.g. [1, 3]")


SYSTEM_PROMPT_V2 = """You answer questions about credit card benefits (insurance-style protections) \
using ONLY the numbered passages and the list of each card's benefits.

Verdicts - choose exactly one:
- "covered": the card has the benefit, and the user's situation meets its requirements \
(for general questions about a benefit the card has, use "covered").
- "not_covered": EITHER the card does not have the benefit (it is not in the card's benefit list), \
OR the passages show the situation fails a requirement (too short a delay, too long a rental, \
an excluded item or reason, a price or value over the limit, paid the wrong way).
- "depends": the answer hinges on a fact the user hasn't given.
- "not_in_documents": ONLY for questions these benefit guides never address at all, such as \
annual fees, interest rates, rewards points, or perks. Never use it just because the user \
doesn't qualify or the card lacks a benefit - that is "not_covered".

Rules:
- Use only facts stated in the passages and the benefit lists. Never use outside knowledge.
- Each card's coverage is separate: only use a passage for the card it belongs to.
- When the user gives numbers (hours, days, dollars), compare each one to the requirement \
and say the comparison (for example, "5 is not more than 8").
- Keep "or" and "and" exactly as written: "A or B" means either one is enough.
- State exact numbers (hours, dollar limits, days) as written in the passages.
- List the conditions the user must meet, and cite the passage numbers you used.

Reply with JSON only."""


class Check(BaseModel):
    """One requirement compared against the user's situation."""
    requirement: str = Field(description="One requirement copied from the passages in their "
                             "own words, including any number")
    user_situation: str = Field(description="The specific fact the user gave about this "
                                "requirement, or 'not stated'")
    met: Literal["yes", "no", "unknown"]


class AnswerV3(BaseModel):
    """Prompt v3: checks and explanation come BEFORE the verdict.

    Field order matters: the model writes the JSON from top to bottom, so the checks
    and the explanation come BEFORE the verdict. Otherwise it commits to a verdict
    first and explains afterwards (prompt v2's main weakness).
    """
    checks: list[Check] = Field(
        description="For a question about the user's situation: one entry per relevant "
                    "requirement. Empty for general questions about a benefit.")
    answer: str = Field(description="A short, direct answer in plain English (2-4 sentences)")
    verdict: Literal["covered", "not_covered", "depends", "not_in_documents"] = Field(
        description="Decided from the checks: see the instructions.")
    conditions: list[str] = Field(
        description="Requirements and limits from the passages, written out as plain "
                    "statements, e.g. 'The item must be bought with the card'. "
                    "Never just a passage number. Empty if none.")
    citations: list[int] = Field(
        description="Numbers of the passages the answer is based on, e.g. [1, 3]")


SYSTEM_PROMPT_V3 = """You answer questions about credit card benefits (insurance-style protections) \
using ONLY the numbered passages and the list of each card's benefits.

Work in this order:
1. checks: only if the user describes their own situation. Find the passages for the \
benefit they are asking about, and list each requirement those passages state that the \
user's situation can be compared against. Copy each requirement in the passage's own \
words, including its number. Do not invent requirement names and do not include \
requirements that have nothing to do with this benefit. For each one, write the specific \
fact the user gave, and whether the requirement is met: "yes", "no", or "unknown" if \
the user didn't say.
   Compare numbers literally (for example, 5 is not more than 8). Keep "or" and "and" \
exactly as written: "A or B" is met if either A or B is true.
2. answer: explain in plain English, stating each comparison and the exact numbers.
3. verdict, decided from the checks:
- "not_covered": any check is "no", OR the card does not have the benefit (it is not in \
the card's benefit list).
- "depends": no check is "no", but at least one important check is "unknown".
- "covered": the card has the benefit and every check is "yes" (for a general question \
about a benefit the card has, with no checks, use "covered").
- "not_in_documents": ONLY for questions these benefit guides never address at all, such \
as annual fees, interest rates, rewards points, or perks. Never use it because the user \
doesn't qualify or the card lacks a benefit - that is "not_covered".

Rules:
- Use only facts stated in the passages and the benefit lists. Never use outside knowledge.
- Each card's coverage is separate: only use a passage for the card it belongs to.
- State exact numbers (hours, dollar limits, days) as written in the passages.
- Cite the passage numbers you used.

Reply with JSON only."""


PROMPTS = {"v2": (SYSTEM_PROMPT_V2, AnswerV2), "v3": (SYSTEM_PROMPT_V3, AnswerV3)}
SYSTEM_PROMPT, Answer = PROMPTS[PROMPT_VERSION]


def get_client() -> OpenAI:
    return OpenAI(base_url=BASE_URL, api_key="not-needed-for-ollama",
                  timeout=TIMEOUT_SECONDS, max_retries=0)


def card_benefits(cards: list[str]) -> str:
    """List which benefits each card has (from the index) and lacks (from the manifest).

    Retrieval only shows the model a few passages, so it can't otherwise know that
    a card simply doesn't have a benefit.
    """
    _, chunks = load_index()
    not_eligible: dict[str, list[str]] = {}
    with open(MANIFEST_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["status"] == "not_eligible":
                name = row["benefit"].replace("-", " ").title()
                not_eligible.setdefault(row["card"], []).append(name)

    lines = []
    for card in cards:
        has = sorted({c["benefit"] for c in chunks
                      if c["card"] == card and c["benefit"] != "Additional Terms"})  # fine print, not a benefit
        line = f"- {card} has: {', '.join(has)}."
        if card in not_eligible:
            line += f" Not eligible for: {', '.join(not_eligible[card])}."
        lines.append(line)
    return ("Benefits each card has (a benefit not listed for a card means the card "
            "does not have it):\n" + "\n".join(lines))


def format_passages(chunks: list[dict]) -> str:
    """Number the chunks and label each with its card, benefit and pages."""
    parts = []
    for i, c in enumerate(chunks, start=1):
        header = f"[{i}] Card: {c['card']} | Benefit: {c['benefit']} | Pages {c['page_start']}-{c['page_end']}"
        parts.append(f"{header}\n{c['text']}")
    return "\n\n".join(parts)


def build_messages(question: str, chunks: list[dict], cards: list[str] | None) -> list[dict]:
    cards_line = f"The user's cards: {', '.join(cards)}\n{card_benefits(cards)}\n\n" if cards else ""
    user = f"{cards_line}Passages:\n\n{format_passages(chunks)}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def parse_reply(text: str) -> Answer:
    """Strip any <think> block and code fences, then validate against the schema."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    return Answer.model_validate_json(text)


def answer_question(question: str, cards: list[str] | None = None, k: int = 5,
                    client: OpenAI | None = None) -> dict:
    """Run the full pipeline. Returns the answer plus everything needed to evaluate it."""
    client = client or get_client()
    start = time.time()
    chunks = retrieve(question, k=k, cards=cards)
    messages = build_messages(question, chunks, cards)

    answer, raw, error = None, "", None
    for _attempt in range(2):  # one retry if the JSON comes back invalid
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0,
                max_tokens=MAX_TOKENS,
                **({"reasoning_effort": REASONING_EFFORT} if REASONING_EFFORT else {}),
                response_format={"type": "json_schema",
                                 "json_schema": {"name": "answer", "schema": Answer.model_json_schema()}},
            )
        except OpenAIError as e:  # e.g. Ollama not running or timed out: record it, don't crash
            error = f"LLM request failed: {e}"
            continue
        raw = response.choices[0].message.content or ""
        if response.choices[0].finish_reason == "length":  # cut off at MAX_TOKENS
            still_thinking = not raw.strip() and getattr(response.choices[0].message, "reasoning", None)
            error = (f"Reply hit the {MAX_TOKENS}-token limit "
                     + ("while still thinking" if still_thinking else "(runaway generation)"))
            continue
        try:
            answer = parse_reply(raw)
            error = None
            break
        except ValidationError as e:
            error = str(e)

    cited = []
    if answer:
        cited = [chunks[n - 1]["chunk_id"] for n in answer.citations if 1 <= n <= len(chunks)]

    return {
        "question": question,
        "cards": cards,
        "answer": answer.model_dump() if answer else None,
        "cited_chunks": cited,
        "retrieved_chunks": [c["chunk_id"] for c in chunks],
        "model": MODEL,
        "prompt_version": PROMPT_VERSION,
        "seconds": round(time.time() - start, 1),
        "raw_reply": raw,
        "error": error,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about your card benefits.")
    parser.add_argument("question")
    parser.add_argument("--cards", nargs="*", help="the user's cards, e.g. venture-x amex-gold")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    result = answer_question(args.question, args.cards, args.k)
    if result["error"]:
        print("The model's reply wasn't valid JSON:\n", result["raw_reply"], "\n", result["error"])
        return

    a = result["answer"]
    if a["checks"]:
        print("\nChecks:")
        for c in a["checks"]:
            print(f"  [{c['met']:>7}] {c['requirement']}  <- {c['user_situation']}")
    print(f"\nVerdict: {a['verdict'].upper()}\n\n{a['answer']}\n")
    if a["conditions"]:
        print("Conditions:")
        for c in a["conditions"]:
            print(f"  - {c}")
    print("\nSources:")
    for chunk_id in result["cited_chunks"]:
        print(f"  - {chunk_id}")
    print(f"\n({result['model']}, {result['seconds']} s; retrieved: {', '.join(result['retrieved_chunks'])})")


if __name__ == "__main__":
    main()