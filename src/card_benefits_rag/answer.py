"""Answer a question from the benefit guides: retrieve, then generate.

1. Retrieve: search the index for the top-k chunks (optionally only the user's cards).
2. Build a prompt: instructions + the numbered passages + the question.
3. Generate: the LLM must reply as JSON matching the Answer schema below.
4. Validate: Pydantic checks the JSON; citation numbers are mapped back to chunks.

Settings come from .env (defaults shown):
    LLM_BASE_URL=http://localhost:11434/v1   (Ollama on this PC)
    LLM_MODEL=qwen3:8b
    LLM_REASONING_EFFORT=none                (turn the model's "thinking" off; leave empty to not send it)

Run:  uv run python -m card_benefits_rag.answer "My flight was delayed 7 hours" --cards venture-x
"""

import argparse
import os
import re
import time
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field, ValidationError

from card_benefits_rag.search import search

load_dotenv()
BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
MAX_TOKENS = 800        # an answer is ~150-300 tokens; this stops runaway generation
TIMEOUT_SECONDS = 120   # give up on a single request after 2 minutes
# Qwen3 "thinks" before answering unless told not to. With thinking on, it can use up
# the whole token budget and never answer. "none" turns thinking off in Ollama.
REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "none") or None


class Answer(BaseModel):
    """The shape every answer must have."""
    verdict: Literal["covered", "not_covered", "depends", "not_in_documents"] = Field(
        description="covered / not_covered if the passages settle it; depends if it hinges "
                    "on conditions the user hasn't stated; not_in_documents if the passages "
                    "don't answer the question")
    answer: str = Field(description="A short, direct answer in plain English (2-4 sentences)")
    conditions: list[str] = Field(
        description="Requirements and limits from the passages that apply, e.g. "
                    "'Delay must exceed 12 hours'. Empty if none.")
    citations: list[int] = Field(
        description="Numbers of the passages the answer is based on, e.g. [1, 3]")


SYSTEM_PROMPT = """You answer questions about credit card benefits (insurance-style protections) \
using ONLY the numbered passages provided. Each passage says which card and benefit it comes from.

Rules:
- Use only facts stated in the passages. Never use outside knowledge or guess.
- Each card's coverage is separate: only use a passage for the card it belongs to.
- If the passages don't answer the question, use verdict "not_in_documents".
- If the user's card has no passage for the benefit they ask about, say it isn't covered by the provided documents.
- State exact numbers (hours, dollar limits, days) as written in the passages.
- List the conditions the user must meet, and cite the passage numbers you used.

Reply with JSON only."""


def get_client() -> OpenAI:
    return OpenAI(base_url=BASE_URL, api_key="not-needed-for-ollama",
                  timeout=TIMEOUT_SECONDS, max_retries=0)


def format_passages(chunks: list[dict]) -> str:
    """Number the chunks and label each with its card, benefit and pages."""
    parts = []
    for i, c in enumerate(chunks, start=1):
        header = f"[{i}] Card: {c['card']} | Benefit: {c['benefit']} | Pages {c['page_start']}-{c['page_end']}"
        parts.append(f"{header}\n{c['text']}")
    return "\n\n".join(parts)


def build_messages(question: str, chunks: list[dict], cards: list[str] | None) -> list[dict]:
    cards_line = f"The user's cards: {', '.join(cards)}\n\n" if cards else ""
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
    chunks = search(question, k=k, cards=cards)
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