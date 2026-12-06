"""REST API for the RAG pipeline.

Endpoints:
  GET  /health   is the API up?
  GET  /cards    the supported cards (from data/cards.csv)
  POST /ask      {"question": "...", "cards": ["venture-x"]} -> verdict, answer, checks, sources

Run from the repo root:  uv run uvicorn card_benefits_rag.api:app --port 8000
Interactive docs:        http://localhost:8000/docs
"""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from card_benefits_rag.answer import MODEL, PROMPT_VERSION, answer_question
from card_benefits_rag.cards import load_cards
from card_benefits_rag.embed import load_model
from card_benefits_rag.search import load_index


# ---- Request and response shapes (FastAPI validates these and documents them at /docs)

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000,
                          examples=["My flight was delayed 7 hours. Am I covered for my hotel?"])
    cards: list[str] = Field(min_length=1, examples=[["sapphire-preferred", "venture-x"]])
    k: int = Field(default=5, ge=1, le=20, description="number of passages to retrieve")


class Check(BaseModel):
    requirement: str
    user_situation: str
    met: Literal["yes", "no", "unknown"]


class Source(BaseModel):
    card: str
    card_name: str
    benefit: str
    page_start: int
    page_end: int
    source_file: str
    version: str
    text: str


class AskResponse(BaseModel):
    verdict: Literal["covered", "not_covered", "depends", "not_in_documents"]
    answer: str
    checks: list[Check]
    conditions: list[str]
    sources: list[Source]
    model: str
    prompt_version: str
    seconds: float


class CardInfo(BaseModel):
    card: str
    name: str
    network: str


# ---- App

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()   # load the embedding model and index at startup,
    load_index()   # so the first question isn't slow
    yield


app = FastAPI(title="Card Benefits RAG", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL}


@app.get("/cards")
def cards() -> list[CardInfo]:
    return [CardInfo(card=slug, **info) for slug, info in load_cards().items()]


@app.post("/ask")
def ask(req: AskRequest) -> AskResponse:
    # A plain `def` (not async): FastAPI runs it in a worker thread, so a slow
    # LLM call doesn't block other requests.
    known = load_cards()
    unknown = [c for c in req.cards if c not in known]
    if unknown:
        raise HTTPException(422, f"Unknown card(s): {', '.join(unknown)}. See GET /cards.")

    result = answer_question(req.question, cards=req.cards, k=req.k)
    if result["error"]:
        raise HTTPException(502, f"The language model failed: {result['error']}")

    _, chunks = load_index()
    by_id = {c["chunk_id"]: c for c in chunks}
    sources = []
    for chunk_id in dict.fromkeys(result["cited_chunks"]):  # keep order, drop repeats
        c = by_id[chunk_id]
        sources.append(Source(
            card=c["card"], card_name=known[c["card"]]["name"], benefit=c["benefit"],
            page_start=c["page_start"], page_end=c["page_end"],
            source_file=c["source_file"], version=c["version"],
            text=c["text"].split("\n", 1)[-1],  # drop the "Card | Benefit" header line
        ))

    a = result["answer"]
    return AskResponse(
        verdict=a["verdict"], answer=a["answer"], checks=a.get("checks", []),
        conditions=a["conditions"], sources=sources, model=result["model"],
        prompt_version=result["prompt_version"], seconds=result["seconds"],
    )