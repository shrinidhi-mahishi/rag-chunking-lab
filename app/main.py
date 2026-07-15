from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.chunking import STRATEGIES, chunks_as_dicts, run_strategy, chunk_stats
from app.retrieve import compare_all, evaluate_strategy, load_document

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="RAG Chunking Lab",
    description="Compare chunking strategies for RAG: fixed, sentence, recursive, markdown, paragraph, sliding words, semantic, title-based.",
    version="0.2.0",
)


class ChunkIn(BaseModel):
    strategy: str
    text: str | None = None


class CompareIn(BaseModel):
    question: str | None = None
    gold: str | None = None
    top_k: int = Field(3, ge=1, le=8)
    strategies: list[str] | None = None


@app.get("/health")
def health():
    return {"ok": True, "service": "rag-chunking-lab"}


@app.get("/api/strategies")
def strategies():
    return {
        "strategies": list(STRATEGIES.keys()),
        "descriptions": {
            "fixed_size": "Fixed character windows with overlap",
            "sliding_words": "Word-level sliding window (token proxy)",
            "sentence": "Grouped sentences with overlap",
            "recursive": "Recursive separator split (LangChain-style)",
            "markdown_headers": "One chunk per ## section",
            "paragraph": "Blank-line paragraphs, merged to a max size",
            "semantic": "Merge sentences until TF-IDF similarity drops (topic shift)",
            "title_based": "Chunk under detected titles; prefix each chunk with Title:",
        },
    }


@app.get("/api/document")
def document():
    text = load_document()
    return {"path": "data/ops_guide.md", "text": text, "chars": len(text)}


@app.post("/api/chunk")
def chunk(body: ChunkIn):
    if body.strategy not in STRATEGIES:
        raise HTTPException(400, f"unknown strategy: {body.strategy}")
    text = body.text or load_document()
    chunks = run_strategy(body.strategy, text)
    return {
        "strategy": body.strategy,
        "stats": chunk_stats(chunks),
        "chunks": chunks_as_dicts(chunks),
    }


@app.post("/api/compare")
def compare(body: CompareIn):
    return compare_all(
        question=body.question,
        gold=body.gold,
        top_k=body.top_k,
        strategies=body.strategies,
    )


@app.post("/api/evaluate")
def evaluate(body: CompareIn | None = None):
    # convenience single-strategy via query params not needed; use compare
    body = body or CompareIn()
    return evaluate_strategy(
        "recursive",
        question=body.question,
        gold=body.gold,
        top_k=body.top_k,
    )


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
