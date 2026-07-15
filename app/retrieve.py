"""Retrieve with TF-IDF and score strategies against a gold answer span."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.chunking import STRATEGIES, chunk_stats, chunks_as_dicts, run_strategy

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "data" / "ops_guide.md"

DEFAULT_QUERIES = [
    {
        "question": "What is Cloud Shield Enterprise pricing?",
        "gold": "Cloud Shield Enterprise list price is $120 per node per month.",
    },
    {
        "question": "Does Helios need a DPA before production?",
        "gold": "Helios requires a signed DPA before any production data processing.",
    },
    {
        "question": "When is SEV-2 opened?",
        "gold": "SEV-2 is opened when API latency p95 exceeds 800ms for five continuous minutes.",
    },
]


def load_document() -> str:
    return DOC.read_text(encoding="utf-8")


def _token_set(text: str) -> set[str]:
    import re

    return {t for t in re.findall(r"[a-z0-9$%]+", text.lower()) if len(t) > 2}


def coverage(gold: str, chunk_text: str) -> float:
    g = _token_set(gold)
    if not g:
        return 0.0
    return len(g & _token_set(chunk_text)) / len(g)


def retrieve(chunks: list[dict], query: str, top_k: int = 3) -> list[dict]:
    if not chunks:
        return []
    corpus = [c["text"] for c in chunks]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        X = vec.fit_transform(corpus + [query])
    except ValueError:
        return []
    q = X[-1]
    docs = X[:-1]
    sims = cosine_similarity(q, docs).ravel()
    order = np.argsort(-sims)[:top_k]
    hits = []
    for rank, i in enumerate(order, 1):
        hits.append(
            {
                "rank": rank,
                "score": round(float(sims[i]), 4),
                "chunk_id": chunks[i]["id"],
                "text": chunks[i]["text"],
                "start": chunks[i]["start"],
                "end": chunks[i]["end"],
                "meta": chunks[i].get("meta", {}),
            }
        )
    return hits


def evaluate_strategy(
    name: str,
    text: str | None = None,
    question: str | None = None,
    gold: str | None = None,
    top_k: int = 3,
    **chunk_kwargs,
) -> dict:
    text = text or load_document()
    q = DEFAULT_QUERIES[0] if not question else {"question": question, "gold": gold or ""}
    chunks = run_strategy(name, text, **chunk_kwargs)
    as_dicts = chunks_as_dicts(chunks)
    hits = retrieve(as_dicts, q["question"], top_k=top_k)
    gold_text = q.get("gold") or ""
    best_cov = max((coverage(gold_text, h["text"]) for h in hits), default=0.0)
    # also check if gold substring appears in any retrieved chunk
    gold_hit = any(gold_text.lower() in h["text"].lower() for h in hits) if gold_text else False
    return {
        "strategy": name,
        "stats": chunk_stats(chunks),
        "question": q["question"],
        "gold": gold_text,
        "gold_substring_hit": gold_hit,
        "best_gold_coverage": round(best_cov, 3),
        "hits": hits,
        "chunks": as_dicts,
    }


def compare_all(
    question: str | None = None,
    gold: str | None = None,
    top_k: int = 3,
    strategies: list[str] | None = None,
) -> dict:
    text = load_document()
    names = strategies or list(STRATEGIES.keys())
    results = []
    for name in names:
        results.append(evaluate_strategy(name, text=text, question=question, gold=gold, top_k=top_k))

    # leaderboard by gold coverage then substring hit
    ranked = sorted(
        results,
        key=lambda r: (r["best_gold_coverage"], r["gold_substring_hit"], -r["stats"]["count"]),
        reverse=True,
    )
    return {
        "document_chars": len(text),
        "question": question or DEFAULT_QUERIES[0]["question"],
        "gold": gold or DEFAULT_QUERIES[0]["gold"],
        "strategies": results,
        "leaderboard": [
            {
                "strategy": r["strategy"],
                "best_gold_coverage": r["best_gold_coverage"],
                "gold_substring_hit": r["gold_substring_hit"],
                "chunk_count": r["stats"]["count"],
                "avg_chars": r["stats"]["avg_chars"],
                "top_score": r["hits"][0]["score"] if r["hits"] else 0.0,
            }
            for r in ranked
        ],
        "sample_queries": DEFAULT_QUERIES,
        "takeaway": (
            "No single chunker wins everywhere: title-based / markdown often keep section facts intact; "
            "semantic chunking follows topic shifts; fixed/sliding windows help dense prose; "
            "recursive remains a strong default — measure on your corpus."
        ),
    }
