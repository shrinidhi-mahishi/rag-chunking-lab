"""
Chunking strategies for RAG — comparable, dependency-light implementations.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Callable


@dataclass
class Chunk:
    id: str
    text: str
    start: int
    end: int
    strategy: str
    meta: dict


def _words(text: str) -> list[str]:
    return text.split()


def fixed_size(text: str, size: int = 220, overlap: int = 40) -> list[Chunk]:
    """Character windows with optional overlap."""
    chunks: list[Chunk] = []
    step = max(1, size - overlap)
    i = 0
    n = 0
    while i < len(text):
        piece = text[i : i + size]
        if piece.strip():
            chunks.append(
                Chunk(
                    id=f"fixed-{n}",
                    text=piece.strip(),
                    start=i,
                    end=min(i + size, len(text)),
                    strategy="fixed_size",
                    meta={"size": size, "overlap": overlap},
                )
            )
            n += 1
        i += step
    return chunks


def sliding_window_words(text: str, window: int = 40, stride: int = 20) -> list[Chunk]:
    """Word-level sliding window (token proxy)."""
    words = _words(text)
    chunks: list[Chunk] = []
    # map word index → char offset approximately via scan
    positions: list[int] = []
    cursor = 0
    for w in words:
        idx = text.find(w, cursor)
        if idx < 0:
            idx = cursor
        positions.append(idx)
        cursor = idx + len(w)

    n = 0
    for i in range(0, max(1, len(words) - window + 1), max(1, stride)):
        span = words[i : i + window]
        if not span:
            continue
        start = positions[i]
        end_word = min(i + window - 1, len(words) - 1)
        end = positions[end_word] + len(words[end_word])
        piece = text[start:end].strip()
        chunks.append(
            Chunk(
                id=f"words-{n}",
                text=piece,
                start=start,
                end=end,
                strategy="sliding_words",
                meta={"window_words": window, "stride": stride},
            )
        )
        n += 1
        if i + window >= len(words):
            break
    if not chunks and text.strip():
        chunks.append(
            Chunk(
                id="words-0",
                text=text.strip(),
                start=0,
                end=len(text),
                strategy="sliding_words",
                meta={"window_words": window, "stride": stride},
            )
        )
    return chunks


def sentence_chunks(text: str, max_sentences: int = 3, overlap_sentences: int = 1) -> list[Chunk]:
    """Group N sentences with optional sentence overlap."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    sents = [p.strip() for p in parts if p.strip()]
    chunks: list[Chunk] = []
    step = max(1, max_sentences - overlap_sentences)
    # locate offsets
    cursor = 0
    spans: list[tuple[int, int]] = []
    for s in sents:
        idx = text.find(s, cursor)
        if idx < 0:
            idx = cursor
        spans.append((idx, idx + len(s)))
        cursor = idx + len(s)

    n = 0
    for i in range(0, len(sents), step):
        group = sents[i : i + max_sentences]
        if not group:
            continue
        start = spans[i][0]
        end = spans[min(i + len(group) - 1, len(spans) - 1)][1]
        chunks.append(
            Chunk(
                id=f"sent-{n}",
                text=" ".join(group),
                start=start,
                end=end,
                strategy="sentence",
                meta={"max_sentences": max_sentences, "overlap_sentences": overlap_sentences},
            )
        )
        n += 1
        if i + max_sentences >= len(sents):
            break
    return chunks


def recursive_separators(
    text: str,
    chunk_size: int = 280,
    overlap: int = 40,
    separators: list[str] | None = None,
) -> list[Chunk]:
    """LangChain-style recursive character splitting by separator hierarchy."""
    separators = separators or ["\n## ", "\n# ", "\n\n", "\n", ". ", " ", ""]

    def split_recursive(blob: str, seps: list[str]) -> list[str]:
        if len(blob) <= chunk_size or not seps:
            return [blob] if blob.strip() else []
        sep = seps[0]
        rest = seps[1:]
        if sep == "":
            # hard cut
            out = []
            for i in range(0, len(blob), chunk_size - overlap):
                out.append(blob[i : i + chunk_size])
            return [o for o in out if o.strip()]
        if sep not in blob:
            return split_recursive(blob, rest)
        pieces = blob.split(sep)
        # reattach separator (except empty)
        merged: list[str] = []
        buf = ""
        for i, p in enumerate(pieces):
            part = (sep + p) if i > 0 and sep.strip() else p
            if len(buf) + len(part) <= chunk_size:
                buf += part
            else:
                if buf.strip():
                    merged.extend(split_recursive(buf, rest) if len(buf) > chunk_size else [buf])
                buf = part
        if buf.strip():
            merged.extend(split_recursive(buf, rest) if len(buf) > chunk_size else [buf])
        return [m for m in merged if m.strip()]

    raw = split_recursive(text, separators)
    chunks: list[Chunk] = []
    cursor = 0
    for n, piece in enumerate(raw):
        idx = text.find(piece.strip()[:40], cursor)
        if idx < 0:
            idx = cursor
        start = idx
        end = idx + len(piece)
        chunks.append(
            Chunk(
                id=f"recursive-{n}",
                text=piece.strip(),
                start=start,
                end=min(end, len(text)),
                strategy="recursive",
                meta={"chunk_size": chunk_size, "overlap": overlap},
            )
        )
        cursor = max(cursor, start + 1)
    return chunks


def markdown_headers(text: str) -> list[Chunk]:
    """Structure-aware: one chunk per ## section (keeps header context)."""
    lines = text.splitlines(keepends=True)
    sections: list[tuple[str, str, int]] = []
    current_title = "Preamble"
    current_body: list[str] = []
    start = 0
    offset = 0
    section_start = 0

    def flush(end_off: int) -> None:
        body = "".join(current_body).strip()
        if body or current_title != "Preamble":
            sections.append((current_title, f"# {current_title}\n\n{body}".strip(), section_start))

    for line in lines:
        if re.match(r"^##\s+", line):
            flush(offset)
            current_title = re.sub(r"^##\s+", "", line).strip()
            current_body = []
            section_start = offset
        else:
            if re.match(r"^#\s+", line) and not re.match(r"^##\s+", line):
                # top-level title — keep in preamble / ignore as section break
                current_body.append(line)
            else:
                current_body.append(line)
        offset += len(line)
    flush(offset)

    chunks = []
    for n, (title, body, st) in enumerate(sections):
        chunks.append(
            Chunk(
                id=f"md-{n}",
                text=body,
                start=st,
                end=st + len(body),
                strategy="markdown_headers",
                meta={"section": title},
            )
        )
    return chunks


def paragraph_chunks(text: str, max_chars: int = 320) -> list[Chunk]:
    """Split on blank lines; merge tiny paragraphs up to max_chars."""
    paras = re.split(r"\n\s*\n", text.strip())
    chunks: list[Chunk] = []
    buf = ""
    buf_start = 0
    cursor = 0
    n = 0

    def emit(piece: str, start: int) -> None:
        nonlocal n
        if not piece.strip():
            return
        chunks.append(
            Chunk(
                id=f"para-{n}",
                text=piece.strip(),
                start=start,
                end=start + len(piece),
                strategy="paragraph",
                meta={"max_chars": max_chars},
            )
        )
        n += 1

    for p in paras:
        idx = text.find(p, cursor)
        if idx < 0:
            idx = cursor
        if not buf:
            buf_start = idx
            buf = p
        elif len(buf) + len(p) + 2 <= max_chars:
            buf = buf + "\n\n" + p
        else:
            emit(buf, buf_start)
            buf_start = idx
            buf = p
        cursor = idx + len(p)
    emit(buf, buf_start)
    return chunks


STRATEGIES: dict[str, Callable[..., list[Chunk]]] = {
    "fixed_size": fixed_size,
    "sliding_words": sliding_window_words,
    "sentence": sentence_chunks,
    "recursive": recursive_separators,
    "markdown_headers": markdown_headers,
    "paragraph": paragraph_chunks,
}


def run_strategy(name: str, text: str, **kwargs) -> list[Chunk]:
    if name not in STRATEGIES:
        raise KeyError(f"unknown strategy: {name}. choose from {list(STRATEGIES)}")
    return STRATEGIES[name](text, **kwargs)


def chunk_stats(chunks: list[Chunk]) -> dict:
    lengths = [len(c.text) for c in chunks] or [0]
    return {
        "count": len(chunks),
        "avg_chars": round(sum(lengths) / max(len(lengths), 1), 1),
        "min_chars": min(lengths),
        "max_chars": max(lengths),
        "total_chars": sum(lengths),
    }


def chunks_as_dicts(chunks: list[Chunk]) -> list[dict]:
    return [asdict(c) for c in chunks]
