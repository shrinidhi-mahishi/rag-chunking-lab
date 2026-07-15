"""
Chunking strategies for RAG — comparable, dependency-light implementations.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Callable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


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


def _sentence_spans(text: str) -> list[tuple[str, int, int]]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    sents = [p.strip() for p in parts if p.strip()]
    cursor = 0
    spans: list[tuple[str, int, int]] = []
    for s in sents:
        idx = text.find(s, cursor)
        if idx < 0:
            idx = cursor
        spans.append((s, idx, idx + len(s)))
        cursor = idx + len(s)
    return spans


def _jaccard(a: str, b: str) -> float:
    ta = {t for t in re.findall(r"[a-z0-9$%]+", a.lower()) if len(t) > 2}
    tb = {t for t in re.findall(r"[a-z0-9$%]+", b.lower()) if len(t) > 2}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _semantic_pack_region(
    spans: list[tuple[str, int, int]],
    similarity_threshold: float | None,
    max_chars: int,
    min_sentences: int,
    max_sentences: int,
    id_prefix: str,
) -> list[Chunk]:
    if not spans:
        return []
    sentences = [s for s, _, _ in spans]
    if len(spans) == 1:
        s, a, b = spans[0]
        return [
            Chunk(
                id=f"{id_prefix}-0",
                text=s,
                start=a,
                end=b,
                strategy="semantic",
                meta={"n_sentences": 1, "break_reason": "eof"},
            )
        ]

    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    try:
        dense = vec.fit_transform(sentences).toarray()
    except ValueError:
        dense = None

    def pair_sim(i: int, j: int) -> float:
        jac = _jaccard(sentences[i], sentences[j])
        if dense is None:
            return jac
        cos = float(cosine_similarity(dense[i : i + 1], dense[j : j + 1])[0, 0])
        return 0.6 * cos + 0.4 * jac

    adjacent = [pair_sim(i, i + 1) for i in range(len(spans) - 1)]
    # If embeddings are near-orthogonal (common on short factual lines), pack by size only
    low_signal = (sum(adjacent) / max(len(adjacent), 1)) < 0.08
    if similarity_threshold is None:
        if low_signal:
            similarity_threshold = -1.0  # disable topic breaks; use max_sentences/max_chars
        else:
            ordered = sorted(adjacent)
            similarity_threshold = ordered[max(0, int(0.35 * (len(ordered) - 1)))]
            similarity_threshold = float(max(0.05, similarity_threshold))

    chunks: list[Chunk] = []
    start_i = 0
    n = 0

    def flush(end_i: int, reason: str, sim: float | None = None) -> None:
        nonlocal start_i, n
        group = spans[start_i : end_i + 1]
        if not group:
            return
        body = " ".join(s for s, _, _ in group)
        chunks.append(
            Chunk(
                id=f"{id_prefix}-{n}",
                text=body,
                start=group[0][1],
                end=group[-1][2],
                strategy="semantic",
                meta={
                    "similarity_threshold": round(similarity_threshold, 3),
                    "max_chars": max_chars,
                    "n_sentences": len(group),
                    "break_reason": reason,
                    "break_similarity": None if sim is None else round(sim, 3),
                    "low_signal_pack": low_signal,
                },
            )
        )
        n += 1
        start_i = end_i + 1

    for i in range(len(spans) - 1):
        n_in_chunk = i - start_i + 1
        current = " ".join(s for s, _, _ in spans[start_i : i + 1])
        would = current + " " + spans[i + 1][0]
        sims_to_chunk = [pair_sim(k, i + 1) for k in range(start_i, i + 1)]
        sim = sum(sims_to_chunk) / len(sims_to_chunk)

        if n_in_chunk >= max_sentences:
            flush(i, "max_sentences", sim)
            continue
        if len(would) > max_chars and n_in_chunk >= min_sentences:
            flush(i, "max_chars", sim)
            continue
        if sim < similarity_threshold and n_in_chunk >= min_sentences:
            flush(i, "topic_shift", sim)
            continue

    if start_i < len(spans):
        flush(len(spans) - 1, "eof")
    return chunks


def semantic_chunking(
    text: str,
    similarity_threshold: float | None = None,
    max_chars: int = 480,
    min_sentences: int = 2,
    max_sentences: int = 4,
) -> list[Chunk]:
    """
    Semantic chunking with hard breaks on markdown headers, then similarity packing
    inside each section.

    Similarity = 0.6 * TF-IDF cosine + 0.4 * Jaccard. If the section has low embedding
    signal, falls back to max_sentences / max_chars packing (still useful on short docs).
    """
    # Split on markdown headers as hard semantic boundaries
    parts = re.split(r"(?=^#{1,3}\s+)", text, flags=re.M)
    regions = [p for p in parts if p.strip()]
    if not regions:
        regions = [text]

    chunks: list[Chunk] = []
    for r_i, region in enumerate(regions):
        # strip heading marker for sentence split but keep heading text
        region_body = re.sub(r"^#{1,3}\s+", "", region, count=1, flags=re.M)
        spans = _sentence_spans(region_body)
        # remap offsets into original `text`
        base = text.find(region_body.strip()[:40])
        if base < 0:
            base = text.find(region[:40]) if region else 0
            base = max(base, 0)
        remapped = []
        for s, a, b in spans:
            remapped.append((s, base + a, base + b))
        packed = _semantic_pack_region(
            remapped or _sentence_spans(region),
            similarity_threshold=similarity_threshold,
            max_chars=max_chars,
            min_sentences=min_sentences,
            max_sentences=max_sentences,
            id_prefix=f"semantic-r{r_i}",
        )
        chunks.extend(packed)

    # re-index ids
    for i, c in enumerate(chunks):
        c.id = f"semantic-{i}"
    return chunks


_TITLE_MD = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_TITLE_NUMBERED = re.compile(r"^(\d+[\.)]\s+|[A-Z]\.\s+)(.+?)\s*$")
_TITLE_UNDERLINE = re.compile(r"^(?:=+|-+)\s*$")


def _is_title_line(line: str, next_line: str | None = None) -> bool:
    s = line.strip()
    if not s or len(s) > 80:
        return False
    if _TITLE_MD.match(s):
        return True
    if _TITLE_NUMBERED.match(s) and not s.endswith("."):
        return True
    # Title Case / short heading without terminal period
    if (
        not s.endswith((".", "?", "!", ":"))
        and 1 <= len(s.split()) <= 8
        and s[0].isupper()
        and sum(1 for w in s.split() if w[:1].isupper()) >= max(1, len(s.split()) // 2)
    ):
        # avoid treating normal sentences as titles
        if s.lower().startswith(("the ", "a ", "an ", "there ", "this ", "northstar ", "helios ")):
            return False
        return True
    # Setext-style: line followed by === or ---
    if next_line and _TITLE_UNDERLINE.match(next_line.strip()) and s[0].isupper():
        return True
    return False


def title_based_chunking(text: str, include_title_prefix: bool = True) -> list[Chunk]:
    """
    Title-based chunking: detect heading/title lines, attach each title to its body.

    Broader than markdown_headers — also catches numbered titles and short Title-Case
    headings. Each chunk is prefixed with the title for retrieval context.
    """
    lines = text.splitlines(keepends=True)
    sections: list[tuple[str, list[str], int]] = []
    title = "Document"
    body: list[str] = []
    section_start = 0
    offset = 0
    i = 0

    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        stripped = line.strip()

        # Setext underline title (Title\\n===)
        if (
            nxt
            and stripped
            and stripped[0].isupper()
            and _TITLE_UNDERLINE.match(nxt.strip())
        ):
            if body or title != "Document":
                sections.append((title, body, section_start))
            title = stripped
            body = []
            section_start = offset
            offset += len(line) + len(nxt)
            i += 2
            continue

        md = _TITLE_MD.match(stripped)
        num = _TITLE_NUMBERED.match(stripped)
        is_heading = bool(md) or bool(num) or _is_title_line(stripped)

        if is_heading and stripped:
            if md:
                new_title = md.group(2).strip()
            elif num:
                new_title = num.group(2).strip()
            else:
                new_title = stripped
            if body or title != "Document":
                sections.append((title, body, section_start))
            title = new_title
            body = []
            section_start = offset
            offset += len(line)
            i += 1
            continue

        body.append(line)
        offset += len(line)
        i += 1

    sections.append((title, body, section_start))

    # Promote empty leading H1/title to a document title prefix on following sections
    doc_title = None
    if sections and not "".join(sections[0][1]).strip() and sections[0][0] != "Document":
        doc_title = sections[0][0]
        sections = sections[1:]

    chunks: list[Chunk] = []
    for n, (tit, body_lines, st) in enumerate(sections):
        body_text = "".join(body_lines).strip()
        if not body_text and tit == "Document":
            continue
        if not body_text:
            continue
        display_title = f"{doc_title} / {tit}" if doc_title else tit
        piece = (
            f"Title: {display_title}\n\n{body_text}".strip()
            if include_title_prefix
            else body_text
        )
        chunks.append(
            Chunk(
                id=f"title-{n}",
                text=piece,
                start=st,
                end=st + max(len("".join(body_lines)), 1),
                strategy="title_based",
                meta={
                    "title": tit,
                    "doc_title": doc_title,
                    "include_title_prefix": include_title_prefix,
                },
            )
        )
    return chunks


STRATEGIES: dict[str, Callable[..., list[Chunk]]] = {
    "fixed_size": fixed_size,
    "sliding_words": sliding_window_words,
    "sentence": sentence_chunks,
    "recursive": recursive_separators,
    "markdown_headers": markdown_headers,
    "paragraph": paragraph_chunks,
    "semantic": semantic_chunking,
    "title_based": title_based_chunking,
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
