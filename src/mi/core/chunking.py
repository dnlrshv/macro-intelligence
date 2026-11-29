"""Shared deterministic document chunking and chunk table synchronization.

Invoked on every document insert and content update across web, email, custom (JSONL),
anchor backfill, and legacy collectors/importers so ``mi.retrieval.search`` sees chunks
for every document write path. Also provides ``backfill_chunks`` for existing unchunked rows.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Connection, Engine, case, delete, exists, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from mi.db.events import record_event
from mi.db.models import Chunk, Document, Source
from mi.ops.window import heavy

DEFAULT_CHUNK_MAX_CHARS = 1200
_CHUNK_INSERT_ROWS = 500
_NAMESPACE = "mi-legacy-import/v1"
_PARA_GAP_RE = re.compile(r"\n\s*\n+")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class TextChunk:
    """A slice of ``clean_text`` with exact character offsets."""

    ord: int
    text: str
    char_start: int
    char_end: int


def chunk_uuid(document_id: uuid.UUID, ord_: int) -> uuid.UUID:
    """Deterministic UUIDv7-shaped primary key for ``(document_id, ord)``."""
    digest = hashlib.sha256(
        "\x1f".join((_NAMESPACE, "chunk", str(document_id), str(ord_))).encode("utf-8")
    ).digest()
    raw = bytearray(digest[:16])
    raw[6] = (raw[6] & 0x0F) | 0x70
    raw[8] = (raw[8] & 0x3F) | 0x80
    return uuid.UUID(bytes=bytes(raw))


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _split_long_span(text: str, start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    """Split ``text[start:end]`` into spans of at most ``max_chars`` characters on natural breaks."""
    spans: list[tuple[int, int]] = []
    cur = start
    while cur < end:
        cur, end = _trim_span(text, cur, end)
        if end - cur <= max_chars:
            if cur < end:
                spans.append((cur, end))
            break
        window_end = cur + max_chars
        window = text[cur:window_end]
        cut: int | None = None
        # Prefer newline break in the second half of the window.
        nl = window.rfind("\n")
        if nl >= max_chars // 3:
            cut = cur + nl
        # Next prefer a sentence boundary.
        if cut is None:
            sentence_cuts = [m.start() for m in _SENTENCE_BREAK_RE.finditer(window)]
            viable = [pos for pos in sentence_cuts if pos >= max_chars // 3]
            if viable:
                cut = cur + viable[-1]
        # Next prefer last whitespace.
        if cut is None:
            ws = max(window.rfind(" "), window.rfind("\t"), window.rfind("\n"))
            if ws > 0:
                cut = cur + ws
        # Hard cut only for unbroken token longer than max_chars.
        if cut is None or cut <= cur:
            cut = window_end
        s_start, s_end = _trim_span(text, cur, cut)
        if s_start < s_end:
            spans.append((s_start, s_end))
        cur = cut
    return spans


def chunk_text(
    clean_text: str | None,
    *,
    max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
) -> list[TextChunk]:
    """Deterministically split ``clean_text`` into :class:`TextChunk` slices with exact offsets.

    Guarantees ``clean_text[c.char_start : c.char_end] == c.text`` and
    ``0 <= c.char_start < c.char_end <= len(clean_text)`` for every returned chunk.
    """
    if not clean_text or not clean_text.strip():
        return []
    if max_chars < 32:
        raise ValueError("max_chars must be >= 32")

    # Locate paragraph spans separated by blank lines.
    para_spans: list[tuple[int, int]] = []
    pos = 0
    for match in _PARA_GAP_RE.finditer(clean_text):
        p_start, p_end = _trim_span(clean_text, pos, match.start())
        if p_start < p_end:
            para_spans.append((p_start, p_end))
        pos = match.end()
    p_start, p_end = _trim_span(clean_text, pos, len(clean_text))
    if p_start < p_end:
        para_spans.append((p_start, p_end))

    # Break any oversized paragraph into natural sub-spans, and merge small adjacent paragraphs
    # when they fit comfortably within max_chars.
    unit_spans: list[tuple[int, int]] = []
    for start, end in para_spans:
        if end - start > max_chars:
            unit_spans.extend(_split_long_span(clean_text, start, end, max_chars))
        else:
            unit_spans.append((start, end))

    chunks: list[TextChunk] = []
    for idx, (c_start, c_end) in enumerate(unit_spans):
        slice_text = clean_text[c_start:c_end]
        if slice_text:
            chunks.append(
                TextChunk(
                    ord=idx,
                    text=slice_text,
                    char_start=c_start,
                    char_end=c_end,
                )
            )
    return chunks


def sync_document_chunks_batch(
    target: Session | Connection,
    items: Sequence[tuple[uuid.UUID, Sequence[Any]] | tuple[uuid.UUID, Sequence[Any], bool]],
) -> int:
    """Upsert and prune ``chunks`` rows for a batch of ``(document_id, chunks[, manages_chunks])``.

    Preserves existing embeddings when ``chunks.text`` is unchanged and resets them to ``NULL``
    when the chunk text at ``(document_id, ord)`` changes. Returns total chunk rows upserted.
    """
    normalized: list[tuple[uuid.UUID, Sequence[Any]]] = []
    for entry in items:
        if len(entry) == 3:
            doc_id, chunks, manages = entry
            if manages:
                normalized.append((doc_id, chunks))
        else:
            doc_id, chunks = entry
            normalized.append((doc_id, chunks))

    chunk_rows = [
        {
            "id": chunk_uuid(doc_id, chunk.ord),
            "document_id": doc_id,
            "ord": chunk.ord,
            "text": chunk.text,
            "char_start": chunk.char_start,
            "char_end": chunk.char_end,
        }
        for doc_id, chunks in normalized
        for chunk in chunks
    ]
    cstmt = pg_insert(Chunk)
    unchanged = Chunk.text == cstmt.excluded.text
    for start in range(0, len(chunk_rows), _CHUNK_INSERT_ROWS):
        target.execute(
            cstmt.on_conflict_do_update(
                index_elements=[Chunk.document_id, Chunk.ord],
                set_={
                    "text": cstmt.excluded.text,
                    "char_start": cstmt.excluded.char_start,
                    "char_end": cstmt.excluded.char_end,
                    "embedding": case((unchanged, Chunk.embedding), else_=None),
                    "embedding_model_id": case((unchanged, Chunk.embedding_model_id), else_=None),
                },
            ),
            chunk_rows[start : start + _CHUNK_INSERT_ROWS],
        )
    for doc_id, chunks in normalized:
        stale = delete(Chunk).where(Chunk.document_id == doc_id)
        if chunks:
            stale = stale.where(Chunk.ord.not_in([chunk.ord for chunk in chunks]))
        target.execute(stale)
    return len(chunk_rows)


def sync_document_chunks(
    target: Session | Connection,
    document_id: uuid.UUID,
    clean_text: str | None,
    *,
    chunks: Sequence[Any] | None = None,
    max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
) -> int:
    """Create or update ``chunks`` rows for ``document_id`` from ``clean_text`` (or ``chunks``)."""
    resolved = list(chunks) if chunks is not None else chunk_text(clean_text, max_chars=max_chars)
    return sync_document_chunks_batch(target, [(document_id, resolved, True)])


@heavy
def backfill_chunks(
    engine: Engine,
    *,
    source_slug: str | None = None,
    limit: int | None = None,
    batch_size: int = 200,
    max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
) -> dict[str, Any]:
    """Backfill ``chunks`` rows for existing documents that have ``clean_text`` but no chunks."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if limit is not None and limit < 1:
        raise ValueError("limit must be >= 1")

    has_chunk = exists(select(1).where(Chunk.document_id == Document.id))
    stmt = (
        select(Document.id, Document.clean_text)
        .where(
            Document.clean_text.is_not(None),
            func.length(func.btrim(Document.clean_text)) > 0,
            ~has_chunk,
        )
        .order_by(Document.created_at.asc(), Document.id.asc())
    )
    if source_slug is not None:
        stmt = stmt.join(Source, Source.id == Document.source_id).where(Source.slug == source_slug)
    if limit is not None:
        stmt = stmt.limit(limit)

    with engine.connect() as conn:
        candidates = conn.execute(stmt).all()

    documents_scanned = len(candidates)
    documents_chunked = 0
    chunks_created = 0

    for start in range(0, len(candidates), batch_size):
        batch = candidates[start : start + batch_size]
        batch_items: list[tuple[uuid.UUID, Sequence[TextChunk], bool]] = []
        for doc_id, text_val in batch:
            built = chunk_text(text_val, max_chars=max_chars)
            if built:
                batch_items.append((doc_id, built, True))
                documents_chunked += 1
        if batch_items:
            with engine.begin() as conn:
                chunks_created += sync_document_chunks_batch(conn, batch_items)

    summary: dict[str, Any] = {
        "source": source_slug,
        "documents_scanned": documents_scanned,
        "documents_chunked": documents_chunked,
        "chunks_created": chunks_created,
    }
    if documents_chunked > 0:
        with Session(engine) as session, session.begin():
            record_event(
                session,
                "backfill.chunks",
                entity_type="documents",
                entity_id=source_slug or "all",
                actor="mi.backfill.chunks",
                payload=summary,
            )
    return summary


__all__ = [
    "DEFAULT_CHUNK_MAX_CHARS",
    "TextChunk",
    "backfill_chunks",
    "chunk_text",
    "chunk_uuid",
    "sync_document_chunks",
    "sync_document_chunks_batch",
]
