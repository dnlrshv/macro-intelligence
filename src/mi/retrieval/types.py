"""Result types of the retrieval API."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True, slots=True)
class DocumentInfo:
    """Document and source metadata carried by every hit (for filtering and citations)."""

    id: uuid.UUID
    title: str | None
    url: str | None
    lang: str | None
    doc_type: str | None
    authors: tuple[str, ...]
    published_at: datetime | None
    available_at: datetime
    text_sha256: str | None  # hash of the parsed text the chunk offsets refer to
    source_id: uuid.UUID
    source_slug: str
    source_name: str
    source_tier: int
    my_pick: bool
    license_class: str
    region_tags: tuple[str, ...]
    asset_tags: tuple[str, ...]
    sector_tags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DissentEvidence:
    """Why a hit counts as opposing evidence: a view or a forecast of the opposite stance."""

    kind: str  # "view" or "forecast"
    id: uuid.UUID
    stance: int  # -1, 0, +1
    forecaster: str | None


@dataclass(frozen=True, slots=True)
class Hit:
    """A ranked chunk. ``char_start``/``char_end`` are offsets into the document's parsed text."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    ord: int
    text: str
    char_start: int
    char_end: int
    score: float
    fts_score: float | None  # None: the chunk was not found by full-text search
    vector_score: float | None  # None: embeddings unused or the chunk was not a vector hit
    recency: float  # 0..1 recency factor that fed the boost
    tier_score: float  # 0..1 (tier 1 -> 1.0, tier 5 -> 0.0)
    document: DocumentInfo
    via: str = "main"  # "main", or "dissent" for an opposing-evidence slot
    dissent: tuple[DissentEvidence, ...] = field(default=())
