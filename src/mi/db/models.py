"""SQLAlchemy 2.0 models for every Phase 0 table (docs/02 Phase 0, docs/03 "cheap now").

The schema itself is owned by the Alembic migrations in ``mi.db.migrations``; a test checks
that these models and the migrated database agree.
"""

from __future__ import annotations

import enum
import uuid
from datetime import date, datetime
from typing import Any

from pgvector.sqlalchemy import HALFVEC
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Computed,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR, UUID
from sqlalchemy.orm import Mapped, mapped_column

from mi.db.base import Base, CreatedAt, JsonObj, TextList, UpdatedAt, UUIDPk

SHA256 = String(64)
SHA256_CHECK = "~ '^[0-9a-f]{64}$'"
LEGACY_PRICE_VINTAGE_ID = uuid.UUID("00000000-0000-0000-0000-000000000001")


def _pg_enum(cls: type[enum.Enum], name: str) -> Enum:
    return Enum(cls, name=name, values_callable=lambda e: [m.value for m in e])


class PublishedAtConfidence(enum.StrEnum):
    HIGH = "high"  # structured metadata (feed, API, PDF properties)
    MEDIUM = "medium"  # parsed from page text or URL
    LOW = "low"  # heuristic or fallback (e.g. collection time)
    UNKNOWN = "unknown"  # no publication date


class LicenseClass(enum.StrEnum):
    PUBLIC = "public"
    FREE_REGISTRATION = "free_registration"
    PREMIUM = "premium"  # paid content: deliver citations and short excerpts only
    PRIVATE = "private"  # personal correspondence, owner-only
    UNKNOWN = "unknown"


class ForecastType(enum.StrEnum):
    DIRECTION = "direction"
    LEVEL = "level"
    RANGE = "range"
    PROBABILITY = "probability"
    RELATIVE = "relative"


class SightingTier(enum.StrEnum):
    PRIMARY_AUTHOR_DOC = "primary_author_doc"
    THIRD_PARTY_QUOTE = "third_party_quote"


class JobState(enum.StrEnum):
    QUEUED = "queued"
    LEASED = "leased"
    DONE = "done"
    FAILED = "failed"
    BLOCKED = "blocked"


class AttemptOutcome(enum.StrEnum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"  # failed; the job may have been re-queued for retry
    BLOCKED = "blocked"
    EXPIRED = "expired"  # lease ran out; reclaimed by the reaper
    DEFERRED = "deferred"  # checkpointed without consuming retry allowance


class AnnotationEventType(enum.StrEnum):
    EARNINGS = "earnings"
    GUIDANCE = "guidance"
    DIVIDEND = "dividend"
    M_AND_A = "M&A"
    SANCTIONS = "sanctions"
    REGULATION = "regulation"
    MACRO_RELEASE = "macro_release"
    CENTRAL_BANK = "central_bank"
    COMMODITY = "commodity"
    GEOPOLITICS = "geopolitics"
    LEGAL = "legal"
    MANAGEMENT = "management"
    RATING = "rating"
    OTHER = "other"


class AnnotationEntityKind(enum.StrEnum):
    TICKER = "ticker"
    INDEX = "index"
    FX = "fx"
    RATE = "rate"
    COMMODITY = "commodity"
    SECTOR = "sector"
    COUNTRY = "country"


class ExpectedHorizon(enum.StrEnum):
    INTRADAY = "intraday"
    DAYS = "days"
    WEEKS = "weeks"
    MONTHS = "months"
    LONG = "long"


ANNOTATION_EVENT_TYPES_SQL = ", ".join(f"'{m.value}'" for m in AnnotationEventType)
ANNOTATION_ENTITY_KINDS_SQL = ", ".join(f"'{m.value}'" for m in AnnotationEntityKind)
EXPECTED_HORIZONS_SQL = ", ".join(f"'{m.value}'" for m in ExpectedHorizon)


# --- sources, blobs, documents, chunks -------------------------------------------------


class Source(Base):
    __tablename__ = "sources"
    __table_args__ = (CheckConstraint("tier BETWEEN 1 AND 5", name="tier_range"),)

    id: Mapped[UUIDPk]
    slug: Mapped[str] = mapped_column(Text, unique=True)
    name: Mapped[str] = mapped_column(Text)
    url: Mapped[str | None] = mapped_column(Text)
    source_type: Mapped[str] = mapped_column(Text)  # web, pdf, email, telegram, podcast, ...
    license_class: Mapped[LicenseClass] = mapped_column(
        _pg_enum(LicenseClass, "license_class"), server_default=LicenseClass.UNKNOWN.value
    )
    region_tags: Mapped[TextList]
    asset_tags: Mapped[TextList]
    type_tags: Mapped[TextList]
    tier: Mapped[int] = mapped_column(SmallInteger, server_default=text("3"))
    my_pick: Mapped[bool] = mapped_column(server_default=text("false"))
    enabled: Mapped[bool] = mapped_column(server_default=text("true"))
    institution_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("institutions.id", ondelete="SET NULL"), index=True
    )
    config: Mapped[JsonObj]
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[CreatedAt]
    updated_at: Mapped[UpdatedAt]


class Blob(Base):
    __tablename__ = "blobs"
    __table_args__ = (
        CheckConstraint(f"sha256 {SHA256_CHECK}", name="sha256_hex"),
        CheckConstraint("size_bytes >= 0", name="size_nonneg"),
    )

    sha256: Mapped[str] = mapped_column(SHA256, primary_key=True)
    uri: Mapped[str] = mapped_column(Text)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    mime: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[CreatedAt]


# Language-aware full-text vector; title weighted above body.
_TS_CONFIG = (
    "CASE lower(split_part(coalesce(lang, ''), '-', 1))"
    " WHEN 'en' THEN 'english'::regconfig WHEN 'ru' THEN 'russian'::regconfig"
    " WHEN 'de' THEN 'german'::regconfig WHEN 'fr' THEN 'french'::regconfig"
    " WHEN 'es' THEN 'spanish'::regconfig WHEN 'it' THEN 'italian'::regconfig"
    " WHEN 'pt' THEN 'portuguese'::regconfig WHEN 'nl' THEN 'dutch'::regconfig"
    " WHEN 'sv' THEN 'swedish'::regconfig ELSE 'simple'::regconfig END"
)
# docs/03 sanity bounds for publication dates (the baseline found year 0001 and 2028): not
# before 1900, and not more than two days (timezone slack) after we first saw the document.
# A date outside them is not stored; keep published_at NULL with confidence 'unknown'.
PUBLISHED_AT_BOUNDS_SQL = (
    "published_at IS NULL OR (published_at >= TIMESTAMPTZ '1900-01-01 00:00:00+00'"
    " AND published_at <= first_seen_at + INTERVAL '2 days')"
)
DOCUMENT_TSV_SQL = (
    f"setweight(to_tsvector({_TS_CONFIG}, coalesce(title, '')), 'A') || "
    f"setweight(to_tsvector({_TS_CONFIG}, coalesce(clean_text, '')), 'B')"
)


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(f"text_sha256 {SHA256_CHECK}", name="text_sha256_hex"),
        CheckConstraint(
            "published_at IS NOT NULL OR published_at_confidence = 'unknown'",
            name="published_at_confidence",
        ),
        CheckConstraint(PUBLISHED_AT_BOUNDS_SQL, name="published_at_bounds"),
        CheckConstraint("content_version >= 1", name="content_version_positive"),
        Index("ix_documents_tsv", "tsv", postgresql_using="gin"),
    )

    id: Mapped[UUIDPk]
    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("sources.id", ondelete="RESTRICT"), index=True
    )
    blob_sha: Mapped[str | None] = mapped_column(
        SHA256, ForeignKey("blobs.sha256", ondelete="RESTRICT"), index=True
    )
    url: Mapped[str | None] = mapped_column(Text, index=True)
    title: Mapped[str | None] = mapped_column(Text)
    lang: Mapped[str | None] = mapped_column(Text)
    authors: Mapped[TextList]
    doc_type: Mapped[str | None] = mapped_column(Text, index=True)
    published_at: Mapped[datetime | None] = mapped_column(index=True)
    published_at_confidence: Mapped[PublishedAtConfidence] = mapped_column(
        _pg_enum(PublishedAtConfidence, "published_at_confidence"),
        server_default=PublishedAtConfidence.UNKNOWN.value,
    )
    published_at_tz: Mapped[str | None] = mapped_column(Text)
    first_seen_at: Mapped[datetime] = mapped_column(server_default=text("now()"))
    ingested_at: Mapped[datetime] = mapped_column(server_default=text("now()"))
    available_at: Mapped[datetime] = mapped_column(server_default=text("now()"), index=True)
    edited_at: Mapped[datetime | None] = mapped_column()
    forward_origin_at: Mapped[datetime | None] = mapped_column()
    content_version: Mapped[int] = mapped_column(Integer, server_default=text("1"))
    story_cluster_id: Mapped[str | None] = mapped_column(Text, index=True)
    text_sha256: Mapped[str | None] = mapped_column(SHA256, index=True)
    clean_text: Mapped[str | None] = mapped_column(Text)
    tsv: Mapped[Any] = mapped_column(TSVECTOR, Computed(DOCUMENT_TSV_SQL, persisted=True))
    backfill: Mapped[bool] = mapped_column(server_default=text("false"))
    meta: Mapped[JsonObj]
    created_at: Mapped[CreatedAt]
    updated_at: Mapped[UpdatedAt]


class SourceCoverage(Base):
    """Per-source collection coverage: when a source was last visited, last succeeded, and
    what the last visit yielded (``mi.collectors``)."""

    __tablename__ = "source_coverage"
    __table_args__ = (
        CheckConstraint("last_status IN ('ok', 'partial', 'error', 'blocked')", name="last_status"),
    )

    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("sources.id", ondelete="CASCADE"), primary_key=True
    )
    last_attempt_at: Mapped[datetime | None]
    last_success_at: Mapped[datetime | None]
    last_new_at: Mapped[datetime | None]  # last visit that found a document we had not stored
    last_status: Mapped[str | None] = mapped_column(Text)  # ok, partial, error, blocked
    last_error: Mapped[str | None] = mapped_column(Text)
    last_pages_fetched: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    last_not_modified: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    last_documents_seen: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    last_documents_new: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    runs: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    consecutive_failures: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    total_documents_new: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))
    updated_at: Mapped[UpdatedAt]


class BackfillRange(Base):
    """Durable per-source date window progress for ``mi.backfill``."""

    __tablename__ = "backfill_ranges"
    __table_args__ = (
        CheckConstraint("date_to >= date_from", name="date_order"),
        CheckConstraint("state IN ('queued', 'running', 'done', 'failed')", name="state"),
        CheckConstraint("documents_seen >= 0 AND documents_new >= 0", name="counts_nonnegative"),
        UniqueConstraint("source_id", "date_from", "date_to", name="uq_backfill_source_range"),
        Index("ix_backfill_ranges_state", "state", "date_from"),
    )

    id: Mapped[UUIDPk]
    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("sources.id", ondelete="CASCADE"), index=True
    )
    date_from: Mapped[date]
    date_to: Mapped[date]
    state: Mapped[str] = mapped_column(Text, server_default="queued")
    documents_seen: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    documents_new: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    input_manifest: Mapped[JsonObj]
    started_at: Mapped[datetime | None]
    completed_at: Mapped[datetime | None]
    updated_at: Mapped[UpdatedAt]


class FetchState(Base):
    """HTTP validators (ETag / Last-Modified) of a URL as last fetched for a source, so the
    next visit can issue a conditional GET. ``url_key`` is the canonical URL."""

    __tablename__ = "fetch_state"
    __table_args__ = (CheckConstraint(f"content_sha256 {SHA256_CHECK}", name="content_sha256_hex"),)

    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("sources.id", ondelete="CASCADE"), primary_key=True
    )
    url_key: Mapped[str] = mapped_column(Text, primary_key=True)
    etag: Mapped[str | None] = mapped_column(Text)
    last_modified: Mapped[str | None] = mapped_column(Text)
    content_sha256: Mapped[str | None] = mapped_column(SHA256)
    config_sha: Mapped[str | None] = mapped_column(SHA256)  # crawl-config hash at fetch time
    document_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"), index=True
    )
    last_status_code: Mapped[int | None] = mapped_column(SmallInteger)
    last_fetched_at: Mapped[datetime]
    updated_at: Mapped[UpdatedAt]


class WebFrontier(Base):
    """Resume cursor of a bounded web visit: the URLs still to fetch and the ones already seen.

    Mutable and one row per source, so URL credentials a crawl met (signed links, ``?token=``)
    never land in the append-only ``events`` log; the row is overwritten at every checkpoint and
    emptied when the crawl cycle completes. ``config_sha`` ties a regular visit's cursor to
    its crawl config. Resumable archives keep independent cursors in ``state`` keyed by their
    config hash, which includes the date range."""

    __tablename__ = "web_frontier"

    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("sources.id", ondelete="CASCADE"), primary_key=True
    )
    config_sha: Mapped[str] = mapped_column(Text)
    state: Mapped[JsonObj]
    updated_at: Mapped[UpdatedAt]


class TelegramChannelState(Base):
    """Per-source Telegram channel cursor, FloodWait deadline, and explicit stop state."""

    __tablename__ = "telegram_channel_state"
    __table_args__ = (
        CheckConstraint(
            "status IN ('ok', 'flood_wait', 'auth_error', 'banned', 'error')",
            name="status",
        ),
        CheckConstraint(
            "last_message_id IS NULL OR last_message_id >= 0",
            name="last_message_id_nonneg",
        ),
        CheckConstraint(
            "backfill_floor_id IS NULL OR backfill_floor_id >= 0",
            name="backfill_floor_id_nonneg",
        ),
    )

    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("sources.id", ondelete="CASCADE"), primary_key=True
    )
    channel: Mapped[str] = mapped_column(Text)
    last_message_id: Mapped[int | None] = mapped_column(BigInteger)
    backfill_floor_id: Mapped[int | None] = mapped_column(BigInteger)
    backfill_completed_at: Mapped[datetime | None]
    flood_wait_until: Mapped[datetime | None]
    status: Mapped[str] = mapped_column(Text, server_default="ok")
    stop_reason: Mapped[str | None] = mapped_column(Text)
    stopped_at: Mapped[datetime | None]
    updated_at: Mapped[UpdatedAt]


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "ord"),
        CheckConstraint("ord >= 0", name="ord_nonneg"),
        CheckConstraint("char_start >= 0 AND char_end >= char_start", name="char_offsets"),
        CheckConstraint(
            "embedding IS NULL OR embedding_model_id IS NOT NULL", name="embedding_model"
        ),
    )

    id: Mapped[UUIDPk]
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    ord: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    char_start: Mapped[int] = mapped_column(Integer)
    char_end: Mapped[int] = mapped_column(Integer)
    # Dimensionless so several embedding models can coexist; ANN indexes are per model
    # (expression index on embedding::halfvec(n) WHERE embedding_model_id = ...).
    embedding: Mapped[Any | None] = mapped_column(HALFVEC())
    embedding_model_id: Mapped[str | None] = mapped_column(Text, index=True)
    created_at: Mapped[CreatedAt]


# --- registries --------------------------------------------------------------------------


class Person(Base):
    __tablename__ = "people"

    id: Mapped[UUIDPk]
    slug: Mapped[str | None] = mapped_column(Text, unique=True)
    name: Mapped[str] = mapped_column(Text, index=True)
    aliases: Mapped[TextList]
    external_ids: Mapped[JsonObj]
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[CreatedAt]
    updated_at: Mapped[UpdatedAt]


class Institution(Base):
    __tablename__ = "institutions"

    id: Mapped[UUIDPk]
    slug: Mapped[str | None] = mapped_column(Text, unique=True)
    name: Mapped[str] = mapped_column(Text, index=True)
    kind: Mapped[str | None] = mapped_column(Text)  # bank, asset_manager, central_bank, ...
    country: Mapped[str | None] = mapped_column(Text)
    url: Mapped[str | None] = mapped_column(Text)
    aliases: Mapped[TextList]
    external_ids: Mapped[JsonObj]
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[CreatedAt]
    updated_at: Mapped[UpdatedAt]


class Affiliation(Base):
    """A person's dated role at an institution (analysts move between firms)."""

    __tablename__ = "affiliations"
    __table_args__ = (
        CheckConstraint(
            "valid_to IS NULL OR valid_from IS NULL OR valid_to >= valid_from",
            name="valid_range",
        ),
    )

    id: Mapped[UUIDPk]
    person_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("people.id", ondelete="CASCADE"), index=True
    )
    institution_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("institutions.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str | None] = mapped_column(Text)
    valid_from: Mapped[date | None]
    valid_to: Mapped[date | None]
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[CreatedAt]


class Target(Base):
    """Canonical forecast target (the id is the canonical id, e.g. ``US.CPI.YOY``)."""

    __tablename__ = "targets"
    __table_args__ = (CheckConstraint("id ~ '^\\S+$'", name="id_no_space"),)

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    kind: Mapped[str] = mapped_column(Text)  # macro, index, fx, rate, yield, commodity, stock
    name: Mapped[str] = mapped_column(Text)
    region: Mapped[str | None] = mapped_column(Text, index=True)
    asset_class: Mapped[str | None] = mapped_column(Text, index=True)
    unit: Mapped[str | None] = mapped_column(Text)
    sign_convention: Mapped[str | None] = mapped_column(Text)
    reference_period: Mapped[str | None] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)
    meta: Mapped[JsonObj]
    created_at: Mapped[CreatedAt]
    updated_at: Mapped[UpdatedAt]


class SeriesBinding(Base):
    """Dated mapping of a target to a vendor series."""

    __tablename__ = "series_bindings"
    __table_args__ = (
        UniqueConstraint(
            "target_id",
            "vendor",
            "symbol",
            "calc",
            "valid_from",
            postgresql_nulls_not_distinct=True,
        ),
        CheckConstraint(
            "valid_to IS NULL OR valid_from IS NULL OR valid_to >= valid_from",
            name="valid_range",
        ),
        CheckConstraint("quote_direction IN ('direct', 'inverse')", name="quote_direction"),
    )

    id: Mapped[UUIDPk]
    target_id: Mapped[str] = mapped_column(ForeignKey("targets.id", ondelete="CASCADE"))
    vendor: Mapped[str] = mapped_column(Text)
    symbol: Mapped[str] = mapped_column(Text)
    calc: Mapped[str] = mapped_column(Text)  # close, total_return, first_print, yoy, ...
    valid_from: Mapped[date | None]
    valid_to: Mapped[date | None]
    quote_direction: Mapped[str] = mapped_column(Text, server_default="direct")
    unit: Mapped[str | None] = mapped_column(Text)
    priority: Mapped[int] = mapped_column(SmallInteger, server_default=text("0"))
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[CreatedAt]


class UnmappedEntity(Base):
    """An unresolved name seen during extraction; counts sightings for cluster review."""

    __tablename__ = "unmapped_entities"
    __table_args__ = (UniqueConstraint("entity_kind", "normalized_name"),)

    id: Mapped[UUIDPk]
    entity_kind: Mapped[str] = mapped_column(Text)
    normalized_name: Mapped[str] = mapped_column(Text)
    display_name: Mapped[str] = mapped_column(Text)
    sightings: Mapped[int] = mapped_column(Integer, server_default=text("1"))
    examples: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'::text[]"))
    created_at: Mapped[CreatedAt]
    updated_at: Mapped[UpdatedAt]


class OpenFigiCache(Base):
    """Durable cache of successful OpenFIGI identifier lookups."""

    __tablename__ = "openfigi_cache"

    query_key: Mapped[str] = mapped_column(Text, primary_key=True)
    figi: Mapped[str] = mapped_column(Text)
    ticker: Mapped[str | None] = mapped_column(Text)
    name: Mapped[str | None] = mapped_column(Text)
    exchange: Mapped[str | None] = mapped_column(Text)
    market_sector: Mapped[str | None] = mapped_column(Text)
    security_type: Mapped[str | None] = mapped_column(Text)
    cached_at: Mapped[CreatedAt]


# --- extraction ----------------------------------------------------------------------------


class ExtractionRun(Base):
    """One LLM call's output, kept verbatim. Immutable (UPDATE/DELETE raise)."""

    __tablename__ = "extraction_runs"
    __table_args__ = (CheckConstraint(f"prompt_sha {SHA256_CHECK}", name="prompt_sha_hex"),)

    id: Mapped[UUIDPk]
    task: Mapped[str] = mapped_column(Text)  # triage, extraction, ...
    provider: Mapped[str] = mapped_column(Text)
    mode: Mapped[str] = mapped_column(Text)  # cli, api
    model: Mapped[str] = mapped_column(Text)
    prompt_sha: Mapped[str] = mapped_column(SHA256)
    schema_version: Mapped[str] = mapped_column(Text)
    document_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("documents.id", ondelete="RESTRICT"), index=True
    )
    document_ids: Mapped[list[uuid.UUID]] = mapped_column(
        ARRAY(UUID(as_uuid=True)), server_default=text("'{}'::uuid[]")
    )
    raw_json: Mapped[Any] = mapped_column(JSONB)
    provenance: Mapped[JsonObj]
    created_at: Mapped[CreatedAt]


class ExtractionResult(Base):
    """Immutable per-document normalized output and validation decisions for a run."""

    __tablename__ = "extraction_results"
    __table_args__ = (CheckConstraint("stage IN ('triage', 'forecasts')", name="stage"),)

    id: Mapped[UUIDPk]
    extraction_run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("extraction_runs.id", ondelete="RESTRICT"), unique=True
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="RESTRICT"), index=True
    )
    stage: Mapped[str] = mapped_column(Text)
    input_signature: Mapped[str] = mapped_column(SHA256)
    data: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[CreatedAt]


class DisclosureScore(Base):
    """Append-only deterministic rule-based disclosure score and annotation."""

    __tablename__ = "disclosure_scores"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "ticker",
            "scorer",
            "scorer_version",
            "input_signature",
            name="uq_disclosure_scores_doc_ticker_sig",
        ),
        CheckConstraint("sentiment BETWEEN -1 AND 1", name="sentiment_range"),
        CheckConstraint("direction IN (-1, 0, 1)", name="direction_sign"),
        CheckConstraint(
            "rule_source IN ('keyword_rule', 'type_default', 'neutral_type')",
            name="rule_source_kind",
        ),
        CheckConstraint("scorer = 'rules'", name="scorer_kind"),
        CheckConstraint(
            "num_nonnulls(target_id, unresolved_target_text) >= 1",
            name="target_or_text",
        ),
        CheckConstraint(f"input_signature {SHA256_CHECK}", name="input_signature_sha256"),
    )

    id: Mapped[UUIDPk]
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="RESTRICT"), index=True
    )
    filing_key: Mapped[str] = mapped_column(Text, index=True)
    ticker: Mapped[str] = mapped_column(Text, index=True)
    emitent_id: Mapped[int | None] = mapped_column(Integer)
    issuer_text: Mapped[str | None] = mapped_column(Text)
    target_id: Mapped[str | None] = mapped_column(
        ForeignKey("targets.id", ondelete="RESTRICT"), index=True
    )
    unresolved_target_text: Mapped[str | None] = mapped_column(Text)
    institution_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("institutions.id", ondelete="RESTRICT"), index=True
    )
    filing_type: Mapped[str] = mapped_column(Text)
    event_type: Mapped[str] = mapped_column(Text)
    sentiment: Mapped[float] = mapped_column(Float)
    direction: Mapped[int] = mapped_column(SmallInteger)
    is_neutral: Mapped[bool] = mapped_column(server_default=text("false"))
    dividend_recommendation: Mapped[bool] = mapped_column(server_default=text("false"))
    rule_source: Mapped[str] = mapped_column(Text)
    matched_rule: Mapped[str | None] = mapped_column(Text)
    scorer: Mapped[str] = mapped_column(Text, server_default="rules")
    scorer_version: Mapped[str] = mapped_column(Text)
    input_signature: Mapped[str] = mapped_column(SHA256)
    data: Mapped[JsonObj]
    created_at: Mapped[CreatedAt]


class Annotation(Base):
    """Append-only structured news annotation (Layer 2). References extraction_runs(task='annotation')."""

    __tablename__ = "annotations"
    __table_args__ = (
        UniqueConstraint(
            "extraction_run_id",
            "document_id",
            name="uq_annotations_run_document",
        ),
        CheckConstraint("content_version >= 1", name="content_version_pos"),
        CheckConstraint(f"input_signature {SHA256_CHECK}", name="input_signature_hex"),
        CheckConstraint(f"template_sha {SHA256_CHECK}", name="template_sha_hex"),
        CheckConstraint("status IN ('ok', 'failed', 'discarded')", name="status"),
        CheckConstraint(
            "(ok AND status = 'ok') OR (NOT ok AND status IN ('failed', 'discarded'))",
            name="ok_status",
        ),
        CheckConstraint(
            f"event_type IS NULL OR event_type IN ({ANNOTATION_EVENT_TYPES_SQL})",
            name="event_type",
        ),
        CheckConstraint("surprise IS NULL OR surprise BETWEEN -2 AND 2", name="surprise_range"),
        CheckConstraint(
            "NOT ok OR (event_type IS NOT NULL AND is_new_information IS NOT NULL"
            " AND surprise IS NOT NULL AND summary_en IS NOT NULL)",
            name="ok_fields",
        ),
        CheckConstraint("ok OR error IS NOT NULL", name="failed_error"),
        Index(
            "ix_annotations_successful_cell",
            "document_id",
            "content_version",
            "seat_revision",
            "template_sha",
            "schema_version",
            unique=True,
            postgresql_where=text("ok"),
        ),
    )

    id: Mapped[UUIDPk]
    extraction_run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("extraction_runs.id", ondelete="RESTRICT"), index=True
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="RESTRICT"), index=True
    )
    content_version: Mapped[int] = mapped_column(Integer, server_default=text("1"))
    input_signature: Mapped[str] = mapped_column(SHA256)
    seat_revision: Mapped[str] = mapped_column(Text, index=True)
    template_sha: Mapped[str] = mapped_column(SHA256)
    schema_version: Mapped[str] = mapped_column(Text)
    effort: Mapped[str] = mapped_column(Text)
    requested_model: Mapped[str] = mapped_column(Text)
    resolved_model: Mapped[str] = mapped_column(Text)
    cli_version: Mapped[str] = mapped_column(Text)
    ok: Mapped[bool] = mapped_column(server_default=text("true"))
    status: Mapped[str] = mapped_column(Text, server_default="ok")
    event_type: Mapped[str | None] = mapped_column(Text)
    is_new_information: Mapped[bool | None]
    surprise: Mapped[float | None] = mapped_column(Float)
    summary_en: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    data: Mapped[JsonObj]
    created_at: Mapped[CreatedAt]


class AnnotationEntity(Base):
    """Append-only affected entity entry for a successful news annotation."""

    __tablename__ = "annotation_entities"
    __table_args__ = (
        UniqueConstraint("annotation_id", "ordinal", name="uq_annotation_entities_ordinal"),
        CheckConstraint("ordinal >= 0", name="ordinal_nonneg"),
        CheckConstraint(f"kind IN ({ANNOTATION_ENTITY_KINDS_SQL}, 'bloc', 'macro')", name="kind"),
        CheckConstraint(
            "num_nonnulls(target_id, unresolved_text, canonical_id) >= 1", name="entity_identity"
        ),
        CheckConstraint("direction IN (-1, 0, 1)", name="direction_sign"),
        CheckConstraint("magnitude BETWEEN 0 AND 3", name="magnitude_range"),
        CheckConstraint("sentiment BETWEEN -1 AND 1", name="sentiment_range"),
        CheckConstraint(
            f"expected_horizon IN ({EXPECTED_HORIZONS_SQL}, 'unspecified')",
            name="expected_horizon",
        ),
        CheckConstraint("confidence BETWEEN 0 AND 1", name="confidence_range"),
        CheckConstraint("char_start >= 0 AND char_end > char_start", name="char_offsets"),
        CheckConstraint(f"text_sha256 {SHA256_CHECK}", name="text_sha256_hex"),
    )

    id: Mapped[UUIDPk]
    annotation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("annotations.id", ondelete="RESTRICT"), index=True
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="RESTRICT"), index=True
    )
    extraction_run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("extraction_runs.id", ondelete="RESTRICT"), index=True
    )
    ordinal: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(Text)
    canonical_id: Mapped[str | None] = mapped_column(Text)
    target_id: Mapped[str | None] = mapped_column(
        ForeignKey("targets.id", ondelete="RESTRICT"), index=True
    )
    unresolved_text: Mapped[str | None] = mapped_column(Text)
    direction: Mapped[int] = mapped_column(SmallInteger)
    magnitude: Mapped[float] = mapped_column(Float)
    sentiment: Mapped[float] = mapped_column(Float)
    expected_horizon: Mapped[str] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Float)
    evidence_quote: Mapped[str] = mapped_column(Text)
    char_start: Mapped[int] = mapped_column(Integer)
    char_end: Mapped[int] = mapped_column(Integer)
    text_sha256: Mapped[str | None] = mapped_column(SHA256)
    created_at: Mapped[CreatedAt]


class View(Base):
    """Narrative stance on a subject (not scorable)."""

    __tablename__ = "views"
    __table_args__ = (
        CheckConstraint(
            "char_start IS NULL OR (char_start >= 0 AND char_end >= char_start)",
            name="char_offsets",
        ),
    )

    id: Mapped[UUIDPk]
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    extraction_run_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("extraction_runs.id", ondelete="RESTRICT"), index=True
    )
    person_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("people.id", ondelete="SET NULL"), index=True
    )
    institution_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("institutions.id", ondelete="SET NULL"), index=True
    )
    subject: Mapped[str] = mapped_column(Text)
    target_id: Mapped[str | None] = mapped_column(
        ForeignKey("targets.id", ondelete="SET NULL"), index=True
    )
    stance: Mapped[str | None] = mapped_column(Text)
    rationale: Mapped[str | None] = mapped_column(Text)
    quote: Mapped[str | None] = mapped_column(Text)
    char_start: Mapped[int | None] = mapped_column(Integer)
    char_end: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[CreatedAt]


class Forecast(Base):
    """A scorable call. ``forecast_key`` (mi.core.forecast_key) makes re-extraction idempotent."""

    __tablename__ = "forecasts"
    __table_args__ = (
        CheckConstraint("forecast_key ~ '^fk[0-9]+:[0-9a-f]{64}$'", name="forecast_key_format"),
        CheckConstraint(
            "num_nonnulls(person_id, institution_id, forecaster_text) >= 1", name="forecaster"
        ),
        CheckConstraint("num_nonnulls(target_id, unresolved_target_text) >= 1", name="target"),
        CheckConstraint("direction IS NULL OR direction IN (-1, 0, 1)", name="direction_sign"),
        CheckConstraint("probability IS NULL OR probability BETWEEN 0 AND 1", name="probability"),
        CheckConstraint("conviction IS NULL OR conviction BETWEEN 0 AND 1", name="conviction"),
        CheckConstraint(
            "forecast_type <> 'direction' OR direction IS NOT NULL", name="direction_value"
        ),
        CheckConstraint("forecast_type <> 'level' OR value_level IS NOT NULL", name="level_value"),
        CheckConstraint(
            "forecast_type <> 'range' OR (value_low IS NOT NULL AND value_high IS NOT NULL"
            " AND value_low <= value_high)",
            name="range_value",
        ),
        CheckConstraint(
            "forecast_type <> 'probability' OR probability IS NOT NULL", name="probability_value"
        ),
        CheckConstraint(
            "forecast_type <> 'relative' OR (direction IS NOT NULL"
            " AND num_nonnulls(relative_target_id, relative_unresolved_text) >= 1)",
            name="relative_value",
        ),
        CheckConstraint("horizon_end IS NULL OR horizon_end >= made_at", name="horizon_after_made"),
        CheckConstraint("NOT horizon_explicit OR horizon_end IS NOT NULL", name="explicit_horizon"),
        CheckConstraint("revision_of_id IS NULL OR revision_of_id <> id", name="revision_not_self"),
    )

    id: Mapped[UUIDPk]
    forecast_key: Mapped[str] = mapped_column(Text, unique=True)
    person_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("people.id", ondelete="RESTRICT"), index=True
    )
    institution_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("institutions.id", ondelete="RESTRICT"), index=True
    )
    forecaster_text: Mapped[str | None] = mapped_column(Text)  # unmapped forecaster name
    forecaster_role: Mapped[str | None] = mapped_column(Text)
    target_id: Mapped[str | None] = mapped_column(
        ForeignKey("targets.id", ondelete="RESTRICT"), index=True
    )
    unresolved_target_text: Mapped[str | None] = mapped_column(Text)
    forecast_type: Mapped[ForecastType] = mapped_column(_pg_enum(ForecastType, "forecast_type"))
    direction: Mapped[int | None] = mapped_column(SmallInteger)  # -1 down, 0 flat, +1 up
    value_level: Mapped[float | None] = mapped_column(Float)
    value_low: Mapped[float | None] = mapped_column(Float)
    value_high: Mapped[float | None] = mapped_column(Float)
    probability: Mapped[float | None] = mapped_column(Float)
    value_unit: Mapped[str | None] = mapped_column(Text)
    relative_target_id: Mapped[str | None] = mapped_column(
        ForeignKey("targets.id", ondelete="RESTRICT"), index=True
    )
    relative_unresolved_text: Mapped[str | None] = mapped_column(Text)
    made_at: Mapped[datetime] = mapped_column(index=True)
    horizon_end: Mapped[datetime | None] = mapped_column(index=True)
    horizon_explicit: Mapped[bool] = mapped_column(server_default=text("false"))
    condition_text: Mapped[str | None] = mapped_column(Text)
    condition_deadline: Mapped[datetime | None]
    conviction: Mapped[float | None] = mapped_column(Float)
    retrospective: Mapped[bool] = mapped_column(server_default=text("false"))
    revision_of_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("forecasts.id", ondelete="SET NULL"), index=True
    )
    superseded_by_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("forecasts.id", ondelete="SET NULL"), index=True
    )
    superseded_at: Mapped[datetime | None]
    extraction_run_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("extraction_runs.id", ondelete="RESTRICT"), index=True
    )
    meta: Mapped[JsonObj]
    created_at: Mapped[CreatedAt]
    updated_at: Mapped[UpdatedAt]


class ForecastSighting(Base):
    """Where a forecast was seen: verbatim quote with char offsets into the parsed text."""

    __tablename__ = "forecast_sightings"
    __table_args__ = (
        UniqueConstraint(
            "forecast_id",
            "document_id",
            "char_start",
            "char_end",
            name="uq_forecast_sightings_location",
        ),
        CheckConstraint("char_start >= 0 AND char_end >= char_start", name="char_offsets"),
        CheckConstraint(f"text_sha256 {SHA256_CHECK}", name="text_sha256_hex"),
    )

    id: Mapped[UUIDPk]
    forecast_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("forecasts.id", ondelete="CASCADE"), index=True
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    extraction_run_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("extraction_runs.id", ondelete="RESTRICT"), index=True
    )
    sighting_tier: Mapped[SightingTier] = mapped_column(_pg_enum(SightingTier, "sighting_tier"))
    quote: Mapped[str] = mapped_column(Text)
    char_start: Mapped[int] = mapped_column(Integer)
    char_end: Mapped[int] = mapped_column(Integer)
    text_sha256: Mapped[str | None] = mapped_column(SHA256)  # parsed-text hash for the offsets
    retrospective: Mapped[bool] = mapped_column(server_default=text("false"))
    created_at: Mapped[CreatedAt]


# --- market and macro data, resolution, scores ----------------------------------------------


class Price(Base):
    """Bitemporal price point with optional Q3b measurement provenance."""

    __tablename__ = "prices"
    __table_args__ = (
        CheckConstraint(
            "valid_until IS NULL OR valid_until > as_of", name="valid_until_after_as_of"
        ),
        CheckConstraint(
            "adjustment_factor IS NULL OR adjustment_factor > 0",
            name="positive_adjustment_factor",
        ),
    )

    vendor: Mapped[str] = mapped_column(Text, primary_key=True)
    symbol: Mapped[str] = mapped_column(Text, primary_key=True)
    field: Mapped[str] = mapped_column(Text, primary_key=True)  # close, adj_close, total_return
    as_of: Mapped[datetime] = mapped_column(primary_key=True)
    known_at: Mapped[datetime] = mapped_column(primary_key=True, server_default=text("now()"))
    value: Mapped[float] = mapped_column(Float)
    currency: Mapped[str | None] = mapped_column(Text)
    vintage_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("price_vintages.id", ondelete="RESTRICT"),
        primary_key=True,
        default=LEGACY_PRICE_VINTAGE_ID,
        server_default=text("'00000000-0000-0000-0000-000000000001'::uuid"),
        index=True,
    )
    basis: Mapped[str | None] = mapped_column(Text)
    session: Mapped[str | None] = mapped_column(Text)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    valid_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    unit: Mapped[str | None] = mapped_column(Text)
    adjustment_factor: Mapped[float | None] = mapped_column(Float)


class PriceVintage(Base):
    """Immutable source and adjustment manifest for one observed price dataset."""

    __tablename__ = "price_vintages"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    source: Mapped[str] = mapped_column(Text)
    cutoff: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    manifest: Mapped[dict] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))
    created_at: Mapped[CreatedAt]


class ReactionContract(Base):
    """Immutable policy and calendar contents, including suspension overlays."""

    __tablename__ = "reaction_contracts"
    policy_version: Mapped[str] = mapped_column(Text, primary_key=True)
    calendar_version: Mapped[str] = mapped_column(Text, primary_key=True)
    manifest: Mapped[dict] = mapped_column(JSONB)


RETURN_DIMENSIONS = (
    "asset",
    "anchor",
    "horizon",
    "policy_version",
    "calendar_version",
    "vintage_id",
)


class ReactionReturn(Base):
    """One document-independent window; evaluations mature without changing its identity."""

    __tablename__ = "reaction_returns"
    __table_args__ = (
        UniqueConstraint(*RETURN_DIMENSIONS, name="uq_reaction_returns_window"),
        UniqueConstraint("id", *RETURN_DIMENSIONS, name="uq_reaction_returns_join"),
        ForeignKeyConstraint(
            ["policy_version", "calendar_version"],
            ["reaction_contracts.policy_version", "reaction_contracts.calendar_version"],
            ondelete="RESTRICT",
        ),
        CheckConstraint("horizon IN (1, 3, 5, 10, 20, 60)", name="horizon"),
    )
    id: Mapped[UUIDPk]
    asset: Mapped[str] = mapped_column(Text)
    anchor: Mapped[datetime]
    horizon: Mapped[int] = mapped_column(SmallInteger)
    policy_version: Mapped[str] = mapped_column(Text)
    calendar_version: Mapped[str] = mapped_column(Text)
    vintage_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("price_vintages.id", ondelete="RESTRICT")
    )
    inputs: Mapped[dict] = mapped_column(JSONB)


class ReactionEvaluation(Base):
    """Append-only observations of maturity and independent missingness at explicit times."""

    __tablename__ = "reaction_evaluations"
    __table_args__ = (
        CheckConstraint("unit IN ('fraction', 'bp')", name="unit"),
        *(
            CheckConstraint(
                f"({field} IS NULL) = ({field}_reason IS NOT NULL) AND "
                f"({field} IS NULL OR ({field} > '-Infinity'::float8 AND "
                f"{field} < 'Infinity'::float8))",
                name=f"{field}_reason",
            )
            for field in ("raw", "excess", "scaled")
        ),
    )
    return_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("reaction_returns.id", ondelete="RESTRICT"), primary_key=True
    )
    evaluated_at: Mapped[datetime] = mapped_column(primary_key=True)
    unit: Mapped[str] = mapped_column(Text)
    matured: Mapped[bool | None]
    raw: Mapped[float | None] = mapped_column(Float)
    excess: Mapped[float | None] = mapped_column(Float)
    scaled: Mapped[float | None] = mapped_column(Float)
    sigma: Mapped[float | None] = mapped_column(Float)
    raw_reason: Mapped[str | None] = mapped_column(Text)
    excess_reason: Mapped[str | None] = mapped_column(Text)
    scaled_reason: Mapped[str | None] = mapped_column(Text)
    final: Mapped[bool]


class ReactionLabel(Base):
    """Immutable document revision join retaining every return-key dimension."""

    __tablename__ = "reaction_labels"
    __table_args__ = (
        ForeignKeyConstraint(
            ["return_id", *RETURN_DIMENSIONS],
            [f"reaction_returns.{column}" for column in ("id", *RETURN_DIMENSIONS)],
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["policy_version", "calendar_version"],
            ["reaction_contracts.policy_version", "reaction_contracts.calendar_version"],
            ondelete="RESTRICT",
        ),
        CheckConstraint("document_revision >= 1", name="revision"),
        CheckConstraint("horizon IN (1, 3, 5, 10, 20, 60)", name="horizon"),
        CheckConstraint(
            "(return_id IS NOT NULL AND anchor IS NOT NULL AND anchor_reason IS NULL) OR "
            "(return_id IS NULL AND anchor IS NULL AND anchor_reason = 'calendar_out_of_range')",
            name="anchor_identity",
        ),
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="RESTRICT"), primary_key=True
    )
    document_revision: Mapped[int] = mapped_column(Integer, primary_key=True)
    prospective: Mapped[bool] = mapped_column(primary_key=True)
    asset: Mapped[str] = mapped_column(Text, primary_key=True)
    horizon: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    policy_version: Mapped[str] = mapped_column(Text, primary_key=True)
    calendar_version: Mapped[str] = mapped_column(Text, primary_key=True)
    vintage_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("price_vintages.id", ondelete="RESTRICT"), primary_key=True
    )
    anchor: Mapped[datetime | None]
    return_id: Mapped[uuid.UUID | None]
    anchor_reason: Mapped[str | None] = mapped_column(Text)
    inputs: Mapped[dict] = mapped_column(JSONB)


class MacroVintage(Base):
    """A macro release value for ``period`` as published in the ``vintage_date`` vintage."""

    __tablename__ = "macro_vintages"

    vendor: Mapped[str] = mapped_column(Text, primary_key=True)
    series: Mapped[str] = mapped_column(Text, primary_key=True)
    period: Mapped[date] = mapped_column(primary_key=True)
    vintage_date: Mapped[date] = mapped_column(primary_key=True)
    value: Mapped[float | None] = mapped_column(Float)
    unit: Mapped[str | None] = mapped_column(Text)
    known_at: Mapped[datetime] = mapped_column(server_default=text("now()"))


class Resolution(Base):
    __tablename__ = "resolutions"
    __table_args__ = (
        CheckConstraint(
            "num_nonnulls(horizon_mult, soft_horizon_months) = 1", name="one_horizon_kind"
        ),
        CheckConstraint("horizon_mult IS NULL OR horizon_mult > 0", name="horizon_mult_pos"),
        CheckConstraint(
            "soft_horizon_months IS NULL OR soft_horizon_months > 0", name="soft_months_pos"
        ),
    )

    id: Mapped[UUIDPk]
    forecast_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("forecasts.id", ondelete="CASCADE"), index=True
    )
    horizon_mult: Mapped[float | None] = mapped_column(Float)  # 1x, 2x, 3x stated horizon
    soft_horizon_months: Mapped[int | None] = mapped_column(SmallInteger)  # horizonless: 3/6/12
    evaluated_at: Mapped[datetime | None]
    input_snapshot: Mapped[dict[str, Any]] = mapped_column(JSONB)  # series id, vintage, times
    outcome: Mapped[str] = mapped_column(Text)
    outcome_value: Mapped[float | None] = mapped_column(Float)
    policy_version: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[CreatedAt]


class Score(Base):
    __tablename__ = "scores"
    __table_args__ = (
        UniqueConstraint(
            "forecast_id",
            "resolution_id",
            "metric",
            "policy_version",
            postgresql_nulls_not_distinct=True,
        ),
    )

    id: Mapped[UUIDPk]
    forecast_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("forecasts.id", ondelete="CASCADE"), index=True
    )
    resolution_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("resolutions.id", ondelete="CASCADE"), index=True
    )
    metric: Mapped[str] = mapped_column(Text)
    value: Mapped[float | None] = mapped_column(Float)
    policy_version: Mapped[str] = mapped_column(Text)
    details: Mapped[JsonObj]
    created_at: Mapped[CreatedAt]


class LeaderboardCell(Base):
    """Materialized scoring-library output, separated by metric and policy.

    A build replaces cells for one policy atomically. JSON retains the library's complete
    statistics (including unavailable intervals as null) without duplicating its contract.
    """

    __tablename__ = "leaderboard_cells"
    __table_args__ = (
        UniqueConstraint(
            "policy_version",
            "metric",
            "dimension",
            "cell_key",
            "stratum",
            name="uq_leaderboard_cell",
        ),
    )

    id: Mapped[UUIDPk]
    policy_version: Mapped[str] = mapped_column(Text, index=True)
    metric: Mapped[str] = mapped_column(Text)
    dimension: Mapped[str] = mapped_column(Text)
    cell_key: Mapped[str] = mapped_column(Text)
    stratum: Mapped[str] = mapped_column(Text)
    as_of: Mapped[datetime]
    data: Mapped[JsonObj]
    created_at: Mapped[CreatedAt]


# --- events and jobs --------------------------------------------------------------------------


class Event(Base):
    """Append-only event log. UPDATE/DELETE raise."""

    __tablename__ = "events"
    __table_args__ = (
        Index("ix_events_entity", "entity_type", "entity_id"),
        Index("ix_events_kind_occurred_at", "kind", "occurred_at"),
    )

    id: Mapped[UUIDPk]
    occurred_at: Mapped[datetime] = mapped_column(server_default=text("now()"))
    kind: Mapped[str] = mapped_column(Text)
    entity_type: Mapped[str | None] = mapped_column(Text)
    entity_id: Mapped[str | None] = mapped_column(Text)
    actor: Mapped[str | None] = mapped_column(Text)
    payload: Mapped[JsonObj]


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (
        CheckConstraint("attempts >= 0", name="attempts_nonneg"),
        CheckConstraint("max_attempts >= 1", name="max_attempts_pos"),
        CheckConstraint(
            "(state = 'leased') = (lease_token IS NOT NULL AND lease_until IS NOT NULL)",
            name="lease_fields",
        ),
        Index(
            "ix_jobs_queued",
            "kind",
            text("priority DESC"),
            "run_after",
            postgresql_where=text("state = 'queued'"),
        ),
        Index("ix_jobs_leased", "lease_until", postgresql_where=text("state = 'leased'")),
        Index("ix_jobs_state_kind", "state", "kind"),
    )

    id: Mapped[UUIDPk]
    kind: Mapped[str] = mapped_column(Text)
    payload: Mapped[JsonObj]
    idempotency_key: Mapped[str] = mapped_column(Text, unique=True)
    state: Mapped[JobState] = mapped_column(
        _pg_enum(JobState, "job_state"), server_default=JobState.QUEUED.value
    )
    priority: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    run_after: Mapped[datetime] = mapped_column(server_default=text("now()"))
    window_deferred_until: Mapped[datetime | None]
    lease_until: Mapped[datetime | None]
    lease_token: Mapped[uuid.UUID | None]
    leased_by: Mapped[str | None] = mapped_column(Text)
    attempts: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    max_attempts: Mapped[int] = mapped_column(Integer, server_default=text("5"))
    last_error: Mapped[str | None] = mapped_column(Text)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[CreatedAt]
    updated_at: Mapped[UpdatedAt]
    finished_at: Mapped[datetime | None]


class JobAttempt(Base):
    __tablename__ = "job_attempts"
    __table_args__ = (
        UniqueConstraint("job_id", "attempt_no"),
        CheckConstraint("attempt_no >= 1", name="attempt_no_pos"),
    )

    id: Mapped[UUIDPk]
    job_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    attempt_no: Mapped[int] = mapped_column(Integer)
    worker_id: Mapped[str] = mapped_column(Text)
    lease_token: Mapped[uuid.UUID] = mapped_column(unique=True)
    started_at: Mapped[datetime] = mapped_column(server_default=text("now()"))
    lease_until: Mapped[datetime]
    finished_at: Mapped[datetime | None]
    outcome: Mapped[AttemptOutcome] = mapped_column(
        _pg_enum(AttemptOutcome, "job_attempt_outcome"),
        server_default=AttemptOutcome.RUNNING.value,
    )
    error: Mapped[str | None] = mapped_column(Text)


# --- owner preferences (owner_id on each) ----------------------------------------------------


class WatchlistItem(Base):
    __tablename__ = "watchlist"
    __table_args__ = (UniqueConstraint("owner_id", "kind", "value"),)

    id: Mapped[UUIDPk]
    owner_id: Mapped[str] = mapped_column(Text, index=True)
    kind: Mapped[str] = mapped_column(Text)  # region, country, asset, sector, target, theme
    value: Mapped[str] = mapped_column(Text)
    target_id: Mapped[str | None] = mapped_column(
        ForeignKey("targets.id", ondelete="SET NULL"), index=True
    )
    weight: Mapped[float] = mapped_column(Float, server_default=text("1"))
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[CreatedAt]
    updated_at: Mapped[UpdatedAt]


class Thesis(Base):
    __tablename__ = "theses"
    __table_args__ = (
        CheckConstraint("status IN ('active', 'closed', 'invalidated')", name="status"),
    )

    id: Mapped[UUIDPk]
    owner_id: Mapped[str] = mapped_column(Text, index=True)
    title: Mapped[str] = mapped_column(Text)
    body: Mapped[str | None] = mapped_column(Text)
    forecast_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("forecasts.id", ondelete="SET NULL"), index=True
    )
    status: Mapped[str] = mapped_column(Text, server_default="active")
    invalidation_condition: Mapped[str | None] = mapped_column(Text)
    opened_at: Mapped[datetime] = mapped_column(server_default=text("now()"))
    closed_at: Mapped[datetime | None]
    created_at: Mapped[CreatedAt]
    updated_at: Mapped[UpdatedAt]


class MyPick(Base):
    """The owner's flagged forecasters/sources ("my picks" tested against the field)."""

    __tablename__ = "my_picks"
    __table_args__ = (
        UniqueConstraint(
            "owner_id",
            "person_id",
            "institution_id",
            "source_id",
            postgresql_nulls_not_distinct=True,
        ),
        CheckConstraint("num_nonnulls(person_id, institution_id, source_id) = 1", name="one_pick"),
    )

    id: Mapped[UUIDPk]
    owner_id: Mapped[str] = mapped_column(Text, index=True)
    person_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("people.id", ondelete="CASCADE"), index=True
    )
    institution_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("institutions.id", ondelete="CASCADE"), index=True
    )
    source_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("sources.id", ondelete="CASCADE"), index=True
    )
    notes: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[CreatedAt]


class BriefLog(Base):
    """Every brief with the ids it cited (enables delta briefs)."""

    __tablename__ = "brief_log"
    __table_args__ = (Index("ix_brief_log_owner_topic", "owner_id", "topic", "created_at"),)

    id: Mapped[UUIDPk]
    owner_id: Mapped[str] = mapped_column(Text)
    topic: Mapped[str] = mapped_column(Text)
    mode: Mapped[str | None] = mapped_column(Text)  # on_demand, watchlist, delta
    query: Mapped[JsonObj]
    cited_ids: Mapped[list[Any]] = mapped_column(JSONB, server_default=text("'[]'::jsonb"))
    provenance: Mapped[JsonObj]
    output: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[CreatedAt]


# --- paid LLM calls and the USD cost ledger (Q9b) --------------------------------------------

USD = Numeric(14, 6)
LLM_LEDGER_ENTRIES = ("reserve", "settle", "release", "block", "unblock")
LLM_BATCH_JOB_STATES = (
    "prepared",
    "submitted",
    "ended",
    "ingested",
    "failed",
    "cancelled",
    "expired",
)
LLM_BATCH_REQUEST_STATES = ("pending", "succeeded", "errored", "expired", "canceled", "ingested")


def _in(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{v}'" for v in values)


class LLMCall(Base):
    """Metadata of one provider invocation (API or CLI, synchronous). Append-only.

    The full request/response/reasoning bodies live in the call log under
    ``<MI_DATA_ROOT>/llm_calls/YYYY/MM/DD/`` (``body_path``); see docs/llm-call-log.md.
    """

    __tablename__ = "llm_calls"

    id: Mapped[UUIDPk]
    request_id: Mapped[str] = mapped_column(Text, index=True)  # MI logical request (all attempts)
    attempt: Mapped[int] = mapped_column(Integer)
    task: Mapped[str] = mapped_column(Text)
    seat: Mapped[str | None] = mapped_column(Text, index=True)
    run_id: Mapped[str | None] = mapped_column(Text)
    provider: Mapped[str] = mapped_column(Text)
    mode: Mapped[str] = mapped_column(Text)  # cli, api
    delivery: Mapped[str] = mapped_column(Text)  # sync, batch (provider Batch APIs, Q9d)
    requested_model: Mapped[str] = mapped_column(Text)
    resolved_model: Mapped[str | None] = mapped_column(Text)
    provider_request_id: Mapped[str | None] = mapped_column(Text)
    provider_batch_id: Mapped[str | None] = mapped_column(Text, index=True)  # batch delivery
    effort: Mapped[str | None] = mapped_column(Text)
    reasoning_settings: Mapped[JsonObj]
    prompt_sha: Mapped[str | None] = mapped_column(Text)
    schema_version: Mapped[str | None] = mapped_column(Text)
    document_refs: Mapped[list[Any]] = mapped_column(JSONB, server_default=text("'[]'::jsonb"))
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    cache_read_tokens: Mapped[int | None] = mapped_column(Integer)
    cache_write_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    reasoning_tokens: Mapped[int | None] = mapped_column(Integer)
    usd: Mapped[Any | None] = mapped_column(USD)
    price_version: Mapped[str | None] = mapped_column(Text)
    latency_ms: Mapped[int | None] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(Text)  # OK, INVALID, ERROR, QUOTA, AUTH_EXPIRED, ...
    validation_errors: Mapped[list[Any]] = mapped_column(JSONB, server_default=text("'[]'::jsonb"))
    error: Mapped[str | None] = mapped_column(Text)
    body_path: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[CreatedAt]


class LLMCostLedger(Base):
    """Append-only USD ledger: reserve before a call, settle (or release) after it.

    Spend of an account in a month = settled USD + USD of reservations not yet settled or
    released. ``block`` stops an account for its month after a billing/insufficient-quota error.
    """

    __tablename__ = "llm_cost_ledger"
    __table_args__ = (
        CheckConstraint(f"entry IN ({_in(LLM_LEDGER_ENTRIES)})", name="entry"),
        CheckConstraint("delivery IN ('sync', 'batch')", name="delivery"),
        CheckConstraint("usd >= 0", name="usd_nonnegative"),
        CheckConstraint("period_month ~ '^[0-9]{4}-[0-9]{2}$'", name="period_month_format"),
        CheckConstraint(
            "(entry IN ('settle', 'release')) = (reservation_id IS NOT NULL)",
            name="reservation_link",
        ),
        Index(
            "ix_llm_cost_ledger_one_close_per_reservation",
            "reservation_id",
            unique=True,
            postgresql_where=text("entry IN ('settle', 'release')"),
        ),
        Index("ix_llm_cost_ledger_account_period", "account", "period_month"),
        Index("ix_llm_cost_ledger_seat_week", "seat", "period_week"),
    )

    id: Mapped[UUIDPk]
    entry: Mapped[str] = mapped_column(Text)
    reservation_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("llm_cost_ledger.id", ondelete="RESTRICT")
    )
    account: Mapped[str] = mapped_column(Text)  # budget account: openai, anthropic, deepseek
    provider: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(Text)
    seat: Mapped[str | None] = mapped_column(Text)
    run_id: Mapped[str | None] = mapped_column(Text)
    # MI logical request of the reserved call (all repair attempts share it).
    request_id: Mapped[str | None] = mapped_column(Text, index=True)
    delivery: Mapped[str] = mapped_column(Text, server_default=text("'sync'"))
    call_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    # Reserve rows: [{"id", "content_version", "text_sha256"}] of the documents the call is
    # for, written before it is dispatched (weekly doc caps and selection holds use them).
    document_refs: Mapped[list[Any]] = mapped_column(JSONB, server_default=text("'[]'::jsonb"))
    # Batch delivery (Q9d): the request a reservation is for, and the provider batch a billing
    # stop was reported by (one stop per identified batch event).
    batch_request_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), index=True)
    provider_batch_id: Mapped[str | None] = mapped_column(Text)
    provider_request_id: Mapped[str | None] = mapped_column(Text)
    input_tokens: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    cache_read_tokens: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    cache_write_tokens: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    output_tokens: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    reasoning_tokens: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    usd: Mapped[Any] = mapped_column(USD, server_default=text("0"))
    price_version: Mapped[str | None] = mapped_column(Text)
    period_month: Mapped[str] = mapped_column(Text)  # YYYY-MM (UTC)
    period_week: Mapped[str] = mapped_column(Text)  # ISO week YYYY-Www (UTC)
    # Earliest periods a settlement can belong to (its reservation's), when it was observed in a
    # later month/ISO week: it counts in every period of that span.
    possible_month_from: Mapped[str | None] = mapped_column(Text)
    possible_week_from: Mapped[str | None] = mapped_column(Text)
    reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[CreatedAt]


class LLMBatchJob(Base):
    """One provider Batch API job (OpenAI Batch or Anthropic Message Batches), Q9d.

    ``request_lines_path`` is the guarded relative path of the exact request lines that were
    (or will be) sent and ``request_lines_sha256`` their digest; ``provider_status`` holds the
    last provider batch object (``provider``) and MI's own job state (``mi``)."""

    __tablename__ = "llm_batch_jobs"
    __table_args__ = (
        CheckConstraint(f"status IN ({_in(LLM_BATCH_JOB_STATES)})", name="status"),
        CheckConstraint(f"request_lines_sha256 {SHA256_CHECK}", name="request_lines_sha256_hex"),
    )

    id: Mapped[UUIDPk]
    provider: Mapped[str] = mapped_column(Text)
    account: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(Text)
    seat: Mapped[str | None] = mapped_column(Text, index=True)
    task: Mapped[str] = mapped_column(Text)
    prompt_sha: Mapped[str | None] = mapped_column(Text)  # template identity, e.g. annotation v1
    schema_version: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, server_default=text("'prepared'"), index=True)
    provider_batch_id: Mapped[str | None] = mapped_column(Text, unique=True)
    input_file_id: Mapped[str | None] = mapped_column(Text)
    output_file_id: Mapped[str | None] = mapped_column(Text)
    error_file_id: Mapped[str | None] = mapped_column(Text)
    request_lines_path: Mapped[str] = mapped_column(Text)
    request_lines_sha256: Mapped[str] = mapped_column(SHA256)
    request_count: Mapped[int] = mapped_column(Integer)
    reserved_usd: Mapped[Any] = mapped_column(USD, server_default=text("0"))
    provider_status: Mapped[JsonObj]
    error: Mapped[str | None] = mapped_column(Text)
    submitted_at: Mapped[datetime | None]
    last_polled_at: Mapped[datetime | None]
    ended_at: Mapped[datetime | None]
    ingested_at: Mapped[datetime | None]
    created_at: Mapped[CreatedAt]
    updated_at: Mapped[UpdatedAt]


class LLMBatchRequest(Base):
    """One request line of a batch job; ingested at most once (Q9d)."""

    __tablename__ = "llm_batch_requests"
    __table_args__ = (
        CheckConstraint(f"status IN ({_in(LLM_BATCH_REQUEST_STATES)})", name="status"),
        UniqueConstraint("job_id", "custom_id"),
    )

    id: Mapped[UUIDPk]
    job_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("llm_batch_jobs.id", ondelete="RESTRICT"), index=True
    )
    custom_id: Mapped[str] = mapped_column(Text)
    document_ids: Mapped[list[uuid.UUID]] = mapped_column(
        ARRAY(UUID(as_uuid=True)), server_default=text("'{}'::uuid[]")
    )
    reservation_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("llm_cost_ledger.id", ondelete="RESTRICT")
    )
    status: Mapped[str] = mapped_column(Text, server_default=text("'pending'"))
    call_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    usd: Mapped[Any | None] = mapped_column(USD)
    error: Mapped[str | None] = mapped_column(Text)
    ingested_at: Mapped[datetime | None]
    created_at: Mapped[CreatedAt]
    updated_at: Mapped[UpdatedAt]


# Annotation triage (Q11a): worth-annotating decision classes, also the training labels of a
# future student triage model.
ANNOTATION_DOC_CLASSES = (
    "news",
    "analysis",
    "forecast_or_house_view",
    "data_release",
    "filing",
    "boilerplate",
    "stub",
    "other",
)


class AnnotationTriage(Base):
    """One append-only worth-annotating decision for a document revision (Q11a).

    ``stage = 'prefilter'``: the deterministic zero-information pre-filter (empty or very short
    text); no model call, no seat. ``stage = 'llm'``: a triage seat's decision, with its
    ``extraction_runs(task='annotation_triage')`` row (the raw batch reply) and the paid call
    ids in ``provenance`` (usage and USD live in the call log and the cost ledger). Every
    decision is kept, skips included; nothing is deleted or updated.
    """

    __tablename__ = "annotation_triage"
    __table_args__ = (
        CheckConstraint("stage IN ('prefilter', 'llm')", name="stage"),
        CheckConstraint("status IN ('ok', 'failed', 'discarded')", name="status"),
        CheckConstraint("content_version >= 1", name="content_version_pos"),
        CheckConstraint(f"template_sha {SHA256_CHECK}", name="template_sha_hex"),
        CheckConstraint(f"input_signature {SHA256_CHECK}", name="input_signature_hex"),
        CheckConstraint(
            f"doc_class IS NULL OR doc_class IN ({_in(ANNOTATION_DOC_CLASSES)})",
            name="doc_class",
        ),
        CheckConstraint(
            "confidence IS NULL OR confidence BETWEEN 0 AND 1", name="confidence_range"
        ),
        CheckConstraint(
            "status <> 'ok' OR (worth_annotating IS NOT NULL AND doc_class IS NOT NULL"
            " AND reason IS NOT NULL)",
            name="ok_fields",
        ),
        CheckConstraint("status = 'ok' OR error IS NOT NULL", name="failed_error"),
        CheckConstraint(
            "stage = 'prefilter' OR (seat IS NOT NULL AND seat_revision IS NOT NULL"
            " AND extraction_run_id IS NOT NULL)",
            name="llm_identity",
        ),
        Index(
            "ix_annotation_triage_decision",
            "document_id",
            "content_version",
            "stage",
            "template_sha",
            text("coalesce(seat_revision, '')"),
            unique=True,
            postgresql_where=text("status = 'ok'"),
        ),
    )

    id: Mapped[UUIDPk]
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="RESTRICT"), index=True
    )
    content_version: Mapped[int] = mapped_column(Integer)
    text_sha256: Mapped[str | None] = mapped_column(SHA256)
    stage: Mapped[str] = mapped_column(Text)
    seat: Mapped[str | None] = mapped_column(Text, index=True)
    seat_revision: Mapped[str | None] = mapped_column(Text)
    prompt_version: Mapped[str] = mapped_column(Text)
    template_sha: Mapped[str] = mapped_column(SHA256)
    schema_version: Mapped[str] = mapped_column(Text)
    input_signature: Mapped[str] = mapped_column(SHA256)
    status: Mapped[str] = mapped_column(Text)
    worth_annotating: Mapped[bool | None]
    doc_class: Mapped[str | None] = mapped_column(Text)
    reason: Mapped[str | None] = mapped_column(Text)
    confidence: Mapped[float | None] = mapped_column(Float)
    # Deterministic features of the input (length, boilerplate keyword hits): stored with the
    # decision, never a silent skip.
    features: Mapped[JsonObj]
    raw_output: Mapped[Any | None] = mapped_column(JSONB)
    error: Mapped[str | None] = mapped_column(Text)
    extraction_run_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("extraction_runs.id", ondelete="RESTRICT"), index=True
    )
    provenance: Mapped[JsonObj]
    created_at: Mapped[CreatedAt]


APPEND_ONLY_TABLES = (
    "reaction_contracts",
    "reaction_returns",
    "reaction_evaluations",
    "reaction_labels",
    "prices",
    "price_vintages",
    "extraction_runs",
    "extraction_results",
    "disclosure_scores",
    "annotations",
    "annotation_entities",
    "events",
    "llm_calls",
    "llm_cost_ledger",
    "annotation_triage",
)


class CollectorPollSlot(Base):
    """Atomic low-rate daytime polling shared by every invocation."""

    __tablename__ = "collector_poll_slots"
    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("sources.id", ondelete="CASCADE"), primary_key=True
    )
    last_started_at: Mapped[datetime]
