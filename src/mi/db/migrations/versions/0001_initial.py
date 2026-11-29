"""Initial schema: every Phase 0 table (docs/02) and the docs/03 "cheap now" items.

Also creates the pgvector extension (unless already installed), ``mi_uuid7()`` (UUIDv7 SQL default; Postgres < 18 has
no built-in) and append-only triggers on ``extraction_runs`` and ``events``.

Revision ID: 0001
Revises:
Create Date: 2026-10-28
"""

from collections.abc import Sequence

import pgvector.sqlalchemy
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# UUIDv7 (RFC 9562) like Postgres 18's uuidv7(): 48-bit unix ms timestamp, then a 12-bit
# sub-millisecond fraction in rand_a (keeps ids time-ordered within a millisecond), then
# the random tail of a v4 uuid (variant bits 10 already set).
MI_UUID7 = """
CREATE FUNCTION mi_uuid7() RETURNS uuid
LANGUAGE plpgsql VOLATILE PARALLEL SAFE AS $$
DECLARE
  ts numeric := extract(epoch FROM clock_timestamp()) * 1000;
  ms bigint := floor(ts)::bigint;
  sub integer := floor((ts - floor(ts)) * 4096)::integer;
  b bytea := uuid_send(gen_random_uuid());
BEGIN
  b := overlay(b PLACING substring(int8send(ms) FROM 3) FROM 1 FOR 6);
  b := set_byte(b, 6, 112 | (sub >> 8));
  b := set_byte(b, 7, sub & 255);
  RETURN encode(b, 'hex')::uuid;
END
$$
"""

FORBID_MUTATION = """
CREATE FUNCTION mi_forbid_mutation() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  RAISE EXCEPTION '% is append-only: % is not allowed', TG_TABLE_NAME, TG_OP
    USING ERRCODE = 'restrict_violation';
END
$$
"""

# pgvector may be provisioned outside this migration (shared by other schemas). The
# migration marks the extension only when it created it, and downgrade drops only a marked
# extension that nothing else depends on.
VECTOR_OWNER_MARK = "mi:0001 created vector"
CREATE_VECTOR = f"""
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') THEN
    CREATE EXTENSION IF NOT EXISTS vector;
    COMMENT ON EXTENSION vector IS '{VECTOR_OWNER_MARK}';
  END IF;
END
$$
"""
DROP_VECTOR = f"""
DO $$
BEGIN
  IF EXISTS (
    SELECT 1 FROM pg_extension
    WHERE extname = 'vector' AND obj_description(oid, 'pg_extension') = '{VECTOR_OWNER_MARK}'
  ) THEN
    BEGIN
      DROP EXTENSION vector;
    EXCEPTION WHEN dependent_objects_still_exist THEN
      RAISE NOTICE 'keeping extension vector: other objects use it';
    END;
  END IF;
END
$$
"""

APPEND_ONLY_TABLES = ("extraction_runs", "events")
ENUM_TYPES = (
    "job_state",
    "job_attempt_outcome",
    "license_class",
    "published_at_confidence",
    "forecast_type",
    "sighting_tier",
)


def upgrade() -> None:
    op.execute(CREATE_VECTOR)
    op.execute(MI_UUID7)
    op.execute(FORBID_MUTATION)
    op.create_table(
        "blobs",
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("uri", sa.Text(), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("mime", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("sha256 ~ '^[0-9a-f]{64}$'", name=op.f("ck_blobs_sha256_hex")),
        sa.CheckConstraint("size_bytes >= 0", name=op.f("ck_blobs_size_nonneg")),
        sa.PrimaryKeyConstraint("sha256", name=op.f("pk_blobs")),
    )
    op.create_table(
        "brief_log",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("topic", sa.Text(), nullable=False),
        sa.Column("mode", sa.Text(), nullable=True),
        sa.Column(
            "query",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "cited_ids",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "provenance",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("output", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_brief_log")),
    )
    op.create_index(
        "ix_brief_log_owner_topic", "brief_log", ["owner_id", "topic", "created_at"], unique=False
    )
    op.create_table(
        "events",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("entity_type", sa.Text(), nullable=True),
        sa.Column("entity_id", sa.Text(), nullable=True),
        sa.Column("actor", sa.Text(), nullable=True),
        sa.Column(
            "payload",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_events")),
    )
    op.create_index("ix_events_entity", "events", ["entity_type", "entity_id"], unique=False)
    op.create_index("ix_events_kind_occurred_at", "events", ["kind", "occurred_at"], unique=False)
    op.create_table(
        "institutions",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("slug", sa.Text(), nullable=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=True),
        sa.Column("country", sa.Text(), nullable=True),
        sa.Column("url", sa.Text(), nullable=True),
        sa.Column(
            "aliases",
            postgresql.ARRAY(sa.Text()),
            server_default=sa.text("'{}'::text[]"),
            nullable=False,
        ),
        sa.Column(
            "external_ids",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_institutions")),
        sa.UniqueConstraint("slug", name=op.f("uq_institutions_slug")),
    )
    op.create_index(op.f("ix_institutions_name"), "institutions", ["name"], unique=False)
    op.create_table(
        "jobs",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column(
            "payload",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        sa.Column(
            "state",
            sa.Enum("queued", "leased", "done", "failed", "blocked", name="job_state"),
            server_default="queued",
            nullable=False,
        ),
        sa.Column("priority", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column(
            "run_after", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.Column("lease_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("lease_token", sa.UUID(), nullable=True),
        sa.Column("leased_by", sa.Text(), nullable=True),
        sa.Column("attempts", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("max_attempts", sa.Integer(), server_default=sa.text("5"), nullable=False),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("result", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "(state = 'leased') = (lease_token IS NOT NULL AND lease_until IS NOT NULL)",
            name=op.f("ck_jobs_lease_fields"),
        ),
        sa.CheckConstraint("attempts >= 0", name=op.f("ck_jobs_attempts_nonneg")),
        sa.CheckConstraint("max_attempts >= 1", name=op.f("ck_jobs_max_attempts_pos")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_jobs")),
        sa.UniqueConstraint("idempotency_key", name=op.f("uq_jobs_idempotency_key")),
    )
    op.create_index(
        "ix_jobs_leased",
        "jobs",
        ["lease_until"],
        unique=False,
        postgresql_where=sa.text("state = 'leased'"),
    )
    op.create_index(
        "ix_jobs_queued",
        "jobs",
        ["kind", sa.literal_column("priority DESC"), "run_after"],
        unique=False,
        postgresql_where=sa.text("state = 'queued'"),
    )
    op.create_index("ix_jobs_state_kind", "jobs", ["state", "kind"], unique=False)
    op.create_table(
        "macro_vintages",
        sa.Column("vendor", sa.Text(), nullable=False),
        sa.Column("series", sa.Text(), nullable=False),
        sa.Column("period", sa.Date(), nullable=False),
        sa.Column("vintage_date", sa.Date(), nullable=False),
        sa.Column("value", sa.Float(), nullable=True),
        sa.Column("unit", sa.Text(), nullable=True),
        sa.Column(
            "known_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.PrimaryKeyConstraint(
            "vendor", "series", "period", "vintage_date", name=op.f("pk_macro_vintages")
        ),
    )
    op.create_table(
        "people",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("slug", sa.Text(), nullable=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column(
            "aliases",
            postgresql.ARRAY(sa.Text()),
            server_default=sa.text("'{}'::text[]"),
            nullable=False,
        ),
        sa.Column(
            "external_ids",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_people")),
        sa.UniqueConstraint("slug", name=op.f("uq_people_slug")),
    )
    op.create_index(op.f("ix_people_name"), "people", ["name"], unique=False)
    op.create_table(
        "prices",
        sa.Column("vendor", sa.Text(), nullable=False),
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("field", sa.Text(), nullable=False),
        sa.Column("as_of", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "known_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.Column("value", sa.Float(), nullable=False),
        sa.Column("currency", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint(
            "vendor", "symbol", "field", "as_of", "known_at", name=op.f("pk_prices")
        ),
    )
    op.create_table(
        "targets",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("region", sa.Text(), nullable=True),
        sa.Column("asset_class", sa.Text(), nullable=True),
        sa.Column("unit", sa.Text(), nullable=True),
        sa.Column("sign_convention", sa.Text(), nullable=True),
        sa.Column("reference_period", sa.Text(), nullable=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column(
            "meta",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("id ~ '^\\S+$'", name=op.f("ck_targets_id_no_space")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_targets")),
    )
    op.create_index(op.f("ix_targets_asset_class"), "targets", ["asset_class"], unique=False)
    op.create_index(op.f("ix_targets_region"), "targets", ["region"], unique=False)
    op.create_table(
        "affiliations",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("person_id", sa.UUID(), nullable=False),
        sa.Column("institution_id", sa.UUID(), nullable=False),
        sa.Column("role", sa.Text(), nullable=True),
        sa.Column("valid_from", sa.Date(), nullable=True),
        sa.Column("valid_to", sa.Date(), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "valid_to IS NULL OR valid_from IS NULL OR valid_to >= valid_from",
            name=op.f("ck_affiliations_valid_range"),
        ),
        sa.ForeignKeyConstraint(
            ["institution_id"],
            ["institutions.id"],
            name=op.f("fk_affiliations_institution_id_institutions"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["person_id"],
            ["people.id"],
            name=op.f("fk_affiliations_person_id_people"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_affiliations")),
    )
    op.create_index(
        op.f("ix_affiliations_institution_id"), "affiliations", ["institution_id"], unique=False
    )
    op.create_index(op.f("ix_affiliations_person_id"), "affiliations", ["person_id"], unique=False)
    op.create_table(
        "job_attempts",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("job_id", sa.UUID(), nullable=False),
        sa.Column("attempt_no", sa.Integer(), nullable=False),
        sa.Column("worker_id", sa.Text(), nullable=False),
        sa.Column("lease_token", sa.UUID(), nullable=False),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("lease_until", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "outcome",
            sa.Enum("running", "done", "failed", "blocked", "expired", name="job_attempt_outcome"),
            server_default="running",
            nullable=False,
        ),
        sa.Column("error", sa.Text(), nullable=True),
        sa.CheckConstraint("attempt_no >= 1", name=op.f("ck_job_attempts_attempt_no_pos")),
        sa.ForeignKeyConstraint(
            ["job_id"], ["jobs.id"], name=op.f("fk_job_attempts_job_id_jobs"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_job_attempts")),
        sa.UniqueConstraint("job_id", "attempt_no", name=op.f("uq_job_attempts_job_id_attempt_no")),
        sa.UniqueConstraint("lease_token", name=op.f("uq_job_attempts_lease_token")),
    )
    op.create_table(
        "series_bindings",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("target_id", sa.Text(), nullable=False),
        sa.Column("vendor", sa.Text(), nullable=False),
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("calc", sa.Text(), nullable=False),
        sa.Column("valid_from", sa.Date(), nullable=True),
        sa.Column("valid_to", sa.Date(), nullable=True),
        sa.Column("quote_direction", sa.Text(), server_default="direct", nullable=False),
        sa.Column("unit", sa.Text(), nullable=True),
        sa.Column("priority", sa.SmallInteger(), server_default=sa.text("0"), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "quote_direction IN ('direct', 'inverse')",
            name=op.f("ck_series_bindings_quote_direction"),
        ),
        sa.CheckConstraint(
            "valid_to IS NULL OR valid_from IS NULL OR valid_to >= valid_from",
            name=op.f("ck_series_bindings_valid_range"),
        ),
        sa.ForeignKeyConstraint(
            ["target_id"],
            ["targets.id"],
            name=op.f("fk_series_bindings_target_id_targets"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_series_bindings")),
        sa.UniqueConstraint(
            "target_id",
            "vendor",
            "symbol",
            "calc",
            "valid_from",
            name=op.f("uq_series_bindings_target_id_vendor_symbol_calc_valid_from"),
            postgresql_nulls_not_distinct=True,
        ),
    )
    op.create_table(
        "sources",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("slug", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("url", sa.Text(), nullable=True),
        sa.Column("source_type", sa.Text(), nullable=False),
        sa.Column(
            "license_class",
            sa.Enum(
                "public", "free_registration", "premium", "private", "unknown", name="license_class"
            ),
            server_default="unknown",
            nullable=False,
        ),
        sa.Column(
            "region_tags",
            postgresql.ARRAY(sa.Text()),
            server_default=sa.text("'{}'::text[]"),
            nullable=False,
        ),
        sa.Column(
            "asset_tags",
            postgresql.ARRAY(sa.Text()),
            server_default=sa.text("'{}'::text[]"),
            nullable=False,
        ),
        sa.Column(
            "type_tags",
            postgresql.ARRAY(sa.Text()),
            server_default=sa.text("'{}'::text[]"),
            nullable=False,
        ),
        sa.Column("tier", sa.SmallInteger(), server_default=sa.text("3"), nullable=False),
        sa.Column("my_pick", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("enabled", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("institution_id", sa.UUID(), nullable=True),
        sa.Column(
            "config",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("tier BETWEEN 1 AND 5", name=op.f("ck_sources_tier_range")),
        sa.ForeignKeyConstraint(
            ["institution_id"],
            ["institutions.id"],
            name=op.f("fk_sources_institution_id_institutions"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_sources")),
        sa.UniqueConstraint("slug", name=op.f("uq_sources_slug")),
    )
    op.create_index(op.f("ix_sources_institution_id"), "sources", ["institution_id"], unique=False)
    op.create_table(
        "watchlist",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("value", sa.Text(), nullable=False),
        sa.Column("target_id", sa.Text(), nullable=True),
        sa.Column("weight", sa.Float(), server_default=sa.text("1"), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["target_id"],
            ["targets.id"],
            name=op.f("fk_watchlist_target_id_targets"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_watchlist")),
        sa.UniqueConstraint(
            "owner_id", "kind", "value", name=op.f("uq_watchlist_owner_id_kind_value")
        ),
    )
    op.create_index(op.f("ix_watchlist_owner_id"), "watchlist", ["owner_id"], unique=False)
    op.create_index(op.f("ix_watchlist_target_id"), "watchlist", ["target_id"], unique=False)
    op.create_table(
        "documents",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("source_id", sa.UUID(), nullable=False),
        sa.Column("blob_sha", sa.String(length=64), nullable=True),
        sa.Column("url", sa.Text(), nullable=True),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("lang", sa.Text(), nullable=True),
        sa.Column(
            "authors",
            postgresql.ARRAY(sa.Text()),
            server_default=sa.text("'{}'::text[]"),
            nullable=False,
        ),
        sa.Column("doc_type", sa.Text(), nullable=True),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "published_at_confidence",
            sa.Enum("high", "medium", "low", "unknown", name="published_at_confidence"),
            server_default="unknown",
            nullable=False,
        ),
        sa.Column(
            "first_seen_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "available_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("text_sha256", sa.String(length=64), nullable=True),
        sa.Column("clean_text", sa.Text(), nullable=True),
        sa.Column(
            "tsv",
            postgresql.TSVECTOR(),
            sa.Computed(
                "setweight(to_tsvector(CASE lower(split_part(coalesce(lang, ''), '-', 1)) WHEN 'en' THEN 'english'::regconfig WHEN 'ru' THEN 'russian'::regconfig WHEN 'de' THEN 'german'::regconfig WHEN 'fr' THEN 'french'::regconfig WHEN 'es' THEN 'spanish'::regconfig WHEN 'it' THEN 'italian'::regconfig WHEN 'pt' THEN 'portuguese'::regconfig WHEN 'nl' THEN 'dutch'::regconfig WHEN 'sv' THEN 'swedish'::regconfig ELSE 'simple'::regconfig END, coalesce(title, '')), 'A') || setweight(to_tsvector(CASE lower(split_part(coalesce(lang, ''), '-', 1)) WHEN 'en' THEN 'english'::regconfig WHEN 'ru' THEN 'russian'::regconfig WHEN 'de' THEN 'german'::regconfig WHEN 'fr' THEN 'french'::regconfig WHEN 'es' THEN 'spanish'::regconfig WHEN 'it' THEN 'italian'::regconfig WHEN 'pt' THEN 'portuguese'::regconfig WHEN 'nl' THEN 'dutch'::regconfig WHEN 'sv' THEN 'swedish'::regconfig ELSE 'simple'::regconfig END, coalesce(clean_text, '')), 'B')",
                persisted=True,
            ),
            nullable=False,
        ),
        sa.Column("backfill", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column(
            "meta",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "published_at IS NOT NULL OR published_at_confidence = 'unknown'",
            name=op.f("ck_documents_published_at_confidence"),
        ),
        sa.CheckConstraint(
            "published_at IS NULL OR (published_at >= TIMESTAMPTZ '1900-01-01 00:00:00+00'"
            " AND published_at <= first_seen_at + INTERVAL '2 days')",
            name=op.f("ck_documents_published_at_bounds"),
        ),
        sa.CheckConstraint(
            "text_sha256 ~ '^[0-9a-f]{64}$'", name=op.f("ck_documents_text_sha256_hex")
        ),
        sa.ForeignKeyConstraint(
            ["blob_sha"],
            ["blobs.sha256"],
            name=op.f("fk_documents_blob_sha_blobs"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_documents_source_id_sources"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_documents")),
    )
    op.create_index(op.f("ix_documents_available_at"), "documents", ["available_at"], unique=False)
    op.create_index(op.f("ix_documents_blob_sha"), "documents", ["blob_sha"], unique=False)
    op.create_index(op.f("ix_documents_doc_type"), "documents", ["doc_type"], unique=False)
    op.create_index(op.f("ix_documents_published_at"), "documents", ["published_at"], unique=False)
    op.create_index(op.f("ix_documents_source_id"), "documents", ["source_id"], unique=False)
    op.create_index(op.f("ix_documents_text_sha256"), "documents", ["text_sha256"], unique=False)
    op.create_index("ix_documents_tsv", "documents", ["tsv"], unique=False, postgresql_using="gin")
    op.create_index(op.f("ix_documents_url"), "documents", ["url"], unique=False)
    op.create_table(
        "my_picks",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("person_id", sa.UUID(), nullable=True),
        sa.Column("institution_id", sa.UUID(), nullable=True),
        sa.Column("source_id", sa.UUID(), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "num_nonnulls(person_id, institution_id, source_id) = 1",
            name=op.f("ck_my_picks_one_pick"),
        ),
        sa.ForeignKeyConstraint(
            ["institution_id"],
            ["institutions.id"],
            name=op.f("fk_my_picks_institution_id_institutions"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["person_id"],
            ["people.id"],
            name=op.f("fk_my_picks_person_id_people"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_my_picks_source_id_sources"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_my_picks")),
        sa.UniqueConstraint(
            "owner_id",
            "person_id",
            "institution_id",
            "source_id",
            name=op.f("uq_my_picks_owner_id_person_id_institution_id_source_id"),
            postgresql_nulls_not_distinct=True,
        ),
    )
    op.create_index(
        op.f("ix_my_picks_institution_id"), "my_picks", ["institution_id"], unique=False
    )
    op.create_index(op.f("ix_my_picks_owner_id"), "my_picks", ["owner_id"], unique=False)
    op.create_index(op.f("ix_my_picks_person_id"), "my_picks", ["person_id"], unique=False)
    op.create_index(op.f("ix_my_picks_source_id"), "my_picks", ["source_id"], unique=False)
    op.create_table(
        "chunks",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("document_id", sa.UUID(), nullable=False),
        sa.Column("ord", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("char_start", sa.Integer(), nullable=False),
        sa.Column("char_end", sa.Integer(), nullable=False),
        sa.Column("embedding", pgvector.sqlalchemy.halfvec.HALFVEC(), nullable=True),
        sa.Column("embedding_model_id", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "char_start >= 0 AND char_end >= char_start", name=op.f("ck_chunks_char_offsets")
        ),
        sa.CheckConstraint(
            "embedding IS NULL OR embedding_model_id IS NOT NULL",
            name=op.f("ck_chunks_embedding_model"),
        ),
        sa.CheckConstraint("ord >= 0", name=op.f("ck_chunks_ord_nonneg")),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_chunks_document_id_documents"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_chunks")),
        sa.UniqueConstraint("document_id", "ord", name=op.f("uq_chunks_document_id_ord")),
    )
    op.create_index(
        op.f("ix_chunks_embedding_model_id"), "chunks", ["embedding_model_id"], unique=False
    )
    op.create_table(
        "extraction_runs",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("task", sa.Text(), nullable=False),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("mode", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("prompt_sha", sa.String(length=64), nullable=False),
        sa.Column("schema_version", sa.Text(), nullable=False),
        sa.Column("document_id", sa.UUID(), nullable=True),
        sa.Column(
            "document_ids",
            postgresql.ARRAY(sa.UUID()),
            server_default=sa.text("'{}'::uuid[]"),
            nullable=False,
        ),
        sa.Column("raw_json", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "provenance",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "prompt_sha ~ '^[0-9a-f]{64}$'", name=op.f("ck_extraction_runs_prompt_sha_hex")
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_extraction_runs_document_id_documents"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_extraction_runs")),
    )
    op.create_index(
        op.f("ix_extraction_runs_document_id"), "extraction_runs", ["document_id"], unique=False
    )
    op.create_table(
        "forecasts",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("forecast_key", sa.Text(), nullable=False),
        sa.Column("person_id", sa.UUID(), nullable=True),
        sa.Column("institution_id", sa.UUID(), nullable=True),
        sa.Column("forecaster_text", sa.Text(), nullable=True),
        sa.Column("forecaster_role", sa.Text(), nullable=True),
        sa.Column("target_id", sa.Text(), nullable=True),
        sa.Column("unresolved_target_text", sa.Text(), nullable=True),
        sa.Column(
            "forecast_type",
            sa.Enum("direction", "level", "range", "probability", "relative", name="forecast_type"),
            nullable=False,
        ),
        sa.Column("direction", sa.SmallInteger(), nullable=True),
        sa.Column("value_level", sa.Float(), nullable=True),
        sa.Column("value_low", sa.Float(), nullable=True),
        sa.Column("value_high", sa.Float(), nullable=True),
        sa.Column("probability", sa.Float(), nullable=True),
        sa.Column("value_unit", sa.Text(), nullable=True),
        sa.Column("relative_target_id", sa.Text(), nullable=True),
        sa.Column("relative_unresolved_text", sa.Text(), nullable=True),
        sa.Column("made_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("horizon_end", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "horizon_explicit", sa.Boolean(), server_default=sa.text("false"), nullable=False
        ),
        sa.Column("condition_text", sa.Text(), nullable=True),
        sa.Column("condition_deadline", sa.DateTime(timezone=True), nullable=True),
        sa.Column("conviction", sa.Float(), nullable=True),
        sa.Column("retrospective", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("revision_of_id", sa.UUID(), nullable=True),
        sa.Column("superseded_by_id", sa.UUID(), nullable=True),
        sa.Column("superseded_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("extraction_run_id", sa.UUID(), nullable=True),
        sa.Column(
            "meta",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "forecast_key ~ '^fk[0-9]+:[0-9a-f]{64}$'",
            name=op.f("ck_forecasts_forecast_key_format"),
        ),
        sa.CheckConstraint(
            "forecast_type <> 'direction' OR direction IS NOT NULL",
            name=op.f("ck_forecasts_direction_value"),
        ),
        sa.CheckConstraint(
            "forecast_type <> 'level' OR value_level IS NOT NULL",
            name=op.f("ck_forecasts_level_value"),
        ),
        sa.CheckConstraint(
            "forecast_type <> 'probability' OR probability IS NOT NULL",
            name=op.f("ck_forecasts_probability_value"),
        ),
        sa.CheckConstraint(
            "forecast_type <> 'range' OR (value_low IS NOT NULL AND value_high IS NOT NULL AND value_low <= value_high)",
            name=op.f("ck_forecasts_range_value"),
        ),
        sa.CheckConstraint(
            "forecast_type <> 'relative' OR (direction IS NOT NULL AND num_nonnulls(relative_target_id, relative_unresolved_text) >= 1)",
            name=op.f("ck_forecasts_relative_value"),
        ),
        sa.CheckConstraint(
            "NOT horizon_explicit OR horizon_end IS NOT NULL",
            name=op.f("ck_forecasts_explicit_horizon"),
        ),
        sa.CheckConstraint(
            "conviction IS NULL OR conviction BETWEEN 0 AND 1", name=op.f("ck_forecasts_conviction")
        ),
        sa.CheckConstraint(
            "direction IS NULL OR direction IN (-1, 0, 1)", name=op.f("ck_forecasts_direction_sign")
        ),
        sa.CheckConstraint(
            "horizon_end IS NULL OR horizon_end >= made_at",
            name=op.f("ck_forecasts_horizon_after_made"),
        ),
        sa.CheckConstraint(
            "num_nonnulls(person_id, institution_id, forecaster_text) >= 1",
            name=op.f("ck_forecasts_forecaster"),
        ),
        sa.CheckConstraint(
            "num_nonnulls(target_id, unresolved_target_text) >= 1", name=op.f("ck_forecasts_target")
        ),
        sa.CheckConstraint(
            "probability IS NULL OR probability BETWEEN 0 AND 1",
            name=op.f("ck_forecasts_probability"),
        ),
        sa.CheckConstraint(
            "revision_of_id IS NULL OR revision_of_id <> id",
            name=op.f("ck_forecasts_revision_not_self"),
        ),
        sa.ForeignKeyConstraint(
            ["extraction_run_id"],
            ["extraction_runs.id"],
            name=op.f("fk_forecasts_extraction_run_id_extraction_runs"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["institution_id"],
            ["institutions.id"],
            name=op.f("fk_forecasts_institution_id_institutions"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["person_id"],
            ["people.id"],
            name=op.f("fk_forecasts_person_id_people"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["relative_target_id"],
            ["targets.id"],
            name=op.f("fk_forecasts_relative_target_id_targets"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["revision_of_id"],
            ["forecasts.id"],
            name=op.f("fk_forecasts_revision_of_id_forecasts"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["superseded_by_id"],
            ["forecasts.id"],
            name=op.f("fk_forecasts_superseded_by_id_forecasts"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["target_id"],
            ["targets.id"],
            name=op.f("fk_forecasts_target_id_targets"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_forecasts")),
        sa.UniqueConstraint("forecast_key", name=op.f("uq_forecasts_forecast_key")),
    )
    op.create_index(
        op.f("ix_forecasts_extraction_run_id"), "forecasts", ["extraction_run_id"], unique=False
    )
    op.create_index(op.f("ix_forecasts_horizon_end"), "forecasts", ["horizon_end"], unique=False)
    op.create_index(
        op.f("ix_forecasts_institution_id"), "forecasts", ["institution_id"], unique=False
    )
    op.create_index(op.f("ix_forecasts_made_at"), "forecasts", ["made_at"], unique=False)
    op.create_index(op.f("ix_forecasts_person_id"), "forecasts", ["person_id"], unique=False)
    op.create_index(
        op.f("ix_forecasts_relative_target_id"), "forecasts", ["relative_target_id"], unique=False
    )
    op.create_index(
        op.f("ix_forecasts_revision_of_id"), "forecasts", ["revision_of_id"], unique=False
    )
    op.create_index(
        op.f("ix_forecasts_superseded_by_id"), "forecasts", ["superseded_by_id"], unique=False
    )
    op.create_index(op.f("ix_forecasts_target_id"), "forecasts", ["target_id"], unique=False)
    op.create_table(
        "views",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("document_id", sa.UUID(), nullable=False),
        sa.Column("extraction_run_id", sa.UUID(), nullable=True),
        sa.Column("person_id", sa.UUID(), nullable=True),
        sa.Column("institution_id", sa.UUID(), nullable=True),
        sa.Column("subject", sa.Text(), nullable=False),
        sa.Column("target_id", sa.Text(), nullable=True),
        sa.Column("stance", sa.Text(), nullable=True),
        sa.Column("rationale", sa.Text(), nullable=True),
        sa.Column("quote", sa.Text(), nullable=True),
        sa.Column("char_start", sa.Integer(), nullable=True),
        sa.Column("char_end", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "char_start IS NULL OR (char_start >= 0 AND char_end >= char_start)",
            name=op.f("ck_views_char_offsets"),
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_views_document_id_documents"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["extraction_run_id"],
            ["extraction_runs.id"],
            name=op.f("fk_views_extraction_run_id_extraction_runs"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["institution_id"],
            ["institutions.id"],
            name=op.f("fk_views_institution_id_institutions"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["person_id"],
            ["people.id"],
            name=op.f("fk_views_person_id_people"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["target_id"],
            ["targets.id"],
            name=op.f("fk_views_target_id_targets"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_views")),
    )
    op.create_index(op.f("ix_views_document_id"), "views", ["document_id"], unique=False)
    op.create_index(
        op.f("ix_views_extraction_run_id"), "views", ["extraction_run_id"], unique=False
    )
    op.create_index(op.f("ix_views_institution_id"), "views", ["institution_id"], unique=False)
    op.create_index(op.f("ix_views_person_id"), "views", ["person_id"], unique=False)
    op.create_index(op.f("ix_views_target_id"), "views", ["target_id"], unique=False)
    op.create_table(
        "forecast_sightings",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("forecast_id", sa.UUID(), nullable=False),
        sa.Column("document_id", sa.UUID(), nullable=False),
        sa.Column("extraction_run_id", sa.UUID(), nullable=True),
        sa.Column(
            "sighting_tier",
            sa.Enum("primary_author_doc", "third_party_quote", name="sighting_tier"),
            nullable=False,
        ),
        sa.Column("quote", sa.Text(), nullable=False),
        sa.Column("char_start", sa.Integer(), nullable=False),
        sa.Column("char_end", sa.Integer(), nullable=False),
        sa.Column("text_sha256", sa.String(length=64), nullable=True),
        sa.Column("retrospective", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "text_sha256 ~ '^[0-9a-f]{64}$'", name=op.f("ck_forecast_sightings_text_sha256_hex")
        ),
        sa.CheckConstraint(
            "char_start >= 0 AND char_end >= char_start",
            name=op.f("ck_forecast_sightings_char_offsets"),
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_forecast_sightings_document_id_documents"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["extraction_run_id"],
            ["extraction_runs.id"],
            name=op.f("fk_forecast_sightings_extraction_run_id_extraction_runs"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["forecast_id"],
            ["forecasts.id"],
            name=op.f("fk_forecast_sightings_forecast_id_forecasts"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_forecast_sightings")),
        sa.UniqueConstraint(
            "forecast_id",
            "document_id",
            "char_start",
            "char_end",
            name="uq_forecast_sightings_location",
        ),
    )
    op.create_index(
        op.f("ix_forecast_sightings_document_id"),
        "forecast_sightings",
        ["document_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_forecast_sightings_extraction_run_id"),
        "forecast_sightings",
        ["extraction_run_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_forecast_sightings_forecast_id"),
        "forecast_sightings",
        ["forecast_id"],
        unique=False,
    )
    op.create_table(
        "resolutions",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("forecast_id", sa.UUID(), nullable=False),
        sa.Column("horizon_mult", sa.Float(), nullable=True),
        sa.Column("soft_horizon_months", sa.SmallInteger(), nullable=True),
        sa.Column("evaluated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("input_snapshot", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("outcome", sa.Text(), nullable=False),
        sa.Column("outcome_value", sa.Float(), nullable=True),
        sa.Column("policy_version", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "horizon_mult IS NULL OR horizon_mult > 0", name=op.f("ck_resolutions_horizon_mult_pos")
        ),
        sa.CheckConstraint(
            "num_nonnulls(horizon_mult, soft_horizon_months) = 1",
            name=op.f("ck_resolutions_one_horizon_kind"),
        ),
        sa.CheckConstraint(
            "soft_horizon_months IS NULL OR soft_horizon_months > 0",
            name=op.f("ck_resolutions_soft_months_pos"),
        ),
        sa.ForeignKeyConstraint(
            ["forecast_id"],
            ["forecasts.id"],
            name=op.f("fk_resolutions_forecast_id_forecasts"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_resolutions")),
    )
    op.create_index(
        op.f("ix_resolutions_forecast_id"), "resolutions", ["forecast_id"], unique=False
    )
    op.create_table(
        "theses",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("owner_id", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("body", sa.Text(), nullable=True),
        sa.Column("forecast_id", sa.UUID(), nullable=True),
        sa.Column("status", sa.Text(), server_default="active", nullable=False),
        sa.Column("invalidation_condition", sa.Text(), nullable=True),
        sa.Column(
            "opened_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('active', 'closed', 'invalidated')", name=op.f("ck_theses_status")
        ),
        sa.ForeignKeyConstraint(
            ["forecast_id"],
            ["forecasts.id"],
            name=op.f("fk_theses_forecast_id_forecasts"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_theses")),
    )
    op.create_index(op.f("ix_theses_forecast_id"), "theses", ["forecast_id"], unique=False)
    op.create_index(op.f("ix_theses_owner_id"), "theses", ["owner_id"], unique=False)
    op.create_table(
        "scores",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("forecast_id", sa.UUID(), nullable=False),
        sa.Column("resolution_id", sa.UUID(), nullable=True),
        sa.Column("metric", sa.Text(), nullable=False),
        sa.Column("value", sa.Float(), nullable=True),
        sa.Column("policy_version", sa.Text(), nullable=False),
        sa.Column(
            "details",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["forecast_id"],
            ["forecasts.id"],
            name=op.f("fk_scores_forecast_id_forecasts"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["resolution_id"],
            ["resolutions.id"],
            name=op.f("fk_scores_resolution_id_resolutions"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_scores")),
        sa.UniqueConstraint(
            "forecast_id",
            "resolution_id",
            "metric",
            "policy_version",
            name=op.f("uq_scores_forecast_id_resolution_id_metric_policy_version"),
            postgresql_nulls_not_distinct=True,
        ),
    )
    op.create_index(op.f("ix_scores_forecast_id"), "scores", ["forecast_id"], unique=False)
    op.create_index(op.f("ix_scores_resolution_id"), "scores", ["resolution_id"], unique=False)
    for table in APPEND_ONLY_TABLES:
        op.execute(
            f"CREATE TRIGGER {table}_append_only BEFORE UPDATE OR DELETE ON {table} "
            "FOR EACH ROW EXECUTE FUNCTION mi_forbid_mutation()"
        )
        op.execute(
            f"CREATE TRIGGER {table}_no_truncate BEFORE TRUNCATE ON {table} "
            "FOR EACH STATEMENT EXECUTE FUNCTION mi_forbid_mutation()"
        )


def downgrade() -> None:
    op.drop_index(op.f("ix_scores_resolution_id"), table_name="scores")
    op.drop_index(op.f("ix_scores_forecast_id"), table_name="scores")
    op.drop_table("scores")
    op.drop_index(op.f("ix_theses_owner_id"), table_name="theses")
    op.drop_index(op.f("ix_theses_forecast_id"), table_name="theses")
    op.drop_table("theses")
    op.drop_index(op.f("ix_resolutions_forecast_id"), table_name="resolutions")
    op.drop_table("resolutions")
    op.drop_index(op.f("ix_forecast_sightings_forecast_id"), table_name="forecast_sightings")
    op.drop_index(op.f("ix_forecast_sightings_extraction_run_id"), table_name="forecast_sightings")
    op.drop_index(op.f("ix_forecast_sightings_document_id"), table_name="forecast_sightings")
    op.drop_table("forecast_sightings")
    op.drop_index(op.f("ix_views_target_id"), table_name="views")
    op.drop_index(op.f("ix_views_person_id"), table_name="views")
    op.drop_index(op.f("ix_views_institution_id"), table_name="views")
    op.drop_index(op.f("ix_views_extraction_run_id"), table_name="views")
    op.drop_index(op.f("ix_views_document_id"), table_name="views")
    op.drop_table("views")
    op.drop_index(op.f("ix_forecasts_target_id"), table_name="forecasts")
    op.drop_index(op.f("ix_forecasts_superseded_by_id"), table_name="forecasts")
    op.drop_index(op.f("ix_forecasts_revision_of_id"), table_name="forecasts")
    op.drop_index(op.f("ix_forecasts_relative_target_id"), table_name="forecasts")
    op.drop_index(op.f("ix_forecasts_person_id"), table_name="forecasts")
    op.drop_index(op.f("ix_forecasts_made_at"), table_name="forecasts")
    op.drop_index(op.f("ix_forecasts_institution_id"), table_name="forecasts")
    op.drop_index(op.f("ix_forecasts_horizon_end"), table_name="forecasts")
    op.drop_index(op.f("ix_forecasts_extraction_run_id"), table_name="forecasts")
    op.drop_table("forecasts")
    op.drop_index(op.f("ix_extraction_runs_document_id"), table_name="extraction_runs")
    op.drop_table("extraction_runs")
    op.drop_index(op.f("ix_chunks_embedding_model_id"), table_name="chunks")
    op.drop_table("chunks")
    op.drop_index(op.f("ix_my_picks_source_id"), table_name="my_picks")
    op.drop_index(op.f("ix_my_picks_person_id"), table_name="my_picks")
    op.drop_index(op.f("ix_my_picks_owner_id"), table_name="my_picks")
    op.drop_index(op.f("ix_my_picks_institution_id"), table_name="my_picks")
    op.drop_table("my_picks")
    op.drop_index(op.f("ix_documents_url"), table_name="documents")
    op.drop_index("ix_documents_tsv", table_name="documents", postgresql_using="gin")
    op.drop_index(op.f("ix_documents_text_sha256"), table_name="documents")
    op.drop_index(op.f("ix_documents_source_id"), table_name="documents")
    op.drop_index(op.f("ix_documents_published_at"), table_name="documents")
    op.drop_index(op.f("ix_documents_doc_type"), table_name="documents")
    op.drop_index(op.f("ix_documents_blob_sha"), table_name="documents")
    op.drop_index(op.f("ix_documents_available_at"), table_name="documents")
    op.drop_table("documents")
    op.drop_index(op.f("ix_watchlist_target_id"), table_name="watchlist")
    op.drop_index(op.f("ix_watchlist_owner_id"), table_name="watchlist")
    op.drop_table("watchlist")
    op.drop_index(op.f("ix_sources_institution_id"), table_name="sources")
    op.drop_table("sources")
    op.drop_table("series_bindings")
    op.drop_table("job_attempts")
    op.drop_index(op.f("ix_affiliations_person_id"), table_name="affiliations")
    op.drop_index(op.f("ix_affiliations_institution_id"), table_name="affiliations")
    op.drop_table("affiliations")
    op.drop_index(op.f("ix_targets_region"), table_name="targets")
    op.drop_index(op.f("ix_targets_asset_class"), table_name="targets")
    op.drop_table("targets")
    op.drop_table("prices")
    op.drop_index(op.f("ix_people_name"), table_name="people")
    op.drop_table("people")
    op.drop_table("macro_vintages")
    op.drop_index("ix_jobs_state_kind", table_name="jobs")
    op.drop_index("ix_jobs_queued", table_name="jobs", postgresql_where=sa.text("state = 'queued'"))
    op.drop_index("ix_jobs_leased", table_name="jobs", postgresql_where=sa.text("state = 'leased'"))
    op.drop_table("jobs")
    op.drop_index(op.f("ix_institutions_name"), table_name="institutions")
    op.drop_table("institutions")
    op.drop_index("ix_events_kind_occurred_at", table_name="events")
    op.drop_index("ix_events_entity", table_name="events")
    op.drop_table("events")
    op.drop_index("ix_brief_log_owner_topic", table_name="brief_log")
    op.drop_table("brief_log")
    op.drop_table("blobs")
    for name in ENUM_TYPES:
        op.execute(f"DROP TYPE {name}")
    op.execute("DROP FUNCTION mi_forbid_mutation()")
    op.execute("DROP FUNCTION mi_uuid7()")
    op.execute(DROP_VECTOR)
