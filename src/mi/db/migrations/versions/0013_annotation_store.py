"""Append-only annotations and annotation_entities tables (Q2a).

Revision ID: 0013
Revises: 0012
Create Date: 2026-04-20
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from mi.db.models import (
    ANNOTATION_ENTITY_KINDS_SQL,
    ANNOTATION_EVENT_TYPES_SQL,
    EXPECTED_HORIZONS_SQL,
    SHA256_CHECK,
)

revision = "0013"
down_revision = "0012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "annotations",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            nullable=False,
            server_default=sa.text("mi_uuid7()"),
        ),
        sa.Column("extraction_run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "content_version",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("1"),
        ),
        sa.Column("input_signature", sa.String(length=64), nullable=False),
        sa.Column("seat_revision", sa.Text(), nullable=False),
        sa.Column("template_sha", sa.String(length=64), nullable=False),
        sa.Column("schema_version", sa.Text(), nullable=False),
        sa.Column("effort", sa.Text(), nullable=False),
        sa.Column("requested_model", sa.Text(), nullable=False),
        sa.Column("resolved_model", sa.Text(), nullable=False),
        sa.Column("cli_version", sa.Text(), nullable=False),
        sa.Column("ok", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("status", sa.Text(), nullable=False, server_default="ok"),
        sa.Column("event_type", sa.Text(), nullable=True),
        sa.Column("is_new_information", sa.Boolean(), nullable=True),
        sa.Column("surprise", sa.Float(), nullable=True),
        sa.Column("summary_en", sa.Text(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column(
            "data",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.ForeignKeyConstraint(
            ["extraction_run_id"],
            ["extraction_runs.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            ondelete="RESTRICT",
        ),
        sa.UniqueConstraint(
            "extraction_run_id",
            "document_id",
            name="uq_annotations_run_document",
        ),
        sa.CheckConstraint("content_version >= 1", name="content_version_pos"),
        sa.CheckConstraint(
            f"input_signature {SHA256_CHECK}",
            name="input_signature_hex",
        ),
        sa.CheckConstraint(
            f"template_sha {SHA256_CHECK}",
            name="template_sha_hex",
        ),
        sa.CheckConstraint("status IN ('ok', 'failed', 'discarded')", name="status"),
        sa.CheckConstraint(
            "(ok AND status = 'ok') OR (NOT ok AND status IN ('failed', 'discarded'))",
            name="ok_status",
        ),
        sa.CheckConstraint(
            f"event_type IS NULL OR event_type IN ({ANNOTATION_EVENT_TYPES_SQL})",
            name="event_type",
        ),
        sa.CheckConstraint(
            "surprise IS NULL OR surprise BETWEEN -2 AND 2",
            name="surprise_range",
        ),
        sa.CheckConstraint(
            "NOT ok OR (event_type IS NOT NULL AND is_new_information IS NOT NULL"
            " AND surprise IS NOT NULL AND summary_en IS NOT NULL)",
            name="ok_fields",
        ),
        sa.CheckConstraint("ok OR error IS NOT NULL", name="failed_error"),
    )
    op.create_index(
        "ix_annotations_extraction_run_id",
        "annotations",
        ["extraction_run_id"],
    )
    op.create_index("ix_annotations_document_id", "annotations", ["document_id"])
    op.create_index("ix_annotations_seat_revision", "annotations", ["seat_revision"])
    op.create_index(
        "ix_annotations_successful_cell",
        "annotations",
        [
            "document_id",
            "content_version",
            "seat_revision",
            "template_sha",
            "schema_version",
        ],
        unique=True,
        postgresql_where=sa.text("ok"),
    )

    op.create_table(
        "annotation_entities",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            nullable=False,
            server_default=sa.text("mi_uuid7()"),
        ),
        sa.Column("annotation_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("extraction_run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("target_id", sa.Text(), nullable=True),
        sa.Column("unresolved_text", sa.Text(), nullable=True),
        sa.Column("direction", sa.SmallInteger(), nullable=False),
        sa.Column("magnitude", sa.Float(), nullable=False),
        sa.Column("sentiment", sa.Float(), nullable=False),
        sa.Column("expected_horizon", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("evidence_quote", sa.Text(), nullable=False),
        sa.Column("char_start", sa.Integer(), nullable=False),
        sa.Column("char_end", sa.Integer(), nullable=False),
        sa.Column("text_sha256", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.ForeignKeyConstraint(
            ["annotation_id"],
            ["annotations.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["extraction_run_id"],
            ["extraction_runs.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["target_id"],
            ["targets.id"],
            ondelete="RESTRICT",
        ),
        sa.UniqueConstraint(
            "annotation_id",
            "ordinal",
            name="uq_annotation_entities_ordinal",
        ),
        sa.CheckConstraint("ordinal >= 0", name="ordinal_nonneg"),
        sa.CheckConstraint(
            f"kind IN ({ANNOTATION_ENTITY_KINDS_SQL})",
            name="kind",
        ),
        sa.CheckConstraint(
            "num_nonnulls(target_id, unresolved_text) >= 1",
            name="entity_identity",
        ),
        sa.CheckConstraint("direction IN (-1, 0, 1)", name="direction_sign"),
        sa.CheckConstraint("magnitude BETWEEN 0 AND 3", name="magnitude_range"),
        sa.CheckConstraint("sentiment BETWEEN -1 AND 1", name="sentiment_range"),
        sa.CheckConstraint(
            f"expected_horizon IN ({EXPECTED_HORIZONS_SQL})",
            name="expected_horizon",
        ),
        sa.CheckConstraint("confidence BETWEEN 0 AND 1", name="confidence_range"),
        sa.CheckConstraint(
            "char_start >= 0 AND char_end > char_start",
            name="char_offsets",
        ),
        sa.CheckConstraint(
            f"text_sha256 {SHA256_CHECK}",
            name="text_sha256_hex",
        ),
    )
    op.create_index(
        "ix_annotation_entities_annotation_id",
        "annotation_entities",
        ["annotation_id"],
    )
    op.create_index(
        "ix_annotation_entities_document_id",
        "annotation_entities",
        ["document_id"],
    )
    op.create_index(
        "ix_annotation_entities_extraction_run_id",
        "annotation_entities",
        ["extraction_run_id"],
    )
    op.create_index(
        "ix_annotation_entities_target_id",
        "annotation_entities",
        ["target_id"],
    )

    op.execute("""
        CREATE OR REPLACE FUNCTION mi_check_annotation_run() RETURNS trigger AS $$
        DECLARE
            run_task text;
            parent_ok boolean;
            parent_doc uuid;
            parent_run uuid;
        BEGIN
            SELECT task INTO run_task
            FROM extraction_runs
            WHERE id = NEW.extraction_run_id;

            IF run_task IS DISTINCT FROM 'annotation' THEN
                RAISE EXCEPTION
                    'table % requires extraction_runs(task=''annotation''), got %',
                    TG_TABLE_NAME, COALESCE(run_task, 'NULL')
                    USING ERRCODE = 'check_violation';
            END IF;

            IF TG_TABLE_NAME = 'annotation_entities' THEN
                SELECT ok, document_id, extraction_run_id
                INTO parent_ok, parent_doc, parent_run
                FROM annotations
                WHERE id = NEW.annotation_id;

                IF NOT COALESCE(parent_ok, false) THEN
                    RAISE EXCEPTION
                        'annotation_entities require a successful parent annotation (ok=true)'
                        USING ERRCODE = 'check_violation';
                END IF;

                IF parent_doc IS DISTINCT FROM NEW.document_id
                   OR parent_run IS DISTINCT FROM NEW.extraction_run_id THEN
                    RAISE EXCEPTION
                        'annotation_entities document_id and extraction_run_id must match parent annotation'
                        USING ERRCODE = 'check_violation';
                END IF;
            END IF;

            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
    """)

    for table in ("annotations", "annotation_entities"):
        op.execute(f"""
            CREATE TRIGGER {table}_check_annotation_run
            BEFORE INSERT ON {table}
            FOR EACH ROW EXECUTE FUNCTION mi_check_annotation_run();
        """)
        op.execute(f"""
            CREATE TRIGGER {table}_append_only
            BEFORE UPDATE OR DELETE ON {table}
            FOR EACH ROW EXECUTE FUNCTION mi_forbid_mutation();
        """)
        op.execute(f"""
            CREATE TRIGGER {table}_no_truncate
            BEFORE TRUNCATE ON {table}
            FOR EACH STATEMENT EXECUTE FUNCTION mi_forbid_mutation();
        """)


def downgrade() -> None:
    op.drop_table("annotation_entities")
    op.drop_table("annotations")
    op.execute("DROP FUNCTION IF EXISTS mi_check_annotation_run();")
