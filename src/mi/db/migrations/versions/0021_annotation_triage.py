"""Append-only annotation triage decisions (Q11a).

One row per worth-annotating decision for a document revision: the deterministic
zero-information pre-filter (``stage = 'prefilter'``) or a triage seat (``stage = 'llm'``,
linked to its ``extraction_runs`` row). Paid annotation seats take only documents with a positive
decision (plus an audit sample of negatives); every decision is kept as training data.

Revision ID: 0021
Revises: 0020
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0021"
down_revision = "0020"
branch_labels = None
depends_on = None

DOC_CLASSES = (
    "news",
    "analysis",
    "forecast_or_house_view",
    "data_release",
    "filing",
    "boilerplate",
    "stub",
    "other",
)
SHA256_CHECK = "~ '^[0-9a-f]{64}$'"


def _jsonb(name: str, *, nullable: bool = False) -> sa.Column:
    if nullable:
        return sa.Column(name, postgresql.JSONB(astext_type=sa.Text()), nullable=True)
    return sa.Column(
        name,
        postgresql.JSONB(astext_type=sa.Text()),
        server_default=sa.text("'{}'::jsonb"),
        nullable=False,
    )


def upgrade() -> None:
    classes = ", ".join(f"'{c}'" for c in DOC_CLASSES)
    op.create_table(
        "annotation_triage",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("document_id", sa.UUID(), nullable=False),
        sa.Column("content_version", sa.Integer(), nullable=False),
        sa.Column("text_sha256", sa.String(length=64), nullable=True),
        sa.Column("stage", sa.Text(), nullable=False),
        sa.Column("seat", sa.Text(), nullable=True),
        sa.Column("seat_revision", sa.Text(), nullable=True),
        sa.Column("prompt_version", sa.Text(), nullable=False),
        sa.Column("template_sha", sa.String(length=64), nullable=False),
        sa.Column("schema_version", sa.Text(), nullable=False),
        sa.Column("input_signature", sa.String(length=64), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("worth_annotating", sa.Boolean(), nullable=True),
        sa.Column("doc_class", sa.Text(), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        _jsonb("features"),
        _jsonb("raw_output", nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("extraction_run_id", sa.UUID(), nullable=True),
        _jsonb("provenance"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "stage IN ('prefilter', 'llm')", name=op.f("ck_annotation_triage_stage")
        ),
        sa.CheckConstraint(
            "status IN ('ok', 'failed', 'discarded')", name=op.f("ck_annotation_triage_status")
        ),
        sa.CheckConstraint(
            "content_version >= 1", name=op.f("ck_annotation_triage_content_version_pos")
        ),
        sa.CheckConstraint(
            f"template_sha {SHA256_CHECK}", name=op.f("ck_annotation_triage_template_sha_hex")
        ),
        sa.CheckConstraint(
            f"input_signature {SHA256_CHECK}",
            name=op.f("ck_annotation_triage_input_signature_hex"),
        ),
        sa.CheckConstraint(
            f"doc_class IS NULL OR doc_class IN ({classes})",
            name=op.f("ck_annotation_triage_doc_class"),
        ),
        sa.CheckConstraint(
            "confidence IS NULL OR confidence BETWEEN 0 AND 1",
            name=op.f("ck_annotation_triage_confidence_range"),
        ),
        sa.CheckConstraint(
            "status <> 'ok' OR (worth_annotating IS NOT NULL AND doc_class IS NOT NULL"
            " AND reason IS NOT NULL)",
            name=op.f("ck_annotation_triage_ok_fields"),
        ),
        sa.CheckConstraint(
            "status = 'ok' OR error IS NOT NULL", name=op.f("ck_annotation_triage_failed_error")
        ),
        sa.CheckConstraint(
            "stage = 'prefilter' OR (seat IS NOT NULL AND seat_revision IS NOT NULL"
            " AND extraction_run_id IS NOT NULL)",
            name=op.f("ck_annotation_triage_llm_identity"),
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_annotation_triage_document_id_documents"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["extraction_run_id"],
            ["extraction_runs.id"],
            name=op.f("fk_annotation_triage_extraction_run_id_extraction_runs"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_annotation_triage")),
    )
    op.create_index(op.f("ix_annotation_triage_document_id"), "annotation_triage", ["document_id"])
    op.create_index(op.f("ix_annotation_triage_seat"), "annotation_triage", ["seat"])
    op.create_index(
        op.f("ix_annotation_triage_extraction_run_id"), "annotation_triage", ["extraction_run_id"]
    )
    op.create_index(
        "ix_annotation_triage_decision",
        "annotation_triage",
        [
            "document_id",
            "content_version",
            "stage",
            "template_sha",
            sa.text("coalesce(seat_revision, '')"),
        ],
        unique=True,
        postgresql_where=sa.text("status = 'ok'"),
    )
    op.execute(
        "CREATE TRIGGER annotation_triage_append_only BEFORE UPDATE OR DELETE ON annotation_triage "
        "FOR EACH ROW EXECUTE FUNCTION mi_forbid_mutation()"
    )
    op.execute(
        "CREATE TRIGGER annotation_triage_no_truncate BEFORE TRUNCATE ON annotation_triage "
        "FOR EACH STATEMENT EXECUTE FUNCTION mi_forbid_mutation()"
    )


def downgrade() -> None:
    op.drop_table("annotation_triage")
