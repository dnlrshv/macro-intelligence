"""Immutable per-document extraction snapshots, including rejected model outputs.

Revision ID: 0005
Revises: 0004
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "extraction_results",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("extraction_run_id", sa.UUID(), nullable=False),
        sa.Column("document_id", sa.UUID(), nullable=False),
        sa.Column("stage", sa.Text(), nullable=False),
        sa.Column("input_signature", sa.String(64), nullable=False),
        sa.Column("data", postgresql.JSONB(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "stage IN ('triage', 'forecasts')", name=op.f("ck_extraction_results_stage")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_extraction_results")),
        sa.UniqueConstraint(
            "extraction_run_id", name=op.f("uq_extraction_results_extraction_run_id")
        ),
        sa.ForeignKeyConstraint(
            ["extraction_run_id"],
            ["extraction_runs.id"],
            ondelete="RESTRICT",
            name=op.f("fk_extraction_results_extraction_run_id_extraction_runs"),
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            ondelete="RESTRICT",
            name=op.f("fk_extraction_results_document_id_documents"),
        ),
    )
    op.create_index(
        op.f("ix_extraction_results_document_id"), "extraction_results", ["document_id"]
    )
    op.execute(
        "CREATE TRIGGER extraction_results_append_only BEFORE UPDATE OR DELETE ON extraction_results "
        "FOR EACH ROW EXECUTE FUNCTION mi_forbid_mutation()"
    )
    op.execute(
        "CREATE TRIGGER extraction_results_no_truncate BEFORE TRUNCATE ON extraction_results "
        "FOR EACH STATEMENT EXECUTE FUNCTION mi_forbid_mutation()"
    )


def downgrade() -> None:
    op.drop_table("extraction_results")
