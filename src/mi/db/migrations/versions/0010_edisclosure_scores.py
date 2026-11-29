"""Append-only deterministic rule-based disclosure scores (Q1d-edisclosure).

Revision ID: 0010
Revises: 0009
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0010"
down_revision: str | Sequence[str] | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "disclosure_scores",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("document_id", sa.UUID(), nullable=False),
        sa.Column("filing_key", sa.Text(), nullable=False),
        sa.Column("ticker", sa.Text(), nullable=False),
        sa.Column("emitent_id", sa.Integer(), nullable=True),
        sa.Column("issuer_text", sa.Text(), nullable=True),
        sa.Column("target_id", sa.Text(), nullable=True),
        sa.Column("unresolved_target_text", sa.Text(), nullable=True),
        sa.Column("institution_id", sa.UUID(), nullable=True),
        sa.Column("filing_type", sa.Text(), nullable=False),
        sa.Column("event_type", sa.Text(), nullable=False),
        sa.Column("sentiment", sa.Float(), nullable=False),
        sa.Column("direction", sa.SmallInteger(), nullable=False),
        sa.Column("is_neutral", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column(
            "dividend_recommendation",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column("rule_source", sa.Text(), nullable=False),
        sa.Column("matched_rule", sa.Text(), nullable=True),
        sa.Column("scorer", sa.Text(), server_default="rules", nullable=False),
        sa.Column("scorer_version", sa.Text(), nullable=False),
        sa.Column("input_signature", sa.String(64), nullable=False),
        sa.Column(
            "data", postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_disclosure_scores")),
        sa.UniqueConstraint(
            "document_id",
            "ticker",
            "scorer",
            "scorer_version",
            "input_signature",
            name="uq_disclosure_scores_doc_ticker_sig",
        ),
        sa.CheckConstraint(
            "sentiment BETWEEN -1 AND 1",
            name=op.f("ck_disclosure_scores_sentiment_range"),
        ),
        sa.CheckConstraint(
            "direction IN (-1, 0, 1)",
            name=op.f("ck_disclosure_scores_direction_sign"),
        ),
        sa.CheckConstraint(
            "rule_source IN ('keyword_rule', 'type_default', 'neutral_type')",
            name=op.f("ck_disclosure_scores_rule_source_kind"),
        ),
        sa.CheckConstraint(
            "scorer = 'rules'",
            name=op.f("ck_disclosure_scores_scorer_kind"),
        ),
        sa.CheckConstraint(
            "num_nonnulls(target_id, unresolved_target_text) >= 1",
            name=op.f("ck_disclosure_scores_target_or_text"),
        ),
        sa.CheckConstraint(
            "input_signature ~ '^[0-9a-f]{64}$'",
            name=op.f("ck_disclosure_scores_input_signature_sha256"),
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            ondelete="RESTRICT",
            name=op.f("fk_disclosure_scores_document_id_documents"),
        ),
        sa.ForeignKeyConstraint(
            ["target_id"],
            ["targets.id"],
            ondelete="RESTRICT",
            name=op.f("fk_disclosure_scores_target_id_targets"),
        ),
        sa.ForeignKeyConstraint(
            ["institution_id"],
            ["institutions.id"],
            ondelete="RESTRICT",
            name=op.f("fk_disclosure_scores_institution_id_institutions"),
        ),
    )
    op.create_index(op.f("ix_disclosure_scores_document_id"), "disclosure_scores", ["document_id"])
    op.create_index(op.f("ix_disclosure_scores_filing_key"), "disclosure_scores", ["filing_key"])
    op.create_index(op.f("ix_disclosure_scores_ticker"), "disclosure_scores", ["ticker"])
    op.create_index(op.f("ix_disclosure_scores_target_id"), "disclosure_scores", ["target_id"])
    op.create_index(
        op.f("ix_disclosure_scores_institution_id"), "disclosure_scores", ["institution_id"]
    )
    op.execute(
        "CREATE TRIGGER disclosure_scores_append_only BEFORE UPDATE OR DELETE ON disclosure_scores "
        "FOR EACH ROW EXECUTE FUNCTION mi_forbid_mutation()"
    )
    op.execute(
        "CREATE TRIGGER disclosure_scores_no_truncate BEFORE TRUNCATE ON disclosure_scores "
        "FOR EACH STATEMENT EXECUTE FUNCTION mi_forbid_mutation()"
    )


def downgrade() -> None:
    op.drop_table("disclosure_scores")
