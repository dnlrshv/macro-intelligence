"""Versioned reaction windows, document joins, and append-only maturation.

Revision ID: 0016
Revises: 0015
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0016"
down_revision = "0015"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "reaction_contracts",
        sa.Column("policy_version", sa.Text(), nullable=False),
        sa.Column("calendar_version", sa.Text(), nullable=False),
        sa.Column("manifest", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.PrimaryKeyConstraint(
            "policy_version", "calendar_version", name=op.f("pk_reaction_contracts")
        ),
    )
    op.create_table(
        "reaction_returns",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("asset", sa.Text(), nullable=False),
        sa.Column("anchor", sa.DateTime(timezone=True), nullable=False),
        sa.Column("horizon", sa.SmallInteger(), nullable=False),
        sa.Column("policy_version", sa.Text(), nullable=False),
        sa.Column("calendar_version", sa.Text(), nullable=False),
        sa.Column("vintage_id", sa.UUID(), nullable=False),
        sa.Column("inputs", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.CheckConstraint(
            "horizon IN (1, 3, 5, 10, 20, 60)", name=op.f("ck_reaction_returns_horizon")
        ),
        sa.ForeignKeyConstraint(
            ["policy_version", "calendar_version"],
            ["reaction_contracts.policy_version", "reaction_contracts.calendar_version"],
            name=op.f("fk_reaction_returns_policy_version_reaction_contracts"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["vintage_id"],
            ["price_vintages.id"],
            name=op.f("fk_reaction_returns_vintage_id_price_vintages"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_reaction_returns")),
        sa.UniqueConstraint(
            "asset",
            "anchor",
            "horizon",
            "policy_version",
            "calendar_version",
            "vintage_id",
            name="uq_reaction_returns_window",
        ),
        sa.UniqueConstraint(
            "id",
            "asset",
            "anchor",
            "horizon",
            "policy_version",
            "calendar_version",
            "vintage_id",
            name="uq_reaction_returns_join",
        ),
    )
    op.create_table(
        "reaction_evaluations",
        sa.Column("return_id", sa.UUID(), nullable=False),
        sa.Column("evaluated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("unit", sa.Text(), nullable=False),
        sa.Column("matured", sa.Boolean(), nullable=True),
        sa.Column("raw", sa.Float(), nullable=True),
        sa.Column("excess", sa.Float(), nullable=True),
        sa.Column("scaled", sa.Float(), nullable=True),
        sa.Column("sigma", sa.Float(), nullable=True),
        sa.Column("raw_reason", sa.Text(), nullable=True),
        sa.Column("excess_reason", sa.Text(), nullable=True),
        sa.Column("scaled_reason", sa.Text(), nullable=True),
        sa.Column("final", sa.Boolean(), nullable=False),
        sa.CheckConstraint(
            "(excess IS NULL) = (excess_reason IS NOT NULL) AND (excess IS NULL OR (excess > '-Infinity'::float8 AND excess < 'Infinity'::float8))",
            name=op.f("ck_reaction_evaluations_excess_reason"),
        ),
        sa.CheckConstraint(
            "(raw IS NULL) = (raw_reason IS NOT NULL) AND (raw IS NULL OR (raw > '-Infinity'::float8 AND raw < 'Infinity'::float8))",
            name=op.f("ck_reaction_evaluations_raw_reason"),
        ),
        sa.CheckConstraint(
            "(scaled IS NULL) = (scaled_reason IS NOT NULL) AND (scaled IS NULL OR (scaled > '-Infinity'::float8 AND scaled < 'Infinity'::float8))",
            name=op.f("ck_reaction_evaluations_scaled_reason"),
        ),
        sa.CheckConstraint("unit IN ('fraction', 'bp')", name=op.f("ck_reaction_evaluations_unit")),
        sa.ForeignKeyConstraint(
            ["return_id"],
            ["reaction_returns.id"],
            name=op.f("fk_reaction_evaluations_return_id_reaction_returns"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("return_id", "evaluated_at", name=op.f("pk_reaction_evaluations")),
    )
    op.create_table(
        "reaction_labels",
        sa.Column("document_id", sa.UUID(), nullable=False),
        sa.Column("document_revision", sa.Integer(), nullable=False),
        sa.Column("prospective", sa.Boolean(), nullable=False),
        sa.Column("asset", sa.Text(), nullable=False),
        sa.Column("horizon", sa.SmallInteger(), nullable=False),
        sa.Column("policy_version", sa.Text(), nullable=False),
        sa.Column("calendar_version", sa.Text(), nullable=False),
        sa.Column("vintage_id", sa.UUID(), nullable=False),
        sa.Column("anchor", sa.DateTime(timezone=True), nullable=True),
        sa.Column("return_id", sa.UUID(), nullable=True),
        sa.Column("anchor_reason", sa.Text(), nullable=True),
        sa.Column("inputs", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.CheckConstraint(
            "(return_id IS NOT NULL AND anchor IS NOT NULL AND anchor_reason IS NULL) OR (return_id IS NULL AND anchor IS NULL AND anchor_reason = 'calendar_out_of_range')",
            name=op.f("ck_reaction_labels_anchor_identity"),
        ),
        sa.CheckConstraint("document_revision >= 1", name=op.f("ck_reaction_labels_revision")),
        sa.CheckConstraint(
            "horizon IN (1, 3, 5, 10, 20, 60)", name=op.f("ck_reaction_labels_horizon")
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_reaction_labels_document_id_documents"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["policy_version", "calendar_version"],
            ["reaction_contracts.policy_version", "reaction_contracts.calendar_version"],
            name=op.f("fk_reaction_labels_policy_version_reaction_contracts"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            [
                "return_id",
                "asset",
                "anchor",
                "horizon",
                "policy_version",
                "calendar_version",
                "vintage_id",
            ],
            [
                "reaction_returns.id",
                "reaction_returns.asset",
                "reaction_returns.anchor",
                "reaction_returns.horizon",
                "reaction_returns.policy_version",
                "reaction_returns.calendar_version",
                "reaction_returns.vintage_id",
            ],
            name=op.f("fk_reaction_labels_return_id_reaction_returns"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["vintage_id"],
            ["price_vintages.id"],
            name=op.f("fk_reaction_labels_vintage_id_price_vintages"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint(
            "document_id",
            "document_revision",
            "prospective",
            "asset",
            "horizon",
            "policy_version",
            "calendar_version",
            "vintage_id",
            name=op.f("pk_reaction_labels"),
        ),
    )
    op.execute(
        "CREATE TRIGGER reaction_contracts_append_only BEFORE UPDATE OR DELETE ON reaction_contracts FOR EACH ROW EXECUTE FUNCTION mi_forbid_mutation()"
    )
    op.execute(
        "CREATE TRIGGER reaction_contracts_no_truncate BEFORE TRUNCATE ON reaction_contracts FOR EACH STATEMENT EXECUTE FUNCTION mi_forbid_mutation()"
    )
    op.execute(
        "CREATE TRIGGER reaction_returns_append_only BEFORE UPDATE OR DELETE ON reaction_returns FOR EACH ROW EXECUTE FUNCTION mi_forbid_mutation()"
    )
    op.execute(
        "CREATE TRIGGER reaction_returns_no_truncate BEFORE TRUNCATE ON reaction_returns FOR EACH STATEMENT EXECUTE FUNCTION mi_forbid_mutation()"
    )
    op.execute(
        "CREATE TRIGGER reaction_evaluations_append_only BEFORE UPDATE OR DELETE ON reaction_evaluations FOR EACH ROW EXECUTE FUNCTION mi_forbid_mutation()"
    )
    op.execute(
        "CREATE TRIGGER reaction_evaluations_no_truncate BEFORE TRUNCATE ON reaction_evaluations FOR EACH STATEMENT EXECUTE FUNCTION mi_forbid_mutation()"
    )
    op.execute(
        "CREATE TRIGGER reaction_labels_append_only BEFORE UPDATE OR DELETE ON reaction_labels FOR EACH ROW EXECUTE FUNCTION mi_forbid_mutation()"
    )
    op.execute(
        "CREATE TRIGGER reaction_labels_no_truncate BEFORE TRUNCATE ON reaction_labels FOR EACH STATEMENT EXECUTE FUNCTION mi_forbid_mutation()"
    )


def downgrade() -> None:
    op.drop_table("reaction_labels")
    op.drop_table("reaction_evaluations")
    op.drop_table("reaction_returns")
    op.drop_table("reaction_contracts")
