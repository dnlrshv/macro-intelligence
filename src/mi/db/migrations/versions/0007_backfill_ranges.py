"""Durable progress for paced, source-scoped archival backfills."""

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "backfill_ranges",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("source_id", sa.UUID(), nullable=False),
        sa.Column("date_from", sa.Date(), nullable=False),
        sa.Column("date_to", sa.Date(), nullable=False),
        sa.Column("state", sa.Text(), server_default="queued", nullable=False),
        sa.Column("documents_seen", sa.Integer(), server_default="0", nullable=False),
        sa.Column("documents_new", sa.Integer(), server_default="0", nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("date_to >= date_from", name="date_order"),
        sa.CheckConstraint("state IN ('queued', 'running', 'done', 'failed')", name="state"),
        sa.CheckConstraint("documents_seen >= 0 AND documents_new >= 0", name="counts_nonnegative"),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("source_id", "date_from", "date_to", name="uq_backfill_source_range"),
    )
    op.create_index("ix_backfill_ranges_state", "backfill_ranges", ["state", "date_from"])
    op.create_index("ix_backfill_ranges_source_id", "backfill_ranges", ["source_id"])


def downgrade() -> None:
    op.drop_table("backfill_ranges")
