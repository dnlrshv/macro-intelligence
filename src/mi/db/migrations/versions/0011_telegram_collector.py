"""Per-channel Telegram collector state: cursor, FloodWait deadline, and stop status.

Revision ID: 0011
Revises: 0010
Create Date: 2026-11-12
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: tuple[str, ...] | None = None
depends_on: tuple[str, ...] | None = None


def upgrade() -> None:
    op.create_table(
        "telegram_channel_state",
        sa.Column("source_id", sa.UUID(), nullable=False),
        sa.Column("channel", sa.Text(), nullable=False),
        sa.Column("last_message_id", sa.BigInteger(), nullable=True),
        sa.Column("backfill_floor_id", sa.BigInteger(), nullable=True),
        sa.Column("backfill_completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("flood_wait_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", sa.Text(), server_default="ok", nullable=False),
        sa.Column("stop_reason", sa.Text(), nullable=True),
        sa.Column("stopped_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('ok', 'flood_wait', 'auth_error', 'banned', 'error')",
            name=op.f("ck_telegram_channel_state_status"),
        ),
        sa.CheckConstraint(
            "last_message_id IS NULL OR last_message_id >= 0",
            name=op.f("ck_telegram_channel_state_last_message_id_nonneg"),
        ),
        sa.CheckConstraint(
            "backfill_floor_id IS NULL OR backfill_floor_id >= 0",
            name=op.f("ck_telegram_channel_state_backfill_floor_id_nonneg"),
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_telegram_channel_state_source_id_sources"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("source_id", name=op.f("pk_telegram_channel_state")),
    )


def downgrade() -> None:
    op.drop_table("telegram_channel_state")
