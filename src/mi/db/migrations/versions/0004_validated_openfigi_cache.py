"""Store classification evidence for validated stock cache entries.

Revision ID: 0004
Revises: 0003
Create Date: 2026-10-30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | Sequence[str] | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Also repairs databases that already applied the original 0003 constraints.
    op.alter_column("targets", "unit", existing_type=sa.Text(), nullable=True)
    op.alter_column("targets", "sign_convention", existing_type=sa.Text(), nullable=True)
    op.alter_column("targets", "reference_period", existing_type=sa.Text(), nullable=True)
    op.add_column("openfigi_cache", sa.Column("market_sector", sa.Text(), nullable=True))
    op.add_column("openfigi_cache", sa.Column("security_type", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("openfigi_cache", "security_type")
    op.drop_column("openfigi_cache", "market_sector")
