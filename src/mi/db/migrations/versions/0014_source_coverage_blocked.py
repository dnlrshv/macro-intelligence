"""Allow explicit ``blocked`` status in ``source_coverage`` (Q1e premium health).

Revision ID: 0014
Revises: 0013
Create Date: 2026-11-11
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0014"
down_revision: str | Sequence[str] | None = "0013"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint(
        op.f("ck_source_coverage_last_status"),
        "source_coverage",
        type_="check",
    )
    op.create_check_constraint(
        op.f("ck_source_coverage_last_status"),
        "source_coverage",
        "last_status IN ('ok', 'partial', 'error', 'blocked')",
    )


def downgrade() -> None:
    op.execute(
        sa.text("UPDATE source_coverage SET last_status = 'error' WHERE last_status = 'blocked'")
    )
    op.drop_constraint(
        op.f("ck_source_coverage_last_status"),
        "source_coverage",
        type_="check",
    )
    op.create_check_constraint(
        op.f("ck_source_coverage_last_status"),
        "source_coverage",
        "last_status IN ('ok', 'partial', 'error')",
    )
