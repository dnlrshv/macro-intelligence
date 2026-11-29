"""Bound persisted legacy availability by MI ingestion/recovery time.

Revision ID: 0009
Revises: 0008
Create Date: 2026-11-12
"""

from __future__ import annotations

from alembic import op

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: tuple[str, ...] | None = None
depends_on: tuple[str, ...] | None = None


def upgrade() -> None:
    # The legacy writer recorded its latest MI import in ingested_at, even for
    # recovered/revised text whose availability was left at upstream discovery.
    # For older rows 0008 initialized ingested_at at migration time. Without a
    # retained content history this repair must err late, including metadata-only
    # reimports, rather than expose today's text in historical retrieval.
    op.execute(
        "UPDATE documents SET available_at = ingested_at"
        " WHERE meta ? 'legacy' AND available_at < ingested_at"
    )


def downgrade() -> None:
    # Old availability cannot be reconstructed safely; keep the repaired timestamps.
    pass
