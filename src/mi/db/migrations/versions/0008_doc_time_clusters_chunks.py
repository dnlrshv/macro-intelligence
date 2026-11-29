"""Document time provenance, revision tracking, and cross-source story cluster columns.

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-11
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: tuple[str, ...] | None = None
depends_on: tuple[str, ...] | None = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("published_at_tz", sa.Text(), nullable=True))
    op.add_column(
        "documents",
        sa.Column(
            "ingested_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.add_column("documents", sa.Column("edited_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column(
        "documents",
        sa.Column("forward_origin_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column(
            "content_version",
            sa.Integer(),
            server_default=sa.text("1"),
            nullable=False,
        ),
    )
    op.add_column("documents", sa.Column("story_cluster_id", sa.Text(), nullable=True))
    op.create_check_constraint(
        "content_version_positive",
        "documents",
        "content_version >= 1",
    )
    op.create_index("ix_documents_story_cluster_id", "documents", ["story_cluster_id"])


def downgrade() -> None:
    op.drop_index("ix_documents_story_cluster_id", table_name="documents")
    op.drop_constraint("content_version_positive", "documents", type_="check")
    op.drop_column("documents", "story_cluster_id")
    op.drop_column("documents", "content_version")
    op.drop_column("documents", "forward_origin_at")
    op.drop_column("documents", "edited_at")
    op.drop_column("documents", "ingested_at")
    op.drop_column("documents", "published_at_tz")
