"""Collection state: per-source coverage and per-URL fetch validators (P5 web collectors).

Revision ID: 0002
Revises: 0001
Create Date: 2026-10-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "source_coverage",
        sa.Column("source_id", sa.UUID(), nullable=False),
        sa.Column("last_attempt_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_success_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_new_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_status", sa.Text(), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("last_pages_fetched", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("last_not_modified", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("last_documents_seen", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("last_documents_new", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("runs", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column(
            "consecutive_failures", sa.Integer(), server_default=sa.text("0"), nullable=False
        ),
        sa.Column(
            "total_documents_new", sa.BigInteger(), server_default=sa.text("0"), nullable=False
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "last_status IN ('ok', 'partial', 'error')",
            name=op.f("ck_source_coverage_last_status"),
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_source_coverage_source_id_sources"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("source_id", name=op.f("pk_source_coverage")),
    )
    op.create_table(
        "fetch_state",
        sa.Column("source_id", sa.UUID(), nullable=False),
        sa.Column("url_key", sa.Text(), nullable=False),
        sa.Column("etag", sa.Text(), nullable=True),
        sa.Column("last_modified", sa.Text(), nullable=True),
        sa.Column("content_sha256", sa.String(length=64), nullable=True),
        sa.Column("config_sha", sa.String(length=64), nullable=True),
        sa.Column("document_id", sa.UUID(), nullable=True),
        sa.Column("last_status_code", sa.SmallInteger(), nullable=True),
        sa.Column("last_fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "content_sha256 ~ '^[0-9a-f]{64}$'", name=op.f("ck_fetch_state_content_sha256_hex")
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_fetch_state_document_id_documents"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_fetch_state_source_id_sources"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("source_id", "url_key", name=op.f("pk_fetch_state")),
    )
    op.create_index(op.f("ix_fetch_state_document_id"), "fetch_state", ["document_id"])


def downgrade() -> None:
    op.drop_index(op.f("ix_fetch_state_document_id"), table_name="fetch_state")
    op.drop_table("fetch_state")
    op.drop_table("source_coverage")
