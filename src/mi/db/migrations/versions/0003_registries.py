"""Registry entity clustering and OpenFIGI lookup cache.

Revision ID: 0003
Revises: 0002
Create Date: 2026-10-30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # These columns remain nullable for legacy target writers. Seed ingestion validates them.
    op.create_table(
        "unmapped_entities",
        sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False),
        sa.Column("entity_kind", sa.Text(), nullable=False),
        sa.Column("normalized_name", sa.Text(), nullable=False),
        sa.Column("display_name", sa.Text(), nullable=False),
        sa.Column("sightings", sa.Integer(), server_default=sa.text("1"), nullable=False),
        sa.Column(
            "examples", sa.ARRAY(sa.Text()), server_default=sa.text("'{}'::text[]"), nullable=False
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_unmapped_entities")),
        sa.UniqueConstraint(
            "entity_kind",
            "normalized_name",
            name=op.f("uq_unmapped_entities_entity_kind_normalized_name"),
        ),
    )
    op.create_table(
        "openfigi_cache",
        sa.Column("query_key", sa.Text(), nullable=False),
        sa.Column("figi", sa.Text(), nullable=False),
        sa.Column("ticker", sa.Text(), nullable=True),
        sa.Column("name", sa.Text(), nullable=True),
        sa.Column("exchange", sa.Text(), nullable=True),
        sa.Column(
            "cached_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.PrimaryKeyConstraint("query_key", name=op.f("pk_openfigi_cache")),
    )


def downgrade() -> None:
    op.drop_table("openfigi_cache")
    op.drop_table("unmapped_entities")
    op.alter_column("targets", "reference_period", existing_type=sa.Text(), nullable=True)
    op.alter_column("targets", "sign_convention", existing_type=sa.Text(), nullable=True)
    op.alter_column("targets", "unit", existing_type=sa.Text(), nullable=True)
