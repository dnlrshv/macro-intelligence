"""Store Q3b price source, session, unit, and adjustment provenance.

Revision ID: 0015
Revises: 0014
Create Date: 2026-11-14
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0015"
down_revision: str | Sequence[str] | None = "0014"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "price_vintages",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("cutoff", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "manifest",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_price_vintages")),
    )
    op.execute(
        sa.text(
            "INSERT INTO price_vintages (id, source, cutoff, manifest) VALUES "
            "('00000000-0000-0000-0000-000000000001', 'legacy', now(), "
            '\'{"note":"pre-Q3b price rows; original source manifest unavailable"}\'::jsonb)'
        )
    )
    op.add_column("prices", sa.Column("vintage_id", postgresql.UUID(as_uuid=True), nullable=True))
    op.add_column("prices", sa.Column("basis", sa.Text(), nullable=True))
    op.add_column("prices", sa.Column("session", sa.Text(), nullable=True))
    op.add_column("prices", sa.Column("published_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("prices", sa.Column("valid_until", sa.DateTime(timezone=True), nullable=True))
    op.add_column("prices", sa.Column("unit", sa.Text(), nullable=True))
    op.add_column("prices", sa.Column("adjustment_factor", sa.Float(), nullable=True))
    op.execute(
        sa.text(
            "UPDATE prices SET vintage_id = '00000000-0000-0000-0000-000000000001' WHERE vintage_id IS NULL"
        )
    )
    op.alter_column(
        "prices",
        "vintage_id",
        existing_type=postgresql.UUID(as_uuid=True),
        nullable=False,
        server_default=sa.text("'00000000-0000-0000-0000-000000000001'::uuid"),
    )
    op.drop_constraint(op.f("pk_prices"), "prices", type_="primary")
    op.create_primary_key(
        op.f("pk_prices"),
        "prices",
        ["vendor", "symbol", "field", "as_of", "known_at", "vintage_id"],
    )
    op.create_index(op.f("ix_prices_vintage_id"), "prices", ["vintage_id"], unique=False)
    op.create_foreign_key(
        op.f("fk_prices_vintage_id_price_vintages"),
        "prices",
        "price_vintages",
        ["vintage_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.create_check_constraint(
        op.f("ck_prices_valid_until_after_as_of"),
        "prices",
        "valid_until IS NULL OR valid_until > as_of",
    )
    op.create_check_constraint(
        op.f("ck_prices_positive_adjustment_factor"),
        "prices",
        "adjustment_factor IS NULL OR adjustment_factor > 0",
    )
    for table in ("prices", "price_vintages"):
        op.execute(
            f"CREATE TRIGGER {table}_append_only BEFORE UPDATE OR DELETE ON {table} "
            "FOR EACH ROW EXECUTE FUNCTION mi_forbid_mutation()"
        )
        op.execute(
            f"CREATE TRIGGER {table}_no_truncate BEFORE TRUNCATE ON {table} "
            "FOR EACH STATEMENT EXECUTE FUNCTION mi_forbid_mutation()"
        )


def downgrade() -> None:
    """Collapse vintage collisions to the latest cutoff, creation time, then UUID.

    The 0014 schema cannot represent multiple vintages of the same revision. This
    lossy collapse is confined to the transactional schema downgrade; normal 0015
    writes remain append-only.
    """
    for table in ("prices", "price_vintages"):
        op.execute(f"DROP TRIGGER IF EXISTS {table}_no_truncate ON {table}")
        op.execute(f"DROP TRIGGER IF EXISTS {table}_append_only ON {table}")
    op.drop_constraint(op.f("ck_prices_positive_adjustment_factor"), "prices", type_="check")
    op.drop_constraint(op.f("ck_prices_valid_until_after_as_of"), "prices", type_="check")
    op.execute(
        sa.text(
            "WITH ranked AS ("
            " SELECT p.ctid AS row_id, row_number() OVER ("
            " PARTITION BY p.vendor, p.symbol, p.field, p.as_of, p.known_at"
            " ORDER BY v.cutoff DESC, v.created_at DESC, p.vintage_id DESC"
            " ) AS position"
            " FROM prices p JOIN price_vintages v ON v.id = p.vintage_id"
            ") DELETE FROM prices p USING ranked r"
            " WHERE p.ctid = r.row_id AND r.position > 1"
        )
    )
    op.drop_constraint(op.f("fk_prices_vintage_id_price_vintages"), "prices", type_="foreignkey")
    op.drop_constraint(op.f("pk_prices"), "prices", type_="primary")
    op.create_primary_key(
        op.f("pk_prices"), "prices", ["vendor", "symbol", "field", "as_of", "known_at"]
    )
    op.drop_index(op.f("ix_prices_vintage_id"), table_name="prices")
    for name in (
        "adjustment_factor",
        "unit",
        "valid_until",
        "published_at",
        "session",
        "basis",
        "vintage_id",
    ):
        op.drop_column("prices", name)
    op.drop_table("price_vintages")
