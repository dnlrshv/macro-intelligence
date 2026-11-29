"""Paid API seats: LLM call log metadata and the USD cost ledger (Q9b).

Synchronous provider calls only. Provider Batch API jobs are item Q9d-batch-apis, which adds
its own tables and columns in a later revision.

Revision ID: 0019
Revises: 0018
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0019"
down_revision = "0018"
branch_labels = None
depends_on = None

USD = sa.Numeric(14, 6)


def _id() -> sa.Column:
    return sa.Column("id", sa.UUID(), server_default=sa.text("mi_uuid7()"), nullable=False)


def _ts(name: str, *, nullable: bool = False) -> sa.Column:
    if nullable:
        return sa.Column(name, sa.DateTime(timezone=True), nullable=True)
    return sa.Column(
        name, sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
    )


def _jsonb(name: str, default: str = "'{}'::jsonb") -> sa.Column:
    return sa.Column(
        name,
        postgresql.JSONB(astext_type=sa.Text()),
        server_default=sa.text(default),
        nullable=False,
    )


def _tokens(nullable: bool) -> list[sa.Column]:
    names = (
        "input_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "output_tokens",
        "reasoning_tokens",
    )
    if nullable:
        return [sa.Column(n, sa.Integer(), nullable=True) for n in names]
    return [sa.Column(n, sa.Integer(), server_default=sa.text("0"), nullable=False) for n in names]


def _append_only(table: str) -> None:
    op.execute(
        f"CREATE TRIGGER {table}_append_only BEFORE UPDATE OR DELETE ON {table} "
        "FOR EACH ROW EXECUTE FUNCTION mi_forbid_mutation()"
    )
    op.execute(
        f"CREATE TRIGGER {table}_no_truncate BEFORE TRUNCATE ON {table} "
        "FOR EACH STATEMENT EXECUTE FUNCTION mi_forbid_mutation()"
    )


def upgrade() -> None:
    op.create_table(
        "llm_calls",
        _id(),
        sa.Column("request_id", sa.Text(), nullable=False),
        sa.Column("attempt", sa.Integer(), nullable=False),
        sa.Column("task", sa.Text(), nullable=False),
        sa.Column("seat", sa.Text(), nullable=True),
        sa.Column("run_id", sa.Text(), nullable=True),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("mode", sa.Text(), nullable=False),
        sa.Column("delivery", sa.Text(), nullable=False),
        sa.Column("requested_model", sa.Text(), nullable=False),
        sa.Column("resolved_model", sa.Text(), nullable=True),
        sa.Column("provider_request_id", sa.Text(), nullable=True),
        sa.Column("effort", sa.Text(), nullable=True),
        _jsonb("reasoning_settings"),
        sa.Column("prompt_sha", sa.Text(), nullable=True),
        sa.Column("schema_version", sa.Text(), nullable=True),
        _jsonb("document_refs", "'[]'::jsonb"),
        *_tokens(nullable=True),
        sa.Column("usd", USD, nullable=True),
        sa.Column("price_version", sa.Text(), nullable=True),
        sa.Column("latency_ms", sa.BigInteger(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False),
        _jsonb("validation_errors", "'[]'::jsonb"),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("body_path", sa.Text(), nullable=True),
        _ts("created_at"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_llm_calls")),
    )
    op.create_index(op.f("ix_llm_calls_request_id"), "llm_calls", ["request_id"])
    op.create_index(op.f("ix_llm_calls_seat"), "llm_calls", ["seat"])
    _append_only("llm_calls")

    op.create_table(
        "llm_cost_ledger",
        _id(),
        sa.Column("entry", sa.Text(), nullable=False),
        sa.Column("reservation_id", sa.UUID(), nullable=True),
        sa.Column("account", sa.Text(), nullable=False),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("seat", sa.Text(), nullable=True),
        sa.Column("run_id", sa.Text(), nullable=True),
        # MI logical request of the reserved call (all repair attempts share it).
        sa.Column("request_id", sa.Text(), nullable=True),
        sa.Column("delivery", sa.Text(), server_default=sa.text("'sync'"), nullable=False),
        sa.Column("call_id", sa.UUID(), nullable=True),
        # Reserve rows: the documents the call is for, written before it is dispatched.
        _jsonb("document_refs", "'[]'::jsonb"),
        sa.Column("provider_request_id", sa.Text(), nullable=True),
        *_tokens(nullable=False),
        sa.Column("usd", USD, server_default=sa.text("0"), nullable=False),
        sa.Column("price_version", sa.Text(), nullable=True),
        sa.Column("period_month", sa.Text(), nullable=False),
        sa.Column("period_week", sa.Text(), nullable=False),
        # Earliest periods a settlement can belong to (its reservation's), when it was observed
        # in a later month/ISO week: it counts in every period of that span.
        sa.Column("possible_month_from", sa.Text(), nullable=True),
        sa.Column("possible_week_from", sa.Text(), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        _ts("created_at"),
        sa.CheckConstraint(
            "entry IN ('reserve', 'settle', 'release', 'block', 'unblock')",
            name=op.f("ck_llm_cost_ledger_entry"),
        ),
        sa.CheckConstraint("delivery = 'sync'", name=op.f("ck_llm_cost_ledger_delivery")),
        sa.CheckConstraint("usd >= 0", name=op.f("ck_llm_cost_ledger_usd_nonnegative")),
        sa.CheckConstraint(
            "period_month ~ '^[0-9]{4}-[0-9]{2}$'",
            name=op.f("ck_llm_cost_ledger_period_month_format"),
        ),
        sa.CheckConstraint(
            "(entry IN ('settle', 'release')) = (reservation_id IS NOT NULL)",
            name=op.f("ck_llm_cost_ledger_reservation_link"),
        ),
        sa.ForeignKeyConstraint(
            ["reservation_id"],
            ["llm_cost_ledger.id"],
            name=op.f("fk_llm_cost_ledger_reservation_id_llm_cost_ledger"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_llm_cost_ledger")),
    )
    op.create_index(
        "ix_llm_cost_ledger_one_close_per_reservation",
        "llm_cost_ledger",
        ["reservation_id"],
        unique=True,
        postgresql_where=sa.text("entry IN ('settle', 'release')"),
    )
    op.create_index(
        "ix_llm_cost_ledger_account_period", "llm_cost_ledger", ["account", "period_month"]
    )
    op.create_index("ix_llm_cost_ledger_seat_week", "llm_cost_ledger", ["seat", "period_week"])
    op.create_index(op.f("ix_llm_cost_ledger_request_id"), "llm_cost_ledger", ["request_id"])
    _append_only("llm_cost_ledger")


def downgrade() -> None:
    op.drop_table("llm_cost_ledger")
    op.drop_table("llm_calls")
