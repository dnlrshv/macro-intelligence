"""Provider Batch API delivery for paid seats: batch jobs, their requests, ledger links (Q9d).

- ``llm_batch_jobs``: one provider batch (OpenAI Batch or Anthropic Message Batches) with its
  provider batch id, the guarded path and SHA-256 of the exact request lines, and its state.
- ``llm_batch_requests``: one request line of a job (its documents, reservation and call id);
  ingested at most once.
- ``llm_cost_ledger`` accepts ``delivery = 'batch'`` and links a batch reservation (and a
  billing stop a batch reported) to its request and provider batch: the same USD ledger,
  monthly budgets and weekly caps as synchronous calls.
- ``llm_calls.provider_batch_id``: the provider batch a logged call belongs to.

Revision ID: 0020
Revises: 0019
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0020"
down_revision = "0019"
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


def upgrade() -> None:
    op.add_column("llm_calls", sa.Column("provider_batch_id", sa.Text(), nullable=True))
    op.create_index(op.f("ix_llm_calls_provider_batch_id"), "llm_calls", ["provider_batch_id"])

    op.add_column("llm_cost_ledger", sa.Column("batch_request_id", sa.UUID(), nullable=True))
    op.add_column("llm_cost_ledger", sa.Column("provider_batch_id", sa.Text(), nullable=True))
    op.drop_constraint(op.f("ck_llm_cost_ledger_delivery"), "llm_cost_ledger", type_="check")
    op.create_check_constraint(
        op.f("ck_llm_cost_ledger_delivery"), "llm_cost_ledger", "delivery IN ('sync', 'batch')"
    )
    op.create_index(
        op.f("ix_llm_cost_ledger_batch_request_id"), "llm_cost_ledger", ["batch_request_id"]
    )

    op.create_table(
        "llm_batch_jobs",
        _id(),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("account", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("seat", sa.Text(), nullable=True),
        sa.Column("task", sa.Text(), nullable=False),
        sa.Column("prompt_sha", sa.Text(), nullable=True),
        sa.Column("schema_version", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), server_default=sa.text("'prepared'"), nullable=False),
        sa.Column("provider_batch_id", sa.Text(), nullable=True),
        sa.Column("input_file_id", sa.Text(), nullable=True),
        sa.Column("output_file_id", sa.Text(), nullable=True),
        sa.Column("error_file_id", sa.Text(), nullable=True),
        sa.Column("request_lines_path", sa.Text(), nullable=False),
        sa.Column("request_lines_sha256", sa.String(64), nullable=False),
        sa.Column("request_count", sa.Integer(), nullable=False),
        sa.Column("reserved_usd", USD, server_default=sa.text("0"), nullable=False),
        sa.Column(
            "provider_status",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("error", sa.Text(), nullable=True),
        _ts("submitted_at", nullable=True),
        _ts("last_polled_at", nullable=True),
        _ts("ended_at", nullable=True),
        _ts("ingested_at", nullable=True),
        _ts("created_at"),
        _ts("updated_at"),
        sa.CheckConstraint(
            "status IN ('prepared', 'submitted', 'ended', 'ingested', 'failed', 'cancelled', "
            "'expired')",
            name=op.f("ck_llm_batch_jobs_status"),
        ),
        sa.CheckConstraint(
            "request_lines_sha256 ~ '^[0-9a-f]{64}$'",
            name=op.f("ck_llm_batch_jobs_request_lines_sha256_hex"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_llm_batch_jobs")),
        sa.UniqueConstraint("provider_batch_id", name=op.f("uq_llm_batch_jobs_provider_batch_id")),
    )
    op.create_index(op.f("ix_llm_batch_jobs_seat"), "llm_batch_jobs", ["seat"])
    op.create_index(op.f("ix_llm_batch_jobs_status"), "llm_batch_jobs", ["status"])

    op.create_table(
        "llm_batch_requests",
        _id(),
        sa.Column("job_id", sa.UUID(), nullable=False),
        sa.Column("custom_id", sa.Text(), nullable=False),
        sa.Column(
            "document_ids",
            postgresql.ARRAY(sa.UUID()),
            server_default=sa.text("'{}'::uuid[]"),
            nullable=False,
        ),
        sa.Column("reservation_id", sa.UUID(), nullable=True),
        sa.Column("status", sa.Text(), server_default=sa.text("'pending'"), nullable=False),
        sa.Column("call_id", sa.UUID(), nullable=True),
        sa.Column("usd", USD, nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        _ts("ingested_at", nullable=True),
        _ts("created_at"),
        _ts("updated_at"),
        sa.CheckConstraint(
            "status IN ('pending', 'succeeded', 'errored', 'expired', 'canceled', 'ingested')",
            name=op.f("ck_llm_batch_requests_status"),
        ),
        sa.ForeignKeyConstraint(
            ["job_id"],
            ["llm_batch_jobs.id"],
            name=op.f("fk_llm_batch_requests_job_id_llm_batch_jobs"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["reservation_id"],
            ["llm_cost_ledger.id"],
            name=op.f("fk_llm_batch_requests_reservation_id_llm_cost_ledger"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_llm_batch_requests")),
        sa.UniqueConstraint(
            "job_id", "custom_id", name=op.f("uq_llm_batch_requests_job_id_custom_id")
        ),
    )
    op.create_index(op.f("ix_llm_batch_requests_job_id"), "llm_batch_requests", ["job_id"])


def downgrade() -> None:
    op.drop_table("llm_batch_requests")
    op.drop_table("llm_batch_jobs")
    op.drop_index(op.f("ix_llm_cost_ledger_batch_request_id"), table_name="llm_cost_ledger")
    # Batch ledger rows cannot satisfy the synchronous-only constraint: the downgrade fails
    # (append-only ledger) rather than silently dropping paid history.
    op.drop_constraint(op.f("ck_llm_cost_ledger_delivery"), "llm_cost_ledger", type_="check")
    op.create_check_constraint(
        op.f("ck_llm_cost_ledger_delivery"), "llm_cost_ledger", "delivery = 'sync'"
    )
    op.drop_column("llm_cost_ledger", "provider_batch_id")
    op.drop_column("llm_cost_ledger", "batch_request_id")
    op.drop_index(op.f("ix_llm_calls_provider_batch_id"), table_name="llm_calls")
    op.drop_column("llm_calls", "provider_batch_id")
