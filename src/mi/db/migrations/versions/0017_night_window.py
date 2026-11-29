"""Durable light-poll pacing and checkpointed queue attempts.

Revision ID: 0017
Revises: 0016
"""

import sqlalchemy as sa
from alembic import op

revision = "0017"
down_revision = "0016"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "jobs", sa.Column("window_deferred_until", sa.DateTime(timezone=True), nullable=True)
    )
    op.execute("ALTER TYPE job_attempt_outcome ADD VALUE IF NOT EXISTS 'deferred'")
    op.create_table(
        "collector_poll_slots",
        sa.Column(
            "source_id",
            sa.UUID(),
            sa.ForeignKey("sources.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("last_started_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade():
    op.drop_column("jobs", "window_deferred_until")
    op.drop_table("collector_poll_slots")
    op.execute("UPDATE job_attempts SET outcome='failed' WHERE outcome::text='deferred'")
    op.execute("ALTER TABLE job_attempts ALTER COLUMN outcome DROP DEFAULT")
    op.execute("ALTER TYPE job_attempt_outcome RENAME TO job_attempt_outcome_old")
    op.execute(
        "CREATE TYPE job_attempt_outcome AS ENUM ('running', 'done', 'failed', 'blocked', 'expired')"
    )
    op.execute(
        "ALTER TABLE job_attempts ALTER COLUMN outcome TYPE job_attempt_outcome USING outcome::text::job_attempt_outcome"
    )
    op.execute(
        "ALTER TABLE job_attempts ALTER COLUMN outcome SET DEFAULT 'running'::job_attempt_outcome"
    )
    op.execute("DROP TYPE job_attempt_outcome_old")
