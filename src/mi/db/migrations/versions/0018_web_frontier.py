"""Mutable resume cursor of a bounded web visit (keeps URL credentials out of events).

Also clears the page validators that visits before Q10a stored for sitemap-like URLs. A sitemap
index no longer keeps validators (its child sitemaps change on their own, so its 304 says
nothing about them), but a row stored earlier for an index root, or for a nested index reached
as a page, would still answer 304 under an unchanged crawl config and hide what the children
gained. The rows are a conditional-GET cache: each cleared URL costs one unconditional fetch on
its next visit (an RSS feed with such a URL too). Document rows keep their validators.

Revision ID: 0018
Revises: 0017
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0018"
down_revision = "0017"
branch_labels = None
depends_on = None

# Page rows (no document) of URLs that look like sitemaps: an ``.xml`` path (the only children
# a crawl follows from an index) or ``sitemap`` anywhere in the URL.
CLEAR_SITEMAP_VALIDATORS = """
DELETE FROM fetch_state
WHERE document_id IS NULL
  AND (split_part(url_key, '?', 1) ILIKE '%.xml' OR url_key ILIKE '%sitemap%')
"""


def upgrade():
    op.create_table(
        "web_frontier",
        sa.Column(
            "source_id",
            sa.UUID(),
            sa.ForeignKey("sources.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("config_sha", sa.Text(), nullable=False),
        sa.Column(
            "state",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.execute(sa.text(CLEAR_SITEMAP_VALIDATORS))


def downgrade():
    # the cleared validators are a cache: the next fetch of each URL stores them again
    op.drop_table("web_frontier")
