"""A publisher-wide recovery feed cannot silently broaden a section source's scope."""

from __future__ import annotations

import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.rss import RssCollector
from mi.db.models import Document

from .conftest import add_source
from .test_recovery_crawl import BASE, FixtureClient


@pytest.mark.db
def test_feed_item_scope_filters_metadata_even_when_full_text_is_disabled(engine: Engine, settings):
    feed = (
        '<rss version="2.0"><channel><title>Publisher</title>'
        "<item><guid>research</guid><title>Research</title><link>https://research.example/research/outlook</link><description>Growth outlook</description></item>"
        "<item><guid>corporate</guid><title>Corporate</title><link>https://research.example/careers/job</link><description>Job listing</description></item>"
        "<item><guid>no-link</guid><title>No link</title><description>Missing scope</description></item>"
        "</channel></rss>"
    )
    ref = add_source(
        engine,
        "scoped-feed",
        BASE + "/feed.xml",
        source_type="rss",
        config={
            "fetch_full_text": False,
            "extract": {"item_link_allow": [r"https://research\.example/research/.+"]},
        },
    )
    client = FixtureClient({BASE + "/feed.xml": (feed, "application/rss+xml")})
    result = RssCollector(engine, ref, BlobStore(settings), client=client).run()
    assert result.status == "ok" and result.stats.documents_seen == 1
    with Session(engine) as s:
        docs = list(s.scalars(select(Document).where(Document.source_id == ref.id)))
        assert [d.title for d in docs] == ["Research"]
    assert client.seen == [BASE + "/feed.xml"]


@pytest.mark.db
def test_invalid_feed_item_scope_is_rejected_before_any_fetch(engine: Engine, settings):
    ref = add_source(
        engine,
        "bad-scope",
        BASE + "/feed.xml",
        source_type="rss",
        config={"extract": {"item_link_allow": ["["]}},
    )
    client = FixtureClient({})
    result = RssCollector(engine, ref, BlobStore(settings), client=client).run()
    assert result.status == "error" and "invalid feed item scope" in result.error
    assert client.seen == []
