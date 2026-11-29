"""Bounded recovery crawls checkpoint their frontier, never starve URLs or ingest challenges."""

from __future__ import annotations

from collections import Counter

import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.http import HttpResponse
from mi.collectors.sources import CrawlConfig, SourceConfigError
from mi.collectors.web import WebCollector
from mi.db.models import Document, FetchState, WebFrontier

from .conftest import add_source, make_pdf

BASE = "https://research.example"


class FixtureClient:
    def __init__(self, routes, clock=None, step=0):
        self.routes, self.clock, self.step = routes, clock or [0.0], step
        self.seen = []

    def get(self, url, *args, **kwargs):
        self.seen.append(url)
        self.clock[0] += self.step
        body, ctype = self.routes[url]
        return HttpResponse(
            url, url, 200, {"content-type": ctype}, body.encode() if isinstance(body, str) else body
        )

    def close(self):
        pass


def frontier(engine, source_id):
    """The persisted resume cursor (a mutable row; the events carry counts only)."""
    with Session(engine) as s:
        return s.get(WebFrontier, source_id).state


@pytest.mark.db
def test_time_budget_resumes_pending_documents_without_revisiting_completed_prefix(
    engine: Engine, settings
):
    ref = add_source(engine, "budget", BASE + "/catalog", config={"crawl_budget_seconds": 3})
    client = FixtureClient(
        {
            BASE + "/catalog": (
                '<a href="/a.pdf">a</a><a href="/b.pdf">b</a><a href="/c.pdf">c</a>',
                "text/html",
            ),
            **{BASE + f"/{n}.pdf": (make_pdf(n), "application/pdf") for n in "abc"},
        },
        step=2,
    )
    first = WebCollector(
        engine, ref, BlobStore(settings), client=client, monotonic=lambda: client.clock[0]
    ).run()
    assert first.status == "partial" and first.stats.documents_seen == 1
    assert [t["url"] for t in frontier(engine, ref.id)["pending"]] == [
        BASE + "/b.pdf",
        BASE + "/c.pdf",
    ]
    second = WebCollector(
        engine, ref, BlobStore(settings), client=client, monotonic=lambda: client.clock[0]
    ).run()
    assert second.status == "ok" and second.stats.documents_seen == 2
    assert Counter(client.seen)[BASE + "/catalog"] == 1
    assert Counter(client.seen)[BASE + "/a.pdf"] == 1
    assert frontier(engine, ref.id)["pending"] == []
    with Session(engine) as s:
        assert len(list(s.scalars(select(Document).where(Document.source_id == ref.id)))) == 3
        assert (
            s.scalar(
                select(FetchState).where(
                    FetchState.source_id == ref.id, FetchState.document_id.is_(None)
                )
            )
            is None
        )


@pytest.mark.db
def test_selectors_and_bounded_pagination_keep_scope_and_resume_next_page(engine: Engine, settings):
    ref = add_source(
        engine,
        "pagination",
        BASE + "/catalog",
        config={
            "crawl_budget_seconds": 120,
            "extract": {
                "catalog_link_selector": "a.report",
                "pagination_selector": "a[rel=next]",
                "max_catalog_pages": 2,
                "capture_articles": True,
                "link_allow": [r"https://research\.example/research/.+"],
            },
        },
    )
    article = (
        "<html><title>Outlook</title><article><p>Growth and rates research.</p></article></html>"
    )
    client = FixtureClient(
        {
            BASE + "/catalog": (
                '<a href="/privacy">Privacy</a><a class="report" href="/research/one">One</a><a rel="next" href="/catalog?page=2">Next</a>',
                "text/html",
            ),
            BASE + "/catalog?page=2": (
                '<a class="report" href="/research/two">Two</a><a rel="next" href="https://other.example/page">external</a>',
                "text/html",
            ),
            BASE + "/research/one": (article, "text/html"),
            BASE + "/research/two": (article.replace("Outlook", "Rates"), "text/html"),
        }
    )
    first = WebCollector(engine, ref, BlobStore(settings), client=client).run()
    assert first.status == "partial" and first.stats.documents_seen == 1
    assert frontier(engine, ref.id)["pending"][0]["url"] == BASE + "/catalog?page=2"
    second = WebCollector(engine, ref, BlobStore(settings), client=client).run()
    assert second.status == "ok" and second.stats.documents_seen == 1
    assert client.seen == [
        BASE + "/catalog",
        BASE + "/research/one",
        BASE + "/catalog?page=2",
        BASE + "/research/two",
    ]


@pytest.mark.db
def test_sitemap_navigation_ignores_article_filter_but_stays_on_origin(engine: Engine, settings):
    ref = add_source(
        engine,
        "sitemap",
        BASE + "/sitemap.xml",
        config={
            "crawl_budget_seconds": 120,
            "extract": {
                "capture_articles": True,
                "link_allow": [r"https://research\.example/research/.+"],
            },
        },
    )
    client = FixtureClient(
        {
            BASE + "/sitemap.xml": (
                "<sitemapindex><sitemap><loc>https://research.example/posts.xml</loc></sitemap><sitemap><loc>https://other.example/posts.xml</loc></sitemap></sitemapindex>",
                "application/xml",
            ),
            BASE + "/posts.xml": (
                "<urlset><url><loc>https://research.example/research/outlook</loc></url><url><loc>https://research.example/privacy</loc></url></urlset>",
                "application/xml",
            ),
            BASE + "/research/outlook": (
                "<html><article><p>Rates outlook.</p></article></html>",
                "text/html",
            ),
        }
    )
    result = WebCollector(engine, ref, BlobStore(settings), client=client).run()
    assert result.status == "ok" and result.stats.documents_seen == 1
    assert client.seen == [BASE + "/sitemap.xml", BASE + "/posts.xml", BASE + "/research/outlook"]


@pytest.mark.db
def test_public_http_challenge_stops_whole_crawl_without_storing_shell(engine: Engine, settings):
    ref = add_source(
        engine, "challenge", BASE + "/catalog", config={"extract": {"capture_articles": True}}
    )
    client = FixtureClient(
        {
            BASE + "/catalog": ('<a href="/one">one</a><a href="/two">two</a>', "text/html"),
            BASE + "/one": ("<html><title>Just a moment...</title></html>", "text/html"),
        }
    )
    result = WebCollector(engine, ref, BlobStore(settings), client=client).run()
    assert result.status == "error" and result.stats.documents_seen == 0
    assert client.seen == [BASE + "/catalog", BASE + "/one"]
    assert "bot challenge" in result.error
    with Session(engine) as s:
        assert list(s.scalars(select(Document).where(Document.source_id == ref.id))) == []


@pytest.mark.parametrize(
    "config",
    [
        {"crawl_budget_seconds": 0},
        {"crawl_budget_seconds": float("nan")},
        {"extract": {"max_catalog_pages": 2}},
        {"extract": {"pagination_selector": "a.next"}},
        {"crawl_budget_seconds": 120, "extract": {"catalog_link_selector": "["}},
    ],
)
def test_invalid_budget_or_selector_fails_closed(config):
    with pytest.raises(SourceConfigError):
        CrawlConfig.from_config(config, BASE)


@pytest.mark.db
def test_sitemap_index_scope_excludes_non_research_children(engine: Engine, settings):
    ref = add_source(
        engine,
        "index-scope",
        BASE + "/sitemap.xml",
        config={
            "crawl_budget_seconds": 120,
            "extract": {
                "sitemap_allow": [r"https://research\.example/posts\.xml"],
                "link_allow": [r"https://research\.example/research/.+"],
                "capture_articles": True,
            },
        },
    )
    client = FixtureClient(
        {
            BASE + "/sitemap.xml": (
                "<sitemapindex><sitemap><loc>https://research.example/posts.xml</loc></sitemap><sitemap><loc>https://research.example/people.xml</loc></sitemap></sitemapindex>",
                "application/xml",
            ),
            BASE + "/posts.xml": (
                "<urlset><url><loc>https://research.example/research/outlook</loc></url></urlset>",
                "application/xml",
            ),
            BASE + "/research/outlook": (
                "<html><article><p>Rates outlook.</p></article></html>",
                "text/html",
            ),
        }
    )
    result = WebCollector(engine, ref, BlobStore(settings), client=client).run()
    assert result.status == "ok" and result.stats.documents_seen == 1
    assert BASE + "/people.xml" not in client.seen


def test_bounded_sources_do_not_spend_their_time_budget_on_hidden_http_retries(
    data_root, monkeypatch
):
    import uuid

    import httpx

    from mi.collectors import fetchers
    from mi.collectors.sources import SourceRef
    from mi.db.models import LicenseClass

    sent = []

    def respond(request):
        sent.append(str(request.url))
        return httpx.Response(503, text="temporarily unavailable")

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(fetchers, "scoped_transport", lambda *args: transport)
    ref = SourceRef(
        uuid.uuid4(),
        "bounded",
        "bounded",
        BASE + "/catalog",
        LicenseClass.PUBLIC,
        {"crawl_budget_seconds": 120, "request_delay_seconds": 0, "request_timeout_seconds": 20},
    )
    client = fetchers.build_fetcher(ref.crawl_config(), ref, data_root)
    try:
        with pytest.raises(httpx.HTTPStatusError):
            client.get(ref.url)
    finally:
        client.close()
    assert sent == [BASE + "/catalog"]
