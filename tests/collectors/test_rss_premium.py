"""Optional premium full text for RSS items through the stored session (Q10b, offline).

The feed is served by the local ``Site``; the premium article pages (www.wsj.com) are rendered
by the fake Playwright ``World``; the session is a synthetic storage_state under the data root.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, replace
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pytest
from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session

import mi.collectors.rss as rss_module
from mi.collectors import browser as browser_module
from mi.collectors.blobs import BlobStore
from mi.collectors.http import PoliteClient
from mi.collectors.premium import PremiumBudget, PremiumPolicy
from mi.collectors.rss import (
    RssCollector,
    RssConfigError,
    load_rss_config,
    parse_feed_xml,
    parse_rss_config,
)
from mi.collectors.scheduler import FULL_TEXT_JOB_KIND, RSS_JOB_KIND, work
from mi.collectors.sessions import save_session
from mi.collectors.sources import SourceRef
from mi.core.redistribution import is_premium_body
from mi.core.settings import Settings
from mi.db import queue
from mi.db.models import Document, Job, LicenseClass, Source
from mi.ops.window import WindowClosed

from .conftest import Site, add_source
from .fake_playwright import FakePage, World
from .test_probe import _full_article_html
from .test_rss import _rss2_xml

COOKIE = "SYNTHETIC-PREMIUM-COOKIE"
ARTICLE_SENTENCE = "Central bank balance sheet normalization"
LINKS = [f"https://www.wsj.com/articles/markets-story-{i}" for i in range(3)]
PAYWALL = (
    "<html><body><article><h1>Teaser</h1><p>"
    + "Markets moved sharply on the decision. " * 5
    + "</p><div class='paywall-barrier'>Subscribe to read</div></article></body></html>"
)


@pytest.fixture(autouse=True)
def _premium_hosts_are_public(monkeypatch: pytest.MonkeyPatch) -> None:
    """www.wsj.com would be resolved over DNS; stand in a public answer (no network)."""
    validate = rss_module._validate_article_destination

    def check(url: str) -> None:
        if urlparse(url).hostname == "www.wsj.com":
            return
        validate(url)

    monkeypatch.setattr(rss_module, "_validate_article_destination", check)


def _session(data_root: Path, *, days: float = 10.0) -> None:
    save_session(
        data_root,
        "wsj",
        {
            "cookies": [
                {
                    "name": "sso",
                    "value": COOKIE,
                    "domain": ".wsj.com",
                    "path": "/",
                    "expires": time.time() + days * 86_400.0,
                }
            ],
            "origins": [],
        },
    )


def _feed(site: Site, links: list[str] = LINKS) -> str:
    site.add(
        "/wsj.xml",
        _rss2_xml(
            *(
                (f"wsj-{i}", f"WSJ story {i}", link, f"Short teaser {i}.", "")
                for i, link in enumerate(links)
            )
        ),
        content_type="application/rss+xml",
    )
    return site.url("/wsj.xml")


def _source(engine: Engine, feed_url: str, premium: dict | None):
    config: dict = {"feed_url": feed_url, "request_delay_seconds": 0, "jitter_seconds": 0}
    if premium is not None:
        config["premium_full_text"] = premium
    return add_source(
        engine,
        "wsj_markets",
        feed_url,
        source_type="rss",
        license_class=LicenseClass.PREMIUM,
        config=config,
    )


def _world(links: list[str] = LINKS, html: str | None = None) -> World:
    world = World()
    for i, link in enumerate(links):
        world.page(link, html or _full_article_html(f"WSJ story {i}"))
    return world


def _docs(engine: Engine) -> dict[str, Document]:
    with Session(engine) as s:
        return {d.meta["external_id"]: d for d in s.scalars(select(Document))}


def _window_closes_after_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """The run starts inside the window; it has closed by the time items are processed."""
    calls = iter([True])
    monkeypatch.setattr(rss_module, "allowed", lambda *_a: next(calls, False))


@pytest.mark.db
def test_premium_full_text_is_off_by_default(
    engine: Engine, site: Site, settings: Settings, data_root: Path
) -> None:
    _session(data_root)
    world = _world()
    source = _source(engine, _feed(site), premium=None)
    result = RssCollector(
        engine, source, BlobStore(settings), playwright_factory=world.factory
    ).run()
    assert result.status == "ok" and result.stats.documents_new == 3
    assert world.started == 0 and world.urls == []  # no browser at all
    for doc in _docs(engine).values():
        assert doc.meta["full_text_fetched"] is False
        assert ARTICLE_SENTENCE not in (doc.clean_text or "")


@pytest.mark.db
def test_premium_full_text_reads_articles_through_the_stored_session(
    engine: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    _session(data_root)
    world = _world()
    source = _source(engine, _feed(site), premium={"enabled": True})
    result = RssCollector(
        engine, source, BlobStore(settings), playwright_factory=world.factory
    ).run()
    assert result.status == "ok", result.error
    assert world.urls == LINKS
    # one headed browser for the run, with the stored session as data
    assert world.started == 1 and len(world.browsers) == 1
    assert world.browsers[0].launch_kwargs["headless"] is False
    state = world.browsers[0].contexts[0].kwargs["storage_state"]
    assert state["cookies"][0]["value"] == COOKIE
    docs = _docs(engine)
    for doc in docs.values():
        assert doc.meta["full_text_fetched"] is True
        assert doc.meta["full_text_access"] == "premium_session"
        assert doc.meta["license_class"] == "premium"
        assert ARTICLE_SENTENCE in (doc.clean_text or "")
        blob = BlobStore(settings).path_for(doc.blob_sha)
        assert blob.is_file() and blob.resolve().is_relative_to(data_root.resolve())
    # credentials and paywalled text never reach logs
    assert COOKIE not in caplog.text and ARTICLE_SENTENCE not in caplog.text
    assert world.stopped == 1  # the session browser was closed with the run


@pytest.mark.db
def test_per_run_article_budget_leaves_the_rest_owed_for_the_next_run(
    engine: Engine, site: Site, settings: Settings, data_root: Path
) -> None:
    _session(data_root)
    world = _world()
    source = _source(engine, _feed(site), premium={"enabled": True, "max_articles": 2})
    first = RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory)
    assert first.run().status == "ok"
    assert world.urls == LINKS[:2]
    docs = _docs(engine)
    assert docs["wsj-2"].meta["full_text_fetched"] is False
    assert docs["wsj-2"].meta["full_text_fallback_reason"] == "premium_article_budget"

    second = RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory)
    assert second.run().status == "ok"
    assert world.urls == LINKS  # only the owed item, never the stored ones again
    assert _docs(engine)["wsj-2"].meta["full_text_fetched"] is True


@pytest.mark.db
def test_a_stored_premium_article_is_not_read_again_when_its_feed_entry_changes(
    engine: Engine, site: Site, settings: Settings, data_root: Path, allow_premium: bool
) -> None:
    from mi.core.redistribution import premium_bodies_allowed

    assert premium_bodies_allowed() is allow_premium
    _session(data_root)
    world = _world()
    feed_url = _feed(site)
    source = _source(engine, feed_url, premium={"enabled": True})
    RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory).run()
    assert world.urls == LINKS
    site.add(  # the publisher edits every title
        "/wsj.xml",
        _rss2_xml(
            *(
                (f"wsj-{i}", f"WSJ story {i} (updated)", link, f"Short teaser {i}.", "")
                for i, link in enumerate(LINKS)
            )
        ),
        content_type="application/rss+xml",
    )
    result = RssCollector(
        engine, source, BlobStore(settings), playwright_factory=world.factory
    ).run()
    assert result.status == "ok"
    assert world.urls == LINKS  # no premium request spent on stored articles
    for doc in _docs(engine).values():
        assert ARTICLE_SENTENCE in (doc.clean_text or "")
        assert is_premium_body(doc.meta) and doc.meta["license_class"] == "premium"


def _slow_pages(monkeypatch: pytest.MonkeyPatch, clock: list[float], seconds: float) -> list:
    """Every premium page takes ``seconds`` on ``clock``; a navigation given a shorter timeout
    fails when it runs out, as Playwright's does. Returns the timeouts (ms) navigations got."""
    original = FakePage.goto
    timeouts: list[float] = []

    def goto(self, url, wait_until="load", timeout=30000):
        timeouts.append(timeout)
        if timeout < seconds * 1000:
            clock[0] += timeout / 1000
            raise TimeoutError(f"Timeout {timeout}ms exceeded")
        clock[0] += seconds
        return original(self, url, wait_until=wait_until, timeout=timeout)

    monkeypatch.setattr(FakePage, "goto", goto)
    return timeouts


@pytest.mark.db
def test_per_run_wall_time_budget_also_ends_a_fetch_in_progress(
    engine: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``max_seconds`` bounds the run, not only when its last fetch starts: the second article
    starts at 20 s of a 30 s budget and its navigation is cut at 30 s, nothing of it kept."""
    _session(data_root)
    world = _world()
    source = _source(engine, _feed(site), premium={"enabled": True, "max_seconds": 30})
    clock = [0.0]
    budget = PremiumBudget(PremiumPolicy(enabled=True, max_seconds=30), monotonic=lambda: clock[0])
    timeouts = _slow_pages(monkeypatch, clock, 20.0)
    result = RssCollector(
        engine,
        source,
        BlobStore(settings),
        playwright_factory=world.factory,
        premium_budget=budget,
    ).run()
    assert result.status == "ok", result.error
    assert clock[0] <= 30.0  # the run ended at its deadline (it used to end at 40 s)
    assert timeouts == [30_000, 10_000]  # the second navigation got only what was left
    docs = _docs(engine)
    assert docs["wsj-0"].meta["full_text_fetched"] is True
    for owed in ("wsj-1", "wsj-2"):
        assert docs[owed].meta["full_text_fetched"] is False
        assert docs[owed].meta["full_text_fallback_reason"] == "premium_time_budget"
        assert ARTICLE_SENTENCE not in (docs[owed].clean_text or "")
        # running out of time is not a failed attempt of the article
        assert "premium_full_text_attempts" not in docs[owed].meta
    assert len(timeouts) == 2  # no third start after the deadline
    assert world.urls == LINKS[:1]  # the cut navigation delivered nothing


@pytest.mark.db
@pytest.mark.parametrize("first_run", ["article_budget", "session_missing"])
def test_an_unchanged_feed_never_strands_owed_premium_items(
    engine: Engine, site: Site, settings: Settings, data_root: Path, first_run: str
) -> None:
    """With a stable ETag, a run that leaves items owed (budget, missing session) must not let
    the next run's 304 skip them: the feed is acknowledged only once nothing is owed."""
    feed_url = _feed(site)
    site.routes["/wsj.xml"].etag = '"wsj-v1"'
    world = _world()
    if first_run == "article_budget":
        _session(data_root)
        source = _source(engine, feed_url, premium={"enabled": True, "max_articles": 1})
    else:
        source = _source(engine, feed_url, premium={"enabled": True})

    def run() -> None:
        result = RssCollector(
            engine, source, BlobStore(settings), playwright_factory=world.factory
        ).run()
        assert result.status == "ok", result.error

    run()
    if first_run == "article_budget":
        assert world.urls == LINKS[:1]
        run()
        assert world.urls == LINKS[:2]
        run()
    else:
        assert world.urls == []
        _session(data_root)  # the owner logs in again
        run()
    assert world.urls == LINKS
    assert all(d.meta["full_text_fetched"] for d in _docs(engine).values())
    # Nothing is owed any more: the feed's validators are kept and the next poll is a 304.
    run()
    assert site.hits("/wsj.xml")[-1].status == 304
    assert world.urls == LINKS


@pytest.mark.db
@pytest.mark.parametrize(
    ("days", "reason"),
    [(None, "premium_session_missing"), (0.5, "premium_session_expiring")],
    ids=["missing", "expiring"],
)
def test_missing_or_expiring_session_is_skipped_cleanly(
    engine: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    days: float | None,
    reason: str,
) -> None:
    if days is not None:
        _session(data_root, days=days)
    world = _world()
    source = _source(engine, _feed(site), premium={"enabled": True, "min_session_days": 1})
    result = RssCollector(
        engine, source, BlobStore(settings), playwright_factory=world.factory
    ).run()
    assert result.status == "ok" and result.error is None  # not a source error
    assert result.stats.documents_new == 3
    assert world.started == 0  # never launched a browser
    for doc in _docs(engine).values():
        assert doc.meta["full_text_fetched"] is False
        assert doc.meta["full_text_fallback_reason"] == reason


@pytest.mark.db
def test_paywall_stub_is_never_stored_as_full_text_and_retries_are_bounded(
    engine: Engine, site: Site, settings: Settings, data_root: Path
) -> None:
    _session(data_root)
    world = _world(LINKS[:1], html=PAYWALL)
    source = _source(engine, _feed(site, LINKS[:1]), premium={"enabled": True})
    for _ in range(5):
        RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory).run()
    doc = _docs(engine)["wsj-0"]
    assert doc.meta["full_text_fetched"] is False
    assert "Short teaser 0." in (doc.clean_text or "")
    assert doc.meta["premium_full_text_attempts"] == 3
    assert world.urls == LINKS[:1] * 3  # three attempts across runs, then left as summary


@pytest.mark.db
def test_premium_items_are_never_queued_for_daytime_or_deferred_fetches(
    engine: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _session(data_root)
    world = _world()
    source = _source(engine, _feed(site), premium={"enabled": True})
    _window_closes_after_start(monkeypatch)
    result = RssCollector(
        engine, source, BlobStore(settings), playwright_factory=world.factory
    ).run()
    assert result.status == "ok"
    assert world.started == 0
    with Session(engine) as s:
        assert (
            s.scalar(select(func.count()).select_from(Job).where(Job.kind == FULL_TEXT_JOB_KIND))
            == 0
        )
    assert {d.meta["full_text_fallback_reason"] for d in _docs(engine).values()} == {"night_window"}


@pytest.mark.db
def test_premium_rss_poll_is_refused_outside_the_night_window(
    engine: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import UTC, datetime

    from mi.ops import window

    monkeypatch.setattr(window, "utc_now", lambda: datetime(2026, 11, 15, 12, tzinfo=UTC))
    _session(data_root)
    world = _world()
    source = _source(engine, _feed(site), premium={"enabled": True})
    with pytest.raises(WindowClosed):
        RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory).run()
    assert world.started == 0 and site.paths() == []


@pytest.mark.db
def test_deferred_full_text_jobs_share_one_premium_budget(
    engine: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deferred ``collect.rss-fulltext`` jobs (e.g. queued before the source became premium)
    must not each get a fresh allowance: one worker run spends at most ``max_articles``."""
    _session(data_root)
    world = _world()
    feed_url = _feed(site)
    source = _source(engine, feed_url, premium={"enabled": True, "max_articles": 2})
    # Store the items first (window closing: summaries only, nothing fetched or queued).
    with monkeypatch.context() as mp:
        _window_closes_after_start(mp)
        RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory).run()
    items = parse_feed_xml(site.routes["/wsj.xml"].body, feed_url=feed_url)  # type: ignore[arg-type]
    for item in items:
        queue.enqueue(
            engine,
            FULL_TEXT_JOB_KIND,
            {"source_id": str(source.id), "slug": source.slug, "item": asdict(item)},
            idempotency_key=f"legacy:{item.external_id}",
        )
    monkeypatch.setattr(browser_module, "default_playwright", world.factory)
    out = work(engine, settings=settings, kinds=[FULL_TEXT_JOB_KIND])
    assert len(out.results) == 3
    assert world.urls == LINKS[:2]
    fetched = [d for d in _docs(engine).values() if d.meta["full_text_fetched"]]
    assert len(fetched) == 2
    # The job skipped for the allowance is still owed, not done (fetch_full_text is off here).
    states = _job_states(engine)
    assert states["legacy:wsj-0"][0] == states["legacy:wsj-1"][0] == "done"
    state, error = states["legacy:wsj-2"]
    assert state != "done" and "premium full text owed (premium_article_budget)" in error


def _job_states(engine: Engine) -> dict[str, tuple[str, str]]:
    with Session(engine) as s:
        return {
            job.idempotency_key: (job.state, job.last_error or "")
            for job in s.scalars(select(Job).where(Job.kind == FULL_TEXT_JOB_KIND))
        }


@pytest.mark.db
def test_a_deferred_job_skipped_for_a_missing_session_stays_owed(
    engine: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _world(LINKS[:1])
    feed_url = _feed(site, LINKS[:1])
    source = _source(engine, feed_url, premium={"enabled": True})
    with monkeypatch.context() as mp:
        _window_closes_after_start(mp)
        RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory).run()
    [item] = parse_feed_xml(site.routes["/wsj.xml"].body, feed_url=feed_url)  # type: ignore[arg-type]
    queue.enqueue(
        engine,
        FULL_TEXT_JOB_KIND,
        {"source_id": str(source.id), "slug": source.slug, "item": asdict(item)},
        idempotency_key="legacy:wsj-0",
    )
    monkeypatch.setattr(browser_module, "default_playwright", world.factory)
    [result] = work(engine, settings=settings, kinds=[FULL_TEXT_JOB_KIND]).results
    # Round 2: a skip is not a failed attempt (it was "error" here, and spent the job's retries).
    assert result.status == "skipped"
    assert world.started == 0  # no session: no browser
    state, error = _job_states(engine)["legacy:wsj-0"]
    assert state != "done" and "premium full text owed (premium_session_missing)" in error


@pytest.mark.db
def test_a_feed_poll_and_deferred_jobs_in_one_worker_share_one_premium_allowance(
    engine: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scheduled feed poll and a legacy deferred job of the same source, run by the same
    worker, spend one ``max_articles`` allowance between them, in either order."""
    _session(data_root)
    world = _world()
    feed_url = _feed(site)
    source = _source(engine, feed_url, premium={"enabled": True, "max_articles": 2})
    with monkeypatch.context() as mp:
        _window_closes_after_start(mp)  # store summaries only: all three items owed
        RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory).run()
    items = parse_feed_xml(site.routes["/wsj.xml"].body, feed_url=feed_url)  # type: ignore[arg-type]
    queue.enqueue(
        engine,
        FULL_TEXT_JOB_KIND,
        {"source_id": str(source.id), "slug": source.slug, "item": asdict(items[2])},
        idempotency_key="legacy:wsj-2",
    )
    queue.enqueue(
        engine,
        RSS_JOB_KIND,
        {"source_id": str(source.id), "slug": source.slug, "collector_kind": "rss"},
        idempotency_key="poll:wsj_markets",
    )
    monkeypatch.setattr(browser_module, "default_playwright", world.factory)
    out = work(engine, settings=settings, kinds=[RSS_JOB_KIND, FULL_TEXT_JOB_KIND])
    assert len(out.results) == 2
    assert len(world.urls) == 2  # not 2 for the poll plus 1 for the deferred job
    assert sum(bool(d.meta["full_text_fetched"]) for d in _docs(engine).values()) == 2


def test_owner_config_parses_and_validates_premium_full_text() -> None:
    base = {"slug": "wsj_markets", "name": "WSJ Markets", "url": "https://feeds.example.com/x"}
    cfg = parse_rss_config(
        {
            "feeds": [
                {
                    **base,
                    "license_class": "premium",
                    "premium_full_text": {"enabled": True, "max_articles": 5, "max_seconds": 300},
                }
            ]
        }
    )
    entry = cfg.feeds["wsj_markets"]
    assert entry.to_source_config()["premium_full_text"] == {
        "enabled": True,
        "max_articles": 5,
        "max_seconds": 300.0,
        "min_session_days": 1.0,
    }
    # absent: no key at all (off by default)
    plain = parse_rss_config({"feeds": [{**base, "license_class": "premium"}]})
    assert "premium_full_text" not in plain.feeds["wsj_markets"].to_source_config()
    with pytest.raises(RssConfigError, match="requires license_class premium"):
        parse_rss_config(
            {"feeds": [{**base, "license_class": "public", "premium_full_text": {"enabled": True}}]}
        )
    with pytest.raises(RssConfigError, match="unknown keys"):
        parse_rss_config(
            {"feeds": [{**base, "license_class": "premium", "premium_full_text": {"max": 1}}]}
        )
    with pytest.raises(RssConfigError, match="max_articles must be at least 1"):
        parse_rss_config(
            {
                "feeds": [
                    {
                        **base,
                        "license_class": "premium",
                        "premium_full_text": {"enabled": True, "max_articles": 0},
                    }
                ]
            }
        )


def test_commented_premium_example_in_the_shipped_template_is_valid() -> None:
    import yaml

    template = Path(__file__).resolve().parents[2] / "config" / "rss-feeds.example.yaml"
    text = template.read_text(encoding="utf-8")
    block = text[text.index("  # - slug: wsj_markets_rss") :]
    uncommented = "\n".join(line.replace("  # ", "  ", 1) for line in block.splitlines())
    defaults = yaml.safe_load(text)["defaults"]
    cfg = parse_rss_config({"defaults": defaults, "feeds": yaml.safe_load(uncommented)})
    entry = cfg.feeds["wsj_markets_rss"]
    assert entry.license_class is LicenseClass.PREMIUM
    assert entry.to_source_config()["premium_full_text"]["enabled"] is False  # off by default
    # It is the shipped wsj_markets_rss feed written out with the block, so replacing that
    # feed's line changes nothing else; a `wsj_markets` slug would collide with the web source
    # of that name, which sync-rss protects (leaves untouched) instead of creating the feed.
    shipped = load_rss_config(template).feeds["wsj_markets_rss"]
    assert replace(entry, premium_full_text=None) == shipped


def _edition(site: Site, indexes: list[int], *, etag: str) -> None:
    """Serve a feed edition listing ``LINKS[i]`` for each index (stable ids ``wsj-{i}``)."""
    site.add(
        "/wsj.xml",
        _rss2_xml(
            *((f"wsj-{i}", f"WSJ story {i}", LINKS[i], f"Short teaser {i}.", "") for i in indexes)
        ),
        content_type="application/rss+xml",
        etag=etag,
    )


@pytest.mark.db
def test_an_owed_item_is_still_fetched_once_the_feed_rotates_it_out(
    engine: Engine, site: Site, settings: Settings, data_root: Path
) -> None:
    """Round 2: with ``max_articles=1`` the first poll stored the second item as a summary; the
    next edition dropped it for a new one, and the collector fetched the new item and never came
    back to the owed one. Owed items are kept on their stored documents and retried, oldest
    first, whether or not the feed still lists them."""
    _session(data_root)
    world = _world()
    _edition(site, [0, 1], etag='"wsj-e1"')
    source = _source(engine, site.url("/wsj.xml"), premium={"enabled": True, "max_articles": 1})

    def run() -> None:
        result = RssCollector(
            engine, source, BlobStore(settings), playwright_factory=world.factory
        ).run()
        assert result.status == "ok", result.error

    run()
    assert world.urls == LINKS[:1]  # wsj-1 is owed (article budget)
    _edition(site, [0, 2], etag='"wsj-e2"')  # wsj-1 rotated out, wsj-2 is new
    run()
    assert world.urls == LINKS[:2]  # the owed item first; now wsj-2 is owed
    _edition(site, [2], etag='"wsj-e3"')
    run()
    assert world.urls == LINKS
    docs = _docs(engine)
    assert set(docs) == {"wsj-0", "wsj-1", "wsj-2"}
    for doc in docs.values():
        assert doc.meta["full_text_fetched"] is True and is_premium_body(doc.meta)
        assert ARTICLE_SENTENCE in (doc.clean_text or "")
    # Nothing is owed any more: the feed is acknowledged again and polled conditionally.
    run()
    assert site.hits("/wsj.xml")[-1].status == 304
    assert world.urls == LINKS


@pytest.mark.db
def test_an_unchanged_feed_still_retries_an_item_owed_by_a_deferred_job(
    engine: Engine, site: Site, settings: Settings, data_root: Path
) -> None:
    """A 304 does not hide owed work: an item a deferred job could not fetch (the worker's
    allowance was spent) is retried by the next feed poll from storage, while the feed is
    unchanged and no longer lists it."""
    _session(data_root)
    world = _world()
    feed_url = site.url("/wsj.xml")
    _edition(site, [1], etag='"wsj-e1"')
    source = _source(engine, feed_url, premium=None)  # stored as a summary before premium
    assert RssCollector(engine, source, BlobStore(settings)).run().status == "ok"
    [owed] = parse_feed_xml(site.routes["/wsj.xml"].body, feed_url=feed_url)  # type: ignore[arg-type]

    with Session(engine) as s, s.begin():
        s.get(Source, source.id).config = {
            **source.config,
            "premium_full_text": {"enabled": True, "max_articles": 5},
        }
    with Session(engine) as s:
        source = SourceRef.from_row(s.get(Source, source.id))
    _edition(site, [0], etag='"wsj-e2"')
    first = RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory)
    assert first.run().status == "ok"
    assert world.urls == LINKS[:1]  # nothing owed: the feed's validators are kept

    spent = PremiumBudget(PremiumPolicy(enabled=True, max_articles=1))
    spent.spend()
    job = RssCollector(
        engine,
        source,
        BlobStore(settings),
        playwright_factory=world.factory,
        premium_budget=spent,
    ).run_full_text(asdict(owed))
    assert job.status == "skipped", job.error
    assert "premium full text owed (premium_article_budget)" in (job.error or "")
    assert world.urls == LINKS[:1]

    result = RssCollector(
        engine, source, BlobStore(settings), playwright_factory=world.factory
    ).run()
    assert result.status == "ok", result.error
    assert site.hits("/wsj.xml")[-1].status == 304  # the feed is unchanged ...
    assert world.urls == [LINKS[0], LINKS[1]]  # ... and the owed item was still fetched
    assert is_premium_body(_docs(engine)["wsj-1"].meta)


@pytest.mark.db
def test_a_deferred_job_skipped_night_after_night_keeps_its_retries(
    engine: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round 2: the scheduler recorded each premium skip of a deferred job (no session, spent
    allowance) as a failed attempt, so a job with a few retries ended ``failed`` before the
    owner logged in again. A skip postpones the job to the next night without spending one."""
    world = _world(LINKS[:1])
    feed_url = _feed(site, LINKS[:1])
    source = _source(engine, feed_url, premium={"enabled": True})
    with monkeypatch.context() as mp:
        _window_closes_after_start(mp)
        RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory).run()
    [item] = parse_feed_xml(site.routes["/wsj.xml"].body, feed_url=feed_url)  # type: ignore[arg-type]
    queue.enqueue(
        engine,
        FULL_TEXT_JOB_KIND,
        {"source_id": str(source.id), "slug": source.slug, "item": asdict(item)},
        idempotency_key="legacy:wsj-0",
        max_attempts=2,
    )
    monkeypatch.setattr(browser_module, "default_playwright", world.factory)

    def job() -> Job:
        with Session(engine) as s:
            return s.scalars(select(Job).where(Job.idempotency_key == "legacy:wsj-0")).one()

    for _night in range(4):  # no stored session, night after night
        [result] = work(engine, settings=settings, kinds=[FULL_TEXT_JOB_KIND]).results
        assert result.status == "skipped"
        state = job()
        assert state.state == "queued" and state.attempts == 0
        assert "premium full text owed (premium_session_missing)" in (state.last_error or "")
        with engine.begin() as conn:  # not due again within the run; due the next night
            assert conn.scalar(
                text("SELECT run_after > now() FROM jobs WHERE id = :id"), {"id": state.id}
            )
            conn.execute(text("UPDATE jobs SET run_after = now() WHERE id = :id"), {"id": state.id})
    assert world.started == 0

    _session(data_root)  # the owner logs in again
    [result] = work(engine, settings=settings, kinds=[FULL_TEXT_JOB_KIND]).results
    assert result.status == "ok", result.error
    assert job().state == "done"
    assert world.urls == LINKS[:1] and is_premium_body(_docs(engine)["wsj-0"].meta)


@pytest.mark.db
def test_owed_items_are_retried_while_the_feed_itself_fails(
    engine: Engine, site: Site, settings: Settings, data_root: Path
) -> None:
    """Owed work does not depend on the feed at all: the articles are on the publisher's site,
    so an owed item is retried even on a run whose feed request fails (the run is still an
    error)."""
    _session(data_root)
    world = _world()
    _edition(site, [0, 1], etag='"wsj-e1"')
    source = _source(engine, site.url("/wsj.xml"), premium={"enabled": True, "max_articles": 1})
    first = RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory)
    assert first.run().status == "ok"
    assert world.urls == LINKS[:1]  # wsj-1 is owed
    site.add("/wsj.xml", "gone", status=404)
    result = RssCollector(
        engine, source, BlobStore(settings), playwright_factory=world.factory
    ).run()
    assert result.status == "error" and "feed" in (result.error or "")
    assert world.urls == LINKS[:2]  # the owed item was still fetched
    assert is_premium_body(_docs(engine)["wsj-1"].meta)


@pytest.mark.db
def test_a_premium_redirect_to_a_private_address_is_never_contacted(
    engine: Engine, site: Site, settings: Settings, data_root: Path
) -> None:
    """Round 2: premium RSS validated an article's redirect destination only after Chromium had
    followed the redirect and read the page. Each hop of the navigation is now checked before
    Chromium sends it: a publisher URL redirecting to a private address never reaches it."""
    _session(data_root)
    internal = "http://10.1.2.3/internal-admin"
    world = World()
    world.page(LINKS[0], _full_article_html("WSJ story 0"), final_url=internal)
    source = _source(engine, _feed(site, LINKS[:1]), premium={"enabled": True})
    result = RssCollector(
        engine, source, BlobStore(settings), playwright_factory=world.factory
    ).run()
    assert world.native_requests == [LINKS[0]]  # the private hop was never sent
    assert "not publicly routable" in (result.error or "")
    doc = _docs(engine)["wsj-0"]
    assert doc.meta["full_text_fetched"] is False and not is_premium_body(doc.meta)
    assert doc.meta["premium_full_text_attempts"] == 1  # a failed attempt: retries stay bounded


_REAL_DESTINATION_CHECK = rss_module._validate_article_destination  # before any fixture patch
HANGING_HOST = "edge.wsj-cdn.example"


@pytest.mark.db
@pytest.mark.parametrize("hangs_on", ["article", "redirect"])
def test_a_hanging_destination_check_cannot_hold_a_premium_run_past_max_seconds(
    engine: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    hangs_on: str,
) -> None:
    """Round 3: a premium article's destination check (a blocking DNS lookup, for the article
    URL before the fetch and for each redirect hop from the browser's request pause) ran
    unbounded, so a hanging resolver held the run past ``max_seconds``. It now ends with the
    run's time; running out is not a failed attempt, and the article stays owed."""
    _session(data_root)
    hang = "www.wsj.com" if hangs_on == "article" else HANGING_HOST
    world = World()
    world.page(
        LINKS[0],
        _full_article_html("WSJ story 0"),
        final_url=f"https://{HANGING_HOST}/story" if hangs_on == "redirect" else None,
    )
    source = _source(engine, _feed(site, LINKS[:1]), premium={"enabled": True, "max_seconds": 2})
    lookups: list[str] = []

    def resolve(host: str, port: int) -> tuple[str, ...]:
        if host == hang:
            lookups.append(host)
            time.sleep(8.0)  # e.g. an unreachable DNS server
        return ("203.0.113.10",)

    monkeypatch.setattr(rss_module, "_validate_article_destination", _REAL_DESTINATION_CHECK)
    monkeypatch.setattr(rss_module, "resolve_public_addresses", resolve)
    started = time.monotonic()
    RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory).run()
    elapsed = time.monotonic() - started
    assert lookups == [hang]
    assert elapsed < 5.0, elapsed  # ended with max_seconds, not with the 8 s lookup
    if hangs_on == "article":
        assert world.started == 0 and world.urls == []  # nothing was launched or navigated
    else:
        assert world.native_requests == [LINKS[0]]  # the hanging hop was never sent
    doc = _docs(engine)["wsj-0"]
    assert doc.meta["full_text_fetched"] is False and not is_premium_body(doc.meta)
    assert doc.meta["full_text_fallback_reason"] == "premium_time_budget"
    assert "premium_full_text_attempts" not in doc.meta  # running out of time is no attempt


CHALLENGE = (Path(__file__).parent / "data" / "challenges" / "datadome.html").read_text()


@pytest.mark.db
def test_a_challenged_owed_article_cannot_starve_the_articles_after_it(
    engine: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round 3: a bot challenge halted the run without counting an attempt of the article it
    answered. An owed article the publisher kept challenging after the feed rotated it out was
    retried first, oldest first, so it took every run's only premium fetch, its attempt counter
    stayed unset, and the readable article after it stayed a summary for ever. The challenge
    still halts the source for the run; it is now a failed attempt of that article, which is
    retried at most 3 times across runs like a paywall marker or an error."""
    monkeypatch.setattr(browser_module, "CHALLENGE_GRACE_SECONDS", 0.0)  # no real-time grace
    _session(data_root)
    world = _world()
    world.page(LINKS[1], CHALLENGE, status=403)  # wsj-1 is answered with a challenge
    _edition(site, [0, 1], etag='"wsj-e1"')
    source = _source(engine, site.url("/wsj.xml"), premium={"enabled": True, "max_articles": 1})

    def run() -> str | None:
        return (
            RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory)
            .run()
            .error
        )

    assert run() is None
    assert world.urls == LINKS[:1]  # wsj-1 is owed (article budget)
    _edition(site, [2], etag='"wsj-e2"')  # wsj-1 rotated out; wsj-2 is new and readable
    for night in (1, 2, 3):
        assert "bot challenge (datadome)" in (run() or "")
        # The owed wsj-1 first; its challenge halts the source: wsj-2 is not requested.
        assert world.urls == [LINKS[0]] + [LINKS[1]] * night
        docs = _docs(engine)
        assert docs["wsj-1"].meta.get("premium_full_text_attempts") == night
        assert docs["wsj-1"].meta["premium_full_text_last_failure"] == "premium_challenge"
        assert not is_premium_body(docs["wsj-2"].meta)
    assert run() is None  # wsj-1's retries are spent: this run reaches wsj-2
    assert world.urls == [LINKS[0]] + [LINKS[1]] * 3 + [LINKS[2]]
    docs = _docs(engine)
    assert is_premium_body(docs["wsj-2"].meta)
    assert ARTICLE_SENTENCE in (docs["wsj-2"].clean_text or "")
    assert docs["wsj-1"].meta["full_text_fetched"] is False
    assert not is_premium_body(docs["wsj-1"].meta)
    assert "Short teaser 1." in (docs["wsj-1"].clean_text or "")
    assert run() is None  # nothing is owed any more
    assert world.urls == [LINKS[0]] + [LINKS[1]] * 3 + [LINKS[2]]


@pytest.mark.db
def test_a_challenged_deferred_job_waits_for_the_next_night_and_counts_the_attempt(
    engine: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deferred job whose article is answered with a challenge is not retried in this run
    (the challenge halts the source): it waits for the next night without spending one of the
    job's retries, while the article's own attempt is counted, so its retries stay bounded."""
    monkeypatch.setattr(browser_module, "CHALLENGE_GRACE_SECONDS", 0.0)  # no real-time grace
    _session(data_root)
    world = _world(LINKS[:1], html=CHALLENGE)
    world.pages[LINKS[0]].status = 403
    feed_url = _feed(site, LINKS[:1])
    source = _source(engine, feed_url, premium={"enabled": True})
    with monkeypatch.context() as mp:
        _window_closes_after_start(mp)  # store the summary only
        RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory).run()
    [item] = parse_feed_xml(site.routes["/wsj.xml"].body, feed_url=feed_url)  # type: ignore[arg-type]
    queue.enqueue(
        engine,
        FULL_TEXT_JOB_KIND,
        {"source_id": str(source.id), "slug": source.slug, "item": asdict(item)},
        idempotency_key="legacy:wsj-0",
        max_attempts=2,
    )
    monkeypatch.setattr(browser_module, "default_playwright", world.factory)

    def job() -> Job:
        with Session(engine) as s:
            return s.scalars(select(Job).where(Job.idempotency_key == "legacy:wsj-0")).one()

    for night in (1, 2, 3):
        [result] = work(engine, settings=settings, kinds=[FULL_TEXT_JOB_KIND]).results
        assert result.status == "skipped", result.error
        state = job()
        assert state.state == "queued" and state.attempts == 0
        assert "bot challenge (datadome)" in (state.last_error or "")
        with engine.begin() as conn:  # not due again within the run; due the next night
            assert conn.scalar(
                text("SELECT run_after > now() FROM jobs WHERE id = :id"), {"id": state.id}
            )
            conn.execute(text("UPDATE jobs SET run_after = now() WHERE id = :id"), {"id": state.id})
        assert world.urls == LINKS[:1] * night
        assert _docs(engine)["wsj-0"].meta.get("premium_full_text_attempts") == night
    # The article's retries are spent: the job ends without another session request.
    [result] = work(engine, settings=settings, kinds=[FULL_TEXT_JOB_KIND]).results
    assert result.status == "ok", result.error
    assert job().state == "done"
    assert world.urls == LINKS[:1] * 3
    doc = _docs(engine)["wsj-0"]
    assert doc.meta["full_text_fetched"] is False and not is_premium_body(doc.meta)


def _jobs(engine: Engine) -> dict[str, Job]:
    with Session(engine) as s:
        return {job.idempotency_key: job for job in s.scalars(select(Job))}


def _postponed_without_a_retry_spent(engine: Engine, job: Job) -> None:
    """A deferred job a challenge halted waits for the next night, its retries intact."""
    assert job.state == "queued" and job.attempts == 0, (job.state, job.attempts)
    with engine.connect() as conn:
        assert conn.scalar(
            text("SELECT run_after > now() FROM jobs WHERE id = :id"), {"id": job.id}
        )


@pytest.mark.db
@pytest.mark.parametrize(
    ("first", "second"),
    [
        (RSS_JOB_KIND, FULL_TEXT_JOB_KIND),
        (FULL_TEXT_JOB_KIND, RSS_JOB_KIND),
        (FULL_TEXT_JOB_KIND, FULL_TEXT_JOB_KIND),
    ],
    ids=["poll-then-deferred", "deferred-then-poll", "two-deferred"],
)
def test_a_challenge_halts_the_source_for_the_later_jobs_of_the_worker_run(
    engine: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    first: str,
    second: str,
) -> None:
    """Round 4: a challenge halted the source's session requests only on the collector that saw
    it, but a worker runs each job of a source with a fresh collector, sharing only the premium
    budget. With allowance left, the next job of the same source requested another article
    through the session, in every order. The halt is now kept on the shared budget; the
    deferred retry rules are unchanged: the challenged article's attempt is counted, and a job
    the halt postponed waits for the next night without spending one of its retries."""
    monkeypatch.setattr(browser_module, "CHALLENGE_GRACE_SECONDS", 0.0)  # no real-time grace
    _session(data_root)
    world = _world(LINKS[:2])
    world.page(LINKS[0], CHALLENGE, status=403)  # wsj-0 is answered with a challenge
    feed_url = _feed(site, LINKS[:2])
    source = _source(engine, feed_url, premium={"enabled": True, "max_articles": 5})
    with monkeypatch.context() as mp:
        _window_closes_after_start(mp)  # store the summaries only: both items owed
        RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory).run()
    items = parse_feed_xml(site.routes["/wsj.xml"].body, feed_url=feed_url)  # type: ignore[arg-type]
    for index, kind in enumerate((first, second)):
        payload: dict = {"source_id": str(source.id), "slug": source.slug}
        if kind == FULL_TEXT_JOB_KIND:
            payload["item"] = asdict(items[index])
        else:
            payload["collector_kind"] = "rss"
        queue.enqueue(engine, kind, payload, idempotency_key=f"job-{index}", priority=10 - index)
    monkeypatch.setattr(browser_module, "default_playwright", world.factory)

    out = work(engine, settings=settings, kinds=[RSS_JOB_KIND, FULL_TEXT_JOB_KIND])

    assert len(out.results) == 2
    assert "bot challenge (datadome)" in (out.results[0].error or "")
    assert world.urls == LINKS[:1]  # the challenged request, and no session request after it
    docs = _docs(engine)
    assert docs["wsj-0"].meta["premium_full_text_attempts"] == 1  # the challenged article
    assert docs["wsj-0"].meta["premium_full_text_last_failure"] == "premium_challenge"
    assert "premium_full_text_attempts" not in docs["wsj-1"].meta  # never requested
    assert not is_premium_body(docs["wsj-1"].meta)
    assert docs["wsj-1"].meta[rss_module.PREMIUM_ITEM_KEY]  # still owed for the next night
    jobs = _jobs(engine)
    for index, kind in enumerate((first, second)):
        if kind == FULL_TEXT_JOB_KIND:
            _postponed_without_a_retry_spent(engine, jobs[f"job-{index}"])
    if second == FULL_TEXT_JOB_KIND:
        assert out.results[1].status == "skipped"
        assert "premium full text owed (premium_challenge)" in (jobs["job-1"].last_error or "")


@pytest.mark.db
def test_a_challenge_whose_grace_max_seconds_ends_still_halts_the_source(
    engine: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Delta review of the Q10a rebase: a challenge still shown when the run's ``max_seconds``
    ended its grace was reported as the run deadline (``premium_time_budget``), so the
    publisher's refusal passed for running out of time: the source was not halted and no
    attempt of the article was counted. It is a challenge like any other now: the source's
    session requests halt and the article's attempt is counted. The grace still ends at
    ``max_seconds``."""
    _session(data_root)
    world = _world()
    world.page(LINKS[0], CHALLENGE, status=403)  # reached 25 s into the 30 s run
    source = _source(engine, _feed(site), premium={"enabled": True, "max_seconds": 30})
    clock = [0.0]
    budget = PremiumBudget(PremiumPolicy(enabled=True, max_seconds=30), monotonic=lambda: clock[0])
    _slow_pages(monkeypatch, clock, 25.0)
    init = browser_module.BrowserClient.__init__

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    def on_clock(self, settings, **kwargs):  # the grace's polls sleep on the run's clock
        init(self, settings, sleep=sleep, **kwargs)

    monkeypatch.setattr(browser_module.BrowserClient, "__init__", on_clock)
    result = RssCollector(
        engine,
        source,
        BlobStore(settings),
        playwright_factory=world.factory,
        premium_budget=budget,
    ).run()
    assert "bot challenge (datadome)" in (result.error or "")
    assert COOKIE not in (result.error or "")
    assert clock[0] == 30.0  # the grace ended at max_seconds: nothing waited past it
    assert world.urls == LINKS[:1]  # no session request after the challenge
    docs = _docs(engine)
    assert docs["wsj-0"].meta["full_text_fallback_reason"] == "premium_challenge"
    assert docs["wsj-0"].meta["premium_full_text_attempts"] == 1
    assert docs["wsj-0"].meta["premium_full_text_last_failure"] == "premium_challenge"
    for doc in docs.values():
        assert doc.meta["full_text_fetched"] is False and not is_premium_body(doc.meta)
    for never_requested in ("wsj-1", "wsj-2"):
        assert "premium_full_text_attempts" not in docs[never_requested].meta


@pytest.mark.db
@pytest.mark.parametrize("answer", ["datadome-header", "refusal-page", "interstitial-page"])
def test_a_challenged_feed_request_halts_the_sources_session_requests(
    engine: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
) -> None:
    """Round 4: owed items are retried even when the feed request fails (their articles are
    elsewhere), and that held when the publisher had answered the feed request itself with a
    bot challenge: the owed article was then requested through the session. A challenged feed
    (a challenge header, or a challenge page, refused or not, which no client inspects at a
    feed's ``.xml`` URL) now halts the source's session requests for the run, and for a later
    job of the same worker, while other feed failures still retry owed items
    (``test_owed_items_are_retried_while_the_feed_itself_fails``)."""
    _session(data_root)
    world = _world(LINKS[:2])
    feed_url = _feed(site, LINKS[:2])
    source = _source(engine, feed_url, premium={"enabled": True})
    with monkeypatch.context() as mp:
        _window_closes_after_start(mp)  # store the summaries only: both items owed
        RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory).run()
    items = parse_feed_xml(site.routes["/wsj.xml"].body, feed_url=feed_url)  # type: ignore[arg-type]

    def answer_feed(request: httpx.Request) -> httpx.Response:
        if answer == "datadome-header":
            return httpx.Response(403, headers={"X-DataDome": "protected"})
        status = 403 if answer == "refusal-page" else 200  # a challenge page, refusing or not
        return httpx.Response(status, text=CHALLENGE, headers={"content-type": "text/html"})

    feed_client = PoliteClient(delay_seconds=0, transport=httpx.MockTransport(answer_feed))
    common = {"source_id": str(source.id), "slug": source.slug}
    queue.enqueue(
        engine,
        RSS_JOB_KIND,
        {**common, "collector_kind": "rss"},
        idempotency_key="poll",
        priority=10,
    )
    queue.enqueue(
        engine,
        FULL_TEXT_JOB_KIND,
        {**common, "item": asdict(items[1])},
        idempotency_key="deferred",
        priority=9,
    )
    monkeypatch.setattr(browser_module, "default_playwright", world.factory)

    poll, deferred = work(
        engine,
        settings=settings,
        kinds=[RSS_JOB_KIND, FULL_TEXT_JOB_KIND],
        client_factory=lambda _ref: feed_client,
    ).results
    feed_client.close()

    assert poll.status == "error" and "bot challenge (datadome)" in (poll.error or "")
    assert world.started == 0 and world.urls == []  # no session request at all
    assert deferred.status == "skipped"
    _postponed_without_a_retry_spent(engine, _jobs(engine)["deferred"])
    for doc in _docs(engine).values():
        assert not is_premium_body(doc.meta)
        assert "premium_full_text_attempts" not in doc.meta  # nothing was requested
        assert doc.meta[rss_module.PREMIUM_ITEM_KEY]  # still owed for the next night


def test_budget_clock_starts_on_first_request() -> None:
    clock = [0.0]
    budget = PremiumBudget(PremiumPolicy(enabled=True, max_seconds=30), monotonic=lambda: clock[0])
    clock[0] = 100.0
    assert budget.exhausted() is None
    budget.spend()
    assert budget.remaining_seconds() == 30
    clock[0] = 130.0
    assert budget.exhausted() == "premium_time_budget"


@pytest.mark.db
def test_idle_worker_budget_still_fetches_owed_items(
    engine: Engine, site: Site, settings: Settings, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _session(data_root)
    world = _world()
    source = _source(
        engine, _feed(site), premium={"enabled": True, "max_articles": 2, "max_seconds": 30}
    )
    clock = [0.0]
    budget = PremiumBudget(
        PremiumPolicy(enabled=True, max_articles=2, max_seconds=30), monotonic=lambda: clock[0]
    )
    clock[0] = 100.0  # earlier non-premium work in this run
    result = RssCollector(
        engine, source, BlobStore(settings), playwright_factory=world.factory, premium_budget=budget
    ).run()
    assert result.status == "ok"
    assert world.urls == LINKS[:2]


@pytest.mark.db
def test_worker_idle_between_feed_and_owed_jobs_keeps_premium_allowance(
    engine: Engine, site: Site, settings: Settings, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = _world()
    feed_url = _feed(site)
    source = _source(
        engine, feed_url, premium={"enabled": True, "max_articles": 2, "max_seconds": 30}
    )
    with monkeypatch.context() as mp:
        _window_closes_after_start(mp)
        RssCollector(engine, source, BlobStore(settings), playwright_factory=world.factory).run()
    items = parse_feed_xml(site.routes["/wsj.xml"].body, feed_url=feed_url)
    queue.enqueue(
        engine,
        RSS_JOB_KIND,
        {"source_id": str(source.id), "slug": source.slug, "collector_kind": "rss"},
        idempotency_key="first-poll",
    )
    for item in items:
        queue.enqueue(
            engine,
            FULL_TEXT_JOB_KIND,
            {"source_id": str(source.id), "slug": source.slug, "item": asdict(item)},
            idempotency_key=f"owed:{item.external_id}",
        )
    clock = [0.0]
    monkeypatch.setattr(
        rss_module,
        "PremiumBudget",
        lambda policy: PremiumBudget(policy, monotonic=lambda: clock[0]),
    )
    original = RssCollector.run_full_text

    def after_other_work(self, *args, **kwargs):
        clock[0] = 100.0
        _session(data_root)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RssCollector, "run_full_text", after_other_work)
    monkeypatch.setattr(browser_module, "default_playwright", world.factory)
    out = work(engine, settings=settings, kinds=[RSS_JOB_KIND, FULL_TEXT_JOB_KIND])
    assert len(out.results) == 4
    assert world.urls == LINKS[:2]
