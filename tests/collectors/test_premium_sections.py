"""Barron's section collector through the stored session (``premium_sections``; offline)."""

from __future__ import annotations

import time
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.api import models as m
from mi.api.service import READ_OPERATIONS, Service
from mi.collectors import browser as browser_mod
from mi.collectors.budget import VisitBudget
from mi.collectors.scheduler import schedule_day, work
from mi.collectors.sessions import save_session
from mi.collectors.sources import SourceRef
from mi.collectors.web import WebCollector
from mi.core.redistribution import WITHHELD, is_premium_body
from mi.core.settings import Settings
from mi.db.models import Document, Event, Job, LicenseClass, Source, SourceCoverage, WebFrontier
from mi.extraction.pipeline import PremiumBodyWithheld
from mi.extraction.pipeline import _document as extraction_document
from mi.ops.window import WindowClosed
from mi.retrieval.filters import SearchFilters
from mi.retrieval.search import search

from .conftest import add_source, visit
from .fake_playwright import FakePage, World
from .test_browser import CLOUDFLARE
from .test_probe import _full_article_html
from .test_rss_premium import _slow_pages

pytestmark = pytest.mark.db

SECTION = "https://www.barrons.com/topics/markets"
ARTICLES = [f"https://www.barrons.com/articles/markets-story-{i}" for i in range(3)]
COOKIE = "SYNTHETIC-BARRONS-SSO"
ARTICLE_SENTENCE = "Central bank balance sheet normalization"
OPS = {op.name: op for op in READ_OPERATIONS}
TEASER = (
    "<html><body><article><h1>Teaser</h1><p>"
    + "Stocks rallied after the report. " * 5
    + "</p><div class='paywall-barrier'>Subscribe to read</div></article></body></html>"
)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = World()
    monkeypatch.setattr(browser_mod, "default_playwright", w.factory)
    links = "".join(f'<a href="{a}">story {i}</a>' for i, a in enumerate(ARTICLES))
    w.page(SECTION, f'<html><body>{links}<a href="https://www.barrons.com/topics/other">x</a></body></html>')  # fmt: skip
    for i, article in enumerate(ARTICLES):
        w.page(article, _full_article_html(f"Barron's story {i}"))
    return w


def _session(settings: Settings, *, days: float = 10.0) -> None:
    save_session(
        settings.data_root,
        "barrons",
        {
            "cookies": [
                {
                    "name": "sso",
                    "value": COOKIE,
                    "domain": ".barrons.com",
                    "path": "/",
                    "expires": time.time() + days * 86_400,
                }
            ],
            "origins": [],
        },
    )


def _source(
    engine: Engine,
    premium: dict | None,
    *,
    access_mode: str = "authenticated_manual",
    license_class: LicenseClass = LicenseClass.PREMIUM,
):
    config: dict = {
        "access_mode": access_mode,
        "request_delay_seconds": 0,
        "extract": {"link_allow": [r"https://www\.barrons\.com/articles/.+"]},
    }
    if premium is not None:
        config["premium_sections"] = premium
    return add_source(
        engine, "barrons_markets", SECTION, license_class=license_class, config=config
    )


def _docs(engine: Engine) -> dict[str, Document]:
    with Session(engine) as s:
        return {d.url: d for d in s.scalars(select(Document))}


def test_a_section_source_is_off_unless_enabled(
    engine: Engine, settings: Settings, world: World
) -> None:
    _session(settings)
    ref = _source(engine, premium={})
    result = visit(engine, ref, settings)
    assert result.status == "skipped" and (result.error or "").startswith("premium_disabled")
    assert world.started == 0 and world.navigations == []
    with Session(engine) as s:
        assert s.get(SourceCoverage, ref.id) is None  # a skip is not a visit
        [event] = s.scalars(select(Event).where(Event.kind == "collect.premium.skipped"))
        assert event.payload["reason"].startswith("premium_disabled")


def test_section_articles_are_read_through_the_session_within_the_article_bound(
    engine: Engine, settings: Settings, world: World
) -> None:
    _session(settings)
    ref = _source(engine, premium={"enabled": True, "max_articles": 2})
    first = visit(engine, ref, settings)
    assert first.status == "ok", first.error  # reaching the bound is not an error
    assert world.urls == [SECTION, *ARTICLES[:2]]
    launch = world.launch_attempts[0]
    assert launch["headless"] is False  # headed, like every authenticated_manual visit
    assert world.browsers[0].contexts[0].kwargs["storage_state"]["cookies"][0]["value"] == COOKIE
    docs = _docs(engine)
    assert set(docs) == set(ARTICLES[:2])
    for doc in docs.values():
        assert doc.meta["license_class"] == "premium"
        assert doc.meta["full_text_access"] == "premium_session"  # never redistributed
        assert "Central bank balance sheet normalization" in (doc.clean_text or "")
        assert COOKIE not in str(doc.meta)

    # The next night resumes the checkpointed frontier: the third article only.
    second = visit(engine, ref, settings)
    assert second.status == "ok", second.error
    assert world.urls == [SECTION, *ARTICLES]
    # A later run reads the section again but never re-reads a stored article.
    third = visit(engine, ref, settings)
    assert third.status == "ok"
    assert world.urls == [SECTION, *ARTICLES, SECTION]
    assert len(_docs(engine)) == 3


def test_section_visit_is_bounded_in_wall_time(
    engine: Engine, settings: Settings, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``max_seconds`` ends the visit, not only when its last fetch starts: each page takes
    25 s; the second article starts at 50 s of 60 s and its navigation is cut at 60 s."""
    _session(settings)
    ref = _source(engine, premium={"enabled": True, "max_seconds": 60})
    clock = [0.0]
    timeouts = _slow_pages(monkeypatch, clock, 25.0)
    result = visit(engine, ref, settings, monotonic=lambda: clock[0])
    assert result.status == "ok", result.error  # reaching the bound is not an error
    assert clock[0] <= 60.0  # it used to end at 75 s
    assert timeouts == [30_000, 30_000, 10_000]  # the last got only what was left
    assert world.urls == [SECTION, ARTICLES[0]]
    assert set(_docs(engine)) == {ARTICLES[0]}  # nothing of the cut article is kept
    # ...and it is still pending: the next night reads it.
    clock[0] = 1000.0
    second = visit(engine, ref, settings, monotonic=lambda: clock[0])
    assert second.status == "ok", second.error
    assert set(_docs(engine)) >= {ARTICLES[0], ARTICLES[1]}


def test_an_article_the_run_deadline_cuts_waits_behind_the_others(
    engine: Engine, settings: Settings, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A section visit is a bounded web visit with a resumable frontier: an article whose fetch
    ``max_seconds`` cuts moves behind the rest of the cursor like any fetch the visit's time
    limit cuts (``MAX_FETCH_CUTS``), so an article that hangs cannot hold the section's other
    articles night after night. Reaching the bound is still not an error; cut twice in one
    crawl cycle, the article fails for that cycle and the next cycle rediscovers it."""
    _session(settings)
    ref = _source(engine, premium={"enabled": True, "max_seconds": 25})
    clock = [0.0]
    hanging = ARTICLES[0]
    load_seconds = {SECTION: 10.0, hanging: 600.0}  # every other article loads in 5 s
    original = FakePage.goto

    def goto(self, url, wait_until="load", timeout=30000):
        seconds = load_seconds.get(url, 5.0)
        if timeout < seconds * 1000:  # cut like Playwright's own navigation timeout
            clock[0] += timeout / 1000
            raise TimeoutError(f"Timeout {timeout}ms exceeded")
        clock[0] += seconds
        return original(self, url, wait_until=wait_until, timeout=timeout)

    monkeypatch.setattr(FakePage, "goto", goto)
    first = visit(engine, ref, settings, monotonic=lambda: clock[0])
    assert first.status == "ok" and first.error is None  # the section, then the cut article
    assert world.urls == [SECTION] and _docs(engine) == {}
    clock[0] = 1000.0
    second = visit(engine, ref, settings, monotonic=lambda: clock[0])
    assert world.urls == [SECTION, *ARTICLES[1:]]  # the articles behind it came first
    assert set(_docs(engine)) == set(ARTICLES[1:])
    assert second.status == "partial"  # cut a second time: failed for this crawl cycle
    assert f"{hanging}: the visit time limit cut this fetch 2 times" in (second.error or "")
    clock[0] = 2000.0
    third = visit(engine, ref, settings, monotonic=lambda: clock[0])
    assert third.status == "ok" and third.error is None
    assert world.urls == [SECTION, *ARTICLES[1:], SECTION]  # a new cycle reads the section again


class _Clock:
    """A visit's monotonic clock, which the session browser's pacing and challenge polls also
    sleep on: only what a visit spends moves it, so nothing really waits."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _on_clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """Every section visit (one a worker runs too) and the browser it builds run on one clock."""
    clock = _Clock()
    browser_init = browser_mod.BrowserClient.__init__
    visit_init = WebCollector.__init__

    def browser_on_clock(self: Any, settings: Any, **kwargs: Any) -> None:
        kwargs.setdefault("sleep", clock.sleep)
        browser_init(self, settings, **kwargs)

    def visit_on_clock(self: Any, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("monotonic", clock)
        visit_init(self, *args, **kwargs)

    monkeypatch.setattr(browser_mod.BrowserClient, "__init__", browser_on_clock)
    monkeypatch.setattr(WebCollector, "__init__", visit_on_clock)
    return clock


# A web visit budget tighter than the section's max_seconds (60 s) and the 10 s challenge grace.
TIGHT = VisitBudget(seconds=5, new_documents=None, pages=None)
DAY = date(2026, 11, 19)


@pytest.mark.parametrize("budget", [None, TIGHT], ids=["max-seconds-only", "tighter-visit-budget"])
def test_a_challenge_the_visit_deadline_ends_still_blocks_the_section(
    engine: Engine,
    settings: Settings,
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    budget: VisitBudget | None,
) -> None:
    """Delta review of the Q10a rebase, the offline Barron's case: a section visit's wall time is
    the tighter of ``max_seconds`` and the web visit budget, and its session browser takes that
    as its run deadline. A publisher challenge still shown when a 5 s visit budget ended its 10 s
    grace was reported as that deadline: the article moved behind the cursor like a slow fetch
    and the visit was recorded ``ok``, while with ``max_seconds`` alone the same challenge was
    ``blocked``. It now blocks the source whichever limit ends the grace, and nothing waits past
    that limit or requests anything after the challenge."""
    _session(settings)
    ref = _source(engine, {"enabled": True, "max_seconds": 60})
    world.page(ARTICLES[0], CLOUDFLARE, status=403)
    clock = _on_clock(monkeypatch)
    result = visit(engine, ref, settings, budget=budget)
    assert result.status == "blocked", (result.summary(), clock.now)
    assert "bot challenge (cloudflare)" in (result.error or "")
    assert COOKIE not in (result.error or "")
    assert world.urls == [SECTION, ARTICLES[0]]  # nothing after the challenge
    # the grace ran for its 10 s, or for what was left of the 5 s visit
    assert clock.now == (5.0 if budget else browser_mod.CHALLENGE_GRACE_SECONDS)
    assert _docs(engine) == {}
    with Session(engine) as s:
        coverage = s.get(SourceCoverage, ref.id)
        assert coverage is not None and coverage.last_status == "blocked"


def test_the_worker_blocks_a_section_job_whose_challenge_the_visit_deadline_ended(
    engine: Engine, settings: Settings, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker's side of the delta review: the challenge reported as a deadline let the worker
    complete the section's job, and the next night's visit resumed the cursor it had rotated, so
    the section's other articles were requested through the session right after a challenge.
    The job is now blocked like that of any challenged authenticated source, and no later night
    reaches another article while the publisher keeps challenging the first one."""
    _session(settings)
    ref = _source(engine, {"enabled": True, "max_seconds": 60})
    world.page(ARTICLES[0], CLOUDFLARE, status=403)
    _on_clock(monkeypatch)

    def night(day: date) -> list[str]:
        schedule_day(engine, day)
        morning = datetime(day.year, day.month, day.day, 8, tzinfo=UTC)
        out = work(engine, settings=settings, budget=TIGHT, now=lambda: morning)
        return [result.status for result in out.results]

    assert night(DAY) == ["blocked"]
    with Session(engine) as s:
        [job] = s.scalars(select(Job).where(Job.kind == "collect.web"))
        assert job.state.value == "blocked" and job.attempts == 1
        assert "bot challenge (cloudflare)" in (job.last_error or "")
        assert s.get(SourceCoverage, ref.id).last_status == "blocked"
    assert world.urls == [SECTION, ARTICLES[0]]
    assert night(DAY) == []  # blocked for the rest of the day
    assert night(DAY + timedelta(days=1)) == ["blocked"]  # challenged again the next night ...
    assert world.urls == [SECTION, ARTICLES[0]] * 2  # ... and no other article was requested


def test_an_article_the_tighter_visit_deadline_cuts_still_moves_behind_the_others(
    engine: Engine, settings: Settings, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control: before any challenge is known, a fetch the tighter visit deadline cuts is an
    ordinary cut fetch: neither an error nor a block, and its URL moves behind the rest of the
    cursor (``MAX_FETCH_CUTS``)."""
    _session(settings)
    ref = _source(engine, {"enabled": True, "max_seconds": 60})
    clock = _on_clock(monkeypatch)
    attempts: list[str] = []
    original = FakePage.goto

    def goto(self: FakePage, url: str, wait_until: str = "load", timeout: float = 30000) -> Any:
        attempts.append(url)
        if url == ARTICLES[0]:  # hangs: cut like Playwright's own navigation timeout
            clock.now += timeout / 1000
            raise TimeoutError(f"Timeout {timeout}ms exceeded")
        return original(self, url, wait_until=wait_until, timeout=timeout)

    monkeypatch.setattr(FakePage, "goto", goto)
    result = visit(engine, ref, settings, budget=TIGHT)
    assert result.status == "ok" and result.error is None
    assert attempts == [SECTION, ARTICLES[0]] and clock.now == 5.0
    with Session(engine) as s:
        pending = s.get(WebFrontier, ref.id).state["pending"]
        assert s.get(SourceCoverage, ref.id).last_status == "ok"
    assert [task["url"] for task in pending] == [*ARTICLES[1:], ARTICLES[0]]
    assert pending[-1]["cuts"] == 1
    assert _docs(engine) == {}


def test_a_challenge_that_clears_within_the_tighter_visit_deadline_yields_the_article(
    engine: Engine, settings: Settings, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control: a challenge that clears within what is left of the visit still yields the article,
    read through the session and stored like the others."""
    _session(settings)
    ref = _source(engine, {"enabled": True, "max_seconds": 60})
    readable = _full_article_html("Barron's story 0")
    world.page(ARTICLES[0], [CLOUDFLARE, CLOUDFLARE, readable], status=403)
    clock = _on_clock(monkeypatch)
    result = visit(engine, ref, settings, budget=TIGHT)
    assert result.status == "ok", result.error
    assert clock.now == 2.0  # cleared on the first poll, 2 s into the visit
    assert world.urls == [SECTION, *ARTICLES]
    docs = _docs(engine)
    assert set(docs) == set(ARTICLES)
    assert ARTICLE_SENTENCE in (docs[ARTICLES[0]].clean_text or "")


def _challenge_first_article(world: World, form: str) -> None:
    """The first article shows a Cloudflare challenge. ``in-place``: the article replaces it from
    the second read on; ``reload``: a header-only challenge whose script reloads the page during
    that read, the new document without the header; ``flagged``: the reload's new document still
    flags the challenge; ``unchanged``: the challenge never clears."""
    readable = _full_article_html("Barron's story 0")
    if form == "unchanged":
        world.page(ARTICLES[0], CLOUDFLARE, status=403)
    elif form == "reload":
        world.page(
            ARTICLES[0], [CLOUDFLARE, readable], status=403,
            headers={"cf-mitigated": "challenge"}, reloads={1: (200, {})},
        )  # fmt: skip
    elif form == "flagged":
        world.page(
            ARTICLES[0], [CLOUDFLARE, readable], status=403,
            reloads={1: (200, {"cf-mitigated": "challenge"})},
        )  # fmt: skip
    else:
        world.page(ARTICLES[0], [CLOUDFLARE, readable], status=403)


def _slow_first_grace_read(monkeypatch: pytest.MonkeyPatch, clock: _Clock) -> list[float]:
    """The first article's second read, the grace's first (right after the page's own read showed
    the challenge), is slow: it answers 4 s into the visit, one second before a 5 s visit budget
    ends. Returns when each read of that article started, on the visit clock."""
    original = FakePage.content
    started: list[float] = []

    def content(self: FakePage) -> str:
        if self.url == ARTICLES[0]:
            started.append(clock.now)
            if self._calls == 1:
                clock.now = 4.0
        return original(self)

    monkeypatch.setattr(FakePage, "content", content)
    return started


@pytest.mark.parametrize("form", ["in-place", "reload"])
def test_an_article_the_first_grace_read_finds_cleared_is_stored(
    engine: Engine,
    settings: Settings,
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    form: str,
) -> None:
    """Delta review 2 of the Q10a rebase, the offline Barron's case: the grace's first DOM read
    of a challenged article (right after the page's own read) was slow and answered 4 s into the
    5 s visit with the article, the challenge cleared meanwhile (in place, or by reloading the
    page). That read was never judged: the grace slept out the visit's last second and reported
    the challenge, and the section was blocked for the day although the publisher had let the
    session through. A read that completes in time is judged at once: the article is stored
    like the others and the visit goes on."""
    _session(settings)
    ref = _source(engine, {"enabled": True, "max_seconds": 60})
    _challenge_first_article(world, form)
    clock = _on_clock(monkeypatch)
    reads = _slow_first_grace_read(monkeypatch, clock)
    result = visit(engine, ref, settings, budget=TIGHT)
    assert result.status == "ok", (result.summary(), clock.now)
    assert result.error is None
    assert reads == [0.0, 0.0]  # the page's own read and the grace's first, none after it
    assert clock.now == 4.0  # nothing slept after the read that found it cleared
    assert world.urls == [SECTION, *ARTICLES]  # the visit went on within its 5 s
    docs = _docs(engine)
    assert set(docs) == set(ARTICLES)
    assert ARTICLE_SENTENCE in (docs[ARTICLES[0]].clean_text or "")
    assert docs[ARTICLES[0]].meta["full_text_access"] == "premium_session"
    with Session(engine) as s:
        assert s.get(SourceCoverage, ref.id).last_status == "ok"


@pytest.mark.parametrize("form", ["unchanged", "flagged"])
def test_a_challenge_the_first_grace_read_still_shows_blocks_the_section(
    engine: Engine,
    settings: Settings,
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    form: str,
) -> None:
    """Control: the same slow first read still showing the challenge (the page unchanged, or a
    reload whose new document still flags it) blocks the section when the 5 s visit ends. No read
    of the article starts at or after that, and nothing else is requested."""
    _session(settings)
    ref = _source(engine, {"enabled": True, "max_seconds": 60})
    _challenge_first_article(world, form)
    clock = _on_clock(monkeypatch)
    reads = _slow_first_grace_read(monkeypatch, clock)
    result = visit(engine, ref, settings, budget=TIGHT)
    assert result.status == "blocked", (result.summary(), clock.now)
    assert "bot challenge (cloudflare)" in (result.error or "")
    assert COOKIE not in (result.error or "")
    assert reads == [0.0, 0.0] and clock.now == 5.0  # the last second waited out, no read after
    assert world.urls == [SECTION, ARTICLES[0]]  # nothing after the challenge
    assert _docs(engine) == {}
    with Session(engine) as s:
        assert s.get(SourceCoverage, ref.id).last_status == "blocked"


def test_the_worker_completes_a_section_job_whose_first_grace_read_found_the_article(
    engine: Engine, settings: Settings, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker's side of delta review 2: the cleared article reported as a challenge sent the
    section's job down the same-day block path. The job is done, and the articles are stored."""
    _session(settings)
    ref = _source(engine, {"enabled": True, "max_seconds": 60})
    _challenge_first_article(world, "in-place")
    clock = _on_clock(monkeypatch)
    _slow_first_grace_read(monkeypatch, clock)
    schedule_day(engine, DAY)
    morning = datetime(DAY.year, DAY.month, DAY.day, 8, tzinfo=UTC)
    out = work(engine, settings=settings, budget=TIGHT, now=lambda: morning)
    assert [result.status for result in out.results] == ["ok"]
    with Session(engine) as s:
        [job] = s.scalars(select(Job).where(Job.kind == "collect.web"))
        assert job.state.value == "done" and job.attempts == 1
        assert s.get(SourceCoverage, ref.id).last_status == "ok"
    assert set(_docs(engine)) == set(ARTICLES)


@pytest.mark.parametrize(
    ("days", "reason"),
    [(None, "premium_session_missing"), (0.25, "premium_session_expiring")],
    ids=["missing", "expiring"],
)
def test_missing_or_expiring_session_skips_cleanly(
    engine: Engine, settings: Settings, world: World, days: float | None, reason: str
) -> None:
    if days is not None:
        _session(settings, days=days)
    ref = _source(engine, premium={"enabled": True, "min_session_days": 1})
    result = visit(engine, ref, settings)
    assert result.status == "skipped" and (result.error or "").startswith(reason)
    assert COOKIE not in (result.error or "")
    assert world.started == 0 and world.navigations == []


def test_a_paywall_teaser_is_never_stored_as_the_article(
    engine: Engine, settings: Settings, world: World
) -> None:
    _session(settings)
    world.page(ARTICLES[0], TEASER)
    ref = _source(engine, premium={"enabled": True})
    result = visit(engine, ref, settings)
    assert result.status == "partial"
    assert "paywall stub (paywall-barrier)" in (result.error or "")
    assert set(_docs(engine)) == set(ARTICLES[1:])


def test_section_collection_waits_for_the_night_window(
    engine: Engine, settings: Settings, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mi.ops import window

    monkeypatch.setattr(window, "utc_now", lambda: datetime(2026, 11, 15, 12, tzinfo=UTC))
    _session(settings)
    ref = _source(engine, premium={"enabled": True})
    with pytest.raises(WindowClosed):
        visit(engine, ref, settings)
    assert world.started == 0


def test_premium_sections_requires_the_authenticated_access_mode(
    engine: Engine, settings: Settings, world: World
) -> None:
    ref = _source(engine, premium={"enabled": True}, access_mode="public_browser")
    result = visit(engine, ref, settings)
    assert result.status == "error"
    assert result.error == "config: premium_sections requires access_mode authenticated_manual"
    assert world.started == 0


def test_premium_policy_is_off_when_absent_and_rejects_typos() -> None:
    from mi.collectors.premium import PremiumPolicy
    from mi.collectors.sources import SourceConfigError

    assert PremiumPolicy.from_config(None, "premium_sections").enabled is False
    with pytest.raises(SourceConfigError, match="enabled must be true or false"):
        PremiumPolicy.from_config({"enabled": "yes"}, "premium_sections")


@pytest.mark.parametrize("license_class", [LicenseClass.PUBLIC, LicenseClass.UNKNOWN])
def test_premium_sections_requires_a_premium_license(
    engine: Engine, settings: Settings, world: World, license_class: LicenseClass
) -> None:
    """Bodies read through the session would otherwise be stored under another license."""
    _session(settings)
    ref = _source(engine, premium={"enabled": True}, license_class=license_class)
    result = visit(engine, ref, settings)
    assert result.status == "error"
    assert result.error == "config: premium_sections requires license_class premium"
    assert world.started == 0 and world.navigations == []
    assert _docs(engine) == {}


def _reconfigure(engine: Engine, ref, config: dict):
    """The owner edits the source row; the next visit reads it from the database."""
    with Session(engine) as s, s.begin():
        s.get(Source, ref.id).config = config
    with Session(engine) as s:
        return SourceRef.from_row(s.get(Source, ref.id))


def test_a_later_refresh_preserves_premium_provenance(
    engine: Engine, settings: Settings, world: World, allow_premium: bool
) -> None:
    """Round 2: an article read through ``premium_sections`` was refreshed by the same source as a
    plain ``authenticated_manual`` crawl (the section option removed). An HTML-only change made
    a new revision with the same text; the refresh replaced the meta, dropped the marker, and the
    API/MCP service, search and extraction all took the full body again. The marker is the
    body's provenance: it survives every later revision."""
    _session(settings)
    ref = _source(engine, premium={"enabled": True, "max_articles": 1})
    assert visit(engine, ref, settings).status == "ok"
    [doc] = _docs(engine).values()
    assert doc.url == ARTICLES[0] and is_premium_body(doc.meta)
    body = doc.clean_text or ""
    assert ARTICLE_SENTENCE in body

    # An HTML-only change (same article text), then a refresh without premium_sections.
    world.page(
        ARTICLES[0],
        _full_article_html("Barron's story 0", extra_head='<meta name="build" content="2">'),
    )
    config = {k: v for k, v in ref.config.items() if k != "premium_sections"}
    config["extract"] = {**config["extract"], "capture_articles": True}
    plain = _reconfigure(engine, ref, config)
    result = visit(engine, plain, settings)
    assert result.status == "ok", result.error
    assert world.urls.count(ARTICLES[0]) == 2  # the refresh did read it again

    with Session(engine) as s:
        refreshed = s.get(Document, doc.id)
        assert refreshed.content_version == 2  # a new revision ...
        assert refreshed.clean_text == body  # ... of the same text
        assert is_premium_body(refreshed.meta)
        assert refreshed.meta["license_class"] == "premium"
        assert refreshed.meta["revisions"]  # the earlier body is still in its history

    service = Service(engine, settings)
    [item] = service.execute(OPS["documents"], m.DocumentsRequest(document_id=doc.id)).items
    assert item.url == ARTICLES[0]  # the citation stays
    with engine.connect() as conn:
        hits = search(conn, "balance sheet normalization", filters=SearchFilters(), k=50)
    assert (doc.id in {hit.document_id for hit in hits}) is allow_premium
    if allow_premium:
        assert item.content.text == body and item.content_withheld is None
        with Session(engine) as s:
            assert extraction_document(s, doc.id).text == body
    else:
        assert item.content is None and item.content_withheld == WITHHELD
        with Session(engine) as s, pytest.raises(PremiumBodyWithheld):
            extraction_document(s, doc.id)


ALIAS = ARTICLES[0] + "-new-slug"
BUILD2 = '<meta name="build" content="2">'
UPDATE = "<p>Updated with the latest market reaction to the decision.</p>"


@pytest.mark.parametrize(
    "variant",
    [
        "redirect-html-changed",  # the reviewer's case: same URL after the redirect, same text
        "redirect-text-changed",  # same canonical URL, an updated text
        "same-text-elsewhere",  # no redirect: the same text at another URL
    ],
)
def test_a_new_link_to_a_premium_article_never_stores_a_shareable_copy(
    engine: Engine, settings: Settings, world: World, variant: str
) -> None:
    """Round 3: after ``premium_sections`` read an article, the option was removed and the same
    source crawled as plain ``authenticated_manual`` with article capture. The section now
    linked the article under a new URL (redirecting to it) and its HTML had changed while its
    text had not: the store looked up the requested URL and the exact blob only, missed the
    marked row and inserted an unmarked copy, whose full body the API/MCP service returned. A
    copy of a premium body this source stores under another row now carries the marker too: the
    source holds a premium body with the same text or the same canonical URL."""
    _session(settings)
    ref = _source(engine, premium={"enabled": True, "max_articles": 1})
    assert visit(engine, ref, settings).status == "ok"
    [original] = _docs(engine).values()
    assert is_premium_body(original.meta) and ARTICLE_SENTENCE in (original.clean_text or "")

    world.page(SECTION, f'<html><body><a href="{ALIAS}">story 0, new link</a></body></html>')
    if variant == "same-text-elsewhere":
        world.page(ALIAS, _full_article_html("Barron's story 0", extra_head=BUILD2))
    else:
        changed = (
            _full_article_html("Barron's story 0", extra_head=BUILD2)
            if variant == "redirect-html-changed"
            else _full_article_html("Barron's story 0", extra_body=UPDATE)
        )
        world.page(ARTICLES[0], changed)  # the article as it reads now ...
        world.page(ALIAS, changed, final_url=ARTICLES[0])  # ... reached through the new link
    config = {k: v for k, v in ref.config.items() if k != "premium_sections"}
    config["extract"] = {**config["extract"], "capture_articles": True}
    result = visit(engine, _reconfigure(engine, ref, config), settings)
    assert result.status == "ok", result.error
    assert ALIAS in world.urls  # the plain crawl did read the new link

    with Session(engine) as s:
        rows = list(s.scalars(select(Document).where(Document.source_id == ref.id)))
    assert len(rows) == 2  # the copy is a row of its own ...
    copy = next(row for row in rows if row.id != original.id)
    assert is_premium_body(copy.meta) and copy.meta["license_class"] == "premium"  # ... marked
    service = Service(engine, settings)
    for row in (original, copy):
        [item] = service.execute(OPS["documents"], m.DocumentsRequest(document_id=row.id)).items
        assert item.content is None and item.content_withheld == WITHHELD
    with engine.connect() as conn:
        hits = search(conn, "balance sheet normalization", filters=SearchFilters(), k=50)
    assert not {original.id, copy.id} & {hit.document_id for hit in hits}
    with Session(engine) as s, pytest.raises(PremiumBodyWithheld):
        extraction_document(s, copy.id)


def test_another_source_with_the_same_text_is_never_marked(
    engine: Engine, settings: Settings, world: World
) -> None:
    """The copy rule only looks inside the source that read the premium body: another source
    (here a public outlet republishing the same text) keeps its own license and behaviour."""
    _session(settings)
    ref = _source(engine, premium={"enabled": True, "max_articles": 1})
    assert visit(engine, ref, settings).status == "ok"
    outlet, story = "https://www.republisher.example/markets", "https://www.republisher.example/s"
    world.page(outlet, f'<html><body><a href="{story}">story</a></body></html>')
    world.page(story, _full_article_html("Barron's story 0"))
    other = add_source(
        engine,
        "republisher_markets",
        outlet,
        license_class=LicenseClass.PUBLIC,
        config={
            "access_mode": "public_browser",
            "request_delay_seconds": 0,
            "extract": {
                "link_allow": [r"https://www\.republisher\.example/s"],
                "capture_articles": True,
            },
        },
    )
    assert visit(engine, other, settings).status == "ok"
    with Session(engine) as s:
        [republished] = s.scalars(select(Document).where(Document.source_id == other.id))
        [premium] = s.scalars(select(Document).where(Document.source_id == ref.id))
    assert republished.text_sha256 == premium.text_sha256
    assert not is_premium_body(republished.meta) and republished.meta["license_class"] == "public"
