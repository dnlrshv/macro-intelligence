"""A failed write never puts a premium article's text in logs or errors (Q10b round 4; offline).

Postgres repeats the failing row in its error and SQLAlchemy lists the statement's bound
parameters, a document's clean text among them. Round 4 reproduced both in the log of a failed
Barron's write (the collectors logged the exception's whole traceback text and used its text as
the visit's error); RSS formatted its failures the same way, and a deferred full-text job let the
exception, text and all, out of the worker. A test-only constraint here rejects the premium
article's row on every premium path: RSS full text as a feed poll and as a deferred job, and the
Barron's section collector. Each must report the failure by its diagnostics only (class, SQLSTATE,
table and constraint) and log where it happened as traceback frames, never any exception text.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

import pytest
from sqlalchemy import Engine, select, text
from sqlalchemy.orm import Session

from mi.collectors import browser as browser_module
from mi.collectors.blobs import BlobStore
from mi.collectors.rss import RssCollector, parse_feed_xml
from mi.collectors.scheduler import FULL_TEXT_JOB_KIND, work
from mi.core.settings import Settings
from mi.db import queue
from mi.db.models import Event, Job, JobAttempt, SourceCoverage

from .conftest import Site, visit
from .fake_playwright import World
from .test_premium_sections import ARTICLES, SECTION
from .test_premium_sections import _session as barrons_session
from .test_premium_sections import _source as barrons_source
from .test_probe import _full_article_html
from .test_rss_premium import (  # _premium_hosts_are_public: autouse, www.wsj.com offline
    LINKS,
    _feed,
    _premium_hosts_are_public,  # noqa: F401
    _session,
    _source,
    _window_closes_after_start,
)

pytestmark = pytest.mark.db

BODY_TOKEN = "Subscriber-only-passage-5f3a9c"  # in the article's clean text
RAW_TOKEN = "raw-markup-only-7d21e4"  # only in the article's raw HTML
CONSTRAINT = "test_rejects_the_premium_article"
DIAGNOSTICS = (
    "IntegrityError (psycopg.errors.CheckViolation, SQLSTATE 23514, table documents, "
    f"constraint {CONSTRAINT})"
)
# The article's text, and what Postgres and SQLAlchemy put around data in their errors.
LEAKS = (BODY_TOKEN, RAW_TOKEN, "[parameters:", "[SQL:", "Failing row contains", "DETAIL:")


def _article(title: str) -> str:
    return _full_article_html(
        title,
        extra_head=f'<meta name="x-test" content="{RAW_TOKEN}">',
        extra_body=f"<p>{BODY_TOKEN} " + "and the rest of a subscriber paragraph. " * 3 + "</p>",
    )


@pytest.fixture
def rejecting(engine: Engine) -> Engine:
    """Any document row whose text carries the article's body is rejected (test-only)."""
    with engine.begin() as conn:
        conn.execute(
            text(
                f"ALTER TABLE documents ADD CONSTRAINT {CONSTRAINT} "
                f"CHECK (position('{BODY_TOKEN}' in coalesce(clean_text, '')) = 0) NOT VALID"
            )
        )
    yield engine
    with engine.begin() as conn:
        conn.execute(text(f"ALTER TABLE documents DROP CONSTRAINT {CONSTRAINT}"))


def _persisted_text(engine: Engine) -> dict[str, str]:
    """Every error text this run persisted: coverage, jobs, their attempts and events."""
    with Session(engine) as s:
        return {
            "coverage": json.dumps([c.last_error for c in s.scalars(select(SourceCoverage))]),
            "jobs": json.dumps([j.last_error for j in s.scalars(select(Job))]),
            "attempts": json.dumps([a.error for a in s.scalars(select(JobAttempt))]),
            "events": json.dumps([e.payload for e in s.scalars(select(Event))], default=str),
        }


def _assert_no_leak(where: dict[str, str]) -> None:
    for name, blob in where.items():
        for leak in LEAKS:
            assert leak not in blob, (name, leak)


def test_a_failed_premium_rss_write_logs_and_reports_no_article_text(
    rejecting: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    _session(data_root)
    world = World()
    world.page(LINKS[0], _article("WSJ story 0"))
    source = _source(rejecting, _feed(site, LINKS[:1]), premium={"enabled": True})

    result = RssCollector(
        rejecting, source, BlobStore(settings), playwright_factory=world.factory
    ).run()

    assert world.urls == LINKS[:1]  # read through the session; then its write failed
    assert result.status == "error"
    assert result.error == DIAGNOSTICS  # what failed, and where in the schema
    assert f"rss poll of wsj_markets failed: {DIAGNOSTICS}" in caplog.text
    assert "in _process_item_inner" in caplog.text  # where: the stack, as frames only
    _assert_no_leak({"log": caplog.text, "result": result.error, **_persisted_text(rejecting)})


def test_a_failed_write_in_a_deferred_premium_job_stays_in_the_worker_without_text(
    rejecting: Engine,
    site: Site,
    settings: Settings,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    _session(data_root)
    world = World()
    world.page(LINKS[0], _article("WSJ story 0"))
    feed_url = _feed(site, LINKS[:1])
    source = _source(rejecting, feed_url, premium={"enabled": True})
    with monkeypatch.context() as mp:
        _window_closes_after_start(mp)  # the summary only: the article is owed
        RssCollector(rejecting, source, BlobStore(settings), playwright_factory=world.factory).run()
    [item] = parse_feed_xml(site.routes["/wsj.xml"].body, feed_url=feed_url)  # type: ignore[arg-type]
    queue.enqueue(
        rejecting,
        FULL_TEXT_JOB_KIND,
        {"source_id": str(source.id), "slug": source.slug, "item": asdict(item)},
        idempotency_key="deferred",
    )
    monkeypatch.setattr(browser_module, "default_playwright", world.factory)

    # The failure is the job's, not the worker's: no exception (and its text) escapes.
    [result] = work(rejecting, settings=settings, kinds=[FULL_TEXT_JOB_KIND]).results

    assert world.urls == LINKS[:1]
    assert result.status == "error" and result.error == DIAGNOSTICS
    with Session(rejecting) as s:
        job = s.scalars(select(Job).where(Job.idempotency_key == "deferred")).one()
        assert job.state != "done" and job.last_error == DIAGNOSTICS  # failed: retried later
    assert f"rss full-text job of wsj_markets failed: {DIAGNOSTICS}" in caplog.text
    assert "in _process_item_inner" in caplog.text
    _assert_no_leak({"log": caplog.text, "result": result.error, **_persisted_text(rejecting)})


def test_a_failed_barrons_section_write_logs_and_reports_no_article_text(
    rejecting: Engine,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    world = World()
    monkeypatch.setattr(browser_module, "default_playwright", world.factory)
    world.page(SECTION, f'<html><body><a href="{ARTICLES[0]}">story 0</a></body></html>')
    world.page(ARTICLES[0], _article("Barron's story 0"))
    barrons_session(settings)
    ref = barrons_source(rejecting, {"enabled": True, "max_articles": 1})

    result = visit(rejecting, ref, settings)

    assert world.urls == [SECTION, ARTICLES[0]]  # read through the session; its write failed
    assert result.status == "error"
    assert result.error == DIAGNOSTICS
    assert f"visit of barrons_markets failed: {DIAGNOSTICS}" in caplog.text
    assert "in _store_document" in caplog.text
    _assert_no_leak({"log": caplog.text, "result": result.error, **_persisted_text(rejecting)})
