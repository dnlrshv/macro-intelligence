"""Native Q1d collection stays available through the Q1e scheduler."""

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.collectors.http import PoliteClient
from mi.collectors.scheduler import schedule_day, work
from mi.core.settings import Settings
from mi.db import migrate
from mi.db.engine import make_engine
from mi.db.models import Chunk, DisclosureScore, Document, Job, SourceCoverage
from tests.db.conftest import pg_dsn, scratch_dsn  # noqa: F401

from .conftest import add_source

pytestmark = pytest.mark.db


@pytest.fixture
def engine(scratch_dsn: str) -> Iterator[Engine]:  # noqa: F811
    # Q1d scores are append-only and retain document FKs, so use a dedicated DB
    # instead of the collector fixture that deletes documents between tests.
    migrate.upgrade(scratch_dsn)
    native_engine = make_engine(scratch_dsn)
    try:
        yield native_engine
    finally:
        native_engine.dispose()


def test_scheduler_dispatches_edisclosure_to_native_parser_and_scorer(
    engine: Engine, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture_dir = Path(__file__).resolve().parents[1] / "fixtures" / "edisclosure"
    company = (fixture_dir / "company_page_legacy_dom.html").read_text()
    event = (fixture_dir / "event_page_board_dividend_recommendation.html").read_text()
    now = datetime(2026, 6, 25, 10, tzinfo=UTC)
    ref = add_source(
        engine,
        "edisclosure",
        "https://e-disclosure.ru/",
        source_type="edisclosure",
        config={"collector": "edisclosure", "jitter_seconds": 0},
        type_tags=["disclosure"],
    )
    monkeypatch.setattr("mi.edisclosure.collector.load_issuer_mapping", lambda _: {"SBER": 3043})
    requested = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        if request.url.path == "/":
            body = "<html>e-disclosure home</html>"
        elif request.url.path == "/portal/company.aspx":
            body = company
        else:
            assert request.url.path == "/portal/event.aspx"
            body = event
        return httpx.Response(200, text=body)

    scheduled = schedule_day(engine, now.date(), enabled_kinds=["disclosures"])
    assert scheduled.enqueued == [ref.slug]
    out = work(
        engine,
        settings=settings,
        enabled_kinds=["disclosures"],
        client_factory=lambda _: PoliteClient(
            delay_seconds=0, transport=httpx.MockTransport(handler)
        ),
        now=lambda: now,
    )
    [result] = out.results
    assert result.status == "ok", result.error
    assert any("/portal/company.aspx?id=3043" in url for url in requested)
    assert any("/portal/event.aspx" in url for url in requested)
    with Session(engine) as session:
        docs = session.scalars(select(Document).where(Document.source_id == ref.id)).all()
        assert docs and result.stats.documents_new == len(docs)
        assert all(doc.story_cluster_id is not None for doc in docs)
        assert session.scalars(
            select(Chunk).where(Chunk.document_id.in_([doc.id for doc in docs]))
        ).all()
        assert session.scalars(select(DisclosureScore)).all()
        assert session.get(SourceCoverage, ref.id).last_status == "ok"
        [job] = session.scalars(select(Job)).all()
        assert job.kind == "collect.disclosures" and job.state.value == "done"


def test_a_failing_native_browser_starts_once_per_job_and_then_not_at_all(
    engine: Engine, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 review: the scheduled native fetcher started Playwright outside the launch breaker
    shared by every process of the data root, and the collector took its failed start for a
    page's error (the scheduler hands it a plain fetch closure), so every issuer of a job started
    another driver, and so did every later job or restarted worker. Now a failed start ends the
    run (aborted, whatever wraps the fetcher) and counts; after MI_BROWSER_START_FAILURES (3) such
    jobs, the next ones launch nothing."""
    import playwright.sync_api

    from mi.collectors.scheduler import _run_edisclosure_source

    from .test_browser_launch_breaker import DeadDriver
    from .test_browser_profile_cleanup import leftovers

    now = datetime(2026, 6, 25, 10, tzinfo=UTC)
    ref = add_source(
        engine,
        "edisclosure",
        "https://e-disclosure.ru/",
        source_type="edisclosure",
        config={"collector": "edisclosure", "request_delay_seconds": 0, "jitter_seconds": 0},
        type_tags=["disclosure"],
    )
    monkeypatch.setattr(
        "mi.edisclosure.collector.load_issuer_mapping",
        lambda _: {"SBER": 3043, "GAZP": 934, "LKOH": 17},
    )
    dead = DeadDriver()
    monkeypatch.setattr(playwright.sync_api, "sync_playwright", dead)
    errors = []
    for _ in range(5):  # five jobs (or restarted workers), three issuers each
        result = _run_edisclosure_source(
            engine, ref, settings=settings, client=None, now=lambda: now, progress=lambda: None
        )
        assert result.status == "error"
        assert len(result.stats.errors) == 1  # the run ended there: no issuer was tried after it
        errors.append(result.error or "")
    assert dead.starts == 3  # one per job until the breaker opened, none after
    started = "home warmup failed: BrowserStartError: playwright failed to start: "
    assert all(error.startswith(started) and "Connection.init" in error for error in errors[:3])
    suspended = "home warmup failed: BrowserStartError: browser launching is suspended "
    assert all(error.startswith(suspended) for error in errors[3:]), errors
    assert leftovers(settings.data_root) == []
