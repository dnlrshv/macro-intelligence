from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.annotation.selection import SelectionPolicy
from mi.annotation.triage import record_prefilter_skips, triage_candidates
from mi.collectors import browser
from mi.collectors.blobs import BlobStore
from mi.collectors.cli import collect_app
from mi.collectors.premium import MAX_PREMIUM_ATTEMPTS
from mi.collectors.rss import RssCollector
from mi.collectors.scheduler import FULL_TEXT_JOB_KIND, premium_backfill, work
from mi.core.redistribution import is_premium_body, premium_body_meta
from mi.db.models import AnnotationTriage, Document, Job, JobState, LicenseClass, Source
from tests.collectors.conftest import add_source
from tests.collectors.test_rss import _rss2_xml
from tests.collectors.test_rss_premium import (
    CHALLENGE,
    LINKS,
    PAYWALL,
    _feed,
    _premium_hosts_are_public,  # noqa: F401
    _session,
    _world,
)

pytestmark = pytest.mark.db


def test_premium_backfill_dry_run_bounded_and_refetches_exact_revision(
    engine, settings, data_root, site, monkeypatch
):
    from mi.collectors import cli as collect_cli
    from mi.collectors import scheduler
    from mi.collectors.sources import SourceRef
    from mi.ops.window import NightWindow

    now = datetime.now(UTC).replace(hour=15, minute=0, second=0, microsecond=0)
    window = NightWindow(start="00:30", end="07:00", timezone="UTC")
    monkeypatch.setattr(scheduler, "utc_now", lambda: now)
    monkeypatch.setattr(scheduler, "runtime_window", lambda: window)
    monkeypatch.setattr(collect_cli, "_engine", lambda: engine)
    links = [*LINKS, f"{LINKS[0]}-second", f"{LINKS[0]}-complete"]
    source = add_source(
        engine,
        "q11c_premium",
        _feed(site, links),
        source_type="rss",
        license_class=LicenseClass.PREMIUM,
        config={"request_delay_seconds": 0, "jitter_seconds": 0},
    )
    RssCollector(engine, source, BlobStore(settings)).run()
    with Session(engine) as session, session.begin():
        row = session.get(Source, source.id)
        row.config = {**row.config, "premium_full_text": {"enabled": True}}
        docs = {
            doc.url: doc
            for doc in session.scalars(select(Document).where(Document.source_id == source.id))
        }
        assert set(docs) == set(links)
        for i, url in enumerate(links):
            doc = docs[url]
            doc.first_seen_at = now - timedelta(days=i + 1)
            doc.published_at = doc.first_seen_at
        docs[links[1]].published_at = now - timedelta(days=30)
        docs[links[2]].meta = {**docs[links[2]].meta, "premium_full_text_attempts": 3}
        docs[links[4]].meta = {**docs[links[4]].meta, **premium_body_meta()}
        first, second = docs[links[0]].id, docs[links[3]].id

    cli = CliRunner()
    command = ["premium-backfill", "--days", "7"]
    assert cli.invoke(collect_app, command).exit_code == 2
    for slug in ("", "unknown-slug"):
        invalid = cli.invoke(collect_app, [*command, "--source", slug, "--apply"])
        assert invalid.exit_code == 2
        assert "not an enabled premium full-text RSS source" in invalid.output
    assert cli.invoke(collect_app, [*command, "--all", "--source", source.slug]).exit_code == 2
    args = [*command, "--source", source.slug, "--limit", "1"]
    dry = cli.invoke(collect_app, args)
    assert dry.exit_code == 0, (dry.output, dry.exception)
    assert "1" in dry.output and "dry run" in dry.output.lower()
    with Session(engine) as session:
        assert list(session.scalars(select(Job))) == []
    applied = cli.invoke(collect_app, [*args, "--apply"])
    assert applied.exit_code == 0, (applied.output, applied.exception)
    with Session(engine) as session:
        assert {job.payload["document_id"] for job in session.scalars(select(Job))} == {str(first)}
    all_result = cli.invoke(collect_app, [*command, "--all", "--apply"])
    assert all_result.exit_code == 0, (all_result.output, all_result.exception)
    assert "queued 1 " in all_result.output
    assert "queued 0 " in cli.invoke(collect_app, [*command, "--all", "--apply"]).output
    with Session(engine) as session:
        jobs = {job.payload["document_id"]: job for job in session.scalars(select(Job))}
        assert set(jobs) == {str(first), str(second)}
        for doc_id, job in jobs.items():
            assert job.kind == "collect.rss-fulltext"
            assert job.payload["content_version"] == 1
            assert job.idempotency_key == f"annotation-refetch:{doc_id}:1"
            assert job.window_deferred_until == job.run_after == window.next_start(now)
        payload = dict(jobs[str(first)].payload)
        stale_payload = dict(jobs[str(second)].payload)
        source = SourceRef.from_row(session.get(Source, source.id))
    with Session(engine) as session, session.begin():
        session.get(Document, second).content_version = 2

    _session(data_root)
    world = _world()
    result = RssCollector(
        engine, source, BlobStore(settings), playwright_factory=world.factory
    ).run_full_text(
        payload["item"],
        entry_sha=payload["entry_sha"],
        document_id=payload["document_id"],
        content_version=payload["content_version"],
    )
    assert result.status == "ok", result.error
    stale = RssCollector(
        engine, source, BlobStore(settings), playwright_factory=world.factory
    ).run_full_text(
        stale_payload["item"],
        entry_sha=stale_payload["entry_sha"],
        document_id=stale_payload["document_id"],
        content_version=stale_payload["content_version"],
    )
    assert stale.status == "ok", stale.error
    assert world.urls == LINKS[:1]
    with Session(engine) as session:
        doc = session.get(Document, first)
        assert doc.content_version == 2 and is_premium_body(doc.meta)


@pytest.mark.parametrize("failure", ["challenge", "paywall", "fetch_error"])
def test_premium_backfill_completes_at_article_attempt_cap(
    engine, settings, data_root, site, monkeypatch, failure
):
    url = LINKS[0]
    summary = "Markets rallied after investors revised their forecasts. " * 4
    site.add("/feed.xml", _rss2_xml(("item", "Market update", url, summary, "")))
    source = add_source(
        engine,
        "q11c_exhausted",
        site.url("/feed.xml"),
        source_type="rss",
        license_class=LicenseClass.PREMIUM,
        config={"request_delay_seconds": 0, "jitter_seconds": 0},
    )
    assert RssCollector(engine, source, BlobStore(settings)).run().status == "ok"
    _session(data_root)
    world = _world([url], html=CHALLENGE if failure == "challenge" else PAYWALL)
    if failure == "challenge":
        world.pages[url].status = 403
    elif failure == "fetch_error":
        world.pages[url].status = 500
    monkeypatch.setattr(browser, "CHALLENGE_GRACE_SECONDS", 0.0)
    monkeypatch.setattr(browser, "default_playwright", world.factory)
    policy = SelectionPolicy()

    def candidates(session):
        return triage_candidates(
            session,
            seat_revision="fake",
            policy=policy,
            limit=1,
            attempted=set(),
            source_condition=True,
        )

    with Session(engine) as session, session.begin():
        row = session.get(Source, source.id)
        row.config = {**row.config, "premium_full_text": {"enabled": True}}
        [doc] = session.scalars(select(Document))
        doc_id = doc.id
        with session.begin_nested() as observation:
            assert record_prefilter_skips(session, policy) == 1
            assert session.scalar(select(AnnotationTriage.reason)) == "awaiting_full_text"
            assert candidates(session) == []
            observation.rollback()

    assert premium_backfill(engine, source=source.slug, days=7, limit=1, apply=True) == 1
    total_runs = MAX_PREMIUM_ATTEMPTS + (failure == "challenge")
    for run in range(1, total_runs + 1):
        # Drive the next due slot without sleeping through backoff or another night.
        with Session(engine) as session, session.begin():
            job = session.scalars(select(Job)).one()
            assert job.payload["document_id"] == str(doc_id)
            assert job.payload["content_version"] == 1
            job.run_after = func.now()
        [result] = work(engine, settings=settings, kinds=[FULL_TEXT_JOB_KIND]).results
        with Session(engine) as session:
            job = session.scalars(select(Job)).one()
            doc = session.get(Document, doc_id)
            attempts = min(run, MAX_PREMIUM_ATTEMPTS)
            assert doc.meta["premium_full_text_attempts"] == attempts
            assert doc.meta["full_text_fetched"] is False
            assert doc.content_version == 1 and summary.strip() in doc.clean_text
            assert world.urls == [url] * attempts
            if run < total_runs:
                assert result.status == ("skipped" if failure == "challenge" else "error")
                assert job.state == JobState.QUEUED
                assert job.attempts == (0 if failure == "challenge" else run)
                assert job.run_after > session.scalar(select(func.now()))
            else:
                assert result.status == "ok", result.error
                assert job.state == JobState.DONE
                assert job.last_error is None
            assert [candidate.id for candidate in candidates(session)] == (
                [doc_id] if attempts == MAX_PREMIUM_ATTEMPTS else []
            )
    assert work(engine, settings=settings, kinds=[FULL_TEXT_JOB_KIND]).results == []
    assert world.urls == [url] * MAX_PREMIUM_ATTEMPTS
