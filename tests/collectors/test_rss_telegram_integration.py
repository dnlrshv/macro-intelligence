"""RSS and Telegram share the scheduler and CLI without losing queue semantics."""

from datetime import UTC, datetime

import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.cli import app
from mi.collectors import scheduler
from mi.collectors.scheduler import RSS_JOB_KIND, work
from mi.core.settings import Settings, get_settings
from mi.db import queue
from mi.db.models import Document, Event, Job, SourceCoverage, TelegramChannelState

from .conftest import Site, add_source, make_pdf
from .test_rss import _rss2_xml
from .test_telegram_collector import (
    AuthKeyUnregisteredError,
    FakeChannelTelethonClient,
    FloodWaitError,
    _seed_secondary_session,
    make_fake_message,
)

pytestmark = pytest.mark.db


@pytest.mark.parametrize(
    ("telegram_status", "rss_only_first"),
    [("ok", False), ("ok", True), ("flood_wait", False), ("auth_error", False)],
)
def test_cli_worker_preserves_rss_web_and_telegram_queue_semantics(
    engine: Engine,
    site: Site,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    telegram_status: str,
    rss_only_first: bool,
) -> None:
    monkeypatch.setenv("MI_PG_DSN", engine.url.render_as_string(hide_password=False))
    monkeypatch.setenv("MI_COLLECT_ENABLE_RSS", "1")
    monkeypatch.setenv("MI_COLLECT_ENABLE_TELEGRAM", "1")
    get_settings.cache_clear()
    # Real collectors heartbeat through the queue, and acknowledgements must use
    # the refreshed lease even as the worker moves between collector kinds.
    renewed = {}
    extend_lease = queue.extend_lease

    def extend(bind, held, lease_seconds):
        refreshed = extend_lease(bind, held, lease_seconds)
        renewed[held.job_id] = refreshed
        return refreshed

    monkeypatch.setattr(scheduler, "HEARTBEAT_SECONDS", 0)
    monkeypatch.setattr(queue, "extend_lease", extend)
    complete = queue.complete

    def complete_refreshed(bind, held, result):
        assert held is renewed[held.job_id]
        return complete(bind, held, result)

    monkeypatch.setattr(queue, "complete", complete_refreshed)
    _seed_secondary_session(settings.data_root)
    now = datetime.now(UTC)
    client = FakeChannelTelethonClient(
        {"mixed_channel": [make_fake_message(301, "Telegram macro report", published_at=now)]},
        error_on_iter={
            "ok": None,
            "flood_wait": FloodWaitError(3600),
            "auth_error": AuthKeyUnregisteredError("synthetic revoked session"),
        }[telegram_status],
    )
    monkeypatch.setattr(
        "mi.collectors.telegram.collector.default_telethon_client_factory",
        lambda _s, _i, _h: client,
    )
    telegram = add_source(
        engine, "a_telegram", "https://t.me/s/mixed_channel", source_type="telegram"
    )
    rss = add_source(
        engine,
        "b_rss",
        site.url("/rss.xml"),
        source_type="rss",
        config={"min_host_interval_seconds": 0, "jitter_seconds": 0},
    )
    web = add_source(engine, "c_web", site.url("/web/"))
    site.add(
        "/rss.xml",
        _rss2_xml(("rss-1", "RSS macro report", site.url("/rss-story"), "RSS report body", "")),
        content_type="application/rss+xml",
        etag='"mixed-feed"',
    )
    site.page("/web/", "/web/report.pdf")
    site.add("/web/report.pdf", make_pdf("Web macro report"), content_type="application/pdf")

    runner = CliRunner()
    scheduled = runner.invoke(app, ["collect", "schedule", "--day", now.date().isoformat()])
    assert scheduled.exit_code == 0, scheduled.output
    assert "enqueued 3, already queued 0, unsupported 0" in scheduled.output
    again = runner.invoke(app, ["collect", "schedule", "--day", now.date().isoformat()])
    assert again.exit_code == 0, again.output
    assert "enqueued 0, already queued 3, unsupported 0" in again.output

    if rss_only_first:
        filtered = work(engine, settings=settings, kinds=[RSS_JOB_KIND])
        assert [r.slug for r in filtered.results] == [rss.slug]
        assert client.connect_calls == 0
        with Session(engine) as session:
            assert {
                job.payload["slug"]: job.state.value for job in session.scalars(select(Job))
            } == {telegram.slug: "queued", rss.slug: "done", web.slug: "queued"}

    ran = runner.invoke(app, ["collect", "work"])
    assert ran.exit_code == 0, ran.output
    assert f"ran {2 if rss_only_first else 3} job(s)" in ran.output
    with Session(engine) as session:
        jobs = {job.payload["slug"]: job for job in session.scalars(select(Job))}
        assert {job.kind for job in jobs.values()} == {
            "collect.web",
            "collect.rss",
            "collect.telegram",
        }
        assert len(jobs) == 3
        assert all(job.max_attempts >= 200 for job in jobs.values())
        assert jobs[rss.slug].state.value == jobs[web.slug].state.value == "done"
        state = session.get(TelegramChannelState, telegram.id)
        assert state.status == telegram_status
        tg_job = jobs[telegram.slug]
        assert (
            tg_job.state.value
            == {"ok": "done", "flood_wait": "queued", "auth_error": "blocked"}[telegram_status]
        )
        if telegram_status == "flood_wait":
            assert tg_job.run_after >= state.flood_wait_until > now
        if telegram_status == "ok":
            assert state.last_message_id == 301
        assert all(job.attempts == 1 for job in jobs.values())
        documents = list(session.scalars(select(Document)))
        assert {doc.source_id for doc in documents} == (
            {rss.id, web.id, telegram.id} if telegram_status == "ok" else {rss.id, web.id}
        )
        coverage = list(session.scalars(select(SourceCoverage)))
        assert {row.source_id for row in coverage} == {rss.id, web.id, telegram.id}
        assert all(row.runs == 1 for row in coverage)
        events = list(
            session.scalars(
                select(Event).where(
                    Event.entity_id.in_([str(rss.id), str(web.id), str(telegram.id)])
                )
            )
        )
        assert {"collect.rss.visited", "collect.web.visited"} <= {e.kind for e in events}
        assert ("collect.telegram.visited" in {e.kind for e in events}) == (telegram_status == "ok")
    assert client.connect_calls == client.disconnect_calls == 1


def test_queued_rss_keeps_owner_feed_overrides_and_header_isolation(
    engine: Engine, site: Site, settings: Settings
) -> None:
    import yaml

    from mi.collectors.scheduler import schedule_day

    now = datetime.now(UTC)
    owner = add_source(engine, "owner_rss", site.url("/stale.xml"), source_type="rss")
    public = add_source(
        engine,
        "public_rss",
        site.url("/public.xml"),
        source_type="rss",
        config={"min_host_interval_seconds": 0, "jitter_seconds": 0},
    )
    for name in ("owner", "public"):
        site.add(
            f"/{name}.xml",
            _rss2_xml((name, f"{name} item", site.url(f"/{name}/story"), f"{name} summary", "")),
            content_type="application/rss+xml",
        )
    owner_path = settings.data_root / "etc" / "rss-feeds.yaml"
    owner_path.parent.mkdir(parents=True)
    owner_path.write_text(
        yaml.safe_dump(
            {
                "defaults": {"min_host_interval_seconds": 0, "jitter_seconds": 0},
                "feeds": [
                    {
                        "slug": owner.slug,
                        "name": owner.name,
                        "url": site.url("/owner.xml"),
                        "headers": {"X-Owner-Feed": "synthetic-owner-only"},
                    }
                ],
            }
        )
    )
    scheduled = schedule_day(engine, now.date(), enabled_kinds=["rss"])
    assert sorted(scheduled.enqueued) == [owner.slug, public.slug]
    collected = work(engine, settings=settings, enabled_kinds=["rss"])
    assert len(collected.results) == 2 and all(
        result.status == "ok" for result in collected.results
    )
    with Session(engine) as session:
        docs = session.scalars(select(Document)).all()
        assert {doc.source_id for doc in docs} == {owner.id, public.id}
        assert all(doc.story_cluster_id is not None for doc in docs)
        assert {job.kind for job in session.scalars(select(Job))} == {"collect.rss"}
    requests = {request.path: request for request in site.requests}
    assert "/stale.xml" not in requests
    assert requests["/owner.xml"].headers["x-owner-feed"] == "synthetic-owner-only"
    assert "x-owner-feed" not in requests["/public.xml"].headers
