"""Daily scheduling, the worker, coverage and decoupling from processing."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session

from mi.collectors.coverage import coverage_by_dimension, coverage_rows
from mi.collectors.scheduler import JOB_KIND, collect_now, schedule_day, work
from mi.collectors.sources import SourceConfigError
from mi.core.settings import Settings
from mi.db import queue
from mi.db.models import Chunk, Document, Job, Source, SourceCoverage

from .conftest import Site, add_source, make_pdf

pytestmark = pytest.mark.db

DAY = date(2026, 10, 28)


def jobs(engine: Engine, kind: str | None = JOB_KIND) -> list[Job]:
    with Session(engine) as s:
        q = select(Job).order_by(Job.idempotency_key)
        if kind:
            q = q.where(Job.kind == kind)
        return list(s.scalars(q))


def simple_site(site: Site, n: int = 2) -> None:
    site.page("/cat/", *[f"/files/{i}.pdf" for i in range(n)], etag='"cat"')
    for i in range(n):
        site.add(f"/files/{i}.pdf", make_pdf(f"Report {i}"), content_type="application/pdf")


def test_schedule_enqueues_one_job_per_enabled_source(engine: Engine, site: Site) -> None:
    add_source(engine, "a", site.url("/cat/"))
    add_source(engine, "b", site.url("/cat/"))
    add_source(engine, "off", site.url("/cat/"), enabled=False)
    result = schedule_day(engine, DAY)
    assert sorted(result.enqueued) == ["a", "b"] and result.already_queued == []
    assert [j.idempotency_key for j in jobs(engine)] == [
        "collect.web:a:2026-10-28",
        "collect.web:b:2026-10-28",
    ]
    payload = jobs(engine)[0].payload
    assert payload["slug"] == "a" and payload["day"] == "2026-10-28"


def test_schedule_is_idempotent_per_day_and_repeats_daily(engine: Engine, site: Site) -> None:
    add_source(engine, "a", site.url("/cat/"))
    schedule_day(engine, DAY)
    again = schedule_day(engine, DAY)
    assert again.enqueued == [] and again.already_queued == ["a"]
    assert len(jobs(engine)) == 1
    # one open collect.web job per source: the next day waits until the visit has run
    waiting = schedule_day(engine, DAY + timedelta(days=1))
    assert waiting.enqueued == [] and waiting.skipped_open == ["a"] and len(jobs(engine)) == 1
    held = queue.lease(engine, "w", kinds=[JOB_KIND])
    queue.complete(engine, held, {})
    nxt = schedule_day(engine, DAY + timedelta(days=1))
    assert nxt.enqueued == ["a"] and len(jobs(engine)) == 2


def test_schedule_covers_every_enabled_source_without_a_cap(engine: Engine, site: Site) -> None:
    count = 250
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO sources (slug, name, url, source_type, config) "
                "SELECT 'bulk-' || i, 'Bulk ' || i, :url, 'web', '{}'::jsonb "
                "FROM generate_series(1, :n) AS i"
            ),
            {"url": site.url("/cat/"), "n": count},
        )
    result = schedule_day(engine, DAY)
    assert len(result.enqueued) == count and len(jobs(engine)) == count


def test_schedule_reports_enabled_sources_this_collector_cannot_visit(
    engine: Engine, site: Site
) -> None:
    add_source(engine, "ok", site.url("/cat/"))
    add_source(engine, "api", site.url("/cat/"), config={"access_mode": "public_api"})
    add_source(engine, "tg", None, source_type="telegram")
    add_source(engine, "nourl", None)
    result = schedule_day(engine, DAY)
    assert result.enqueued == ["ok"]
    assert sorted(result.unsupported) == ["api", "nourl", "tg"]


def test_worker_visits_every_scheduled_source_and_records_coverage(
    engine: Engine, site: Site, settings: Settings
) -> None:
    simple_site(site, 3)
    refs = [add_source(engine, f"s{i}", site.url("/cat/")) for i in range(3)]
    schedule_day(engine, DAY)
    out = work(engine, settings=settings)
    assert len(out.results) == 3 and all(r.status == "ok" for r in out.results)
    assert {j.state.value for j in jobs(engine)} == {"done"}
    with Session(engine) as s:
        cov = {c.source_id: c for c in s.scalars(select(SourceCoverage))}
    assert set(cov) == {r.id for r in refs}
    assert all(c.last_success_at and c.last_status == "ok" and c.runs == 1 for c in cov.values())


def test_one_failing_source_does_not_stop_the_others(
    engine: Engine, site: Site, settings: Settings
) -> None:
    simple_site(site)
    site.add("/broken/", "x", status=500)
    good = add_source(engine, "good", site.url("/cat/"))
    bad = add_source(engine, "bad", site.url("/broken/"))
    add_source(engine, "good2", site.url("/cat/"))
    schedule_day(engine, DAY)
    out = work(engine, settings=settings, max_jobs=10)
    assert sorted(r.slug for r in out.results) == ["bad", "good", "good2"]
    by_slug = {j.payload["slug"]: j for j in jobs(engine)}
    assert by_slug["good"].state.value == "done" and by_slug["good2"].state.value == "done"
    assert by_slug["bad"].state.value == "queued" and by_slug["bad"].last_error  # retry later
    assert by_slug["bad"].attempts == 1
    with Session(engine) as s:
        bad_cov = s.get(SourceCoverage, bad.id)
        good_cov = s.get(SourceCoverage, good.id)
    assert bad_cov.last_status == "error" and bad_cov.last_success_at is None
    assert bad_cov.consecutive_failures == 1 and good_cov.last_success_at is not None


def test_unsupported_config_blocks_the_job_instead_of_retrying(
    engine: Engine, site: Site, settings: Settings
) -> None:
    add_source(
        engine, "weird", site.url("/cat/"), config={"tls_trust": {"x": 1}}
    )  # not a valid pin
    schedule_day(engine, DAY)
    work(engine, settings=settings)
    [job] = jobs(engine)
    assert job.state.value == "blocked" and "tls_trust" in job.last_error
    assert site.requests == []


def test_job_for_a_disabled_source_is_skipped(
    engine: Engine, site: Site, settings: Settings
) -> None:
    ref = add_source(engine, "gone", site.url("/cat/"))
    schedule_day(engine, DAY)
    with engine.begin() as conn:
        conn.execute(text("UPDATE sources SET enabled = false WHERE slug = 'gone'"))
    out = work(engine, settings=settings)
    assert out.skipped == ["gone"] and out.results == [] and site.requests == []
    assert jobs(engine)[0].state.value == "done" and ref


def test_coverage_tracks_last_success_and_yield_across_visits(
    engine: Engine, site: Site, settings: Settings
) -> None:
    simple_site(site, 3)
    ref = add_source(engine, "cov", site.url("/cat/"))
    clock = [datetime(2026, 10, 28, 6, tzinfo=UTC)]

    def now() -> datetime:
        return clock[0]

    collect_now(engine, ["cov"], settings=settings, now=now)
    with Session(engine) as s:
        c1 = s.get(SourceCoverage, ref.id)
        assert (c1.last_documents_new, c1.last_documents_seen, c1.total_documents_new) == (3, 3, 3)
        assert c1.last_success_at == clock[0] and c1.last_new_at == clock[0] and c1.runs == 1

    clock[0] += timedelta(days=1)
    collect_now(engine, ["cov"], settings=settings, now=now)
    with Session(engine) as s:
        c2 = s.get(SourceCoverage, ref.id)
        assert c2.last_documents_new == 0 and c2.total_documents_new == 3 and c2.runs == 2
        assert c2.last_success_at == clock[0]  # a quiet visit is still a success
        assert c2.last_new_at == datetime(2026, 10, 28, 6, tzinfo=UTC)  # unchanged
        assert c2.last_not_modified == 1

    site.routes["/cat/"].status = 500
    clock[0] += timedelta(days=1)
    [failed] = collect_now(engine, ["cov"], settings=settings, now=now)
    assert failed.status == "error"
    with Session(engine) as s:
        c3 = s.get(SourceCoverage, ref.id)
        assert c3.last_status == "error" and c3.consecutive_failures == 1 and c3.runs == 3
        assert c3.last_success_at == datetime(2026, 10, 29, 6, tzinfo=UTC)  # last good visit kept
        assert c3.last_attempt_at == clock[0] and c3.total_documents_new == 3 and c3.last_error

    site.routes["/cat/"].status = 200
    clock[0] += timedelta(days=1)
    collect_now(engine, ["cov"], settings=settings, now=now)
    with Session(engine) as s:
        assert s.get(SourceCoverage, ref.id).consecutive_failures == 0


def test_coverage_report_by_region_asset_and_type(
    engine: Engine, site: Site, settings: Settings
) -> None:
    simple_site(site, 2)
    add_source(
        engine,
        "ru1",
        site.url("/cat/"),
        region_tags=["russia"],
        asset_tags=["fx"],
        type_tags=["central_bank"],
    )
    add_source(
        engine,
        "ru2",
        site.url("/cat/"),
        region_tags=["russia", "RU"],
        asset_tags=[],
        type_tags=["broker"],
    )
    add_source(engine, "us1", site.url("/missing/"), region_tags=["us"], type_tags=["central_bank"])
    add_source(engine, "off", site.url("/cat/"), region_tags=["russia"], enabled=False)
    collect_now(engine, ["ru1", "us1"], settings=settings)
    rows = coverage_rows(engine)
    by_slug = {r.slug: r for r in rows}
    assert by_slug["ru2"].last_status is None and by_slug["ru2"].yield_ratio is None
    assert by_slug["ru1"].yield_ratio == 1.0 and by_slug["us1"].last_status == "error"
    region = coverage_by_dimension(rows, "region")
    assert region["russia"] == {"sources": 2, "visited": 1, "last_new_documents": 2}
    assert region["us"] == {"sources": 1, "visited": 0, "last_new_documents": 0}
    assert coverage_by_dimension(rows, "type")["central_bank"]["sources"] == 2
    assert coverage_by_dimension(rows, "asset")["(untagged)"]["sources"] == 2


def test_collection_is_decoupled_from_processing(
    engine: Engine, site: Site, settings: Settings
) -> None:
    simple_site(site, 2)
    add_source(engine, "dec", site.url("/cat/"))
    for i in range(5):  # a processing backlog that must neither block nor be touched
        queue.enqueue(engine, "process.extract", {"n": i})
    schedule_day(engine, DAY)
    out = work(engine, settings=settings)
    assert len(out.results) == 1 and out.results[0].stats.documents_new == 2
    with Session(engine) as s:
        assert s.scalar(select(func.count()).select_from(Document)) == 2
        assert s.scalar(select(func.count()).select_from(Chunk)) == 2
        assert s.scalar(text("SELECT count(*) FROM extraction_runs")) == 0
    backlog = jobs(engine, "process.extract")
    assert len(backlog) == 5 and {j.state.value for j in backlog} == {"queued"}
    assert {j.kind for j in jobs(engine, None)} == {
        JOB_KIND,
        "process.extract",
    }  # nothing new enqueued


def test_worker_emits_a_visit_event(engine: Engine, site: Site, settings: Settings) -> None:
    simple_site(site, 1)
    ref = add_source(engine, "ev", site.url("/cat/"))
    schedule_day(engine, DAY)
    work(engine, settings=settings)
    with engine.connect() as conn:
        payload = conn.scalar(
            text(
                "SELECT payload FROM events WHERE kind = 'collect.web.visited' AND entity_id = :i"
            ),
            {"i": str(ref.id)},
        )
    assert payload["documents_new"] == 1 and payload["slug"] == "ev"


def test_collect_now_visits_named_sources_only_and_rejects_unknown(
    engine: Engine, site: Site, settings: Settings
) -> None:
    simple_site(site, 1)
    add_source(engine, "one", site.url("/cat/"))
    add_source(engine, "two", site.url("/cat/"))
    assert [r.slug for r in collect_now(engine, ["two"], settings=settings)] == ["two"]
    assert sorted(r.slug for r in collect_now(engine, None, settings=settings)) == ["one", "two"]
    with pytest.raises(SourceConfigError, match="nope"):
        collect_now(engine, ["nope"], settings=settings)


def test_collect_now_skips_disabled_sources_by_default(
    engine: Engine, site: Site, settings: Settings
) -> None:
    simple_site(site, 1)
    add_source(engine, "on", site.url("/cat/"))
    add_source(engine, "off", site.url("/cat/"), enabled=False)
    assert [r.slug for r in collect_now(engine, None, settings=settings)] == ["on"]
    with Session(engine) as s:
        assert s.scalar(select(func.count()).select_from(Source)) == 2


def test_scheduler_and_worker_support_all_five_collector_kinds_with_enable_flags(
    engine: Engine, site: Site, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mi.collectors.coverage import STATUS_OK, VisitOutcome, record_visit
    from mi.collectors.scheduler import COLLECTOR_KINDS, JOB_KINDS
    from mi.collectors.web import CollectResult, VisitStats

    assert COLLECTOR_KINDS == ("web", "rss", "telegram", "imap", "disclosures")
    simple_site(site, 1)
    site.add(
        "/rss.xml",
        f'<?xml version="1.0"?><rss version="2.0"><channel>'
        f"<item><link>{site.url('/files/0.pdf')}</link></item></channel></rss>",
        content_type="application/rss+xml",
    )
    site.add(
        "/s/macro_chan",
        """<!DOCTYPE html><html><body>
        <div class="tgme_channel_info"><div class="tgme_page_title">Macro Channel</div></div>
        <div class="tgme_widget_message" data-post="macro_chan/101">
          <div class="tgme_widget_message_text">CBR rate outlook<br>Stay hawkish</div>
          <a class="tgme_widget_message_date" href="https://t.me/macro_chan/101">
            <time datetime="2026-10-28T08:15:00+00:00">08:15</time>
          </a>
        </div>
        </body></html>""",
        content_type="text/html; charset=utf-8",
    )
    add_source(engine, "web_src", site.url("/cat/"), source_type="web")
    add_source(engine, "rss_src", site.url("/rss.xml"), source_type="rss")
    add_source(
        engine,
        "tg_src",
        site.url("/s/macro_chan"),
        source_type="telegram",
        config={"access_mode": "public_http", "channel": "macro_chan"},
    )
    add_source(
        engine,
        "imap_src",
        None,
        source_type="email",
        config={"access_mode": "imap", "mailbox": "INBOX"},
    )
    add_source(
        engine,
        "disc_src",
        site.url("/cat/"),
        source_type="disclosures",
        type_tags=["disclosures"],
    )

    # Disabling web via env flag leaves zero jobs scheduled when all other flags are off:
    monkeypatch.setenv("MI_COLLECT_ENABLE_WEB", "0")
    none_sched = schedule_day(engine, DAY)
    assert none_sched.enqueued == []
    assert sorted(none_sched.disabled) == ["disc_src", "imap_src", "rss_src", "tg_src", "web_src"]

    # Enable only rss + disclosures via env flags:
    monkeypatch.setenv("MI_COLLECT_ENABLE_RSS", "1")
    monkeypatch.setenv("MI_COLLECT_ENABLE_DISCLOSURES", "1")
    partial_sched = schedule_day(engine, DAY)
    assert sorted(partial_sched.enqueued) == ["disc_src", "rss_src"]
    assert sorted(partial_sched.disabled) == ["imap_src", "tg_src", "web_src"]

    # Enable all 5 collector kinds:
    for kind in COLLECTOR_KINDS:
        monkeypatch.setenv(f"MI_COLLECT_ENABLE_{kind.upper()}", "1")
    all_sched = schedule_day(engine, DAY)
    assert sorted(all_sched.enqueued) == ["imap_src", "tg_src", "web_src"]
    assert sorted(all_sched.already_queued) == ["disc_src", "rss_src"]
    assert all_sched.disabled == []
    assert all_sched.unsupported == []

    all_jobs = jobs(engine, kind=None)
    assert {j.kind for j in all_jobs} == set(JOB_KINDS.values())

    def custom_runner(kind_label: str):
        def _run(ref):
            ts = datetime(2026, 10, 28, 9, 0, tzinfo=UTC)
            stats = VisitStats(pages_fetched=1, documents_seen=2, documents_new=2)
            record_visit(
                engine,
                ref.id,
                VisitOutcome(
                    status=STATUS_OK,
                    started_at=ts,
                    finished_at=ts,
                    pages_fetched=1,
                    documents_seen=2,
                    documents_new=2,
                ),
            )
            return CollectResult(
                slug=ref.slug, status=STATUS_OK, started_at=ts, finished_at=ts, stats=stats
            )

        return _run

    # Running work with only rss enabled leases ONLY collect.rss:
    rss_only = work(engine, settings=settings, enabled_kinds={"rss": True})
    assert [r.slug for r in rss_only.results] == ["rss_src"]

    # Running work with all 5 kinds enabled drains the remaining 4 collector kinds
    # (using the real default Telegram runner, no fabricated telegram runner):
    rest = work(
        engine,
        settings=settings,
        runners={
            "imap": custom_runner("imap"),
        },
    )
    assert sorted(r.slug for r in rest.results) == ["disc_src", "imap_src", "tg_src", "web_src"]
    assert {j.state.value for j in jobs(engine, kind=None)} == {"done"}
    with Session(engine) as s:
        tg_doc = s.scalar(select(Document).where(Document.url == "https://t.me/macro_chan/101"))
        assert tg_doc is not None and "Stay hawkish" in (tg_doc.clean_text or "")


def test_worker_default_telegram_preview_collects_posts_without_custom_runner(
    engine: Engine, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Public-preview sources collect via the default worker/CLI path without a custom runner.

    MTProto sources use the native Telethon runner, covered by the mixed integration suite.
    """
    import httpx
    from typer.testing import CliRunner

    from mi.cli import app
    from mi.collectors.http import PoliteClient

    feed_v1 = """<!DOCTYPE html><html><body>
    <div class="tgme_channel_info"><div class="tgme_page_title">Macro</div></div>
    <div class="tgme_widget_message" data-post="macro_chan/41">
      <a class="tgme_widget_message_reply" href="https://t.me/macro_chan/40">
        <div class="tgme_widget_message_text">Quoted reply text to ignore</div>
      </a>
      <div class="tgme_widget_message_text">OFZ auction demand strong<br>Yield 15.8%</div>
      <span class="tgme_widget_message_views">4.2K</span>
      <a class="tgme_widget_message_date" href="https://t.me/macro_chan/41">
        <time datetime="2026-10-28T07:30:00+00:00">07:30</time>
      </a>
    </div>
    <div class="tgme_widget_message" data-post="macro_chan/42">
      <!-- media-only post without text: skipped -->
      <a class="tgme_widget_message_date" href="https://t.me/macro_chan/42">
        <time datetime="2026-10-28T07:45:00+00:00">07:45</time>
      </a>
    </div>
    <div class="tgme_widget_message" data-post="other_chan/999">
      <div class="tgme_widget_message_text">Ad from another channel</div>
    </div>
    </body></html>"""

    feed_v2 = feed_v1.replace("Yield 15.8%", "Yield 15.65% (revised)")
    state = {
        "body": feed_v1,
        "status": 200,
        "headers": {"Content-Type": "text/html; charset=utf-8"},
    }
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            state["status"],
            headers=state["headers"],
            content=state["body"].encode("utf-8"),
        )

    transport = httpx.MockTransport(handler)
    ref = add_source(
        engine,
        "tg_mtproto",
        None,
        source_type="telegram",
        config={"access_mode": "public_http", "channel": "@macro_chan", "language": "ru"},
    )

    # 1. Exercise CLI `mi collect schedule --kind telegram` + `mi collect work --kind telegram`
    # (the CLI passes no `runners` override):
    monkeypatch.setenv("MI_PG_DSN", str(engine.url.render_as_string(hide_password=False)))
    monkeypatch.setattr("mi.collectors.fetchers.scoped_transport", lambda *_a, **_kw: transport)
    cli = CliRunner()
    assert (
        cli.invoke(
            app, ["collect", "schedule", "--day", DAY.isoformat(), "--kind", "telegram"]
        ).exit_code
        == 0
    )
    work_res = cli.invoke(app, ["collect", "work", "--kind", "telegram"])
    assert work_res.exit_code == 0, work_res.output
    assert seen_urls == ["https://t.me/s/macro_chan"]

    with Session(engine) as s:
        docs = list(s.scalars(select(Document).where(Document.source_id == ref.id)))
        assert len(docs) == 1
        doc = docs[0]
        assert doc.url == "https://t.me/macro_chan/41"
        assert doc.doc_type == "post"
        assert doc.lang == "ru"
        assert doc.meta["external_id"] == "41"
        assert doc.clean_text == "OFZ auction demand strong\nYield 15.8%"
        assert "Quoted reply text" not in (doc.clean_text or "")
        cov = s.get(SourceCoverage, ref.id)
        assert cov is not None and cov.last_status == "ok" and cov.last_documents_new == 1

    # 2. Next day with edited post updates in place and records revision:
    state["body"] = feed_v2
    schedule_day(engine, DAY + timedelta(days=1), enabled_kinds=["telegram"])
    out2 = work(engine, settings=settings, enabled_kinds=["telegram"])
    assert len(out2.results) == 1 and out2.results[0].status == "ok"
    assert out2.results[0].stats.documents_updated == 1
    with Session(engine) as s:
        [updated] = list(s.scalars(select(Document).where(Document.source_id == ref.id)))
        assert "Yield 15.65% (revised)" in (updated.clean_text or "")
        assert len(updated.meta.get("revisions", [])) == 1

    # 3. Redirect off `/s/` (private/missing channel) fails visibly rather than silent no-op:
    state["status"] = 302
    state["headers"] = {"Location": "https://t.me/macro_chan"}
    state["body"] = ""
    schedule_day(engine, DAY + timedelta(days=2), enabled_kinds=["telegram"])
    out3 = work(
        engine,
        settings=settings,
        enabled_kinds=["telegram"],
        client_factory=lambda _ref: PoliteClient(
            delay_seconds=0.0,
            transport=httpx.MockTransport(
                lambda req: (
                    httpx.Response(302, headers={"Location": "https://t.me/macro_chan"})
                    if req.url.path.startswith("/s/")
                    else httpx.Response(200, text="<html><body>join channel</body></html>")
                )
            ),
        ),
    )
    assert len(out3.results) == 1 and out3.results[0].status == "error"
    assert "preview" in (out3.results[0].error or "").lower()
