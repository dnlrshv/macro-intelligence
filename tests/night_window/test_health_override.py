import json

import pytest
from sqlalchemy import select, text
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.cli import app
from mi.core.settings import get_settings
from mi.db import queue
from mi.db.models import Document
from mi.health.queries import collect_health
from mi.health.render import render_table
from mi.ops.window import allowed
from tests.collectors.fake_playwright import World
from tests.night_window.test_lifecycle import NIGHT, source

pytestmark = pytest.mark.db


def test_health_reports_window_inside_and_deferred_work_per_stage_readonly(
    engine, clock, settings, monkeypatch
):
    row = source(engine)
    with Session(engine) as session, session.begin():
        session.add(
            Document(
                source_id=row.id,
                clean_text="Untriaged content",
                title="Pending",
                available_at=clock[0],
            )
        )
    for kind in [
        "collect.web",
        "collect.rss-fulltext",
        "backfill.archive",
        "annotation.panel",
        "labels.build",
        "export.all",
    ]:
        queue.enqueue(engine, kind)
    with engine.connect() as conn:
        before = conn.execute(text("SELECT sum(attempts), count(*) FROM jobs")).one()
    report = collect_health(engine, now=clock[0])
    assert not report.window["inside"]
    deferred = report.window["deferred"]
    for stage in [
        "collected",
        "triaged",
        "full_text",
        "annotation",
        "reaction_labels",
        "exports",
        "backfill",
    ]:
        assert deferred[stage] >= 1, stage
    assert report.window["start"] == "00:30" and report.window["timezone"] == "Europe/Zurich"
    assert "Deferred to next window:" in render_table(report)
    assert json.loads(report.to_json())["window"] == report.window
    assert collect_health(engine, now=NIGHT).window["inside"]
    assert not any(collect_health(engine, now=NIGHT).window["deferred"].values())
    with engine.connect() as conn:
        assert conn.execute(text("SELECT sum(attempts), count(*) FROM jobs")).one() == before
    monkeypatch.setenv("MI_PG_DSN", engine.url.render_as_string(hide_password=False))
    monkeypatch.setattr("mi.collectors.browser.default_playwright", World().factory)
    get_settings.cache_clear()
    result = CliRunner().invoke(app, ["health", "--json"])
    assert result.exit_code == 0, result.output
    # CLI uses the real observation clock; the advertised config remains stable.
    assert json.loads(result.output)["window"]["timezone"] == "Europe/Zurich"


def test_owner_run_now_uses_existing_job_and_forwards_arguments_without_leaking_override(
    engine, clock, settings, monkeypatch
):
    from mi.extraction import pipeline

    calls = []

    def extract(engine, stage, **kwargs):
        calls.append((stage, kwargs["limit"], allowed()))
        return pipeline.WorkResult()

    monkeypatch.setattr(pipeline, "extract", extract)
    monkeypatch.setenv("MI_PG_DSN", engine.url.render_as_string(hide_password=False))
    get_settings.cache_clear()
    result = CliRunner().invoke(app, ["ops", "run-now", "extract.triage", "--limit", "13"])
    assert result.exit_code == 0, result.output
    assert calls == [("triage", 13, True)]
    assert not allowed()
    result = CliRunner().invoke(app, ["ops", "run-now", "unknown-job"])
    assert result.exit_code == 2 and "unknown job" in result.output
    assert not allowed()


def test_run_now_allows_actual_heavy_export_but_preserves_data_root_guard(
    engine, clock, settings, monkeypatch
):
    from mi.db.export import export_all
    from mi.ops.window import WindowClosed

    with pytest.raises(WindowClosed):
        export_all(engine, settings=settings)
    monkeypatch.setenv("MI_PG_DSN", engine.url.render_as_string(hide_password=False))
    get_settings.cache_clear()
    result = CliRunner().invoke(app, ["ops", "run-now", "db.export", "--day", "2026-11-15"])
    assert result.exit_code == 0, result.output
    assert (settings.data_root / "exports" / "2026-11-15" / "manifest.json").is_file()
    # A time override grants no filesystem exemption.
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "0")
    get_settings.cache_clear()
    result = CliRunner().invoke(app, ["ops", "run-now", "db.export"])
    assert result.exit_code == 2 and "data root refused" in result.output
    assert not allowed()


def test_run_now_admits_window_deferred_jobs_but_keeps_retry_deadlines(
    engine, clock, settings, monkeypatch
):
    from datetime import timedelta

    from mi.collectors.web import CollectResult, VisitStats, WebCollector
    from mi.db.models import Job, JobState
    from mi.ops.window import runtime_window

    row = source(engine)
    with engine.connect() as conn:
        db_now = conn.scalar(text("SELECT now()"))
    until = runtime_window().next_start(max(clock[0], db_now + timedelta(minutes=5)))
    deferred = queue.enqueue(
        engine,
        "collect.web",
        {"source_id": str(row.id)},
        idempotency_key="window",
        run_after=until,
        window_deferred=True,
    )
    retry = queue.enqueue(
        engine, "collect.web", {"source_id": str(row.id)}, idempotency_key="retry", run_after=until
    )
    calls = []

    def visit(self):
        calls.append(self.source.id)
        return CollectResult(self.source.slug, "ok", clock[0], clock[0], VisitStats())

    monkeypatch.setattr(WebCollector, "run", visit)
    monkeypatch.setenv("MI_PG_DSN", engine.url.render_as_string(hide_password=False))
    get_settings.cache_clear()
    result = CliRunner().invoke(app, ["ops", "run-now", "collect.work"])
    assert result.exit_code == 0, result.output
    assert calls == [row.id]
    with Session(engine) as session:
        assert session.get(Job, deferred.job_id).state == JobState.DONE
        assert session.get(Job, deferred.job_id).window_deferred_until is None
        assert session.get(Job, retry.job_id).state == JobState.QUEUED
    assert not allowed()


def test_run_now_rendered_collector_job_uses_existing_scheduler_and_worker(
    engine, clock, settings, monkeypatch
):
    from mi.collectors.web import CollectResult, VisitStats, WebCollector
    from mi.db.models import Job, JobState

    row = source(engine)
    calls = []

    def visit(self):
        calls.append(self.source.id)
        return CollectResult(self.source.slug, "ok", clock[0], clock[0], VisitStats())

    monkeypatch.setattr(WebCollector, "run", visit)
    monkeypatch.setenv("MI_PG_DSN", engine.url.render_as_string(hide_password=False))
    get_settings.cache_clear()
    result = CliRunner().invoke(app, ["ops", "run-now", "collect-web"])
    assert result.exit_code == 0, result.output
    assert calls == [row.id]
    with Session(engine) as session:
        assert session.scalar(select(Job.state)) == JobState.DONE
    assert not allowed()
