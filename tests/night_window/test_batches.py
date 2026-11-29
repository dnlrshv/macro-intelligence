"""Panel/extraction completed outputs survive cutoff and only missing work resumes."""

from datetime import timedelta

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from mi.annotation.runner import run_panel
from mi.db.models import Annotation, Document, Job, JobState
from mi.extraction import pipeline
from mi.ops.window import WindowExpired
from tests.annotation.test_runner import (
    configure,
    documents,
)
from tests.night_window.test_lifecycle import NIGHT, ready, source

pytestmark = pytest.mark.db


def test_panel_stops_new_batches_at_end_and_next_window_only_fills_missing_cells(
    engine, clock, settings, write_snapshot, inference
):
    row = source(engine)
    documents((engine, row.id), 20)
    gate = configure(settings.data_root, write_snapshot)
    clock[0] = NIGHT
    calls, _, hook, _ = inference

    def end_after_first(_):
        clock[0] += timedelta(hours=5)

    hook[0] = end_after_first
    report = run_panel(engine, gate=gate, seat="claude-opus-5-5")
    assert report[0].completed == 10 and report[0].status == "deferred"
    assert len(calls) == 1
    with Session(engine) as session:
        ids = set(session.scalars(select(Annotation.document_id).where(Annotation.ok)))
        assert len(ids) == 10
    clock[0] = NIGHT + timedelta(days=1)
    hook[0] = None
    report = run_panel(engine, gate=gate, seat="claude-opus-5-5")
    assert report[0].completed == 10
    assert len(calls) == 2
    assert not set(calls[0][1]) & set(calls[1][1])
    with Session(engine) as session:
        assert (
            session.scalar(select(func.count()).select_from(Annotation).where(Annotation.ok)) == 20
        )


def test_panel_grace_checkpoint_keeps_previous_batch_and_does_not_store_interrupted_cells(
    engine, clock, settings, write_snapshot, inference
):
    row = source(engine)
    documents((engine, row.id), 30)
    gate = configure(settings.data_root, write_snapshot)
    clock[0] = NIGHT
    calls, _, hook, _ = inference

    def interrupt_second(_):
        if len(calls) == 2:
            raise WindowExpired()

    hook[0] = interrupt_second
    report = run_panel(engine, gate=gate, seat="claude-opus-5-5")
    assert report[0].completed == 15 and report[0].status == "deferred"
    with Session(engine) as session:
        assert (
            session.scalar(select(func.count()).select_from(Annotation).where(Annotation.ok)) == 15
        )
    hook[0] = None
    clock[0] = NIGHT + timedelta(days=1)
    report = run_panel(engine, gate=gate, seat="claude-opus-5-5")
    assert report[0].completed == 15
    assert not set(calls[0][1]) & set(calls[-1][1])
    with Session(engine) as session:
        assert (
            session.scalar(select(func.count()).select_from(Annotation).where(Annotation.ok)) == 30
        )


def test_extraction_releases_unstarted_batches_after_end_and_resumes_without_reextracting(
    engine, clock, settings, monkeypatch
):
    from mi.core.ids import sha256_text

    row = source(engine)
    with Session(engine) as session, session.begin():
        for index in range(20):
            session.add(
                Document(
                    source_id=row.id,
                    title=f"News {index}",
                    clean_text=f"News item {index}",
                    text_sha256=sha256_text(f"News item {index}"),
                    available_at=NIGHT,
                )
            )
    clock[0] = NIGHT
    pipeline.enqueue_documents(engine, "triage", limit=20, now=NIGHT)
    calls = []

    def complete(provider, task, prompt, schema, docs):
        calls.append([d.id for d in docs])
        clock[0] += timedelta(hours=5)
        from mi.llm.batching import BatchItem
        from mi.llm.types import Provenance

        provenance = Provenance(
            task, "fake", "cli", "test", sha256_text(prompt), "1", 1, "q8a", NIGHT.isoformat(), 1
        )
        data = {
            "summary": "No forecast.",
            "key_points": [],
            "doc_type": "news",
            "region_tags": [],
            "sector_tags": [],
            "asset_tags": [],
            "has_forecasts": False,
        }
        return {d.id: BatchItem(d.id, data, provenance) for d in docs}

    monkeypatch.setattr(pipeline, "complete_batched", complete)
    result = pipeline.run_jobs(engine, "triage", limit=20, now=NIGHT)
    assert result.completed == 10 and result.failed == 0
    assert len(calls) == 1
    with Session(engine) as session:
        assert (
            session.scalar(select(func.count()).select_from(Job).where(Job.state == JobState.DONE))
            == 10
        )
        waiting = list(session.scalars(select(Job).where(Job.state == JobState.QUEUED)))
        assert len(waiting) == 10 and all(j.attempts == 0 for j in waiting)
    ready(engine)
    clock[0] = NIGHT + timedelta(days=1)
    result = pipeline.run_jobs(engine, "triage", limit=20, now=clock[0])
    assert result.completed == 10 and result.failed == 0
    assert not set(calls[0]) & set(calls[1])


def test_panel_enforces_grace_deadline_during_uncooperative_provider_call(
    engine, clock, settings, write_snapshot, inference, monkeypatch
):
    import time

    row = source(engine)
    documents((engine, row.id), 5)
    gate = configure(settings.data_root, write_snapshot)
    clock[0] = NIGHT.replace(hour=5, minute=59, second=59, microsecond=999000)
    monkeypatch.setenv("MI_WINDOW_GRACE_SECONDS", "1")
    inference[2][0] = lambda _: time.sleep(2)
    report = run_panel(engine, gate=gate, seat="claude-opus-5-5")
    assert report[0].status == "deferred" and report[0].completed == 0
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Annotation)) == 0
