from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from mi.core.forecast_key import forecast_key
from mi.core.ids import sha256_text
from mi.db.models import (
    Document,
    ExtractionResult,
    ExtractionRun,
    Forecast,
    ForecastSighting,
    Person,
    Source,
    View,
)
from mi.extraction.pipeline import enqueue_documents as _enqueue_documents
from mi.extraction.pipeline import extract as _extract
from mi.extraction.pipeline import run_jobs as _run_jobs

pytestmark = pytest.mark.db

# Always due according to PostgreSQL's real clock, within the same UTC night for every call.
_TEST_NIGHT = datetime.now(UTC).replace(hour=2, minute=0, second=0, microsecond=0) - timedelta(
    days=1
)


def extract(engine, stage, **kwargs):
    """Process the complete corpus (including backfill), also on explicit re-extraction."""
    kwargs.setdefault("spare_quota", True)
    kwargs.setdefault("now", _TEST_NIGHT)
    return _extract(engine, stage, **kwargs)


def run_jobs(engine, stage, **kwargs):
    kwargs.setdefault("spare_quota", True)
    kwargs.setdefault("now", _TEST_NIGHT)
    return _run_jobs(engine, stage, **kwargs)


def enqueue_documents(engine, stage, **kwargs):
    kwargs.setdefault("now", _TEST_NIGHT)
    return _enqueue_documents(engine, stage, **kwargs)


def all_rows(engine, model):
    with Session(engine) as s:
        return list(s.scalars(select(model)).all())


def counts(engine):
    with Session(engine) as s:
        return {
            model.__tablename__: s.scalar(select(func.count()).select_from(model))
            for model in (ExtractionRun, ExtractionResult, Forecast, ForecastSighting, View)
        }


def run_corpus(engine, corpus):
    docs, provider = corpus
    triage = extract(engine, "triage", provider=provider)
    forecasts = extract(engine, "forecasts", provider=provider)
    return docs, provider, triage, forecasts


def test_corpus_helpers_process_backfill_in_both_stages_and_on_reextraction(engine, corpus):
    docs, provider, _, _ = run_corpus(engine, corpus)
    backfill_id = docs["backfill"]
    assert {
        row.stage for row in all_rows(engine, ExtractionResult) if row.document_id == backfill_id
    } == {"triage", "forecasts"}
    assert extract(engine, "forecasts", provider=provider, reextract=True).completed == 8
    assert (
        len(
            [
                row
                for row in all_rows(engine, ExtractionResult)
                if row.document_id == backfill_id and row.stage == "forecasts"
            ]
        )
        == 2
    )


def test_every_document_triaged_flagged_only_extracted_and_traps_are_empty(
    engine, corpus, fixture_docs
):
    docs, provider, triage, forecasts = run_corpus(engine, corpus)
    assert (triage.completed, forecasts.completed, triage.failed, forecasts.failed) == (10, 8, 0, 0)
    assert [call[0] for call in provider.calls] == ["triage", "extraction"]
    assert [len(call[2]) for call in provider.calls] == [10, 8]
    assert provider.preflights == ["triage", "extraction"]
    expected = {str(docs[r["label"]]) for r in fixture_docs if r["triage"]["has_forecasts"]}
    assert {d.id for d in provider.calls[1][2]} == expected
    triages = [r for r in all_rows(engine, ExtractionResult) if r.stage == "triage"]
    assert {r.document_id for r in triages} == set(docs.values())
    for row in fixture_docs:
        assert next(r.data for r in triages if r.document_id == docs[row["label"]]) == row["triage"]
    assert (
        len([r for r in fixture_docs if r["label"].startswith("trap")]) / len(fixture_docs) == 0.3
    )
    sightings = all_rows(engine, ForecastSighting)
    assert not {r.document_id for r in sightings} & {docs[f"trap-{i}"] for i in range(3)}
    assert len(all_rows(engine, View)) == 7
    assert all((v.subject, v.stance, v.rationale) for v in all_rows(engine, View))


def test_fields_target_mapping_source_separation_revision_and_dedup(engine, corpus):
    docs, _, _, _ = run_corpus(engine, corpus)
    forecasts = all_rows(engine, Forecast)
    assert len(forecasts) == 6  # news is another sighting of the first call
    with Session(engine) as s:
        jane = s.scalar(select(Person).where(Person.name == "Jane Doe"))
        primary = s.scalar(
            select(Forecast).where(Forecast.forecast_type == "direction", Forecast.direction == -1)
        )
        revision = s.scalar(
            select(Forecast).where(Forecast.forecast_type == "direction", Forecast.direction == 1)
        )
        assert primary.person_id == jane.id and primary.forecaster_role == "strategist"
        assert primary.forecast_key == forecast_key(
            person_id=jane.id,
            target_id="US.CPI.YOY",
            made_at=datetime(2026, 1, 2, tzinfo=UTC),
            forecast_type="direction",
        )
        assert revision.revision_of_id == primary.id
        sightings = list(
            s.scalars(select(ForecastSighting).where(ForecastSighting.forecast_id == primary.id))
        )
        assert len(sightings) == 2
        assert {r.sighting_tier.value for r in sightings} == {
            "primary_author_doc",
            "third_party_quote",
        }
        news = next(r for r in sightings if r.document_id == docs["news"])
        reporter = s.get(Source, s.get(Document, news.document_id).source_id)
        assert reporter.institution_id is None and primary.institution_id is not None
        assert primary.meta["ranking_eligible"]
        level = next(f for f in forecasts if f.forecast_type == "level")
        assert level.target_id is None and level.unresolved_target_text == "Mars unemployment"
        assert level.value_level == 8 and level.value_unit == "percent"
        assert not level.meta["ranking_eligible"]
        relative = next(f for f in forecasts if f.forecast_type == "relative")
        assert relative.relative_target_id is None and relative.relative_unresolved_text == "GOLD"
        assert (
            relative.condition_text == "the Fed cuts"
            and relative.condition_deadline == datetime(2026, 6, 30, tzinfo=UTC)
        )
        assert relative.conviction == 0.8 and relative.forecaster_role == "research team"
        range_call = next(f for f in forecasts if f.forecast_type == "range")
        assert (range_call.value_low, range_call.value_high) == (2, 3)
        inferred = next(f for f in forecasts if f.forecast_type == "probability")
        assert (
            inferred.probability == 0.4 and not inferred.horizon_explicit and inferred.horizon_end
        )
        assert "horizon_not_explicit" in inferred.meta["ranking_exclusions"]
        for sighting in all_rows(engine, ForecastSighting):
            document = s.get(Document, sighting.document_id)
            assert document.clean_text[sighting.char_start : sighting.char_end] == sighting.quote
            assert sighting.text_sha256 == sha256_text(document.clean_text)


def test_reextraction_preserves_runs_normalized_values_and_canonical_rows(engine, corpus):
    docs, provider, _, _ = run_corpus(engine, corpus)
    before = counts(engine)
    old_raw = {r.id: copy.deepcopy(r.raw_json) for r in all_rows(engine, ExtractionRun)}
    old_forecasts = {
        f.id: (f.value_level, f.direction, f.extraction_run_id) for f in all_rows(engine, Forecast)
    }
    old_results = {r.id: copy.deepcopy(r.data) for r in all_rows(engine, ExtractionResult)}
    provider.outputs[str(docs["primary"])]["extraction"]["forecasts"][0]["direction"] = 1
    assert extract(engine, "forecasts", provider=provider).completed == 0
    assert counts(engine) == before
    assert extract(engine, "forecasts", provider=provider, reextract=True).completed == 8
    after = counts(engine)
    assert after["extraction_runs"] == before["extraction_runs"] + 8
    assert after["extraction_results"] == before["extraction_results"] + 8
    assert (
        after["forecasts"] == before["forecasts"]
        and after["forecast_sightings"] == before["forecast_sightings"]
    )
    assert {
        f.id: (f.value_level, f.direction, f.extraction_run_id) for f in all_rows(engine, Forecast)
    } == old_forecasts
    assert all(
        r.data == old_results[r.id]
        for r in all_rows(engine, ExtractionResult)
        if r.id in old_results
    )
    snapshots = [
        r
        for r in all_rows(engine, ExtractionResult)
        if r.document_id == docs["primary"] and r.stage == "forecasts"
    ]
    assert {r.data["forecasts"][0]["normalized"]["direction"] for r in snapshots} == {-1, 1}
    for run in all_rows(engine, ExtractionRun):
        assert (run.provider, run.mode) == ("fake", "api")
        assert run.model in {"cheap", "strong"} and len(run.prompt_sha) == 64
        assert run.schema_version.startswith("mi.llm.batch/1:mi.extraction.")
        if run.id in old_raw:
            assert run.raw_json == old_raw[run.id]
        else:
            assert run.raw_json == provider.outputs[str(run.document_id)][run.task]
        assert run.provenance["request_id"] and run.provenance["text_sha256"]


@pytest.mark.parametrize("table", ["extraction_runs", "extraction_results"])
def test_audit_rows_refuse_update_delete_and_truncate(engine, corpus, table):
    run_corpus(engine, corpus)
    for sql in (
        f"UPDATE {table} SET created_at = now()",
        f"DELETE FROM {table}",
        f"TRUNCATE {table} CASCADE",
    ):
        with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
            conn.execute(text(sql))


def test_invalid_quotes_dates_and_backfill_inference_are_audited_not_stored(engine, corpus):
    docs, provider = corpus
    provider.outputs[str(docs["primary"])]["extraction"]["forecasts"][0]["char_start"] = 0
    provider.outputs[str(docs["revision"])]["extraction"]["forecasts"][0]["made_at"] = (
        "2025-01-01T00:00:00Z"
    )
    provider.outputs[str(docs["backfill"])]["extraction"]["forecasts"][0]["horizon_explicit"] = (
        False
    )
    run_corpus(engine, corpus)
    results = {
        r.document_id: r for r in all_rows(engine, ExtractionResult) if r.stage == "forecasts"
    }
    for label, reason in (("primary", "quote"), ("revision", "made_at"), ("backfill", "backfill")):
        decision = results[docs[label]].data["forecasts"][0]
        assert decision["status"] == "rejected" and reason in decision["reason"]
    assert not {docs[label] for label in ("primary", "revision", "backfill")} & {
        s.document_id for s in all_rows(engine, ForecastSighting)
    }
    runs = {r.id: r for r in all_rows(engine, ExtractionRun)}
    assert runs[results[docs["backfill"]].extraction_run_id].raw_json["forecasts"][0]["horizon_end"]


def test_retrospective_without_prior_never_creates_first_instance(engine, corpus):
    _docs, provider = corpus
    for outputs in provider.outputs.values():
        for forecast in outputs["extraction"]["forecasts"]:
            forecast["retrospective"] = True
            forecast["made_at"] = "2020-01-01T00:00:00Z"
    run_corpus(engine, corpus)
    assert not all_rows(engine, Forecast) and not all_rows(engine, ForecastSighting)
    decisions = [
        f
        for r in all_rows(engine, ExtractionResult)
        if r.stage == "forecasts"
        for f in r.data["forecasts"]
    ]
    assert len(decisions) == 7 and all(
        "retrospective_without_prospective" in f["reason"] for f in decisions
    )


def test_retrospective_can_attach_to_existing_prospective_call(engine, corpus):
    docs, provider = corpus
    extract(engine, "triage", provider=provider)
    enqueue_documents(engine, "forecasts", limit=1)
    assert run_jobs(engine, "forecasts", provider=provider).completed == 1
    with Session(engine) as s:
        news = s.get(Document, docs["news"])
        news.published_at = datetime(2026, 10, 1, tzinfo=UTC)
        s.commit()
    provider.outputs[str(docs["news"])]["extraction"]["forecasts"][0]["retrospective"] = True
    extract(engine, "triage", provider=provider)
    extract(engine, "forecasts", provider=provider)
    sightings = [s for s in all_rows(engine, ForecastSighting) if s.document_id == docs["news"]]
    assert len(sightings) == 1 and sightings[0].retrospective
    with Session(engine) as s:
        canonical = s.get(Forecast, sightings[0].forecast_id)
        assert not canonical.retrospective
        assert canonical.made_at == datetime(2026, 1, 2, tzinfo=UTC)


@pytest.mark.parametrize("allow", [False, True])
def test_extraction_follows_premium_body_policy(engine, corpus, monkeypatch, allow):
    from mi.core.settings import get_settings

    monkeypatch.setenv("MI_PREMIUM_BODIES", "allow" if allow else "withhold")
    get_settings.cache_clear()
    try:
        _assert_extraction_policy(engine, corpus, allow)
    finally:
        get_settings.cache_clear()


def _assert_extraction_policy(engine, corpus, allow):
    """Q10b: a body read through a premium session stays on the host. It is never enqueued,
    and a job queued before its body became premium is completed as skipped, unsent."""
    docs, provider = corpus
    premium_id = next(iter(docs.values()))
    assert enqueue_documents(engine, "triage") == len(docs)
    with Session(engine) as s, s.begin():
        doc = s.get(Document, premium_id)
        doc.meta = {**doc.meta, "license_class": "premium", "full_text_access": "premium_session"}
    result = run_jobs(engine, "triage", provider=provider)
    sent = {d.id for call in provider.calls for d in call[2]}
    if allow:
        assert str(premium_id) in sent
        assert (result.completed, result.skipped, result.failed) == (len(docs), 0, 0)
        assert enqueue_documents(engine, "triage", reextract=True) == len(docs)
        return
    assert str(premium_id) not in sent
    assert len(sent) == len(docs) - 1
    assert (result.completed, result.skipped, result.failed) == (len(docs) - 1, 1, 0)
    with Session(engine) as s:
        assert s.execute(
            text(
                "SELECT state, result FROM jobs WHERE kind = 'extract.triage' "
                "AND payload->>'document_id' = :id"
            ),
            {"id": str(premium_id)},
        ).one() == ("done", {"skipped": "premium_body_withheld"})
    assert enqueue_documents(engine, "triage", reextract=True) == len(docs) - 1


def test_extraction_triage_defers_an_owed_premium_summary(engine, corpus, tmp_path, monkeypatch):
    from mi.core.settings import get_settings
    from mi.db.models import AnnotationTriage, Job, LicenseClass
    from tests.collectors.test_rss_premium import _session

    docs, provider = corpus
    doc_id = next(iter(docs.values()))
    root = tmp_path / "session-data"
    _session(root)
    monkeypatch.setenv("MI_DATA_ROOT", str(root))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    get_settings.cache_clear()
    try:
        assert enqueue_documents(engine, "triage") == len(docs)
        with Session(engine) as session, session.begin():
            doc = session.get(Document, doc_id)
            src = session.get(Source, doc.source_id)
            src.source_type = "rss"
            src.license_class = LicenseClass.PREMIUM
            src.config = {"premium_full_text": {"enabled": True}}
            doc.url = "https://www.wsj.com/articles/owed"
            doc.meta = {**doc.meta, "collector": "rss"}
        run_jobs(engine, "triage", provider=provider)
        assert str(doc_id) not in {d.id for call in provider.calls for d in call[2]}
        with Session(engine) as session, session.begin():
            job = session.scalar(
                select(Job).where(Job.payload["document_id"].astext == str(doc_id))
            )
            assert (job.state.value, job.attempts, job.last_error) == (
                "queued",
                0,
                "awaiting_full_text",
            )
            decision = session.scalar(
                select(AnnotationTriage).where(AnnotationTriage.document_id == doc_id)
            )
            assert decision.reason == "awaiting_full_text"
            job.run_after = datetime.now(UTC) - timedelta(minutes=1)
            doc = session.get(Document, doc_id)
            doc.meta = {**doc.meta, "premium_full_text_attempts": 3}
        assert run_jobs(engine, "triage", provider=provider).completed == 1
        assert str(doc_id) in {d.id for call in provider.calls for d in call[2]}
    finally:
        get_settings.cache_clear()
