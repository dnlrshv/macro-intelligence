from __future__ import annotations

import copy
from datetime import UTC, datetime

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from mi.db import queue
from mi.db.models import (
    Document,
    ExtractionResult,
    Forecast,
    Job,
    JobAttempt,
    JobState,
    Target,
)
from mi.extraction.pipeline import enqueue_documents as _enqueue_documents
from mi.extraction.pipeline import (
    extract as _extract,
)
from mi.extraction.pipeline import (
    run_jobs as _run_jobs,
)
from mi.llm import ProviderError

from .test_pipeline_db import all_rows, run_corpus

pytestmark = pytest.mark.db

_TEST_NIGHT = datetime(2026, 10, 30, 2, tzinfo=UTC)


def extract(engine, stage, **kwargs):
    """These queue tests exercise extraction behavior with quota available overnight."""
    kwargs.setdefault("spare_quota", True)
    kwargs.setdefault("now", _TEST_NIGHT)
    return _extract(engine, stage, **kwargs)


def run_jobs(engine, stage, **kwargs):
    """These queue tests exercise extraction behavior with quota available overnight."""
    kwargs.setdefault("spare_quota", True)
    kwargs.setdefault("now", _TEST_NIGHT)
    return _run_jobs(engine, stage, **kwargs)


def enqueue_documents(engine, stage, **kwargs):
    """Schedule the test corpus within the same available quota window."""
    kwargs.setdefault("now", _TEST_NIGHT)
    return _enqueue_documents(engine, stage, **kwargs)


def test_limit_idempotency_attempts_and_progress_past_completed_documents(engine, corpus):
    docs, provider = corpus
    assert enqueue_documents(engine, "triage", limit=3) == 3
    assert len(all_rows(engine, Job)) == 3
    assert run_jobs(engine, "triage", limit=2, provider=provider).completed == 2
    assert run_jobs(engine, "triage", limit=2, provider=provider).completed == 1
    assert extract(engine, "triage", limit=3, provider=provider).completed == 3
    assert extract(engine, "triage", limit=100, provider=provider).completed == 4
    assert extract(engine, "triage", provider=provider).completed == 0
    jobs = all_rows(engine, Job)
    assert len(jobs) == len(docs) and all(j.state == JobState.DONE for j in jobs)
    assert len(all_rows(engine, JobAttempt)) == len(docs)
    assert all(j.attempts == 1 and j.max_attempts >= 200 for j in jobs)
    assert all(j.result["extraction_result_id"] for j in jobs)
    assert all(a.outcome.value == "done" for a in all_rows(engine, JobAttempt))


def test_untriaged_docs_never_reach_extraction(engine, corpus):
    _, provider = corpus
    assert enqueue_documents(engine, "forecasts") == 0
    assert run_jobs(engine, "forecasts", provider=provider).completed == 0
    assert provider.calls == []


def test_document_change_after_enqueue_and_during_call_is_fenced(engine, corpus):
    docs, provider = corpus
    enqueue_documents(engine, "triage", limit=1)
    with Session(engine) as s, s.begin():
        s.get(Document, docs["primary"]).clean_text += " changed"
    result = run_jobs(engine, "triage", provider=provider)
    assert result.failed == 1 and not provider.calls
    assert extract(engine, "triage", provider=provider).completed == 10
    enqueue_documents(engine, "forecasts", limit=1)

    def edit(task, documents):
        with Session(engine) as s, s.begin():
            s.get(Document, docs["primary"]).clean_text += " changed again"

    provider.on_call = edit
    assert run_jobs(engine, "forecasts", provider=provider).failed == 1
    assert not all_rows(engine, Forecast)


def test_latest_triage_blocks_stale_positive_and_false_positive_jobs(engine, corpus):
    docs, provider = corpus
    extract(engine, "triage", provider=provider)
    assert enqueue_documents(engine, "forecasts") == 8
    provider.outputs[str(docs["primary"])]["triage"]["has_forecasts"] = False
    assert extract(engine, "triage", provider=provider, reextract=True).completed == 10
    result = run_jobs(engine, "forecasts", provider=provider)
    assert result.skipped == 8 and not [c for c in provider.calls if c[0] == "extraction"]
    assert extract(engine, "forecasts", provider=provider).completed == 7
    outputs = [r for r in all_rows(engine, ExtractionResult) if r.stage == "forecasts"]
    assert docs["primary"] not in {r.document_id for r in outputs}


def test_provider_failure_records_failed_attempts_and_allows_retry(engine, corpus):
    _, provider = corpus
    provider.error = ProviderError("fake subscription interrupted")
    result = extract(engine, "triage", provider=provider)
    assert (result.completed, result.failed) == (0, 10)
    assert not all_rows(engine, ExtractionResult)
    assert all(j.state == JobState.QUEUED and j.attempts == 1 for j in all_rows(engine, Job))
    assert all(a.outcome.value == "failed" for a in all_rows(engine, JobAttempt))
    provider.error = None
    with engine.begin() as conn:
        conn.execute(text("UPDATE jobs SET run_after = now()"))
    assert extract(engine, "triage", provider=provider).completed == 10
    assert len(all_rows(engine, Job)) == 10 and len(all_rows(engine, JobAttempt)) == 20


def test_batches_use_mi_llm_5_to_15_and_keep_earlier_success_on_later_failure(engine, corpus):
    docs, provider = corpus
    exemplar = copy.deepcopy(provider.outputs[str(docs["primary"])])
    with Session(engine) as s, s.begin():
        source_id = s.get(Document, docs["primary"]).source_id
        for i in range(22):
            d = Document(source_id=source_id, title=f"extra {i}", clean_text="example")
            s.add(d)
            s.flush()
            provider.outputs[str(d.id)] = copy.deepcopy(exemplar)

    def fail_second(task, documents):
        if len(provider.calls) == 2:
            raise ProviderError("second batch failed")

    provider.on_call = fail_second
    result = extract(engine, "triage", provider=provider)
    assert [len(c[2]) for c in provider.calls] == [11, 11, 10]
    assert (result.completed, result.failed) == (21, 11)
    assert len(all_rows(engine, ExtractionResult)) == 21
    assert len(provider.preflights) == 3


def test_unknown_named_people_at_same_institution_are_distinct_from_each_other_and_house_view(
    engine, corpus
):
    docs, provider = corpus
    for label, name in (("primary", "Unknown One"), ("news", "Unknown Two")):
        provider.outputs[str(docs[label])]["extraction"]["forecasts"][0]["forecaster"]["person"] = (
            name
        )
    provider.outputs[str(docs["revision"])]["extraction"]["forecasts"][0]["forecaster"] = {
        "institution": "Example Bank"
    }
    run_corpus(engine, corpus)
    direction = [f for f in all_rows(engine, Forecast) if f.forecast_type.value == "direction"]
    assert len(direction) == 3 and len({f.forecast_key for f in direction}) == 3
    assert {f.forecaster_text for f in direction} == {"unknown one", "unknown two", None}
    from mi.core.forecast_key import forecast_key

    for stored in direction:
        assert stored.forecast_key == forecast_key(
            person_id=stored.person_id,
            institution_id=stored.institution_id,
            forecaster_text=stored.forecaster_text,
            target_id=stored.target_id,
            unresolved_target_text=stored.unresolved_target_text,
            made_at=stored.made_at,
            forecast_type=stored.forecast_type,
        )
        if stored.forecaster_text:
            assert stored.institution_id is None
            assert stored.meta["reported_institution_id"]
            assert stored.meta["forecaster"]["institution"] == "Example Bank"

    house = next(f for f in direction if f.forecaster_text is None)
    assert (
        house.revision_of_id is None
    )  # no prior house call; never link a different person's revision


def test_targets_require_exact_unique_registry_match_and_relative_leg_resolves(engine, corpus):
    docs, provider = corpus
    with Session(engine) as s, s.begin():
        s.add(Target(id="GOLD", name="Gold", kind="commodity"))
        s.add_all(
            [
                Target(id="AMBIG.1", name="Same name", kind="macro"),
                Target(id="AMBIG.2", name="Same name", kind="macro"),
            ]
        )
    provider.outputs[str(docs["primary"])]["extraction"]["forecasts"][0]["target_text"] = (
        "  us cpi year on year "
    )
    provider.outputs[str(docs["unknown"])]["extraction"]["forecasts"][0]["target_text"] = (
        "Same name"
    )
    provider.outputs[str(docs["news"])]["extraction"]["forecasts"][0]["target_text"] = (
        "US.CPI.YO"  # close is not a match
    )
    run_corpus(engine, corpus)
    forecasts = all_rows(engine, Forecast)
    assert (
        next(f for f in forecasts if f.forecast_type.value == "relative").relative_target_id
        == "GOLD"
    )
    unresolved = {f.unresolved_target_text for f in forecasts if f.target_id is None}
    assert unresolved == {"Same name", "US.CPI.YO"}
    assert len(all_rows(engine, Target)) == 4  # no invented registry rows


def test_revisions_do_not_cross_targets_or_link_a_future_call(engine, corpus):
    docs, provider = corpus
    provider.outputs[str(docs["revision"])]["extraction"]["forecasts"][0]["target_text"] = (
        "different metric"
    )
    provider.outputs[str(docs["primary"])]["extraction"]["forecasts"][0]["is_revision"] = True
    run_corpus(engine, corpus)
    directions = [f for f in all_rows(engine, Forecast) if f.forecast_type.value == "direction"]
    assert all(f.revision_of_id is None for f in directions)
    assert all("revision_unresolved" in f.meta["ranking_exclusions"] for f in directions)


def test_empty_and_unpublished_documents_still_get_triage(engine, corpus):
    docs, provider = corpus
    with Session(engine) as s, s.begin():
        document = s.get(Document, docs["primary"])
        document.clean_text = None
        document.published_at = None
        document.published_at_confidence = "unknown"
    provider.outputs[str(docs["primary"])]["triage"]["has_forecasts"] = False
    assert extract(engine, "triage", provider=provider).completed == 10
    supplied = next(d for d in provider.calls[0][2] if d.id == str(docs["primary"]))
    assert supplied.text == "" and supplied.meta["published_at"] is None


def test_low_confidence_and_horizonless_forecasts_stored_but_excluded_from_ranking(engine, corpus):
    docs, provider = corpus
    with Session(engine) as s, s.begin():
        s.get(Document, docs["primary"]).published_at_confidence = "low"
    for label in ("primary", "news"):
        payload = provider.outputs[str(docs[label])]["extraction"]["forecasts"][0]
        payload.update(horizon_end=None, horizon_explicit=False)
    run_corpus(engine, corpus)
    primary = next(
        f
        for f in all_rows(engine, Forecast)
        if f.forecast_type.value == "direction" and f.direction == -1
    )
    assert primary.horizon_end is None and not primary.meta["ranking_eligible"]
    assert set(primary.meta["ranking_exclusions"]) == {
        "publication_date_uncertain",
        "horizon_not_explicit",
    }


def test_changed_during_call_output_is_retained_as_discarded_audit(engine, corpus):
    docs, provider = corpus

    def edit(task, documents):
        with Session(engine) as s, s.begin():
            s.get(Document, docs["primary"]).clean_text = "new text"

    provider.on_call = edit
    result = extract(engine, "triage", provider=provider, limit=1)
    assert result.failed == 1
    audit = all_rows(engine, ExtractionResult)[0]
    assert audit.data == {"status": "discarded", "reason": "document changed during model call"}
    from mi.db.models import ExtractionRun

    assert (
        all_rows(engine, ExtractionRun)[0].raw_json
        == provider.outputs[str(docs["primary"])]["triage"]
    )
    provider.on_call = None
    assert extract(engine, "triage", provider=provider, limit=1).completed == 1


def test_semantically_invalid_triage_is_retained_and_retried(engine, corpus):
    docs, provider = corpus
    provider.outputs[str(docs["primary"])]["triage"]["doc_type"] = "  "
    result = extract(engine, "triage", provider=provider, limit=1)
    assert result.failed == 1 and result.completed == 0
    audit = all_rows(engine, ExtractionResult)[0]
    assert audit.data["status"] == "rejected" and not audit.data["has_forecasts"]
    assert all_rows(engine, Job)[0].state == JobState.QUEUED
    assert enqueue_documents(engine, "forecasts") == 0


@pytest.mark.parametrize("window_bounded", [False, True])
def test_lost_lease_rolls_back_audit_and_results_atomically(engine, corpus, window_bounded):
    _, provider = corpus

    def lose_lease(task, documents):
        with engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE jobs SET lease_until = now() - interval '1 second', "
                    "window_deferred_until = CASE WHEN :bounded THEN window_deferred_until ELSE NULL END "
                    "WHERE state = 'leased'"
                ),
                {"bounded": window_bounded},
            )
        queue.reap_expired(engine)

    provider.on_call = lose_lease
    with pytest.raises(queue.LeaseLost):
        extract(engine, "triage", limit=1, provider=provider)
    assert not all_rows(engine, ExtractionResult)
    from mi.db.models import ExtractionRun

    assert not all_rows(engine, ExtractionRun)
    job = all_rows(engine, Job)[0]
    assert job.state == JobState.QUEUED
    assert job.attempts == (0 if window_bounded else 1)
    # Legacy/unbounded leases still expire normally. Window-owned leases preserve
    # their durable recovery time and retry allowance when a worker is lost.
    assert all_rows(engine, JobAttempt)[0].outcome.value == (
        "deferred" if window_bounded else "expired"
    )
    if window_bounded:
        assert job.window_deferred_until is not None
        assert job.run_after == job.window_deferred_until
    else:
        assert job.window_deferred_until is None


def _process_forecasts(dsn, outputs):
    # Production workers are processes: their main thread owns the bounded signal
    # deadline. Each child builds its own engine and mock provider, with no shared pool.
    from mi.db.engine import make_engine
    from mi.ops import window
    from tests.extraction.conftest import FakeProvider

    window.utc_now = lambda: _TEST_NIGHT
    engine = make_engine(dsn)
    try:
        return run_jobs(engine, "forecasts", limit=4, provider=FakeProvider(outputs))
    finally:
        engine.dispose()


def test_concurrent_workers_never_process_the_same_sighting_twice(engine, corpus):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    _, provider = corpus
    extract(engine, "triage", provider=provider)
    enqueue_documents(engine, "forecasts")
    # Workers overlap queue claiming and canonical/sighting inserts, each with the
    # same host window policy and an independently enforced main-thread deadline.
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        futures = [
            pool.submit(
                _process_forecasts,
                engine.url.render_as_string(hide_password=False),
                provider.outputs,
            )
            for _ in range(2)
        ]
        results = [f.result() for f in futures]
    assert sum(r.completed for r in results) == 8
    assert all(r.failed == 0 for r in results)
    assert len(all_rows(engine, Forecast)) == 6
    from mi.db.models import ForecastSighting

    assert len(all_rows(engine, ForecastSighting)) == 7
    assert len(all_rows(engine, JobAttempt)) == 18


def test_revision_matches_normalized_unresolved_target_identity(engine, corpus):
    docs, provider = corpus
    for label in ("primary", "news"):
        provider.outputs[str(docs[label])]["extraction"]["forecasts"][0]["target_text"] = (
            "Unknown metric"
        )
    provider.outputs[str(docs["revision"])]["extraction"]["forecasts"][0]["target_text"] = (
        " UNKNOWN  METRIC "
    )
    run_corpus(engine, corpus)
    directions = [f for f in all_rows(engine, Forecast) if f.forecast_type.value == "direction"]
    prior = next(f for f in directions if f.direction == -1)
    revision = next(f for f in directions if f.direction == 1)
    assert prior.target_id is None and revision.target_id is None
    assert revision.revision_of_id == prior.id
