"""Stage eligibility/completion mapping and content-age rules (docs/01 "Health metric")."""

from __future__ import annotations

import pytest
from sqlalchemy import Connection

from mi.health import STAGES, collect_health
from tests.health.conftest import NOW, Seed, days_ago

pytestmark = pytest.mark.db


def stage(conn: Connection, name: str):
    return collect_health(conn, now=NOW).stage(name)


def test_report_lists_the_six_stages_in_order(conn: Connection) -> None:
    report = collect_health(conn, now=NOW)
    assert STAGES == ("collected", "parsed", "triaged", "extracted", "resolved", "scored")
    assert tuple(s.stage for s in report.stages) == STAGES
    assert report.generated_at == NOW


def test_empty_database_has_zero_counts_and_null_ages(conn: Connection) -> None:
    for s in collect_health(conn, now=NOW).stages:
        assert (s.eligible, s.processed, s.unprocessed) == (0, 0, 0)
        assert s.oldest_unprocessed_at is None
        assert s.oldest_unprocessed_age_seconds is None
        assert s.processed_ratio is None


def test_collected_needs_a_stored_capture(conn: Connection, seed: Seed) -> None:
    src = seed.source()
    seed.document(src, published_at=days_ago(2), blob=True)
    seed.document(src, published_at=days_ago(5), blob=False, parsed=False)  # nothing captured
    s = stage(conn, "collected")
    assert (s.eligible, s.processed) == (2, 1)
    assert s.oldest_unprocessed_age_seconds == pytest.approx(5 * 86400)


def test_parsed_eligible_only_when_collected(conn: Connection, seed: Seed) -> None:
    src = seed.source()
    seed.document(src, published_at=days_ago(1), parsed=True)
    seed.document(src, published_at=days_ago(3), parsed=False)  # blob only: eligible, not done
    seed.document(src, published_at=days_ago(9), blob=False, parsed=False)  # not collected
    s = stage(conn, "parsed")
    assert (s.eligible, s.processed) == (2, 1)
    assert s.oldest_unprocessed_age_seconds == pytest.approx(3 * 86400)


def test_triaged_counts_triage_runs_only_for_parsed_documents(conn: Connection, seed: Seed) -> None:
    src = seed.source()
    done = seed.document(src, published_at=days_ago(1))
    seed.document(src, published_at=days_ago(4))  # parsed, no triage run
    seed.document(src, published_at=days_ago(8), parsed=False)  # not parsed -> not eligible
    other = seed.document(src, published_at=days_ago(2))
    seed.run("triage", done)
    seed.run("extraction", other)  # a different task does not count as triage
    s = stage(conn, "triaged")
    assert (s.eligible, s.processed) == (3, 1)
    assert s.oldest_unprocessed_age_seconds == pytest.approx(4 * 86400)


def test_extracted_eligible_after_triage_and_multi_document_runs_count(
    conn: Connection, seed: Seed
) -> None:
    src = seed.source()
    a = seed.document(src, published_at=days_ago(1))
    b = seed.document(src, published_at=days_ago(2))
    c = seed.document(src, published_at=days_ago(6))
    seed.document(src, published_at=days_ago(30))  # never triaged: not eligible for extraction
    for d in (a, b, c):
        seed.run("triage", d)
    seed.run("extraction", a)
    seed.run("extraction", None, document_ids=[b])  # joint run via document_ids
    s = stage(conn, "extracted")
    assert (s.eligible, s.processed) == (3, 2)
    assert s.oldest_unprocessed_at == days_ago(6)
    assert s.oldest_unprocessed_age_seconds == pytest.approx(6 * 86400)


def test_content_age_uses_published_at_not_first_seen(conn: Connection, seed: Seed) -> None:
    src = seed.source()
    # Cloned/collected just now, but published 40 days ago.
    seed.document(src, published_at=days_ago(40), first_seen_at=NOW, parsed=False)
    s = stage(conn, "parsed")
    assert s.oldest_unprocessed_at == days_ago(40)
    assert s.oldest_unprocessed_age_seconds == pytest.approx(40 * 86400)


def test_content_age_falls_back_to_available_at_never_first_seen(
    conn: Connection, seed: Seed
) -> None:
    src = seed.source()
    seed.document(
        src, published_at=None, available_at=days_ago(7), first_seen_at=days_ago(100), parsed=False
    )
    s = stage(conn, "parsed")
    assert s.oldest_unprocessed_at == days_ago(7)  # not first_seen_at (100d)
    assert s.oldest_unprocessed_age_seconds == pytest.approx(7 * 86400)


def test_oldest_is_the_oldest_unprocessed_not_oldest_overall(conn: Connection, seed: Seed) -> None:
    src = seed.source()
    seed.document(src, published_at=days_ago(90), parsed=True)  # old but processed
    seed.document(src, published_at=days_ago(10), parsed=False)
    seed.document(src, published_at=days_ago(2), parsed=False)
    assert stage(conn, "parsed").oldest_unprocessed_age_seconds == pytest.approx(10 * 86400)


def test_age_is_null_when_everything_eligible_is_processed(conn: Connection, seed: Seed) -> None:
    src = seed.source()
    seed.document(src, published_at=days_ago(50), parsed=True)
    s = stage(conn, "parsed")
    assert (s.eligible, s.processed) == (1, 1)
    assert s.oldest_unprocessed_at is None and s.oldest_unprocessed_age_seconds is None


def test_future_dated_content_does_not_give_negative_age(conn: Connection, seed: Seed) -> None:
    src = seed.source()
    seed.document(src, published_at=NOW, available_at=NOW, parsed=False)
    assert stage(conn, "parsed").oldest_unprocessed_age_seconds == 0.0
    later = collect_health(conn, now=days_ago(1)).stage("parsed")
    assert later.oldest_unprocessed_age_seconds == 0.0


def test_resolved_only_counts_due_current_forecasts(conn: Connection, seed: Seed) -> None:
    seed.forecast(made_at=days_ago(400), horizon_end=days_ago(30))  # due, unresolved
    evaluated = seed.forecast(made_at=days_ago(300), horizon_end=days_ago(10))
    seed.resolution(evaluated, evaluated_at=days_ago(1))
    pending = seed.forecast(made_at=days_ago(500), horizon_end=days_ago(20))
    seed.resolution(pending, evaluated_at=None)  # resolution row exists but not evaluated
    seed.forecast(made_at=days_ago(60), horizon_end=NOW.replace(year=2027))  # not yet due
    seed.forecast(made_at=days_ago(700), horizon_end=days_ago(100), superseded=True)
    s = stage(conn, "resolved")
    assert (s.eligible, s.processed) == (3, 1)
    assert s.oldest_unprocessed_age_seconds == pytest.approx(500 * 86400)  # made_at, not horizon


def test_horizonless_forecast_is_due_after_three_months(conn: Connection, seed: Seed) -> None:
    seed.forecast(made_at=days_ago(100))  # > 3 months
    seed.forecast(made_at=days_ago(30))  # < 3 months
    s = stage(conn, "resolved")
    assert (s.eligible, s.processed) == (1, 0)
    assert s.oldest_unprocessed_age_seconds == pytest.approx(100 * 86400)


def test_scored_counts_scores_on_evaluated_resolutions(conn: Connection, seed: Seed) -> None:
    f1 = seed.forecast(made_at=days_ago(200), horizon_end=days_ago(100))
    f2 = seed.forecast(made_at=days_ago(300), horizon_end=days_ago(100))
    f3 = seed.forecast(made_at=days_ago(900), horizon_end=days_ago(100))
    r1 = seed.resolution(f1, evaluated_at=days_ago(50))
    seed.resolution(f2, evaluated_at=days_ago(50))
    seed.resolution(f3, evaluated_at=None)  # unevaluated: not eligible for scoring
    seed.score(f1, r1)
    s = stage(conn, "scored")
    assert (s.eligible, s.processed) == (2, 1)
    assert s.oldest_unprocessed_age_seconds == pytest.approx(300 * 86400)


def test_scored_excludes_superseded_forecasts(conn: Connection, seed: Seed) -> None:
    current = seed.forecast(made_at=days_ago(200), horizon_end=days_ago(100))
    seed.resolution(current, evaluated_at=days_ago(50))  # current, unscored: counts
    by_time = seed.forecast(made_at=days_ago(900), horizon_end=days_ago(100), superseded=True)
    seed.resolution(by_time, evaluated_at=days_ago(50))  # restated: never scored, not backlog
    by_link = seed.forecast(made_at=days_ago(800), horizon_end=days_ago(100), superseded_by=current)
    seed.resolution(by_link, evaluated_at=days_ago(50))
    s = stage(conn, "scored")
    assert (s.eligible, s.processed) == (1, 0)
    assert s.oldest_unprocessed_age_seconds == pytest.approx(200 * 86400)


def test_queued_failed_jobs_are_not_progress(conn: Connection, seed: Seed) -> None:
    src = seed.source()
    seed.document(src, published_at=days_ago(3), parsed=False)
    seed.collect_job(src, state="queued")
    seed.collect_job(src, state="failed", finished_at=NOW, kind="parse")
    s = stage(conn, "parsed")
    assert (s.eligible, s.processed) == (1, 0)
