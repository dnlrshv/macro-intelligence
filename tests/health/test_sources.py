"""Per-source last successful collection and yield."""

from __future__ import annotations

import pytest
from sqlalchemy import Connection

from mi.health import collect_health
from tests.health.conftest import NOW, Seed, days_ago

pytestmark = pytest.mark.db


def source_row(conn: Connection, slug: str, **kw):
    report = collect_health(conn, now=NOW, **kw)
    return next(s for s in report.sources if s.slug == slug)


def test_source_without_collection_has_no_success(conn: Connection, seed: Seed) -> None:
    seed.source("quiet")
    row = source_row(conn, "quiet")
    assert row.last_success_at is None
    assert row.last_success_documents is None
    assert (row.documents_total, row.documents_window) == (0, 0)


def test_last_success_is_the_most_recent_done_collect_job(conn: Connection, seed: Seed) -> None:
    src = seed.source("feed")
    seed.collect_job(src, finished_at=days_ago(5), result={"documents_new": 7})
    seed.collect_job(src, finished_at=days_ago(1), result={"documents_new": 3})
    seed.collect_job(src, finished_at=days_ago(9), result={"documents_new": 99})
    row = source_row(conn, "feed")
    assert row.last_success_at == days_ago(1)
    assert row.last_success_documents == 3


@pytest.mark.parametrize("state", ["queued", "leased", "failed", "blocked"])
def test_unsuccessful_jobs_are_not_success(conn: Connection, seed: Seed, state: str) -> None:
    src = seed.source("flaky")
    seed.collect_job(src, state=state, finished_at=days_ago(0.1), result={"documents_new": 50})
    assert source_row(conn, "flaky").last_success_at is None
    seed.collect_job(src, finished_at=days_ago(3), result={"documents_new": 2})
    row = source_row(conn, "flaky")  # the older done job still wins over the newer non-done one
    assert row.last_success_at == days_ago(3)
    assert row.last_success_documents == 2


def test_other_kinds_and_other_sources_do_not_count(conn: Connection, seed: Seed) -> None:
    a = seed.source("a")
    b = seed.source("b")
    seed.collect_job(a, finished_at=days_ago(1), kind="parse")
    seed.collect_job(b, finished_at=days_ago(2))
    seed.collect_job(None, finished_at=days_ago(0.5))  # no source in payload
    assert source_row(conn, "a").last_success_at is None
    assert source_row(conn, "b").last_success_at == days_ago(2)


@pytest.mark.parametrize("result", [None, {}, {"documents_new": "many"}, {"documents_new": 1.5}])
def test_missing_or_malformed_yield_is_null_but_success_still_reported(
    conn: Connection, seed: Seed, result: dict | None
) -> None:
    src = seed.source("odd")
    seed.collect_job(src, finished_at=days_ago(1), result=result)
    row = source_row(conn, "odd")
    assert row.last_success_at == days_ago(1)
    assert row.last_success_documents is None


def test_zero_yield_is_reported_as_zero(conn: Connection, seed: Seed) -> None:
    src = seed.source("empty")
    seed.collect_job(src, finished_at=days_ago(1), result={"documents_new": 0})
    assert source_row(conn, "empty").last_success_documents == 0


def test_document_yield_total_and_window(conn: Connection, seed: Seed) -> None:
    src = seed.source("docs")
    other = seed.source("other")
    seed.document(src, first_seen_at=days_ago(1))
    seed.document(src, first_seen_at=days_ago(20))
    seed.document(src, first_seen_at=days_ago(60))
    seed.document(other, first_seen_at=days_ago(1))
    row = source_row(conn, "docs")
    assert (row.documents_total, row.documents_window, row.window_days) == (3, 2, 30)
    narrow = source_row(conn, "docs", window_days=7)
    assert (narrow.documents_total, narrow.documents_window, narrow.window_days) == (3, 1, 7)


def test_disabled_sources_are_listed_with_flag(conn: Connection, seed: Seed) -> None:
    seed.source("off", enabled=False)
    assert source_row(conn, "off").enabled is False


def test_window_days_must_be_positive(conn: Connection) -> None:
    with pytest.raises(ValueError):
        collect_health(conn, now=NOW, window_days=0)


@pytest.mark.parametrize(
    "kind",
    [
        "collect",
        "collect.web",
        "collect.rss",
        "collect.telegram",
        "collect.imap",
        "collect.email",
        "collect.disclosures",
    ],
)
def test_all_collector_job_kinds_count_toward_last_success(
    conn: Connection, seed: Seed, kind: str
) -> None:
    slug = f"src-{kind.replace('.', '-')}"
    src = seed.source(slug)
    seed.collect_job(src, kind=kind, finished_at=days_ago(1), result={"documents_new": 5})
    row = source_row(conn, slug)
    assert row.last_success_at == days_ago(1)
    assert row.last_success_documents == 5


def test_most_recent_done_collector_job_wins_across_legacy_and_namespaced_kinds(
    conn: Connection, seed: Seed
) -> None:
    src = seed.source("mixed-collectors")
    seed.collect_job(src, kind="collect", finished_at=days_ago(5), result={"documents_new": 11})
    seed.collect_job(src, kind="collect.web", finished_at=days_ago(2), result={"documents_new": 4})
    seed.collect_job(src, kind="collect.rss", finished_at=days_ago(1), result={"documents_new": 6})
    # Non-collector jobs must never count toward source collection health:
    for non_collect in ("collect.probe", "parse", "extract.triage", "backfill.archive"):
        seed.collect_job(
            src, kind=non_collect, finished_at=days_ago(0.1), result={"documents_new": 99}
        )
    row = source_row(conn, "mixed-collectors")
    assert row.last_success_at == days_ago(1)
    assert row.last_success_documents == 6


def test_dashboard_health_reports_collect_web_last_success(health_engine, tmp_path) -> None:
    from sqlalchemy import text

    from mi.core.settings import Settings
    from mi.dashboard.data import DashboardData

    with health_engine.begin() as tx_conn:
        local_seed = Seed(tx_conn)
        src = local_seed.source("dash-web")
        local_seed.collect_job(
            src, kind="collect.web", finished_at=days_ago(1), result={"documents_new": 8}
        )
    try:
        report = DashboardData(
            health_engine, Settings(data_root=tmp_path, allow_any_data_root=True)
        ).health()
        row = next(s for s in report.sources if s.slug == "dash-web")
        assert row.last_success_at == days_ago(1)
        assert row.last_success_documents == 8
    finally:
        with health_engine.begin() as cleanup:
            cleanup.execute(
                text("DELETE FROM jobs WHERE payload ->> 'source_id' = :sid"),
                {"sid": str(src)},
            )
            cleanup.execute(text("DELETE FROM sources WHERE id = :sid"), {"sid": str(src)})
