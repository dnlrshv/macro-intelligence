"""Health is read-only, its JSON is stable, and the migration chain is untouched."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from sqlalchemy import Connection, Engine, event, text

from mi.db import migrate
from mi.health import AlertThresholds, collect_health, evaluate_alerts
from tests.health.conftest import NOW, Seed, days_ago

pytestmark = pytest.mark.db

TABLES = (
    "sources",
    "documents",
    "extraction_runs",
    "forecasts",
    "resolutions",
    "scores",
    "jobs",
    "job_attempts",
    "events",
    "blobs",
)


def counts(conn: Connection) -> dict[str, int]:
    return {t: conn.execute(text(f"SELECT count(*) FROM {t}")).scalar_one() for t in TABLES}


def populate(seed: Seed) -> None:
    src = seed.source("s1")
    d = seed.document(src, published_at=days_ago(3), parsed=False)
    seed.run("triage", d)
    f = seed.forecast(made_at=days_ago(200), horizon_end=days_ago(100))
    seed.score(f, seed.resolution(f, evaluated_at=days_ago(1)))
    seed.collect_job(src, finished_at=days_ago(1), result={"documents_new": 4})
    seed.collect_job(src, state="queued")


def test_health_does_not_mutate_anything(conn: Connection, seed: Seed) -> None:
    populate(seed)
    before = counts(conn)
    statements: list[str] = []

    def spy(conn_, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(conn.engine, "before_cursor_execute", spy)
    try:
        collect_health(conn, now=NOW)
    finally:
        event.remove(conn.engine, "before_cursor_execute", spy)
    assert statements
    assert all(s.lstrip().upper().startswith(("SELECT", "WITH")) for s in statements), statements
    assert counts(conn) == before


def test_engine_path_runs_in_a_read_only_transaction(scratch_dsn: str) -> None:
    from mi.db import migrate as mig
    from mi.db.engine import make_engine

    mig.upgrade(scratch_dsn)
    engine = make_engine(scratch_dsn)
    try:
        seen: list[str] = []

        def spy(conn_, cursor, statement, parameters, context, executemany):
            seen.append(statement)

        with engine.begin() as c:
            populate(Seed(c))
        event.listen(engine, "before_cursor_execute", spy)
        report = collect_health(engine, now=NOW)
        event.remove(engine, "before_cursor_execute", spy)
        assert any("SET TRANSACTION READ ONLY" in s for s in seen)
        assert report.stage("triaged").eligible == 0  # the doc is unparsed
        assert report.stage("collected").eligible == 1
        with engine.connect() as c:  # nothing was written
            assert c.execute(text("SELECT count(*) FROM events")).scalar_one() == 0
            assert c.execute(text("SELECT count(*) FROM jobs")).scalar_one() == 2
    finally:
        engine.dispose()


def test_read_only_transaction_would_reject_writes(health_engine: Engine) -> None:
    # Documents the guarantee the engine path relies on.
    with health_engine.begin() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        with pytest.raises(Exception, match="read-only"):
            c.execute(text("INSERT INTO events (kind) VALUES ('x')"))


def test_json_shape_is_stable_and_serializable(conn: Connection, seed: Seed) -> None:
    populate(seed)
    report = collect_health(conn, now=NOW)
    alerts = evaluate_alerts(report, AlertThresholds(default_seconds=0))
    data = json.loads(report.to_json(alerts))
    assert data["schema_version"] == 1
    assert data["generated_at"] == "2026-10-28T12:00:00+00:00"
    assert [s["stage"] for s in data["stages"]] == [
        "collected",
        "parsed",
        "triaged",
        "extracted",
        "resolved",
        "scored",
    ]
    assert set(data["stages"][0]) == {
        "stage",
        "description",
        "eligible",
        "processed",
        "unprocessed",
        "processed_ratio",
        "oldest_unprocessed_at",
        "oldest_unprocessed_age_seconds",
    }
    parsed = next(s for s in data["stages"] if s["stage"] == "parsed")
    assert parsed["oldest_unprocessed_at"] == days_ago(3).isoformat()
    assert parsed["oldest_unprocessed_age_seconds"] == 3 * 86400
    scored = next(s for s in data["stages"] if s["stage"] == "scored")
    assert scored["oldest_unprocessed_age_seconds"] is None  # JSON null
    (src,) = data["sources"]
    assert set(src) == {
        "source_id",
        "slug",
        "name",
        "enabled",
        "last_success_at",
        "last_success_documents",
        "documents_total",
        "documents_window",
        "window_days",
    }
    assert src["last_success_at"] == days_ago(1).isoformat()
    assert src["last_success_documents"] == 4
    assert data["alerts"]["triggered"] is True
    assert datetime.fromisoformat(src["last_success_at"]).tzinfo is not None
    assert datetime.fromisoformat(src["last_success_at"]).astimezone(UTC) == days_ago(1)


def test_json_without_alerts_omits_the_key(conn: Connection) -> None:
    assert "alerts" not in collect_health(conn, now=NOW).to_dict()


def test_now_must_be_timezone_aware(conn: Connection) -> None:
    with pytest.raises(ValueError):
        collect_health(conn, now=datetime(2026, 10, 28))


def test_now_may_be_a_callable(conn: Connection) -> None:
    assert collect_health(conn, now=lambda: NOW).generated_at == NOW


def test_still_exactly_one_alembic_head() -> None:
    assert len(migrate.heads()) == 1
