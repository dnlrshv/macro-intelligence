"""Actual collector coverage and annotation cells, read through private HTTP views."""

from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
import yaml
from sqlalchemy import event, select, text
from sqlalchemy.orm import Session
from tests.dashboard.test_reports import client

from mi.annotation.panel import SeatConfig
from mi.annotation.prompts import (
    ANNOTATION_PROMPT_SHA,
    ANNOTATION_PROMPT_V2_SHA,
    ANNOTATION_PROMPT_V3_SHA,
    ANNOTATION_PROMPT_V4_SHA,
    ANNOTATION_PROMPT_V5_SHA,
    ANNOTATION_PROMPT_V53_SHA,
    ANNOTATION_PROMPT_V54_SHA,
    ANNOTATION_SCHEMA_VERSION,
    ARCHIVED_ANNOTATION_CONTRACTS,
)
from mi.annotation.store import SeatConfig as StorageSeat
from mi.collectors.coverage import VisitOutcome, record_visit
from mi.core.settings import Settings
from mi.dashboard.data import DashboardData
from mi.db import migrate
from mi.db.models import Annotation, Document, ExtractionRun, Source
from mi.llm.sandbox import write_private

pytestmark = pytest.mark.db


@pytest.fixture
def reader(health_engine, tmp_path):
    return DashboardData(health_engine, Settings(data_root=tmp_path, allow_any_data_root=True))


def test_source_coverage_includes_new_kinds_failures_zero_yield_and_never_visited(reader):
    now = datetime.now(UTC)
    prefix = uuid4().hex[:8]
    ids = {}
    with Session(reader.engine) as session, session.begin():
        for kind in ("web", "rss", "telegram", "email", "disclosures", "never"):
            source = Source(
                slug=f"{prefix}-{kind}",
                name=kind,
                source_type=kind,
                enabled=kind != "never",
                region_tags=["test-region"],
                asset_tags=["test-asset"],
                type_tags=[kind],
            )
            session.add(source)
            session.flush()
            ids[kind] = source.id
    for kind in ("web", "rss", "telegram", "email", "disclosures"):
        record_visit(
            reader.engine,
            ids[kind],
            VisitOutcome(
                "ok",
                now - timedelta(days=2),
                now - timedelta(days=2),
                documents_seen=4,
                documents_new=2,
            ),
        )
        record_visit(
            reader.engine,
            ids[kind],
            VisitOutcome(
                "blocked" if kind == "web" else "ok",
                now - timedelta(days=1),
                now - timedelta(days=1),
                documents_seen=2,
                documents_new=0,
            ),
        )
    # Failed/blocked visit retains previous success while last-visit yield stays zero.
    result = client(reader).get("/data", params={"page": "Source coverage"})
    assert result.status_code == 200
    report = result.json()
    by_kind = {r["source_type"]: r for r in report["rows"] if r["slug"].startswith(prefix)}
    assert set(by_kind) == set(ids)
    for kind in ids.keys() - {"never"}:
        row = by_kind[kind]
        assert row["last_documents_new"] == 0
        assert row["yield_ratio"] == 0
        assert row["total_documents_new"] == 2
        assert datetime.fromisoformat(row["last_success_at"]) == now - timedelta(
            days=2 if kind == "web" else 1
        )
        assert row["last_status"] == ("blocked" if kind == "web" else "ok")
    assert by_kind["web"]["consecutive_failures"] == 1
    assert by_kind["never"]["last_success_at"] is None
    assert by_kind["never"]["yield_ratio"] is None
    assert by_kind["never"]["enabled"] is False
    sections = {s["title"]: s["rows"] for s in report["sections"]}
    region = next(r for r in sections["Coverage by region"] if r["region"] == "test-region")
    assert region == {"region": "test-region", "sources": 5, "visited": 5, "last_new_documents": 0}


def test_annotation_progress_counts_only_successful_current_cells_per_seat(reader):
    now = datetime.now(UTC)
    cfg = SeatConfig(f"test-{uuid4().hex[:8]}", "codex", "gpt-6.1-sol", mode="manual")
    write_private(
        reader.settings.data_root,
        "etc/annotation_panel.yaml",
        yaml.safe_dump({"seats": {cfg.name: asdict(cfg)}}),
    )
    revision = StorageSeat(
        cfg.name, cfg.provider, cfg.cli_mode, cfg.model, cfg.effort, "unprobed"
    ).seat_revision
    before = next(r for r in reader.annotation_progress(now=now) if r["seat"] == cfg.name)
    assert before["completed"] == 0
    archived_v4, _ = ARCHIVED_ANNOTATION_CONTRACTS
    scenario_identities = {
        "done-v1": (ANNOTATION_PROMPT_SHA, ANNOTATION_SCHEMA_VERSION),
        "done-v2": (ANNOTATION_PROMPT_V2_SHA, "v2"),
        "done-v3": (ANNOTATION_PROMPT_V3_SHA, "v3"),
        "superseded-v53": (ANNOTATION_PROMPT_V53_SHA, "v4"),
        "superseded-v4": (ANNOTATION_PROMPT_V4_SHA, "v4"),
        "archived-v4": (archived_v4.template_sha, archived_v4.schema_version),
        "wrong-template": ("b" * 64, "v4"),
        "wrong-schema": (ANNOTATION_PROMPT_V3_SHA, "v2"),
        "wrong-schema-v5": (ANNOTATION_PROMPT_V5_SHA, "v3"),
    }
    with Session(reader.engine) as session, session.begin():
        source = Source(slug=uuid4().hex, name="annotation test", source_type="rss")
        session.add(source)
        session.flush()
        for scenario in (
            "done-v1",
            "done-v2",
            "done-v3",
            "done-v54",
            "superseded-v53",
            "superseded-v4",
            "archived-v4",
            "failed",
            "old-content",
            "wrong-template",
            "wrong-schema",
            "wrong-schema-v5",
            "wrong-seat",
            "future-annotation",
            "retry",
            "discarded",
            "blank",
            "null",
            "future-document",
        ):
            template_sha, schema_version = scenario_identities.get(
                scenario, (ANNOTATION_PROMPT_V54_SHA, "v4")
            )
            doc = Document(
                source_id=source.id,
                clean_text=""
                if scenario == "blank"
                else None
                if scenario == "null"
                else "test news",
                available_at=now + timedelta(days=1)
                if scenario == "future-document"
                else now - timedelta(days=2),
                content_version=2 if scenario == "old-content" else 1,
            )
            session.add(doc)
            session.flush()
            for attempt in range(2 if scenario == "retry" else 1):
                run = ExtractionRun(
                    task="annotation",
                    provider=cfg.provider,
                    model=cfg.model,
                    mode="cli",
                    prompt_sha="a" * 64,
                    schema_version=schema_version,
                    document_id=doc.id,
                    raw_json={},
                )
                session.add(run)
                session.flush()
                ok = scenario not in {"failed", "discarded"} and not (
                    scenario == "retry" and attempt == 0
                )
                session.add(
                    Annotation(
                        extraction_run_id=run.id,
                        document_id=doc.id,
                        content_version=1,
                        input_signature="a" * 64,
                        seat_revision="other" if scenario == "wrong-seat" else revision,
                        template_sha=template_sha,
                        schema_version=schema_version,
                        effort=cfg.effort,
                        requested_model=cfg.model,
                        resolved_model=cfg.model,
                        cli_version="test",
                        ok=ok,
                        status="ok" if ok else "discarded" if scenario == "discarded" else "failed",
                        error=None if ok else "failure",
                        event_type="other" if ok else None,
                        is_new_information=True if ok else None,
                        surprise=0 if ok else None,
                        summary_en="Test." if ok else None,
                        data={},
                        created_at=now + timedelta(days=1)
                        if scenario == "future-annotation"
                        else now - timedelta(days=1),
                    )
                )
    rows = reader.annotation_progress(now=now)
    row = next(r for r in rows if r["seat"] == cfg.name)
    assert row["eligible"] - before["eligible"] == 16
    assert row["completed"] == 5
    assert row["failed_attempts"] == 3
    assert row["remaining"] == row["eligible"] - 5
    assert row["completion_ratio"] == 5 / row["eligible"]
    assert row["seat_revision"] == revision
    assert row["template_sha"] == ANNOTATION_PROMPT_V54_SHA
    assert row["schema_version"] == "v4"
    assert row["counted_identities"] == [
        [ANNOTATION_PROMPT_V54_SHA, "v4"],
        [ANNOTATION_PROMPT_V3_SHA, "v3"],
        [ANNOTATION_PROMPT_V2_SHA, "v2"],
        [ANNOTATION_PROMPT_SHA, ANNOTATION_SCHEMA_VERSION],
    ]
    assert any(r["mode"] == "off" and r["completed"] == 0 for r in rows)
    response = client(reader).get("/data", params={"page": "Annotation progress"})
    assert response.status_code == 200
    http_row = next(r for r in response.json()["rows"] if r["seat"] == cfg.name)
    assert http_row["completed"] == 5
    assert http_row["template_sha"] == ANNOTATION_PROMPT_V54_SHA
    assert http_row["schema_version"] == "v4"
    assert http_row["counted_identities"] == row["counted_identities"]


def test_all_new_database_reads_are_read_only_and_preserve_forecaster_scoreboard(reader):
    with reader.engine.begin() as conn:
        conn.execute(
            text("""INSERT INTO leaderboard_cells (dimension, metric, policy_version, stratum, cell_key, as_of, data)
            VALUES ('person', 'direction', :policy, 'all', 'test', now(), CAST(:data AS jsonb))"""),
            {
                "policy": "direction/1",
                "data": '{"person":"test","score":0.42,"rank":1,"rank_lo":1,"rank_hi":2}',
            },
        )
    before = reader.leaderboard(policy_version="direction/1")
    statements = []

    def spy(conn, cursor, statement, params, context, executemany):
        statements.append(statement)

    event.listen(reader.engine, "before_cursor_execute", spy)
    try:
        reader.coverage()
        reader.annotation_progress()
        report = client(reader).get("/data", params={"page": "Pipeline health"}).json()
    finally:
        event.remove(reader.engine, "before_cursor_execute", spy)
    assert sum("SET TRANSACTION READ ONLY" in s for s in statements) == 3
    assert all(
        s.lstrip().upper().startswith(("SELECT", "WITH", "SET TRANSACTION")) for s in statements
    )
    assert reader.leaderboard(policy_version="direction/1") == before
    titles = {s["title"] for s in report["sections"]}
    assert "Backfill and projected finish" in titles
    assert "Runtime window and deferred work" in titles
    with reader.engine.connect() as conn:
        assert migrate.current(reader.engine) == migrate.heads()
        assert len(migrate.heads()) == 1
        assert conn.scalar(select(Source).limit(1)) is not None
