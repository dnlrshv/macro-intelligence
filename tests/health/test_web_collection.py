"""Q10a: ``mi health`` reports the web collection backlog and the stalest enabled web source."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta

import pytest
from sqlalchemy import Connection, text

from mi.db import queue
from mi.db.events import record_event
from mi.health import AlertThresholds, collect_health, render_table, run_alerts
from tests.health.conftest import NOW, days_ago

pytestmark = pytest.mark.db

HOUR = 3600.0


def web_source(
    conn: Connection,
    slug: str,
    *,
    created: datetime,
    attempt: datetime | None = None,
    status: str = "ok",
    new: int = 0,
    enabled: bool = True,
    source_type: str = "web",
    url: str | None = "https://x.example/",
    tier: int = 3,
) -> uuid.UUID:
    source_id = conn.execute(
        text(
            "INSERT INTO sources (slug, name, source_type, enabled, url, tier, created_at)"
            " VALUES (:slug, :slug, :type, :enabled, :url, :tier, :created) RETURNING id"
        ),
        {
            "slug": slug,
            "type": source_type,
            "enabled": enabled,
            "url": url,
            "tier": tier,
            "created": created,
        },
    ).scalar_one()
    if attempt is not None:
        conn.execute(
            text(
                "INSERT INTO source_coverage (source_id, last_attempt_at, last_success_at,"
                " last_status, last_documents_new) VALUES (:id, :at, :at, :status, :new)"
            ),
            {"id": source_id, "at": attempt, "status": status, "new": new},
        )
    return source_id


def web_job(conn: Connection, source_id: uuid.UUID, day: str, *, state: str = "queued") -> None:
    queue.enqueue(
        conn,
        "collect.web",
        {"source_id": str(source_id), "slug": day, "day": day},
        idempotency_key=f"collect.web:{source_id}:{day}",
    )
    key = f"collect.web:{source_id}:{day}"
    if state == "leased":
        conn.execute(
            text(
                "UPDATE jobs SET state = 'leased', lease_token = gen_random_uuid(),"
                " lease_until = now() + interval '1 hour' WHERE idempotency_key = :k"
            ),
            {"k": key},
        )
    elif state == "done":
        conn.execute(
            text("UPDATE jobs SET state = 'done', finished_at = now() WHERE idempotency_key = :k"),
            {"k": key},
        )


@pytest.fixture
def stalled(conn: Connection) -> None:
    """The host1 shape: a never-attempted source, a stale one, a fresh one, plus distractors."""
    old = NOW - timedelta(days=19)
    never = web_source(conn, "wsj_world", created=old, tier=1)
    web_source(conn, "bundesbank", created=old, attempt=days_ago(4), status="partial", new=450)
    fresh = web_source(conn, "fresh", created=old, attempt=days_ago(0.2), new=3)
    web_source(conn, "off", created=old, enabled=False)
    web_source(conn, "feed", created=old, source_type="rss")
    web_source(conn, "nourl", created=old, url=None)
    for day in ("2026-10-15", "2026-10-16", "2026-10-17"):
        web_job(conn, never, day)
    web_job(conn, fresh, "2026-10-28", state="leased")
    web_job(conn, fresh, "2026-10-27", state="done")
    record_event(
        conn,
        "collector.web.frontier",
        entity_type="source",
        entity_id=never,
        payload={"pending": [{"kind": "page", "url": "https://x.example/a"}] * 4},
    )


def test_report_has_web_backlog_and_per_source_last_visit(conn: Connection, stalled: None) -> None:
    web = collect_health(conn, now=NOW).web
    assert web is not None
    assert (web.queued_jobs, web.leased_jobs, web.duplicate_jobs) == (3, 1, 2)
    assert web.oldest_queued_at is not None
    assert (web.enabled_sources, web.never_visited) == (3, 1)
    # stalest first; the never-attempted source counts from its creation
    assert [v.slug for v in web.visits] == ["wsj_world", "bundesbank", "fresh"]
    oldest = web.oldest_unvisited
    assert oldest is not None and oldest.slug == "wsj_world" and oldest.last_attempt_at is None
    assert oldest.age_seconds == pytest.approx(19 * 86400) and oldest.pending_urls == 4
    bundes = web.visits[1]
    assert (bundes.last_status, bundes.last_documents_new, bundes.tier) == ("partial", 450, 3)
    assert bundes.last_attempt_at == days_ago(4) and bundes.pending_urls is None


def test_resume_cursor_size_comes_from_the_frontier_row_not_the_event_urls(
    conn: Connection, stalled: None
) -> None:
    source_id = conn.execute(text("SELECT id FROM sources WHERE slug = 'bundesbank'")).scalar_one()
    pending = [{"kind": "document", "url": f"https://x.example/{i}.pdf"} for i in range(7)]
    conn.execute(
        text(
            "INSERT INTO web_frontier (source_id, config_sha, state) VALUES (:id, 'x', CAST(:state AS jsonb))"
        ),
        {"id": source_id, "state": json.dumps({"pending": pending})},
    )
    record_event(  # the event of the same checkpoint holds counts, never URLs
        conn,
        "collector.web.frontier",
        entity_type="source",
        entity_id=source_id,
        payload={"pending_count": 7},
    )
    web = collect_health(conn, now=NOW).web
    assert web is not None
    assert {v.slug: v.pending_urls for v in web.visits}["bundesbank"] == 7
    conn.execute(
        text("UPDATE web_frontier SET state = '{\"pending\": []}'::jsonb WHERE source_id = :id"),
        {"id": source_id},
    )
    web = collect_health(conn, now=NOW).web
    assert web is not None and {v.slug: v.pending_urls for v in web.visits}["bundesbank"] == 0


def test_json_exposes_web_collection(conn: Connection, stalled: None) -> None:
    data = json.loads(collect_health(conn, now=NOW).to_json())
    web = data["web_collection"]
    assert web["queued_jobs"] == 3 and web["duplicate_jobs"] == 2 and web["never_visited"] == 1
    assert web["oldest_unvisited"]["slug"] == "wsj_world"
    assert web["oldest_unvisited"]["never_visited"] is True
    assert {s["slug"]: s["last_status"] for s in web["sources"]}["bundesbank"] == "partial"


def test_table_renders_the_stall(conn: Connection, stalled: None) -> None:
    text_out = render_table(collect_health(conn, now=NOW))
    assert "Web collection" in text_out and "queued 3" in text_out and "duplicates 2" in text_out
    assert "stalest source wsj_world: never visited, 19d 00h ago" in text_out
    assert "never visited 1" in text_out


def test_a_stalled_web_queue_alerts_when_the_stalest_source_is_too_old(
    conn: Connection, stalled: None
) -> None:
    report = collect_health(conn, now=NOW)
    result = run_alerts(report, AlertThresholds(default_seconds=48 * HOUR))
    web_alerts = [a for a in result.alerts if a.stage == "web_visits"]
    assert result.triggered and len(web_alerts) == 1 and "web_visits" in result.checked
    (alert,) = web_alerts
    assert alert.subject == "wsj_world" and alert.eligible == 3 and alert.processed == 1
    assert "wsj_world" in alert.message and "web collection" in render_table(report, result)
    assert not [
        a
        for a in run_alerts(report, AlertThresholds(default_seconds=20 * 24 * HOUR)).alerts
        if a.stage == "web_visits"
    ]
    per_stage = AlertThresholds(per_stage_seconds={"web_visits": 24 * HOUR})
    assert [a.stage for a in run_alerts(report, per_stage).alerts] == ["web_visits"]


def test_no_alert_without_a_threshold_or_without_web_sources(conn: Connection) -> None:
    assert "web_visits" not in run_alerts(collect_health(conn, now=NOW), AlertThresholds()).checked
    quiet = run_alerts(collect_health(conn, now=NOW), AlertThresholds(default_seconds=HOUR))
    assert not [a for a in quiet.alerts if a.stage == "web_visits"]
    assert collect_health(conn, now=NOW).web.oldest_unvisited is None
