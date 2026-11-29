from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy.orm import Session

from mi.briefs.store import thesis_add
from mi.db.models import Forecast, Thesis, WatchlistItem
from mi.insights.repository import collect_insights, configured_calendar
from tests.retrieval.factory import make_target


@pytest.mark.db
def test_owner_thesis_stores_owner_forecast_and_is_scoped_in_insight_query(briefs_conn):
    with Session(briefs_conn) as session, session.begin():
        target = make_target(session)
        target_id = target.id
    thesis_id = thesis_add(
        briefs_conn,
        "alice",
        "Inflation stays high",
        "Inflation will remain elevated",
        target_id=target_id,
        direction=1,
    )
    with Session(briefs_conn) as session:
        thesis = session.get(Thesis, thesis_id)
        forecast = session.get(Forecast, thesis.forecast_id)
        assert forecast.forecaster_text == "owner"
        assert forecast.target_id == target_id and forecast.direction == 1
        assert collect_insights(briefs_conn, owner_id="bob").thesis_invalidations == ()


@pytest.mark.db
def test_watchlist_target_weight_is_retained_for_alert_prioritization(briefs_conn):
    with Session(briefs_conn) as session, session.begin():
        target = make_target(session)
        session.add(WatchlistItem(owner_id="alice", kind="theme", value=target.name, weight=4.0))
        target_id = target.id
    report = collect_insights(briefs_conn, owner_id="alice", now=datetime.now(UTC))
    assert report.watchlist_weights[target_id] == 4.0


def test_configured_calendar_reads_yaml_without_external_network(tmp_path):
    config = tmp_path / "release-calendar.yaml"
    config.write_text(
        "- name: US CPI\n  kind: cpi\n  target_id: US.CPI.YOY\n  release_at: '2026-11-02T13:30:00+00:00'\n",
        encoding="utf-8",
    )
    events = configured_calendar(config)
    assert len(events) == 1
    assert events[0].name == "US CPI" and events[0].target_id == "US.CPI.YOY"
