import json
from dataclasses import asdict
from datetime import UTC, datetime, timedelta

import pytest
from tests.dashboard.test_reports import client

from mi.annotation.panel import PanelConfig, SeatConfig
from mi.core.settings import Settings
from mi.dashboard.data import DashboardData
from mi.llm.quota import BuildLaneStatus, read_quota_snapshot
from mi.llm.sandbox import write_private


@pytest.mark.parametrize("state", ["fresh", "stale", "missing", "invalid", "exhausted"])
def test_quota_view_uses_q2c_pool_reservations_and_fails_closed(tmp_path, monkeypatch, state):
    now = datetime(2026, 11, 16, 22, tzinfo=UTC)
    seats = [
        SeatConfig("gemini", "agy", "gemini-4-argon", mode="ask", reserve_pct=10),
        SeatConfig("claude", "agy", "claude-sonnet-5-5", mode="auto"),
    ]
    config = {"seats": {s.name: asdict(s) for s in seats}}
    import yaml

    write_private(tmp_path, "etc/annotation_panel.yaml", yaml.safe_dump(config))
    snapshot_path = tmp_path / "quota.json"
    if state != "missing":
        payload = {
            "google": {
                "confidence": "live",
                "as_of": (now - timedelta(minutes=31 if state == "stale" else 5)).isoformat(),
                "pct_used": 20,
                "resets_at": (now + timedelta(hours=12)).isoformat(),
                "buckets": [
                    {
                        "group": group,
                        "window": "weekly",
                        "pct_used": pct,
                        "resets_at": (now + timedelta(hours=12)).isoformat(),
                    }
                    for group, pct in [
                        ("Gemini Models", 100 if state == "exhausted" else 20),
                        ("Claude and GPT models", 5),
                    ]
                ],
            }
        }
        write_private(
            tmp_path, "quota.json", "broken" if state == "invalid" else json.dumps(payload)
        )
    monkeypatch.setattr(
        "mi.annotation.gate.probe_build_lane",
        lambda provider, **kw: BuildLaneStatus(False, provider, "ok"),
    )
    data = DashboardData(
        None,
        Settings(data_root=tmp_path, allow_any_data_root=True, quota_status_path=snapshot_path),
    )
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    result = data.quota(now=now)
    by_seat = {r["seat"]: r for r in result["rows"]}
    panel = PanelConfig.from_mapping(config)
    snapshot = read_quota_snapshot(snapshot_path)
    for seat in seats:
        expected = snapshot.evaluate_pool(
            seat.quota_pool,
            now=now,
            reservation=panel.reservation_for(seat.quota_pool),
            seat_reserve_pct=seat.reserve_pct,
        )
        actual = by_seat[seat.name]
        assert actual["quota_reason"] == expected.reason
        assert actual["pct_used"] == expected.pct_used
        assert actual["builds_reserved_pct"] == expected.builds_reserved_pct
        assert actual["available_pct"] == expected.available_pct
        assert actual["quota_as_of"] == (expected.as_of.isoformat() if expected.as_of else None)
        if state in {"stale", "missing", "invalid"}:
            assert actual["allowed"] is False and actual["available_pct"] == 0
    assert by_seat["gemini"]["bucket"] != by_seat["claude"]["bucket"]
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_quota_view_reads_shared_accounting_kill_switch_and_build_lane(tmp_path, monkeypatch):
    from mi.annotation.accounting import STATE_FILE, AccountingState, Charge, QuotaIdentity

    now = datetime.now(UTC)
    reset = now + timedelta(hours=12)
    write_private(
        tmp_path,
        "etc/annotation_panel.yaml",
        "seats:\n  gpt-6.1-sol:\n    mode: ask\n    weekly_cap: 100\n",
    )
    write_private(
        tmp_path,
        "quota.json",
        json.dumps(
            {
                "codex": {
                    "confidence": "live",
                    "as_of": now.isoformat(),
                    "pct_used": 10,
                    "resets_at": reset.isoformat(),
                }
            }
        ),
    )
    charge = Charge("gpt-6.1-sol", "codex", now.isoformat(), reset.isoformat(), 20, 100)
    write_private(
        tmp_path, STATE_FILE, json.dumps({"version": 1, "charges": {"charge": asdict(charge)}})
    )
    monkeypatch.setattr(
        "mi.annotation.gate.probe_build_lane",
        lambda provider, **kw: BuildLaneStatus(True, provider, "build_lane_lock"),
    )
    reader = DashboardData(
        None,
        Settings(
            data_root=tmp_path, allow_any_data_root=True, quota_status_path=tmp_path / "quota.json"
        ),
    )
    row = next(r for r in reader.quota(now=now)["rows"] if r["seat"] == "gpt-6.1-sol")
    expected = AccountingState.parse((tmp_path / STATE_FILE).read_text()).weekly_used(
        "gpt-6.1-sol", QuotaIdentity("codex", now.isoformat(), reset.isoformat())
    )
    assert row["weekly_used"] == expected == 20
    assert row["remaining_weekly_cap"] == 80
    assert row["build_lane_active"] is True and row["allowed"] is False
    write_private(tmp_path, "etc/ANNOTATION_KILL_SWITCH", "stop")
    row = next(r for r in reader.quota(now=now)["rows"] if r["seat"] == "gpt-6.1-sol")
    assert row["reason"] == "kill_switch" and row["kill_switch_active"] is True
    # Read-only HTTP integration, including unavailable state when accounting is corrupt.
    write_private(tmp_path, STATE_FILE, "broken")
    response = client(reader).get("/data", params={"page": "Quota status"})
    assert response.status_code == 200
    assert response.json()["rows"] == []
    assert "unavailable" in response.json()["controls"].lower()
