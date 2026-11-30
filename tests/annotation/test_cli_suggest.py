"""Tests for ``mi annotate suggest`` CLI and quota-aware suggestion calculation (Q2c-quota)."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mi.annotation.cli import annotate_app
from mi.annotation.gate import AnnotationQuotaGate
from mi.annotation.panel import (
    engage_kill_switch,
    recommended_starting_panel_config,
    write_panel_config,
)
from mi.cli import app as root_app
from tests.annotation.conftest import FIXED_NOW

runner = CliRunner()


@pytest.fixture(autouse=True)
def _idle_build_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    # CLI tests control process detection explicitly instead of disabling it indirectly
    # through the data-root override or depending on the developer machine's processes.
    monkeypatch.setattr("mi.llm.quota._default_ps_lines", lambda: [])


def _write_starting_panel(
    *,
    build_lane_locks: dict[str, list[str]] | None = None,
) -> Path:
    cfg = recommended_starting_panel_config()
    seats_payload: dict[str, dict[str, object]] = {}
    for name, s in cfg.seats.items():
        seats_payload[name] = {
            "provider": s.provider,
            "model": s.model,
            "mode": s.mode,
            "effort": s.effort,
            "weekly_cap": s.weekly_cap,
            "reserve_pct": s.reserve_pct,
            "ask_min_unused_pct": s.ask_min_unused_pct,
            "ask_reset_within_hours": s.ask_reset_within_hours,
        }
        if s.bucket is not None:
            seats_payload[name]["bucket"] = s.bucket
    doc: dict[str, object] = {"seats": seats_payload}
    if build_lane_locks is not None:
        doc["build_lanes"] = {"lock_paths": build_lane_locks}
    return write_panel_config(doc)


def test_suggest_reports_spare_quota_seats_and_suggested_doc_counts(
    data_root: Path,
    write_snapshot: Callable[..., Path],
) -> None:
    """`mi annotate suggest` reports ask seats meeting unused% and reset window with scaled doc counts."""
    _write_starting_panel()
    snap_path = write_snapshot(
        as_of="2026-11-11T21:50:00Z",
        gemini_pct_used=20.0,
        gemini_resets_at="2026-11-12T22:00:00Z",  # 24h from FIXED_NOW
        claude_gpt_pct_used=15.0,
        claude_gpt_resets_at="2026-11-12T16:00:00Z",  # 18h from FIXED_NOW
        codex_pct_used=30.0,
        codex_resets_at="2026-11-12T18:00:00Z",  # 20h from FIXED_NOW
        baba_pct_used=10.0,
        baba_resets_at="2026-11-15T10:00:00Z",  # 84h from FIXED_NOW (> 48h)
    )

    gate = AnnotationQuotaGate(
        quota_status_path=snap_path,
        now_fn=lambda: FIXED_NOW,
    )
    report = gate.suggest()

    by_seat = {item.seat: item for item in report.suggestions}
    # At FIXED_NOW (2026-11-11T22:00:00Z):
    # - claude-opus-5-5 / claude-sonnet-5-5: mode=auto -> not suggested (auto runs on schedule)
    # - gpt-oss-120b: mode=off -> not suggested
    # - qwen3.8-max: mode=ask, resets in 84h > 48h -> outside_reset_window -> not suggested
    # - gemini-3.8-flash: mode=ask, Gemini Models weekly pct_used=20% (80% unused >= 25%), resets in 24h <= 48h
    #   reservations: builds=20 + briefs=5 + qa=5 = 30%, seat_reserve=10% -> available_pct = 40%
    #   weekly_cap=500 -> suggested_docs = round(500 * 0.40) = 200
    # - gemini-4-argon: mode=ask, 80% unused >= 30%, resets in 24h <= 36h
    #   reservations: 30% + seat_reserve=15% -> available_pct = 35%
    #   weekly_cap=300 -> suggested_docs = round(300 * 0.35) = 105
    # - gemini-4-carbon: mode=ask, 80% unused >= 25%, resets in 24h <= 48h
    #   reservations: 30% + seat_reserve=10% -> available_pct = 40%
    #   weekly_cap=400 -> suggested_docs = round(400 * 0.40) = 160
    # - gpt-6-luna: mode=ask, codex weekly pct_used=30% (70% unused >= 25%), resets in 20h <= 48h
    #   reservations: 30% + seat_reserve=10% -> available_pct = 30%
    #   weekly_cap=500 -> suggested_docs = round(500 * 0.30) = 150
    # - gpt-6.1-sol: mode=ask, codex 70% unused >= 30%, resets in 20h <= 36h
    #   reservations: 30% + seat_reserve=15% -> available_pct = 25%
    #   weekly_cap=300 -> suggested_docs = round(300 * 0.25) = 75
    assert set(by_seat) == {
        "gemini-3.8-flash",
        "gemini-4-argon",
        "gemini-4-carbon",
        "gpt-6-luna",
        "gpt-6.1-sol",
    }

    flash_sug = by_seat["gemini-3.8-flash"]
    assert flash_sug.unused_pct == pytest.approx(80.0)
    assert flash_sug.available_pct == pytest.approx(40.0)
    assert flash_sug.hours_until_reset == pytest.approx(24.0)
    assert flash_sug.suggested_docs == 200
    assert "Gemini Models weekly: 80% left (40% spare after reserve)" in flash_sug.prompt
    assert "in 24.0h" in flash_sug.prompt
    assert "Annotate ~200 docs with gemini-3.8-flash now?" in flash_sug.prompt
    # Q2c explicitly omits Telegram buttons ([Run], [Skip])
    assert "[Run]" not in flash_sug.prompt
    assert "[Skip]" not in flash_sug.prompt

    argon_sug = by_seat["gemini-4-argon"]
    assert argon_sug.available_pct == pytest.approx(35.0)
    assert argon_sug.suggested_docs == 105

    luna_sug = by_seat["gpt-6-luna"]
    assert luna_sug.unused_pct == pytest.approx(70.0)
    assert luna_sug.available_pct == pytest.approx(30.0)
    assert luna_sug.suggested_docs == 150


def test_suggest_respects_remaining_weekly_cap(
    data_root: Path,
    write_snapshot: Callable[..., Path],
) -> None:
    """Suggested doc count never exceeds remaining weekly cap (`weekly_cap - weekly_used`)."""
    _write_starting_panel()
    snap_path = write_snapshot(
        gemini_pct_used=20.0,
        gemini_resets_at="2026-11-12T22:00:00Z",
    )
    gate = AnnotationQuotaGate(
        quota_status_path=snap_path,
        now_fn=lambda: FIXED_NOW,
        weekly_used={"gemini-3.8-flash": 485},
    )
    report = gate.suggest(seat="gemini-3.8-flash")
    assert len(report.suggestions) == 1
    assert report.suggestions[0].remaining_weekly_cap == 15
    assert report.suggestions[0].suggested_docs == 15


def test_suggest_excludes_ask_seat_when_reset_too_far_or_unused_too_low(
    data_root: Path,
    write_snapshot: Callable[..., Path],
) -> None:
    """`ask` seats are not suggested if reset is further than `ask_reset_within_hours` or unused < threshold."""
    cfg = recommended_starting_panel_config()
    seats_doc: dict[str, dict[str, object]] = {}
    for name, s in cfg.seats.items():
        seats_doc[name] = {
            "provider": s.provider,
            "model": s.model,
            "mode": s.mode,
            "effort": s.effort,
            "weekly_cap": s.weekly_cap,
            "reserve_pct": s.reserve_pct,
            "ask_min_unused_pct": 50.0 if name == "gpt-6-luna" else s.ask_min_unused_pct,
            "ask_reset_within_hours": s.ask_reset_within_hours,
        }
        if s.bucket is not None:
            seats_doc[name]["bucket"] = s.bucket
    write_panel_config({"seats": seats_doc})

    snap_path = write_snapshot(
        gemini_pct_used=20.0,
        gemini_resets_at="2026-11-15T22:00:00Z",  # 96h (> 48h threshold)
        codex_pct_used=55.0,  # 45% unused (> 40% reserved, but < 50% ask_min_unused_pct on luna)
        codex_resets_at="2026-11-12T18:00:00Z",
        baba_pct_used=75.0,  # 25% unused (<= 30% total reserved -> quota_reserved)
        baba_resets_at="2026-11-12T10:00:00Z",
    )

    gate = AnnotationQuotaGate(
        quota_status_path=snap_path,
        now_fn=lambda: FIXED_NOW,
    )
    report = gate.suggest()
    assert report.suggestions == ()
    by_seat = {d.seat: d for d in report.decisions}
    assert by_seat["gemini-3.8-flash"].ask_reason == "outside_reset_window"
    assert by_seat["gpt-6-luna"].ask_reason == "below_min_unused_pct"
    assert by_seat["gpt-6.1-sol"].ask_reason == "quota_reserved"
    assert by_seat["qwen3.8-max"].ask_reason == "quota_reserved"


def test_suggest_blocks_seats_when_kill_switch_or_stale_snapshot_or_build_lane(
    data_root: Path,
    write_snapshot: Callable[..., Path],
    tmp_path: Path,
) -> None:
    """Kill switch, stale snapshot (>30m), or active build lane prevents suggestions."""
    snap_path = write_snapshot(
        gemini_pct_used=20.0,
        gemini_resets_at="2026-11-12T22:00:00Z",
        codex_pct_used=30.0,
        codex_resets_at="2026-11-12T18:00:00Z",
    )

    # 1. Active build lane on agy and codex blocks both providers' seats
    lock_file = tmp_path / "build.lock"
    lock_file.write_text("building", encoding="utf-8")
    _write_starting_panel(build_lane_locks={"agy": [str(lock_file)], "codex": [str(lock_file)]})

    gate = AnnotationQuotaGate(
        quota_status_path=snap_path,
        now_fn=lambda: FIXED_NOW,
    )
    report_lock = gate.suggest()
    assert report_lock.suggestions == ()
    by_seat = {d.seat: d for d in report_lock.decisions}
    assert by_seat["gemini-3.8-flash"].ask_reason == "build_lane_active"
    assert by_seat["gpt-6-luna"].ask_reason == "build_lane_active"

    # Remove lock; verify suggestions return
    lock_file.unlink()
    assert len(gate.suggest().suggestions) == 5

    # 2. Stale snapshot (>30m) blocks all seats
    stale_gate = AnnotationQuotaGate(
        quota_status_path=snap_path,
        now_fn=lambda: FIXED_NOW + timedelta(minutes=31),
    )
    report_stale = stale_gate.suggest()
    assert report_stale.suggestions == ()
    by_seat_stale = {d.seat: d for d in report_stale.decisions}
    assert by_seat_stale["gemini-3.8-flash"].ask_reason == "stale_snapshot"

    # 3. Global kill switch blocks all seats
    engage_kill_switch("stop panel")
    report_kill = gate.suggest()
    assert report_kill.kill_switch_active is True
    assert report_kill.suggestions == ()
    assert all(d.ask_reason == "kill_switch" for d in report_kill.decisions)
    assert "Annotation kill switch is active" in report_kill.render_text()


@pytest.mark.parametrize(
    "now",
    [
        FIXED_NOW,
        datetime(2026, 11, 14, 22, tzinfo=UTC),
        datetime(2031, 1, 1, 22, tzinfo=UTC),
    ],
    ids=["original-fixture-date", "advisor-reproduction-date", "future-year"],
)
def test_cli_suggest_text_and_json_modes(
    data_root: Path,
    write_snapshot: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
    now: datetime,
) -> None:
    """CLI `suggest` command outputs human-readable text by default and valid JSON with `--json`."""
    # Use the same clock for snapshot timestamps and the real gate behind both CLI entrypoints.
    monkeypatch.setattr(
        "mi.annotation.cli.AnnotationQuotaGate",
        partial(AnnotationQuotaGate, now_fn=lambda: now),
    )
    as_of_iso = now.isoformat().replace("+00:00", "Z")
    reset_iso = (now + timedelta(hours=24)).isoformat().replace("+00:00", "Z")
    far_reset_iso = (now + timedelta(hours=96)).isoformat().replace("+00:00", "Z")
    snap_path = write_snapshot(
        as_of=as_of_iso,
        gemini_pct_used=20.0,
        gemini_resets_at=reset_iso,
        claude_gpt_pct_used=80.0,
        claude_gpt_resets_at=far_reset_iso,
        codex_pct_used=85.0,
        codex_resets_at=far_reset_iso,
        baba_pct_used=85.0,
        baba_resets_at=far_reset_iso,
    )
    _write_starting_panel()

    res_text = runner.invoke(
        annotate_app,
        ["suggest", "--seat", "gemini-3.8-flash", "--quota-status", str(snap_path)],
    )
    assert res_text.exit_code == 0, res_text.output
    assert "Gemini Models weekly: 80% left (40% spare after reserve)" in res_text.output
    assert "Annotate ~200 docs with gemini-3.8-flash now?" in res_text.output
    assert "[Run]" not in res_text.output
    assert "[Skip]" not in res_text.output

    res_json = runner.invoke(
        root_app,
        [
            "annotate",
            "suggest",
            "--json",
            "--seat",
            "gemini-3.8-flash",
            "--quota-status",
            str(snap_path),
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    parsed = json.loads(res_json.output)
    assert parsed["kill_switch_active"] is False
    assert parsed["snapshot_valid"] is True
    assert parsed["snapshot_error"] is None
    assert parsed["as_of"] == as_of_iso
    assert len(parsed["suggestions"]) == 1
    assert parsed["suggestions"][0]["seat"] == "gemini-3.8-flash"
    assert parsed["suggestions"][0]["suggested_docs"] == 200
    assert parsed["suggestions"][0]["hours_until_reset"] == pytest.approx(24.0)


def test_cli_suggest_unknown_seat_exits_with_code_2(
    data_root: Path,
    write_snapshot: Callable[..., Path],
) -> None:
    """Passing an unknown `--seat` returns exit code 2 with an error message."""
    snap_path = write_snapshot()
    res = runner.invoke(
        annotate_app,
        ["suggest", "--seat", "nonexistent-seat", "--quota-status", str(snap_path)],
    )
    assert res.exit_code == 2
    assert "unknown annotation seat" in res.output


@pytest.mark.parametrize("provider", ["openai_compat", "local", "agy"])
@pytest.mark.parametrize("mode", ["off", "ask"])
def test_cli_missing_build_detector_is_structured_and_fail_closed(
    data_root: Path,
    write_snapshot: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    mode: str,
) -> None:
    write_snapshot()
    write_panel_config(
        {
            "build_lanes": {"use_default_process_patterns": False},
            "seats": {"custom": {"provider": provider, "model": "custom", "mode": mode}},
        }
    )
    monkeypatch.setattr(
        "mi.annotation.cli.AnnotationQuotaGate",
        partial(AnnotationQuotaGate, now_fn=lambda: FIXED_NOW),
    )
    result = runner.invoke(annotate_app, ["suggest", "--json", "--seat", "custom"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["suggestions"] == []
    decision = report["seats"][0]
    assert decision["allowed"] is False
    assert decision["reason"] == ("seat_mode_off" if mode == "off" else "build_lane_active")
    assert decision["build_lane_reason"] == "missing_build_lane_detection"


def test_revalidate_cli_passes_options_and_renders_changes(monkeypatch):
    from datetime import date
    from types import SimpleNamespace

    import sqlalchemy.orm

    from mi.annotation import store
    from mi.db import engine as db_engine

    class FakeSession:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def begin(self):
            return self

    engine = SimpleNamespace(dispose=lambda: None)
    monkeypatch.setattr(db_engine, "make_engine", lambda: engine)
    monkeypatch.setattr(sqlalchemy.orm, "Session", FakeSession)
    calls = []
    monkeypatch.setattr(
        store,
        "revalidate_annotations",
        lambda session, since, **kwargs: (
            calls.append((since, kwargs))
            or [
                {
                    "id": "abc:0",
                    "before": "drop",
                    "after": "keep",
                    "reason": "actual_without_comparator",
                }
            ]
        ),
    )
    result = runner.invoke(annotate_app, ["revalidate", "--since", "2025-01-01", "--seat", "sol"])
    assert result.exit_code == 0, result.output
    assert calls == [(date(2025, 1, 1), {"seat": "sol"})]
    assert "abc:0: drop -> keep (actual_without_comparator)" in result.output


def test_revalidate_apply_is_not_an_option():
    result = runner.invoke(annotate_app, ["revalidate", "--since", "2025-01-01", "--apply"])
    assert result.exit_code != 0
    assert "No such option" in result.output
