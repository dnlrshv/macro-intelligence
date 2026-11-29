"""Usage imports must wait for a live window and use the gate's evaluation clock."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from mi.annotation import (
    AnnotationQuotaBlocked,
    AnnotationQuotaGate,
    SeatQuotaDecision,
    write_panel_config,
)
from mi.annotation.accounting import STATE_FILE, AccountingState, QuotaAccounting, QuotaIdentity
from mi.core.settings import Settings
from tests.annotation.conftest import FIXED_NOW

CODEX = "gpt-6-luna"
CLAUDE = "claude-sonnet-5-5"
BAD_WINDOWS = [
    "expired",
    "reset_now",
    "stale",
    "short_max_age",
    "future",
    "stale_confidence",
    "unknown_confidence",
]


def configure(*seats: str, max_age: int = 30) -> None:
    write_panel_config(
        {
            "max_snapshot_age_minutes": max_age,
            "seats": {seat: {"mode": "ask", "weekly_cap": 500, "reserve_pct": 0} for seat in seats},
        }
    )


def damage_window(snapshot: Path, seat: str, damage: str) -> None:
    payload = json.loads(snapshot.read_text())
    status = payload["codex" if seat == CODEX else "google"]
    window = status if seat == CODEX else status["buckets"][2]
    if damage in {"expired", "reset_now"}:
        window["resets_at"] = (
            FIXED_NOW - timedelta(seconds=1 if damage == "expired" else 0)
        ).isoformat()
    elif damage == "stale":
        status["as_of"] = (FIXED_NOW - timedelta(minutes=30, seconds=1)).isoformat()
    elif damage == "future":
        status["as_of"] = (FIXED_NOW + timedelta(minutes=5, seconds=1)).isoformat()
    elif damage.endswith("_confidence"):
        status["confidence"] = damage.removesuffix("_confidence")
    # short_max_age uses the fixture's ten-minute-old snapshot with a five-minute limit.
    snapshot.write_text(json.dumps(payload))


def decision(gate: AnnotationQuotaGate, seat: str, api: str, **kwargs: Any) -> SeatQuotaDecision:
    if api == "check_batch":
        return gate.check_batch(seat, trigger="approved", **kwargs)
    return gate.suggest(seat=seat, **kwargs).decisions[0]


@pytest.mark.parametrize("seat", [CODEX, CLAUDE])
@pytest.mark.parametrize("damage", BAD_WINDOWS)
@pytest.mark.parametrize("api", ["check_batch", "suggest"])
def test_unusable_window_defers_baseline_until_live_snapshot(
    data_root: Path, write_snapshot: Callable[..., Path], seat: str, damage: str, api: str
) -> None:
    configure(seat, max_age=5 if damage == "short_max_age" else 30)
    snapshot = write_snapshot()
    damage_window(snapshot, seat, damage)
    gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [], weekly_used={seat: 495})

    assert decision(gate, seat, api).allowed is False
    assert not (data_root / STATE_FILE).exists()

    # A refreshed window may have a different reset even when the old one was unexpired.
    reset = (FIXED_NOW + timedelta(hours=24)).isoformat()
    write_snapshot(as_of=FIXED_NOW.isoformat(), codex_resets_at=reset, claude_gpt_resets_at=reset)
    for _ in range(2):
        live = decision(gate, seat, api)
        assert live.weekly_used == 495
        assert live.suggested_docs == 5
    restarted = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])
    assert decision(restarted, seat, api).weekly_used == 495
    charges = json.loads((data_root / STATE_FILE).read_text())["charges"].values()
    assert {charge["reset"] for charge in charges} == {reset}


@pytest.mark.parametrize("seat", [CODEX, CLAUDE])
@pytest.mark.parametrize("damage", [*BAD_WINDOWS, "invalid"])
def test_completed_import_rejects_unusable_window_without_writing(
    data_root: Path, write_snapshot: Callable[..., Path], seat: str, damage: str
) -> None:
    configure(seat, max_age=5 if damage == "short_max_age" else 30)
    snapshot = write_snapshot()
    if damage == "invalid":
        snapshot.write_text("{")
    else:
        damage_window(snapshot, seat, damage)
    gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])

    with pytest.raises(AnnotationQuotaBlocked, match="quota window"):
        gate.record_completed_docs(seat, 50)
    assert not (data_root / STATE_FILE).exists()

    write_snapshot(as_of=FIXED_NOW.isoformat())
    assert gate.record_completed_docs(seat, 50) == 50
    assert gate.weekly_used(seat) == 50
    restarted = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])
    assert restarted.weekly_used(seat) == 50


@pytest.mark.parametrize("api", ["check_batch", "suggest"])
def test_historical_queries_retain_baselines_and_existing_charges(
    data_root: Path, write_snapshot: Callable[..., Path], api: str
) -> None:
    configure(CODEX, CLAUDE)
    write_snapshot()
    historical_gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])
    assert historical_gate.record_completed_docs(CLAUDE, 10) == 10
    gate = AnnotationQuotaGate(
        now_fn=lambda: FIXED_NOW + timedelta(days=14),
        ps_fn=lambda: [],
        weekly_used={CODEX: 485},
    )

    for _ in range(2):
        codex = decision(gate, CODEX, api, now=FIXED_NOW)
        assert codex.weekly_used == 485
        assert codex.suggested_docs == 15
        assert decision(gate, CLAUDE, api, now=FIXED_NOW).weekly_used == 10
    charges = json.loads((data_root / STATE_FILE).read_text())["charges"].values()
    assert sorted(charge["docs"] for charge in charges) == [10, 485]


def test_completed_import_uses_one_evaluation_time_at_reset_boundary(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    configure(CODEX)
    reset = FIXED_NOW + timedelta(seconds=1)
    write_snapshot(codex_resets_at=reset.isoformat())
    moments = iter((FIXED_NOW, reset))

    def advancing_clock() -> datetime:
        return next(moments, reset)

    gate = AnnotationQuotaGate(now_fn=advancing_clock, ps_fn=lambda: [])
    assert gate.record_completed_docs(CODEX, 50) == 50
    charges = list(json.loads((data_root / STATE_FILE).read_text())["charges"].values())
    assert len(charges) == 1
    assert charges[0]["docs"] == 50
    assert charges[0]["completed_at"] == FIXED_NOW.isoformat()
    assert charges[0]["reset"] == reset.isoformat()


@pytest.mark.parametrize("api", ["check_batch", "suggest"])
@pytest.mark.parametrize("removed", [False, True])
def test_unknown_seed_seat_is_deferred_until_configured(
    data_root: Path, write_snapshot: Callable[..., Path], api: str, removed: bool
) -> None:
    custom = "custom-codex"
    custom_config = {"provider": "codex", "mode": "ask", "weekly_cap": 500}
    write_snapshot()
    if removed:
        write_panel_config({"seats": {custom: custom_config}})
    else:
        configure(CODEX)
    gate = AnnotationQuotaGate(
        now_fn=lambda: FIXED_NOW, ps_fn=lambda: [], weekly_used={custom: 495, CODEX: 485}
    )
    gate.config_loader.load()
    configure(CODEX)

    assert decision(gate, CODEX, api).suggested_docs == 15
    write_panel_config({"seats": {custom: custom_config}})
    assert decision(gate, custom, api).weekly_used == 495
    assert decision(gate, custom, api).suggested_docs == 5


@pytest.mark.parametrize("exhausted", [False, True])
def test_settings_snapshot_path_and_explicit_override_are_used_for_all_accounting(
    data_root: Path,
    write_snapshot: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
    exhausted: bool,
) -> None:
    configure(CODEX)
    snapshot = write_snapshot(codex_pct_used=100 if exhausted else 30)
    settings = Settings(quota_status_path=snapshot)
    # The injected Settings must take precedence over a different environment path.
    monkeypatch.setenv("MI_QUOTA_STATUS_PATH", str(data_root / "missing.json"))
    gate = AnnotationQuotaGate(
        settings=settings, now_fn=lambda: FIXED_NOW, ps_fn=lambda: [], weekly_used={CODEX: 485}
    )
    assert gate.check_batch(CODEX, trigger="approved").weekly_used == 485
    assert gate.record_completed_docs(CODEX, 5) == 490
    assert gate.weekly_used(CODEX) == 490
    assert gate.suggest(seat=CODEX).decisions[0].weekly_used == 490
    if exhausted:
        assert gate.check_batch(CODEX, trigger="approved").allowed is False
    explicit = AnnotationQuotaGate(
        settings=settings,
        quota_status_path=data_root / "missing.json",
        now_fn=lambda: FIXED_NOW,
        ps_fn=lambda: [],
    )
    assert explicit.check_batch(CODEX, trigger="approved").reason == "missing_snapshot"
    assert explicit.suggest(seat=CODEX).snapshot_valid is False
    with pytest.raises(AnnotationQuotaBlocked):
        explicit.record_completed_docs(CODEX, 1)


def test_save_keeps_in_memory_state_consistent_with_persisted_windows(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    configure(CODEX)
    write_snapshot()
    cfg = AnnotationQuotaGate().config_loader.load().seat(CODEX)
    state = AccountingState()
    expired = QuotaIdentity(
        "codex", (FIXED_NOW - timedelta(minutes=1)).isoformat(), FIXED_NOW.isoformat()
    )
    live = QuotaIdentity(
        "codex", FIXED_NOW.isoformat(), (FIXED_NOW + timedelta(days=1)).isoformat()
    )
    state.reserve(cfg, expired, 50)
    state.reserve(cfg, live, 5)
    accounting = QuotaAccounting()
    accounting.save(data_root, state, now=FIXED_NOW)
    assert state.weekly_used(CODEX, expired) == 0
    assert state.weekly_used(CODEX, live) == 5
    with accounting.locked() as (_, persisted):
        assert state == persisted
