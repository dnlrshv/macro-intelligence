"""`mi annotate batches submit` goes through the runner (gate, source selector, storage identity)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from typer.testing import CliRunner

from mi.annotation import batch_cli
from mi.annotation.panel import INITIAL_ROSTER, PanelConfig
from mi.annotation.runner import SeatRun


class _FakeEngine:
    def dispose(self) -> None:
        pass


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def enabled_panel() -> PanelConfig:
        seats = {n: replace(c, mode="manual") for n, c in INITIAL_ROSTER.items()}
        return PanelConfig(seats=seats)

    monkeypatch.setattr("mi.annotation.panel.load_panel_config", enabled_panel)
    monkeypatch.setattr(batch_cli, "_engine", _fake_engine_cm)

    def fake_run_panel(engine: Any, *, seat: str | None = None, limit: int | None = None) -> list:
        calls.append({"seat": seat, "limit": limit})
        return [SeatRun(seat or "panel", "submitted", "batch job-1", batches=2)]

    monkeypatch.setattr("mi.annotation.runner.run_panel", fake_run_panel)
    monkeypatch.setattr("mi.ops.window.allowed", lambda *a, **k: True)
    return calls


class _fake_engine_cm:
    def __enter__(self) -> _FakeEngine:
        return _FakeEngine()

    def __exit__(self, *exc: object) -> None:
        return None


def _invoke(*args: str) -> Any:
    return CliRunner().invoke(batch_cli.batches_app, ["submit", *args])


def test_submit_delegates_batch_seat_to_runner(wired: list[dict[str, Any]]) -> None:
    batch_seat = next(n for n, c in INITIAL_ROSTER.items() if c.delivery == "batch")
    result = _invoke("--seat", batch_seat, "--limit", "10")
    assert result.exit_code == 0, result.output
    assert wired == [{"seat": batch_seat, "limit": 10}]
    assert "submitted" in result.output and "batches=2" in result.output


def test_submit_refuses_non_batch_seat_without_running(wired: list[dict[str, Any]]) -> None:
    sync_seat = next(
        n for n, c in INITIAL_ROSTER.items() if c.cli_mode == "api" and c.delivery == "sync"
    )
    result = _invoke("--seat", sync_seat)
    assert result.exit_code == 2
    assert "not a batch-delivery API seat" in result.output
    assert wired == []


def test_submit_prints_each_quote_repair_outcome(
    wired: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q11a: the run sends a batch seat's pending quote repairs (or gives them up with a
    reason); the owner sees each outcome."""
    batch_seat = next(n for n, c in INITIAL_ROSTER.items() if c.delivery == "batch")
    outcomes = ("job-1:job-1-0000:dispatched", "job-2:job-2-0000:denied:weekly_cap_exhausted")

    def run_panel(engine: Any, *, seat: str | None = None, limit: int | None = None) -> list:
        return [SeatRun(seat or "panel", "idle", "fewer_than_five", repairs=outcomes)]

    monkeypatch.setattr("mi.annotation.runner.run_panel", run_panel)
    result = _invoke("--seat", batch_seat)
    assert result.exit_code == 0, result.output
    for outcome in outcomes:
        assert f"{batch_seat}\tquote_repair\t{outcome}" in result.output
