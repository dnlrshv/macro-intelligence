"""Q11a Round 3 (advisor ruling): a paid API annotation seat on ``mode: auto`` never opts out of
triage. Owner amendment A lets unattended paid runs take only triage positives and the audit
sample of negatives; ``triage: off`` stays for owner-triggered modes and for CLI seats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mi.annotation.panel import (
    PANEL_CONFIG_RELPATH,
    PanelConfig,
    PanelConfigError,
    PanelConfigLoader,
    SeatConfig,
    write_panel_config,
)
from mi.llm.sandbox import read_private, write_private


def paid(**overrides: Any) -> dict[str, Any]:
    return {
        "provider": "openai",
        "model": "gpt-6.2-sol",
        "cli_mode": "api",
        "effort": "high",
        "weekly_cap": 500,
        "batch_size": 15,
        "weekly_usd_cap": 10.0,
        "sources": "all",
        **overrides,
    }


def _yaml(seat: dict[str, Any], *, unquoted_off: bool = False) -> str:
    body = "\n    ".join(f"{k}: {json.dumps(v)}" for k, v in seat.items())
    return "seats:\n  paid:\n    " + body + ("\n    triage: off\n" if unquoted_off else "\n")


@pytest.mark.parametrize("triage", ["off", False], ids=["quoted", "yaml-boolean"])
def test_a_paid_auto_annotation_seat_with_triage_off_is_refused(triage: Any) -> None:
    """Review probe: ``mode: auto`` with ``triage: off`` was accepted and the runner sent
    documents without any triage decision to the paid seat."""
    with pytest.raises(PanelConfigError, match="requires triage"):
        PanelConfig.from_mapping({"seats": {"paid": paid(mode="auto", triage=triage)}})
    with pytest.raises(PanelConfigError, match="requires triage"):
        SeatConfig(
            name="paid",
            provider="openai",
            model="gpt-6.2-sol",
            cli_mode="api",
            mode="auto",
            triage=triage,
        )
    with pytest.raises(PanelConfigError, match="requires triage"):  # unquoted YAML off
        PanelConfig.from_yaml(_yaml(paid(mode="auto"), unquoted_off=True))


@pytest.mark.parametrize("mode", ["manual", "ask", "off"])
def test_owner_triggered_modes_keep_the_triage_opt_out(mode: str) -> None:
    """The documented Terra versus Haiku trial runs a paid seat with ``triage: off`` manually."""
    panel = PanelConfig.from_mapping({"seats": {"paid": paid(mode=mode, triage="off")}})
    cfg = panel.seat("paid")
    assert (cfg.mode, cfg.triage, cfg.requires_triage) == (mode, "off", True)
    assert PanelConfig.from_yaml(_yaml(paid(mode=mode), unquoted_off=True)).seat("paid") == cfg


def test_a_cli_seat_on_auto_keeps_triage_off() -> None:
    """Subscription CLI seats are not triage-gated (their default) and may say so on auto."""
    panel = PanelConfig.from_mapping(
        {
            "seats": {
                "explicit": {
                    "provider": "agy",
                    "model": "claude-sonnet-5-5",
                    "mode": "auto",
                    "triage": "off",
                },
                "default": {"provider": "codex", "model": "gpt-6.1-sol", "mode": "auto"},
            }
        }
    )
    for name in ("explicit", "default"):
        cfg = panel.seat(name)
        assert (cfg.mode, cfg.cli_mode, cfg.triage) == ("auto", "cli", "off")


def test_a_paid_auto_seat_keeps_its_default_triage_and_a_triage_seat_runs_on_auto() -> None:
    panel = PanelConfig.from_mapping(
        {
            "seats": {
                "paid": paid(mode="auto"),
                "required": paid(mode="auto", triage="required"),
                "triager": paid(model="gpt-6-luna", task="triage", effort="low", mode="auto"),
            }
        }
    )
    assert panel.seat("paid").requires_triage and panel.seat("required").requires_triage
    assert panel.seat("triager").is_triage and panel.seat("triager").triage == "off"


def test_the_refusal_keeps_the_panel_file_unwritten_and_stops_a_hot_reload(
    data_root: Path,
) -> None:
    with pytest.raises(PanelConfigError, match="requires triage"):
        write_panel_config({"seats": {"paid": paid(mode="auto", triage="off")}})
    assert read_private(data_root, PANEL_CONFIG_RELPATH) is None
    # A file edited by hand is refused when it is loaded (the runner's hot reload).
    write_private(data_root, PANEL_CONFIG_RELPATH, _yaml(paid(mode="auto", triage="off")))
    with pytest.raises(PanelConfigError, match="requires triage"):
        PanelConfigLoader().load()
