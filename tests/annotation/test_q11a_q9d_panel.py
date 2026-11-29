"""Q11a x Q9d integration: a triage seat (Q11a) takes sync delivery only. Provider Batch APIs (Q9d)
deliver annotation requests, and the triage runner calls synchronously, so ``delivery: batch``
on a triage seat would have been accepted and silently run as sync."""

from __future__ import annotations

from typing import Any

import pytest

from mi.annotation.panel import PanelConfig, PanelConfigError, SeatConfig


def triage(**overrides: Any) -> dict[str, Any]:
    return {
        "provider": "anthropic",
        "model": "claude-haiku-5-5",
        "cli_mode": "api",
        "task": "triage",
        "effort": "low",
        "batch_size": 15,
        **overrides,
    }


def test_a_triage_seat_refuses_batch_delivery() -> None:
    with pytest.raises(PanelConfigError, match="triage seat takes 'delivery: sync' only"):
        PanelConfig.from_mapping({"seats": {"cheap": triage(delivery="batch")}})
    with pytest.raises(PanelConfigError, match="triage seat takes 'delivery: sync' only"):
        SeatConfig(name="cheap", **triage(delivery="batch"))
    # The roster's triage seat with an owner override.
    with pytest.raises(PanelConfigError, match="triage seat takes 'delivery: sync' only"):
        PanelConfig.from_mapping({"seats": {"triage-claude-haiku-5-5": {"delivery": "batch"}}})


def test_sync_triage_and_batch_annotation_seats_still_load() -> None:
    panel = PanelConfig.from_mapping(
        {
            "seats": {
                "cheap": triage(),
                "bulk": {
                    "provider": "openai",
                    "model": "gpt-6.1-terra",
                    "cli_mode": "api",
                    "delivery": "batch",
                },
            }
        }
    )
    assert panel.seat("cheap").is_triage and panel.seat("cheap").delivery == "sync"
    assert panel.seat("bulk").delivery == "batch" and panel.seat("bulk").requires_triage
