"""Storage and quota policy retain distinct public seat contracts after integration."""

from collections.abc import Callable
from pathlib import Path

import mi.annotation as annotation
from mi.annotation.panel import SeatConfig as PanelSeatConfig
from mi.annotation.store import SeatConfig as StoreSeatConfig
from mi.extraction import store as extraction_store
from mi.llm import Document
from tests.annotation.conftest import FIXED_NOW


def test_public_storage_seat_preserves_q2a_identity_and_extraction_alias() -> None:
    assert annotation.SeatConfig is StoreSeatConfig
    assert extraction_store.SeatConfig is annotation.SeatConfig
    assert "SeatConfig" in annotation.__all__
    seat = annotation.SeatConfig(
        seat="gpt-6-luna",
        provider="codex",
        mode="cli",
        requested_model="gpt-6-luna",
        effort="high",
        cli_version="test-v1",
    )
    identity = annotation.build_annotation_identity(
        Document(id="00000000-0000-0000-0000-000000000001", text="Company reports earnings."),
        seat_config=seat,
    )
    assert identity.seat_revision == seat.seat_revision
    assert identity.requested_model == "gpt-6-luna"
    assert identity.cli_version == "test-v1"


def test_public_panel_seat_drives_quota_policy(write_snapshot: Callable[..., Path]) -> None:
    assert annotation.PanelSeatConfig is PanelSeatConfig
    assert annotation.PanelSeatConfig is not annotation.SeatConfig
    assert "PanelSeatConfig" in annotation.__all__
    seat = annotation.PanelSeatConfig(
        name="gpt-6-luna", provider="codex", model="gpt-6-luna", mode="manual"
    )
    panel = annotation.PanelConfig(seats={seat.name: seat})
    snapshot = annotation.read_quota_snapshot(write_snapshot())
    decision = annotation.evaluate_seat_decision(
        panel.seat(seat.name), panel, snapshot, trigger="manual", now=FIXED_NOW, ps_fn=lambda: []
    )
    assert decision.allowed
    assert decision.remaining_weekly_cap == seat.weekly_cap
    scheduled = annotation.evaluate_seat_decision(
        seat, panel, snapshot, trigger="schedule", now=FIXED_NOW, ps_fn=lambda: []
    )
    assert not scheduled.allowed
    assert scheduled.reason == "seat_mode_manual_only"
