"""Tests for ``etc/annotation_panel.yaml``, seat modes, hot reload, kill switch, and batch gate."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from mi.annotation import (
    INITIAL_ROSTER,
    AnnotationQuotaBlocked,
    AnnotationQuotaGate,
    PanelConfig,
    PanelConfigError,
    QuotaGatedLLM,
    clear_kill_switch,
    engage_kill_switch,
    is_kill_switch_active,
    load_panel_config,
    panel_config_path,
    recommended_starting_panel_config,
    write_panel_config,
)
from mi.annotation.gate import AnnotationPreflightFailed
from mi.core.guard import DataRootError
from mi.llm.batching import complete_batched
from mi.llm.providers import REGISTRY, Provider
from mi.llm.router import RouteEntry, Router, Routing
from mi.llm.types import (
    AllProvidersFailed,
    Document,
    LLMResult,
    Provenance,
    QuotaExceeded,
    RawResponse,
)
from tests.annotation.conftest import FIXED_NOW

ITEM_SCHEMA: dict[str, Any] = {
    "$id": "mi.test.annotation.item/1",
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}


class FakeBatchProvider:
    """Fake LLM implementation that records batch calls and runs an optional hook after each call."""

    provider = "agy"
    model = "claude-sonnet-5-5"

    def __init__(self, on_batch: Callable[[int], None] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.preflights: int = 0
        self.on_batch = on_batch

    def preflight(self, task: str) -> FakeBatchProvider:
        self.preflights += 1
        return self

    def complete(
        self,
        task: str,
        prompt: str,
        json_schema: Mapping[str, Any],
        documents: Sequence[Document | Mapping[str, Any]] | None = None,
    ) -> LLMResult:
        docs = [Document.coerce(d) for d in (documents or ())]
        ids = [d.id for d in docs]
        self.calls.append(ids)
        data = {"results": [{"doc_id": doc_id, "result": {"ok": True}} for doc_id in ids]}
        prov = Provenance(
            task=task,
            provider="agy",
            mode="cli",
            model="claude-sonnet-5-5",
            prompt_sha="0" * 64,
            schema_version="mi.test.annotation.item/1",
            latency_ms=10,
            request_id="req-1",
            created_at=FIXED_NOW.isoformat(),
            attempts=1,
        )
        if self.on_batch is not None:
            self.on_batch(len(self.calls))
        return LLMResult(data=data, text=json.dumps(data), provenance=prov)


def test_annotation_panel_defaults_all_seats_off_when_absent_or_omitted(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    write_snapshot()
    # No etc/annotation_panel.yaml on disk yet -> all seats default to "off"
    cfg = load_panel_config()
    assert set(cfg.seats) == set(INITIAL_ROSTER)
    assert all(seat.mode == "off" for seat in cfg.seats.values())

    gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])
    for seat_name in INITIAL_ROSTER:
        decision = gate.check_batch(seat_name, trigger="schedule")
        assert decision.allowed is False
        assert decision.mode == "off"
        assert decision.reason == "seat_mode_off"

    # Seat defined in YAML without a `mode` key still defaults to "off"
    write_panel_config(
        {
            "seats": {
                "claude-sonnet-5-5": {
                    "weekly_cap": 250,
                    "reserve_pct": 5.0,
                }
            }
        }
    )
    reloaded = load_panel_config()
    assert reloaded.seat("claude-sonnet-5-5").mode == "off"
    assert reloaded.seat("claude-sonnet-5-5").weekly_cap == 250


def test_recommended_starting_roster_modes_and_gpt_oss_auto_rejection() -> None:
    rec = recommended_starting_panel_config()
    assert rec.seat("claude-opus-5-5").mode == "auto"
    assert rec.seat("claude-sonnet-5-5").mode == "auto"
    for ask_seat in (
        "gemini-3.8-flash",
        "gemini-4-argon",
        "gemini-4-carbon",
        "gpt-6-luna",
        "gpt-6.1-sol",
        "qwen3.8-max",
    ):
        assert rec.seat(ask_seat).mode == "ask"
    assert rec.seat("gpt-oss-120b").mode == "off"

    with pytest.raises(PanelConfigError, match="gpt-oss"):
        PanelConfig.from_mapping(
            {
                "seats": {
                    "gpt-oss-120b": {"provider": "agy", "model": "gpt-oss-120b", "mode": "auto"}
                }
            }
        )


def test_hot_reload_on_next_tick_without_restart(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    write_snapshot()
    gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])

    # Tick 1: file absent -> off
    d1 = gate.check_batch("claude-sonnet-5-5", trigger="schedule")
    assert d1.allowed is False
    assert d1.reason == "seat_mode_off"
    assert gate.config_loader.reloads == 1

    # Tick 2: write etc/annotation_panel.yaml with mode=auto -> effective on next tick
    write_panel_config(
        {
            "seats": [
                {
                    "name": "claude-sonnet-5-5",
                    "provider": "agy",
                    "model": "claude-sonnet-5-5",
                    "mode": "auto",
                    "weekly_cap": 200,
                    "reserve_pct": 20.0,
                }
            ]
        }
    )
    d2 = gate.check_batch("claude-sonnet-5-5", trigger="schedule")
    assert d2.allowed is True
    assert d2.mode == "auto"
    assert d2.weekly_cap == 200
    assert d2.seat_reserve_pct == 20.0
    assert d2.available_pct == pytest.approx(80.0)
    assert gate.config_loader.reloads == 2

    # Unchanged file on subsequent tick does not trigger a redundant re-parse
    d2_repeat = gate.check_batch("claude-sonnet-5-5", trigger="schedule")
    assert d2_repeat.allowed is True
    assert gate.config_loader.reloads == 2

    # Tick 3: edit mode to manual -> schedule trigger blocked, manual trigger allowed
    write_panel_config(
        {
            "seats": {
                "claude-sonnet-5-5": {
                    "mode": "manual",
                    "weekly_cap": 150,
                }
            }
        }
    )
    d3_sched = gate.check_batch("claude-sonnet-5-5", trigger="schedule")
    d3_manual = gate.check_batch("claude-sonnet-5-5", trigger="manual")
    assert d3_sched.allowed is False
    assert d3_sched.reason == "seat_mode_manual_only"
    assert d3_manual.allowed is True
    assert d3_manual.weekly_cap == 150
    assert gate.config_loader.reloads == 3

    # Tick 4: remove etc/annotation_panel.yaml -> reverts to all off on next tick
    panel_config_path().unlink()
    d4 = gate.check_batch("claude-sonnet-5-5", trigger="manual")
    assert d4.allowed is False
    assert d4.reason == "seat_mode_off"
    assert gate.config_loader.reloads == 4


def test_seat_modes_off_manual_ask_auto_and_caps(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    write_snapshot(gemini_pct_used=20.0, claude_gpt_pct_used=10.0, codex_pct_used=20.0)
    write_panel_config(
        {
            "reservations": {
                "gemini": {"builds_pct": 20.0, "briefs_pct": 5.0, "qa_pct": 5.0},
                "codex": {"builds_pct": 20.0, "briefs_pct": 5.0, "qa_pct": 5.0},
                "agy_claude_gpt": {"builds_pct": 0.0, "briefs_pct": 0.0, "qa_pct": 0.0},
            },
            "seats": {
                "gpt-oss-120b": {"mode": "off"},
                "gpt-6-luna": {"mode": "manual", "weekly_cap": 100, "reserve_pct": 10.0},
                "gemini-3.8-flash": {
                    "mode": "ask",
                    "weekly_cap": 200,
                    "reserve_pct": 10.0,
                    "ask": {"min_unused_pct": 30.0, "reset_within_hours": 24.0},
                },
                "claude-opus-5-5": {"mode": "auto", "weekly_cap": 50, "reserve_pct": 15.0},
            },
        }
    )
    gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])

    # 1. off: blocked for all triggers
    for trig in ("schedule", "manual", "approved"):
        assert gate.check_batch("gpt-oss-120b", trigger=trig).allowed is False

    # 2. manual: blocked on schedule, allowed on manual
    assert gate.check_batch("gpt-6-luna", trigger="schedule").reason == "seat_mode_manual_only"
    assert gate.check_batch("gpt-6-luna", trigger="manual").allowed is True

    # 3. ask: blocked on schedule without approval, allowed when approved/manual
    assert (
        gate.check_batch("gemini-3.8-flash", trigger="schedule").reason
        == "seat_mode_ask_requires_approval"
    )
    assert gate.check_batch("gemini-3.8-flash", trigger="approved").allowed is True

    # 4. auto: allowed on schedule up to weekly_cap while keeping reserve_pct
    auto_dec = gate.check_batch("claude-opus-5-5", trigger="schedule")
    assert auto_dec.allowed is True
    # 10% used -> 90% unused - 15% seat reserve = 75% available
    assert auto_dec.available_pct == pytest.approx(75.0)

    # Once weekly_cap (50) is reached, seat stops for the week
    gate.record_completed_docs("claude-opus-5-5", 50)
    capped_dec = gate.check_batch("claude-opus-5-5", trigger="schedule")
    assert capped_dec.allowed is False
    assert capped_dec.reason == "weekly_cap_exhausted"


def test_global_kill_switch_stops_all_annotation_modes_and_suggest(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    write_snapshot(gemini_pct_used=10.0, claude_gpt_pct_used=0.0, codex_pct_used=10.0)
    write_panel_config(
        {
            "seats": {
                "claude-sonnet-5-5": {"mode": "auto", "weekly_cap": 500},
                "gpt-6-luna": {"mode": "manual", "weekly_cap": 500},
                "gemini-3.8-flash": {
                    "mode": "ask",
                    "weekly_cap": 500,
                    "ask_min_unused_pct": 20.0,
                    "ask_reset_within_hours": 48.0,
                },
            }
        }
    )
    gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])

    assert is_kill_switch_active() is False
    assert gate.check_batch("claude-sonnet-5-5", trigger="schedule").allowed is True
    assert gate.check_batch("gpt-6-luna", trigger="manual").allowed is True
    assert len(gate.suggest().suggestions) == 1

    # Engage global kill switch under MI_DATA_ROOT
    kill_file = engage_kill_switch("emergency stop")
    assert kill_file.is_relative_to(data_root)
    assert is_kill_switch_active() is True

    for seat, trig in (
        ("claude-sonnet-5-5", "schedule"),
        ("gpt-6-luna", "manual"),
        ("gemini-3.8-flash", "approved"),
    ):
        dec = gate.check_batch(seat, trigger=trig)
        assert dec.allowed is False
        assert dec.reason == "kill_switch"
        assert dec.kill_switch_active is True
        with pytest.raises(AnnotationQuotaBlocked, match="kill_switch"):
            gate.require_batch(seat, trigger=trig)

    report = gate.suggest()
    assert report.kill_switch_active is True
    assert report.suggestions == ()

    # Clear kill switch -> annotation resumes
    clear_kill_switch()
    assert is_kill_switch_active() is False
    assert gate.check_batch("claude-sonnet-5-5", trigger="schedule").allowed is True
    assert len(gate.suggest().suggestions) == 1


def test_data_root_guard_and_symlink_refusal(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Symlink at etc/annotation_panel.yaml pointing outside data_root is refused
    outside = tmp_path / "outside.yaml"
    outside.write_text("seats: {}\n", encoding="utf-8")
    etc_dir = data_root / "etc"
    etc_dir.mkdir(parents=True, exist_ok=True)
    (etc_dir / "annotation_panel.yaml").symlink_to(outside)

    with pytest.raises(DataRootError):
        load_panel_config()

    (etc_dir / "annotation_panel.yaml").unlink()

    # 2. Path traversal in kill_switch_file is rejected
    with pytest.raises(PanelConfigError, match="relative path"):
        PanelConfig.from_mapping({"kill_switch_file": "../outside_kill"})

    # 3. Unguarded data root without MI_ALLOW_ANY_DATA_ROOT fails closed
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "0")
    with pytest.raises(DataRootError):
        load_panel_config()


def test_clear_kill_switch_refuses_symlinked_parent_and_preserves_outside_files(
    data_root: Path, tmp_path: Path
) -> None:
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_kill = outside_dir / "ANNOTATION_KILL_SWITCH"
    outside_kill.write_text("do not delete\n", encoding="utf-8")

    # 1. Intermediate symlink `data/etc -> outside` must be refused and never unlink outside target
    etc_path = data_root / "etc"
    if etc_path.exists() or etc_path.is_symlink():
        etc_path.unlink()
    etc_path.symlink_to(outside_dir)

    assert is_kill_switch_active() is True
    with pytest.raises(DataRootError, match="refusing to follow"):
        clear_kill_switch()
    assert outside_kill.exists()
    assert outside_kill.read_text(encoding="utf-8") == "do not delete\n"

    # 2. Leaf symlink under a real `data/etc` unlinks only the link itself, not the outside target
    etc_path.unlink()
    etc_path.mkdir(mode=0o700)
    leaf_link = etc_path / "ANNOTATION_KILL_SWITCH"
    leaf_link.symlink_to(outside_kill)

    assert is_kill_switch_active() is True
    clear_kill_switch()
    assert not leaf_link.exists() and not leaf_link.is_symlink()
    assert is_kill_switch_active() is False
    assert outside_kill.exists()
    assert outside_kill.read_text(encoding="utf-8") == "do not delete\n"


def test_panel_configured_bucket_reservations_override_defaults(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    # 15% used -> 85% unused across all pools
    write_snapshot(
        gemini_pct_used=15.0,
        claude_gpt_pct_used=15.0,
        codex_pct_used=15.0,
        baba_pct_used=15.0,
    )
    # Configure the runbook's canonical bucket keys ("Gemini Models", "Claude and GPT models")
    # with 90% reservation, plus codex (75%) and qwen alias (50%).
    write_panel_config(
        {
            "reservations": {
                "Gemini Models": {"builds_pct": 90.0, "briefs_pct": 0.0, "qa_pct": 0.0},
                "Claude and GPT models": {"builds_pct": 90.0, "briefs_pct": 0.0, "qa_pct": 0.0},
                "codex": {"builds_pct": 60.0, "briefs_pct": 10.0, "qa_pct": 5.0},
                "qwen": {"builds_pct": 50.0, "briefs_pct": 0.0, "qa_pct": 0.0},
            },
            "seats": {
                "gemini-3.8-flash": {"mode": "ask", "reserve_pct": 0.0},
                "claude-opus-5-5": {"mode": "auto", "reserve_pct": 0.0},
                "gpt-6-luna": {"mode": "manual", "reserve_pct": 0.0},
                "qwen3.8-max": {"mode": "manual", "reserve_pct": 0.0},
            },
        }
    )
    gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])

    gemini_dec = gate.check_batch("gemini-3.8-flash", trigger="approved")
    assert gemini_dec.bucket_reserved_pct == pytest.approx(90.0)
    assert gemini_dec.available_pct == pytest.approx(0.0)
    assert gemini_dec.allowed is False
    assert gemini_dec.reason == "quota_reserved"

    claude_dec = gate.check_batch("claude-opus-5-5", trigger="schedule")
    assert claude_dec.bucket_reserved_pct == pytest.approx(90.0)
    assert claude_dec.available_pct == pytest.approx(0.0)
    assert claude_dec.allowed is False
    assert claude_dec.reason == "quota_reserved"

    codex_dec = gate.check_batch("gpt-6-luna", trigger="manual")
    assert codex_dec.bucket_reserved_pct == pytest.approx(75.0)
    assert codex_dec.available_pct == pytest.approx(10.0)
    assert codex_dec.allowed is True

    qwen_dec = gate.check_batch("qwen3.8-max", trigger="manual")
    assert qwen_dec.bucket_reserved_pct == pytest.approx(50.0)
    assert qwen_dec.available_pct == pytest.approx(35.0)
    assert qwen_dec.allowed is True


def test_pre_batch_enforcement_with_complete_batched_stops_mid_run_on_build_lane_or_cap(
    data_root: Path,
    tmp_path: Path,
    write_snapshot: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_snapshot(claude_gpt_pct_used=0.0)
    agy_lock = tmp_path / "agy-active.lock"
    write_panel_config(
        {
            "build_lanes": {"lock_paths": {"agy": [str(agy_lock)]}},
            "seats": {
                "claude-sonnet-5-5": {
                    "provider": "agy",
                    "model": "claude-sonnet-5-5",
                    "mode": "auto",
                    "weekly_cap": 500,
                    "reserve_pct": 0.0,
                }
            },
        }
    )

    docs = [Document(id=f"doc-{i}", text=f"News item {i}") for i in range(20)]

    # Scenario 1: Build lane lock appears after batch 1 completes -> batch 2 is blocked before call!
    def _activate_build_lane_after_batch_1(batch_num: int) -> None:
        if batch_num == 1:
            agy_lock.write_text("active build lane", encoding="utf-8")

    provider1 = FakeBatchProvider(on_batch=_activate_build_lane_after_batch_1)
    gate1 = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])
    gated1 = QuotaGatedLLM(provider1, gate1, "claude-sonnet-5-5", trigger="schedule")

    with pytest.raises(AnnotationQuotaBlocked, match="build_lane_active"):
        complete_batched(gated1, "annotation", "Annotate documents.", ITEM_SCHEMA, docs)

    # Batch 1 ran (10 docs), Batch 2 was prevented from calling the provider
    assert len(provider1.calls) == 1
    assert len(provider1.calls[0]) == 10
    assert gate1.weekly_used("claude-sonnet-5-5") == 10
    agy_lock.unlink()

    # Scenario 2 uses independent persistent state, with a weekly cap of 10.
    scenario_root = data_root / "independent-cap-scenario"
    scenario_root.mkdir()
    monkeypatch.setenv("MI_DATA_ROOT", str(scenario_root))
    write_panel_config(
        {
            "seats": {
                "claude-sonnet-5-5": {
                    "provider": "agy",
                    "model": "claude-sonnet-5-5",
                    "mode": "auto",
                    "weekly_cap": 10,
                    "reserve_pct": 0.0,
                }
            }
        }
    )
    provider2 = FakeBatchProvider()
    gate2 = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])
    gated2 = QuotaGatedLLM(provider2, gate2, "claude-sonnet-5-5", trigger="schedule")

    with pytest.raises(AnnotationQuotaBlocked, match="weekly_cap_exhausted"):
        complete_batched(gated2, "annotation", "Annotate documents.", ITEM_SCHEMA, docs)

    assert len(provider2.calls) == 1
    assert gate2.weekly_used("claude-sonnet-5-5") == 10


def test_router_fallback_cannot_bypass_provider_and_seat_enforcement(
    data_root: Path,
    tmp_path: Path,
    write_snapshot: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Router fallback must not route an allowed agy seat through a blocked or mismatched provider."""
    # Allowed agy seat has 0% used, while Codex has 100% quota usage and an active build lock.
    write_snapshot(claude_gpt_pct_used=0.0, codex_pct_used=100.0)
    codex_lock = tmp_path / "codex-active.lock"
    codex_lock.write_text("codex build active", encoding="utf-8")
    write_panel_config(
        {
            "build_lanes": {"lock_paths": {"codex": [str(codex_lock)]}},
            "seats": {
                "claude-sonnet-5-5": {
                    "provider": "agy",
                    "model": "claude-sonnet-5-5",
                    "mode": "auto",
                    "weekly_cap": 500,
                    "reserve_pct": 0.0,
                }
            },
        }
    )

    agy_calls: list[str] = []
    codex_calls: list[str] = []

    class _FailingAgyProvider(Provider):
        name = "agy"

        def check_configured(self) -> None:
            pass

        def _call(self, prompt_text: str, json_schema: Mapping[str, Any]) -> RawResponse:
            agy_calls.append(prompt_text)
            raise QuotaExceeded("agy rate limit reached")

    class _FakeCodexProvider(Provider):
        name = "codex"

        def check_configured(self) -> None:
            pass

        def _call(self, prompt_text: str, json_schema: Mapping[str, Any]) -> RawResponse:
            codex_calls.append(prompt_text)
            return RawResponse(
                text=json.dumps({"results": [{"doc_id": "doc-0", "result": {"ok": True}}]})
            )

    monkeypatch.setitem(REGISTRY, "agy", _FailingAgyProvider)
    monkeypatch.setitem(REGISTRY, "codex", _FakeCodexProvider)

    routing = Routing.from_mapping(
        {
            "tasks": {
                "annotation": [
                    ["agy", "claude-sonnet-5-5", "cli"],
                    ["codex", "gpt-6-luna", "cli"],
                ]
            }
        }
    )
    router = Router(routing)
    gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])
    gated = QuotaGatedLLM(router, gate, "claude-sonnet-5-5", trigger="schedule")

    # 1. Direct complete() must block fallback to Codex before _FakeCodexProvider is ever called.
    with pytest.raises(AnnotationQuotaBlocked) as exc_info:
        gated.complete(
            "annotation",
            "Annotate documents.",
            ITEM_SCHEMA,
            [Document(id="doc-0", text="News 0")],
        )
    assert isinstance(exc_info.value, AllProvidersFailed)
    assert "build_lane_active" in str(exc_info.value)
    assert "quota_exhausted" in str(exc_info.value)
    assert "seat_provider_mismatch" in str(exc_info.value)
    assert exc_info.value.decision is not None
    assert exc_info.value.decision.provider == "codex"
    assert exc_info.value.decision.build_lane_active is True
    assert codex_calls == []
    # The failed agy attempt may have spent quota; blocked Codex spends nothing.
    assert gate.weekly_used("claude-sonnet-5-5") == 1

    # 2. preflight() must also block the fallback route without probing Codex.
    with pytest.raises(AnnotationQuotaBlocked) as pre_exc:
        gated.preflight("annotation")
    assert isinstance(pre_exc.value, AllProvidersFailed)
    assert codex_calls == []
    assert gate.weekly_used("claude-sonnet-5-5") == 1

    # 3. Even if Codex has spare quota, no lock, and mode=auto, a QuotaGatedLLM for
    #    claude-sonnet-5-5 is constrained to its configured seat's provider/model.
    codex_lock.unlink()
    write_snapshot(claude_gpt_pct_used=0.0, codex_pct_used=10.0)
    write_panel_config(
        {
            "seats": {
                "claude-sonnet-5-5": {
                    "provider": "agy",
                    "model": "claude-sonnet-5-5",
                    "mode": "auto",
                },
                "gpt-6-luna": {
                    "provider": "codex",
                    "model": "gpt-6-luna",
                    "mode": "auto",
                },
            }
        }
    )
    with pytest.raises(AnnotationQuotaBlocked, match="seat_provider_mismatch"):
        gated.complete(
            "annotation",
            "Annotate documents.",
            ITEM_SCHEMA,
            [Document(id="doc-0", text="News 0")],
        )
    assert codex_calls == []
    assert gate.weekly_used("claude-sonnet-5-5") == 2


def test_panel_config_rejects_and_clamps_snapshot_age_above_30_minutes(
    data_root: Path,
    write_snapshot: Callable[..., Path],
) -> None:
    """max_snapshot_age_minutes > 30 is rejected in config and clamped during evaluation."""
    with pytest.raises(PanelConfigError, match="max_snapshot_age_minutes"):
        PanelConfig(max_snapshot_age_minutes=120.0)

    with pytest.raises(PanelConfigError, match="max_snapshot_age_minutes"):
        PanelConfig.from_mapping({"max_snapshot_age_minutes": 120})

    with pytest.raises(PanelConfigError, match="max_snapshot_age_minutes"):
        write_panel_config(
            {
                "max_snapshot_age_minutes": 120,
                "seats": {"claude-sonnet-5-5": {"mode": "auto"}},
            }
        )

    # Even if PanelConfig validation is bypassed via object.__setattr__, a 60-minute-old
    # snapshot must still fail closed with reason="stale_snapshot".
    write_snapshot(as_of="2026-11-11T21:00:00Z")  # 60 minutes before FIXED_NOW (22:00:00Z)
    write_panel_config({"seats": {"claude-sonnet-5-5": {"mode": "auto"}}})
    gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])
    panel = gate.config_loader.load()
    object.__setattr__(panel, "max_snapshot_age_minutes", 120.0)

    decision = gate.check_batch("claude-sonnet-5-5", trigger="schedule")
    assert decision.allowed is False
    assert decision.reason == "stale_snapshot"


def test_panel_config_rejects_allow_during_build_and_enforces_active_build_lane(
    data_root: Path,
    tmp_path: Path,
    write_snapshot: Callable[..., Path],
) -> None:
    """`build_lanes.allow_during_build` is rejected and cannot bypass active build-lane checks."""
    write_snapshot(claude_gpt_pct_used=0.0)
    agy_lock = tmp_path / "agy-active.lock"
    agy_lock.write_text("active build lane", encoding="utf-8")

    with pytest.raises(PanelConfigError, match="allow_during_build"):
        PanelConfig.from_mapping(
            {
                "build_lanes": {
                    "lock_paths": {"agy": [str(agy_lock)]},
                    "allow_during_build": True,
                },
                "seats": {"claude-sonnet-5-5": {"mode": "auto"}},
            }
        )

    with pytest.raises(PanelConfigError, match="allow_during_build"):
        write_panel_config(
            {
                "build_lanes": {
                    "lock_paths": {"agy": [str(agy_lock)]},
                    "allow_during_build": True,
                },
                "seats": {"claude-sonnet-5-5": {"mode": "auto"}},
            }
        )

    write_panel_config(
        {
            "build_lanes": {"lock_paths": {"agy": [str(agy_lock)]}},
            "seats": {
                "claude-sonnet-5-5": {
                    "provider": "agy",
                    "model": "claude-sonnet-5-5",
                    "mode": "auto",
                    "weekly_cap": 500,
                    "reserve_pct": 0.0,
                }
            },
        }
    )
    gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])
    panel = gate.config_loader.load()
    object.__setattr__(panel.build_lanes, "allow_during_build", True)

    decision = gate.check_batch("claude-sonnet-5-5", trigger="schedule")
    assert decision.allowed is False
    assert decision.build_lane_active is True
    assert decision.reason == "build_lane_active"

    provider = FakeBatchProvider()
    gated = QuotaGatedLLM(provider, gate, "claude-sonnet-5-5", trigger="schedule")
    with pytest.raises(AnnotationQuotaBlocked, match="build_lane_active"):
        gated.complete(
            "annotation",
            "Annotate documents.",
            ITEM_SCHEMA,
            [Document(id="doc-0", text="News 0")],
        )
    assert provider.calls == []


def test_gate_and_quota_gated_llm_reject_batch_larger_than_suggested_or_max_batch_docs(
    data_root: Path,
    write_snapshot: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gate and QuotaGatedLLM enforce computed `suggested_docs` and `max_batch_docs` before calling provider."""
    # 1. Seat has weekly_cap=100, reserve_pct=0, batch_size=15, and 5% available quota -> suggested_docs=5.
    write_snapshot(claude_gpt_pct_used=95.0)
    write_panel_config(
        {
            "seats": {
                "claude-sonnet-5-5": {
                    "provider": "agy",
                    "model": "claude-sonnet-5-5",
                    "mode": "auto",
                    "weekly_cap": 100,
                    "reserve_pct": 0.0,
                    "batch_size": 15,
                }
            }
        }
    )
    gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])

    dec_ok = gate.check_batch("claude-sonnet-5-5", trigger="schedule", batch_docs=5)
    assert dec_ok.allowed is True
    assert dec_ok.suggested_docs == 5
    assert dec_ok.max_batch_docs == 5

    dec_6 = gate.check_batch("claude-sonnet-5-5", trigger="schedule", batch_docs=6)
    assert dec_6.allowed is False
    assert dec_6.reason == "quota_exhausted"
    assert dec_6.suggested_docs == 5
    assert dec_6.max_batch_docs == 5

    dec_15 = gate.check_batch("claude-sonnet-5-5", trigger="schedule", batch_docs=15)
    assert dec_15.allowed is False
    assert dec_15.reason == "quota_exhausted"
    assert dec_15.suggested_docs == 5
    assert dec_15.max_batch_docs == 5

    docs_15 = [Document(id=f"doc-{i}", text=f"News item {i}") for i in range(15)]
    provider = FakeBatchProvider()
    gated = QuotaGatedLLM(provider, gate, "claude-sonnet-5-5", trigger="schedule")

    with pytest.raises(AnnotationQuotaBlocked, match="quota_exhausted"):
        gated.complete("annotation", "Annotate documents.", ITEM_SCHEMA, docs_15)
    assert provider.calls == []
    assert gate.weekly_used("claude-sonnet-5-5") == 0

    with pytest.raises(AnnotationQuotaBlocked, match="quota_exhausted"):
        complete_batched(gated, "annotation", "Annotate documents.", ITEM_SCHEMA, docs_15)
    assert provider.calls == []
    assert gate.weekly_used("claude-sonnet-5-5") == 0

    # A 5-document batch within the computed allowance succeeds.
    docs_5 = docs_15[:5]
    out_5 = complete_batched(gated, "annotation", "Annotate documents.", ITEM_SCHEMA, docs_5)
    assert len(out_5) == 5
    assert len(provider.calls) == 1
    assert gate.weekly_used("claude-sonnet-5-5") == 5

    # 2. Seat has ample quota (suggested_docs=500) and batch_size=10 -> max_batch_docs=10;
    #    a 15-document batch is rejected before calling the provider.
    # This batch-size scenario has independent persistent quota state.
    scenario_root = data_root / "independent-batch-size-scenario"
    scenario_root.mkdir()
    monkeypatch.setenv("MI_DATA_ROOT", str(scenario_root))
    write_snapshot(claude_gpt_pct_used=0.0)
    write_panel_config(
        {
            "seats": {
                "claude-sonnet-5-5": {
                    "provider": "agy",
                    "model": "claude-sonnet-5-5",
                    "mode": "auto",
                    "weekly_cap": 500,
                    "reserve_pct": 0.0,
                    "batch_size": 10,
                }
            }
        }
    )
    gate_batch_cap = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])
    dec_batch_over = gate_batch_cap.check_batch(
        "claude-sonnet-5-5", trigger="schedule", batch_docs=15
    )
    assert dec_batch_over.allowed is False
    assert dec_batch_over.reason == "batch_size_exceeded"
    assert dec_batch_over.suggested_docs == 500
    assert dec_batch_over.max_batch_docs == 10

    provider_batch_cap = FakeBatchProvider()
    gated_batch_cap = QuotaGatedLLM(
        provider_batch_cap, gate_batch_cap, "claude-sonnet-5-5", trigger="schedule"
    )
    with pytest.raises(AnnotationQuotaBlocked, match="batch_size_exceeded"):
        gated_batch_cap.complete("annotation", "Annotate documents.", ITEM_SCHEMA, docs_15)
    assert provider_batch_cap.calls == []
    assert gate_batch_cap.weekly_used("claude-sonnet-5-5") == 0


def test_gate_rejects_missing_applicable_build_lane_detection(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    write_snapshot()
    write_panel_config(
        {
            "build_lanes": {"use_default_process_patterns": False},
            "seats": {"claude-sonnet-5-5": {"mode": "auto"}},
        }
    )
    gate = AnnotationQuotaGate(
        now_fn=lambda: FIXED_NOW,
        ps_fn=lambda: ["123 /bin/bash seat.sh gemini-4-argon"],
    )
    provider = FakeBatchProvider()
    gated = QuotaGatedLLM(provider, gate, "claude-sonnet-5-5")
    with pytest.raises(AnnotationQuotaBlocked, match="build_lane_active") as exc:
        gated.complete("annotation", "Annotate.", ITEM_SCHEMA, [Document(id="d", text="News")])
    assert provider.calls == []
    assert gate.weekly_used("claude-sonnet-5-5") == 0
    assert exc.value.decision.build_lane_reason == "missing_build_lane_detection"


@pytest.mark.parametrize("path", ["direct", "direct_preflight", "router", "router_preflight"])
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("stale_snapshot", "stale_snapshot"),
        ("kill_switch", "kill_switch"),
        ("build_lane", "build_lane_active"),
        ("seat_mode", "seat_mode_off"),
        ("weekly_cap", "weekly_cap_exhausted"),
    ],
)
def test_completed_provider_results_are_returned_and_counted_before_next_policy_check(
    path: str,
    change: str,
    reason: str,
    data_root: Path,
    tmp_path: Path,
    write_snapshot: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exercise Provider.complete itself; no FakeBatchProvider exemption can hide the bug.
    write_snapshot(as_of="2026-11-11T21:30:01Z")
    lock = tmp_path / "agy.lock"
    panel: dict[str, Any] = {
        "build_lanes": {"lock_paths": {"agy": [str(lock)]}},
        "seats": {"claude-sonnet-5-5": {"mode": "auto", "weekly_cap": 500}},
    }
    write_panel_config(panel)
    moment = FIXED_NOW
    calls: list[str] = []

    class CompletingProvider(Provider):
        name = "agy"

        def check_configured(self) -> None:
            pass

        def probe(self) -> str:
            return "OK"

        def _call(self, prompt_text: str, json_schema: Mapping[str, Any]) -> RawResponse:
            nonlocal moment
            calls.append(prompt_text)
            if change == "stale_snapshot":
                moment += timedelta(seconds=2)
            elif change == "kill_switch":
                engage_kill_switch(reason="during provider call")
            elif change == "build_lane":
                lock.touch()
            else:
                panel["seats"]["claude-sonnet-5-5"].update(
                    {"mode": "off"} if change == "seat_mode" else {"weekly_cap": 5}
                )
                write_panel_config(panel)
            return RawResponse(text='{"ok": true}')

    monkeypatch.setitem(REGISTRY, "agy", CompletingProvider)
    inner = (
        Router(
            Routing.from_mapping({"tasks": {"annotation": [["agy", "claude-sonnet-5-5", "cli"]]}})
        )
        if path.startswith("router")
        else CompletingProvider("claude-sonnet-5-5")
    )
    gate = AnnotationQuotaGate(now_fn=lambda: moment, ps_fn=lambda: [])
    gated = QuotaGatedLLM(inner, gate, "claude-sonnet-5-5")
    if path.endswith("preflight"):
        gated = gated.preflight("annotation")
    docs = [Document(id=f"doc-{i}", text=f"News {i}") for i in range(5)]

    result = gated.complete("annotation", "Annotate.", ITEM_SCHEMA, docs)
    assert result.data == {"ok": True}
    assert result.provenance.provider == "agy"
    assert result.provenance.model == "claude-sonnet-5-5"
    assert gate.weekly_used("claude-sonnet-5-5") == 5

    with pytest.raises(AnnotationQuotaBlocked, match=reason):
        gated.complete("annotation", "Annotate.", ITEM_SCHEMA, docs)
    assert len(calls) == 1
    assert gate.weekly_used("claude-sonnet-5-5") == 5


@pytest.mark.parametrize("preflight", [False, True])
def test_unidentified_provider_is_rejected_before_spending_work(
    preflight: bool, data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    write_snapshot()
    write_panel_config({"seats": {"claude-sonnet-5-5": {"mode": "auto"}}})

    class UnidentifiedProvider(FakeBatchProvider):
        provider = None
        model = None

    provider = UnidentifiedProvider()
    gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])
    gated = QuotaGatedLLM(provider, gate, "claude-sonnet-5-5")
    with pytest.raises(ValueError, match="must expose provider and model"):
        if preflight:
            gated.preflight("annotation")
        else:
            gated.complete("annotation", "Annotate.", ITEM_SCHEMA, [Document(id="d", text="News")])
    assert provider.calls == []
    assert provider.preflights == 0
    assert gate.weekly_used("claude-sonnet-5-5") == 0


def test_unknown_seat_returns_mode_off(data_root: Path) -> None:
    decision = AnnotationQuotaGate(ps_fn=lambda: []).check_batch("unknown-seat")
    assert decision.allowed is False
    assert decision.reason == "seat_mode_off"


def test_packaged_router_preflight_rejects_unprobed_api_fallback(
    data_root: Path, write_snapshot: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    write_snapshot()
    write_panel_config({"seats": {"gemini-3.1-pro": {"provider": "agy", "mode": "auto"}}})
    probed: list[str] = []

    def probe(provider: Provider) -> str:
        probed.append(provider.name)
        return "OK"

    monkeypatch.setattr(Provider, "probe", probe)
    gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])
    selected = QuotaGatedLLM(Router(), gate, "gemini-3.1-pro").preflight("annotation")
    assert [entry.provider for entry in selected.inner.routing.route("annotation")] == ["agy"]
    assert probed == ["agy"]
    failures = selected.inner._preflight_failures
    # Q9b: the packaged default route ends with the paid DeepSeek API seat
    assert any("deepseek" in label and "QUOTA:" in reason for label, reason in failures)


@pytest.mark.parametrize("statuses", [("NOT_CONFIGURED", "AUTH_EXPIRED"), ("QUOTA", "ERROR")])
def test_router_preflight_reports_all_rejected_routes_without_spending_work(
    data_root: Path,
    write_snapshot: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
    statuses: tuple[str, str],
) -> None:
    from mi.llm.providers.agy import AgyCLI

    write_snapshot()
    write_panel_config({"seats": {"claude-sonnet-5-5": {"mode": "auto"}}})
    # Separate backends ensure both routes are probed, with all provider calls mocked.
    entries = tuple(
        RouteEntry("agy", "claude-sonnet-5-5", "cli", {"executable": executable})
        for executable in ("primary-agy", "fallback-agy")
    )
    outcomes = dict(zip((entry.options["executable"] for entry in entries), statuses, strict=True))
    probes = []

    def probe(provider: AgyCLI) -> str:
        probes.append(provider.exe)
        return outcomes[provider.exe]

    monkeypatch.setattr(AgyCLI, "probe", probe)
    gate = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])
    gated = QuotaGatedLLM(Router(Routing({"annotation": entries})), gate, "claude-sonnet-5-5")
    with pytest.raises(AnnotationPreflightFailed) as exc:
        gated.preflight("annotation")
    assert exc.value.task == "annotation"
    assert exc.value.failures == [
        (entry.label, f"{status}: preflight")
        for entry, status in zip(entries, statuses, strict=True)
    ]
    assert probes == ["primary-agy", "fallback-agy"]
    assert gate.weekly_used("claude-sonnet-5-5") == 0
