"""Cumulative snapshot allowances and durable shared-pool reservations."""

from __future__ import annotations

import json
import multiprocessing
import os
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from mi.annotation import (
    AnnotationQuotaBlocked,
    AnnotationQuotaGate,
    QuotaGatedLLM,
    write_panel_config,
)
from mi.annotation.accounting import STATE_FILE
from mi.llm.batching import complete_batched
from mi.llm.providers import REGISTRY, Provider
from mi.llm.router import Router, Routing
from mi.llm.types import (
    AllProvidersFailed,
    Document,
    LLMTimeout,
    NotConfigured,
    ProviderError,
    ProviderUnavailable,
)
from tests.annotation.conftest import FIXED_NOW
from tests.annotation.test_panel_and_gate import ITEM_SCHEMA, FakeBatchProvider

SEAT = "gemini-3.8-flash"
OTHER = "gemini-4-argon"


def configure(*, cap: int = 100, other_cap: int = 100) -> None:
    write_panel_config(
        {
            "seats": {
                SEAT: {"mode": "auto", "weekly_cap": cap, "batch_size": 10, "reserve_pct": 0},
                OTHER: {
                    "provider": "google",
                    "mode": "auto",
                    "weekly_cap": other_cap,
                    "batch_size": 10,
                    "reserve_pct": 0,
                },
                "claude-sonnet-5-5": {"mode": "auto", "reserve_pct": 0},
            }
        }
    )


def gate() -> AnnotationQuotaGate:
    return AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [])


def docs(count: int) -> list[Document]:
    return [Document(id=f"d-{i}", text="News") for i in range(count)]


def wrapper(
    provider: FakeBatchProvider,
    quota_gate: AnnotationQuotaGate,
    seat: str,
    *,
    router: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> QuotaGatedLLM:
    provider.model = seat
    if router:

        class FakeAgy(Provider):
            name = "agy"

            def check_configured(self) -> None:
                pass

            def _call(self, *args: Any, **kwargs: Any) -> Any:
                raise AssertionError("complete override should handle the call")

            def probe(self) -> str:
                return "OK"

            def complete(self, *args: Any, **kwargs: Any) -> Any:
                return provider.complete(*args, **kwargs)

        monkeypatch.setitem(REGISTRY, "agy", FakeAgy)
        inner = Router(Routing.from_mapping({"tasks": {"annotation": [["agy", seat, "cli"]]}}))
    else:
        inner = provider
    return QuotaGatedLLM(inner, quota_gate, seat)


@pytest.mark.parametrize("path", ["direct", "direct_preflight", "router", "router_preflight"])
def test_unchanged_snapshot_stops_hundred_doc_run_at_ten(
    data_root: Path,
    write_snapshot: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    snapshot = write_snapshot(gemini_pct_used=60)
    before = snapshot.read_bytes()
    configure()
    provider = FakeBatchProvider()
    quota_gate = gate()
    llm = wrapper(
        provider, quota_gate, SEAT, router=path.startswith("router"), monkeypatch=monkeypatch
    )
    if path.endswith("preflight"):
        llm = llm.preflight("annotation")
    with pytest.raises(AnnotationQuotaBlocked, match="quota_exhausted"):
        complete_batched(
            llm, "annotation", "Annotate", ITEM_SCHEMA, docs(100), min_size=5, max_size=10
        )
    assert len(provider.calls) == 1
    assert len(provider.calls[0]) == 10
    assert quota_gate.weekly_used(SEAT) == 10
    assert gate().weekly_used(SEAT) == 10
    decision = gate().check_batch(SEAT, weekly_used_docs=0)
    assert decision.allowed is False
    assert decision.available_pct == 0
    assert decision.suggested_docs == 0
    assert snapshot.read_bytes() == before
    assert (data_root / STATE_FILE).is_file()


def test_seats_share_fractional_bucket_usage_with_different_caps(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    write_snapshot(gemini_pct_used=60)
    configure(other_cap=200)
    first = FakeBatchProvider()
    first.model = SEAT
    QuotaGatedLLM(first, gate(), SEAT).complete("annotation", "Annotate", ITEM_SCHEMA, docs(5))
    # Five docs at cap 100 spend 5% of the pool. A cap-200 seat has ten docs left.
    second_gate = gate()
    decision = second_gate.check_batch(OTHER, batch_docs=10)
    assert decision.allowed is True
    assert decision.available_pct == 5
    assert decision.suggested_docs == 10
    # A cap edit must not revalue an already-spent fraction.
    configure(cap=1000, other_cap=200)
    assert gate().check_batch(SEAT).suggested_docs == 50
    second = FakeBatchProvider()
    second.model = OTHER
    QuotaGatedLLM(second, second_gate, OTHER).complete(
        "annotation", "Annotate", ITEM_SCHEMA, docs(10)
    )
    for seat in (SEAT, OTHER):
        assert gate().check_batch(seat).allowed is False
        assert gate().check_batch(seat).available_pct == 0
    assert gate().weekly_used(SEAT) == 5
    assert gate().weekly_used(OTHER) == 10
    assert gate().check_batch("claude-sonnet-5-5").allowed is True


def test_custom_bucket_case_aliases_share_the_same_allowance(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    snapshot = write_snapshot(gemini_pct_used=60)
    payload = json.loads(snapshot.read_text())
    for bucket in payload["google"]["buckets"]:
        if bucket["group"] == "Gemini Models":
            bucket["group"] = "Custom Shared Bucket"
    snapshot.write_text(json.dumps(payload))
    write_panel_config(
        {
            "seats": {
                SEAT: {
                    "mode": "auto",
                    "bucket": "Custom Shared Bucket",
                    "weekly_cap": 100,
                    "reserve_pct": 0,
                },
                OTHER: {
                    "mode": "auto",
                    "bucket": "CUSTOM SHARED BUCKET",
                    "weekly_cap": 100,
                    "reserve_pct": 0,
                },
            }
        }
    )
    assert gate().check_batch(SEAT).suggested_docs == 10
    assert gate().check_batch(OTHER).suggested_docs == 10
    provider = FakeBatchProvider()
    provider.model = SEAT
    QuotaGatedLLM(provider, gate(), SEAT).complete("annotation", "Annotate", ITEM_SCHEMA, docs(10))
    assert gate().check_batch(OTHER).allowed is False
    assert gate().check_batch(OTHER).suggested_docs == 0


@pytest.mark.parametrize("documents", [None, []])
@pytest.mark.parametrize("router", [False, True])
def test_empty_document_calls_are_charged_one_unit(
    data_root: Path,
    write_snapshot: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
    documents: Any,
    router: bool,
) -> None:
    write_snapshot(gemini_pct_used=60)
    configure()
    provider = FakeBatchProvider()
    quota_gate = gate()
    llm = wrapper(provider, quota_gate, SEAT, router=router, monkeypatch=monkeypatch)
    for _ in range(10):
        llm.complete("annotation", "Annotate", ITEM_SCHEMA, documents)
    with pytest.raises(AnnotationQuotaBlocked, match="quota_exhausted"):
        llm.complete("annotation", "Annotate", ITEM_SCHEMA, documents)
    assert len(provider.calls) == 10
    assert gate().weekly_used(SEAT) == 10


def test_fractions_do_not_round_up_into_reserved_quota(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    write_snapshot(gemini_pct_used=69.6)
    configure()
    assert gate().check_batch(SEAT).suggested_docs == 0
    # Exact thirds must permit precisely three documents, without floating-point drift.
    write_snapshot(gemini_pct_used=0)
    configure(cap=3)
    write_panel_config(
        {
            "reservations": {"gemini": {"builds_pct": 0, "briefs_pct": 0, "qa_pct": 0}},
            "seats": {SEAT: {"mode": "auto", "weekly_cap": 3, "reserve_pct": 0}},
        }
    )
    provider = FakeBatchProvider()
    provider.model = SEAT
    llm = QuotaGatedLLM(provider, gate(), SEAT)
    for remaining in (3, 2, 1):
        assert gate().check_batch(SEAT).suggested_docs == remaining
        llm.complete("annotation", "Annotate", ITEM_SCHEMA, docs(1))
    assert gate().check_batch(SEAT).allowed is False
    assert len(provider.calls) == 3


def test_snapshot_refresh_retains_weekly_usage_and_old_snapshot_cannot_be_replayed(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    old = write_snapshot(gemini_pct_used=60).read_bytes()
    configure()
    provider = FakeBatchProvider()
    provider.model = SEAT
    quota_gate = gate()
    QuotaGatedLLM(provider, quota_gate, SEAT).complete(
        "annotation", "Annotate", ITEM_SCHEMA, docs(10)
    )
    moment = FIXED_NOW + timedelta(minutes=2)
    snapshot = write_snapshot(as_of=(moment - timedelta(minutes=1)).isoformat(), gemini_pct_used=60)
    fresh = AnnotationQuotaGate(now_fn=lambda: moment, ps_fn=lambda: [])
    assert fresh.check_batch(SEAT).suggested_docs == 10
    assert fresh.check_batch(SEAT).weekly_used == 10
    snapshot.write_bytes(old)
    assert fresh.check_batch(SEAT).suggested_docs == 0
    # A provider reset starts the next weekly window, independently of as_of refreshes.
    moment += timedelta(days=7)
    reset = (moment + timedelta(days=1)).isoformat()
    write_snapshot(as_of=moment.isoformat(), gemini_pct_used=60, gemini_resets_at=reset)
    assert fresh.check_batch(SEAT).weekly_used == 0
    assert fresh.check_batch(SEAT).suggested_docs == 10


def test_refresh_during_call_keeps_original_charge_until_snapshot_covers_completion(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    write_snapshot(gemini_pct_used=60)
    configure()
    moment = FIXED_NOW

    def refresh(_: int) -> None:
        nonlocal moment
        moment += timedelta(minutes=1)
        write_snapshot(as_of=moment.isoformat(), gemini_pct_used=60)
        assert quota_gate.check_batch(SEAT).allowed is False  # pending original reservation

    provider = FakeBatchProvider(on_batch=refresh)
    provider.model = SEAT
    quota_gate = AnnotationQuotaGate(now_fn=lambda: moment, ps_fn=lambda: [])
    QuotaGatedLLM(provider, quota_gate, SEAT).complete(
        "annotation", "Annotate", ITEM_SCHEMA, docs(10)
    )
    assert quota_gate.check_batch(SEAT).allowed is False
    moment += timedelta(minutes=1)
    write_snapshot(as_of=moment.isoformat(), gemini_pct_used=60)
    assert quota_gate.check_batch(SEAT).suggested_docs == 10
    assert quota_gate.weekly_used(SEAT) == 10


def test_imported_weekly_usage_is_persisted_without_spending_current_snapshot_twice(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    write_snapshot(gemini_pct_used=60)
    configure()
    seeded = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [], weekly_used={SEAT: 95})
    assert seeded.check_batch(SEAT).suggested_docs == 5
    assert gate().check_batch(SEAT).weekly_used == 95
    assert gate().check_batch(SEAT).suggested_docs == 5


@pytest.mark.parametrize(
    "failure", [ProviderUnavailable, LLMTimeout, ProviderError, NotConfigured, SystemExit]
)
@pytest.mark.parametrize("router", [False, True])
def test_reservation_failure_and_worker_death_policy(
    data_root: Path,
    write_snapshot: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
    failure: type[BaseException],
    router: bool,
) -> None:
    snapshot = write_snapshot(gemini_pct_used=60)
    configure()

    def fail(_: int) -> None:
        raise failure("failed after submission")

    provider = FakeBatchProvider(on_batch=fail)
    llm = wrapper(provider, gate(), SEAT, router=router, monkeypatch=monkeypatch)
    expected = (
        AllProvidersFailed
        if router and failure in (ProviderUnavailable, NotConfigured)
        else failure
    )
    with pytest.raises(expected):
        llm.complete("annotation", "Annotate", ITEM_SCHEMA, docs(10))
    assert gate().weekly_used(SEAT) == 10
    assert gate().check_batch(SEAT).allowed is False
    with pytest.raises(AnnotationQuotaBlocked):
        llm.complete("annotation", "Annotate", ITEM_SCHEMA, docs(10))
    assert len(provider.calls) == 1
    # The outcome is uncertain: even a newer snapshot must not release the pending charge.
    payload = json.loads(snapshot.read_text())
    payload["google"]["as_of"] = FIXED_NOW.isoformat()
    snapshot.write_text(json.dumps(payload))
    assert gate().check_batch(SEAT).allowed is False
    ledger = json.loads((data_root / STATE_FILE).read_text())
    assert all(c["completed_at"] is None for c in ledger["charges"].values())


@pytest.mark.parametrize("router", [False, True])
def test_known_configuration_failure_before_submission_does_not_charge(
    data_root: Path,
    write_snapshot: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
    router: bool,
) -> None:
    write_snapshot(gemini_pct_used=60)
    configure()

    class Unconfigured(Provider):
        name = "agy"

        def check_configured(self) -> None:
            raise NotConfigured("no executable")

        def _call(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("must not submit")

    monkeypatch.setitem(REGISTRY, "agy", Unconfigured)
    inner = (
        Router(Routing.from_mapping({"tasks": {"annotation": [["agy", SEAT, "cli"]]}}))
        if router
        else Unconfigured(SEAT)
    )
    with pytest.raises(AllProvidersFailed if router else NotConfigured):
        QuotaGatedLLM(inner, gate(), SEAT).complete("annotation", "Annotate", ITEM_SCHEMA, docs(10))
    assert gate().weekly_used(SEAT) == 0
    assert gate().check_batch(SEAT, batch_docs=10).allowed is True


def test_router_fallback_attempts_cannot_reuse_failed_calls_allowance(
    data_root: Path, write_snapshot: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    write_snapshot(gemini_pct_used=60)
    configure()
    calls = []

    class FailingAgy(Provider):
        name = "agy"

        def check_configured(self) -> None:
            pass

        def _call(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("complete override should handle the call")

        def complete(self, *args: Any, **kwargs: Any) -> Any:
            calls.append(self.model)
            raise ProviderUnavailable("request accepted but response lost")

    monkeypatch.setitem(REGISTRY, "agy", FailingAgy)
    inner = Router(Routing.from_mapping({"tasks": {"annotation": [["agy", SEAT, "cli"]] * 3}}))
    with pytest.raises(AnnotationQuotaBlocked, match="quota_exhausted"):
        QuotaGatedLLM(inner, gate(), SEAT).complete("annotation", "Annotate", ITEM_SCHEMA, docs(5))
    assert calls == [SEAT, SEAT]
    assert gate().weekly_used(SEAT) == 10
    assert gate().check_batch(SEAT).available_pct == 0


@pytest.mark.parametrize(
    ("source", "alias", "seat", "provider_name"),
    [
        ("google", "agy", SEAT, "agy"),
        ("google", "GoOgLe", SEAT, "agy"),
        ("google", "AGY", SEAT, "agy"),
        ("baba", "qwen", "qwen3.8-max", "baba"),
        ("baba", "BaBa", "qwen3.8-max", "baba"),
        ("baba", "QWEN", "qwen3.8-max", "baba"),
        ("codex", "CODEX", "gpt-6-sol", "codex"),
    ],
)
def test_snapshot_provider_aliases_preserve_seed_and_completed_charges(
    data_root: Path,
    write_snapshot: Callable[..., Path],
    source: str,
    alias: str,
    seat: str,
    provider_name: str,
) -> None:
    snapshot = write_snapshot()
    payload = json.loads(snapshot.read_text())
    payload[alias] = payload.pop(source)
    snapshot.write_text(json.dumps(payload))
    write_panel_config(
        {
            "seats": {
                seat: {
                    "provider": provider_name,
                    "model": seat,
                    "mode": "ask",
                    "weekly_cap": 100,
                    "reserve_pct": 0,
                }
            }
        }
    )
    seeded = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [], weekly_used={seat: 99})
    assert seeded.check_batch(seat, trigger="approved").weekly_used == 99
    provider = FakeBatchProvider()
    provider.provider, provider.model = provider_name, seat
    QuotaGatedLLM(provider, seeded, seat, trigger="approved").complete(
        "annotation", "Annotate", ITEM_SCHEMA, docs(1)
    )
    decision = gate().check_batch(seat, trigger="approved")
    assert decision.weekly_used == 100
    assert decision.reason == "weekly_cap_exhausted"
    assert gate().suggest(seat=seat).suggestions == ()
    assert len(provider.calls) == 1


@pytest.mark.parametrize("missing", ["provider", "buckets", "target_bucket"])
def test_missing_claude_window_defers_seed_until_its_own_reset_is_known(
    data_root: Path, write_snapshot: Callable[..., Path], missing: str
) -> None:
    seat = "claude-sonnet-5-5"
    snapshot = write_snapshot()
    original = snapshot.read_text()
    payload = json.loads(original)
    if missing == "provider":
        del payload["google"]
    elif missing == "buckets":
        del payload["google"]["buckets"]
    else:
        payload["google"]["buckets"] = payload["google"]["buckets"][:2]
    snapshot.write_text(json.dumps(payload))
    configure()
    seeded = AnnotationQuotaGate(
        now_fn=lambda: FIXED_NOW, ps_fn=lambda: [], weekly_used={seat: 495}
    )
    assert seeded.check_batch(seat).allowed is False
    assert not (data_root / STATE_FILE).exists()
    snapshot.write_text(original)
    decision = seeded.check_batch(seat)
    assert decision.weekly_used == 495
    assert decision.suggested_docs == 5
    provider = FakeBatchProvider()
    QuotaGatedLLM(provider, seeded, seat).complete("annotation", "Annotate", ITEM_SCHEMA, docs(5))
    assert gate().check_batch(seat).reason == "weekly_cap_exhausted"
    ledger = json.loads((data_root / STATE_FILE).read_text())
    assert {c["reset"] for c in ledger["charges"].values()} == {"2026-11-18T10:00:00+00:00"}


def test_gemini_top_level_fallback_preserves_accounting_window(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    snapshot = write_snapshot(gemini_pct_used=60)
    payload = json.loads(snapshot.read_text())
    del payload["google"]["buckets"]
    snapshot.write_text(json.dumps(payload))
    configure()
    seeded = AnnotationQuotaGate(now_fn=lambda: FIXED_NOW, ps_fn=lambda: [], weekly_used={SEAT: 95})
    assert seeded.check_batch(SEAT).suggested_docs == 5
    provider = FakeBatchProvider()
    provider.model = SEAT
    QuotaGatedLLM(provider, seeded, SEAT).complete("annotation", "Annotate", ITEM_SCHEMA, docs(5))
    assert gate().check_batch(SEAT).reason == "weekly_cap_exhausted"


@pytest.mark.parametrize("minimum", [25, 5])
def test_suggestions_use_cumulative_shared_pool_remaining_quota(
    data_root: Path, write_snapshot: Callable[..., Path], minimum: int
) -> None:
    write_snapshot(gemini_pct_used=70)
    write_panel_config(
        {
            "reservations": {"gemini": {"builds_pct": 0, "briefs_pct": 0, "qa_pct": 0}},
            "seats": {
                SEAT: {"mode": "auto", "weekly_cap": 50, "reserve_pct": 0},
                OTHER: {
                    "mode": "ask",
                    "weekly_cap": 100,
                    "reserve_pct": 2,
                    "ask_min_unused_pct": minimum,
                },
            },
        }
    )
    provider = FakeBatchProvider()
    provider.model = SEAT
    QuotaGatedLLM(provider, gate(), SEAT).complete("annotation", "Annotate", ITEM_SCHEMA, docs(10))
    decision = gate().check_batch(OTHER, trigger="approved")
    assert decision.unused_pct == 10
    assert decision.bucket_available_pct == 10
    assert decision.available_pct == 8
    assert decision.ask_eligible is (minimum == 5)
    report = gate().suggest(seat=OTHER)
    assert report.decisions[0] == decision
    rendered = json.loads(report.to_json())
    assert rendered["seats"][0]["unused_pct"] == 10
    if minimum == 25:
        assert decision.ask_reason == "below_min_unused_pct"
        assert report.suggestions == ()
    else:
        assert report.suggestions[0].unused_pct == 10
        assert "10% left (8% spare after reserve)" in report.render_text()
        assert "~8 docs" in report.render_text()
        assert rendered["suggestions"][0]["unused_pct"] == 10


@pytest.mark.parametrize("damage", ["json", "shape", "symlink"])
def test_invalid_ledger_fails_closed_before_provider_call(
    data_root: Path, write_snapshot: Callable[..., Path], damage: str
) -> None:
    write_snapshot(gemini_pct_used=60)
    configure()
    ledger = data_root / STATE_FILE
    ledger.parent.mkdir(parents=True)
    if damage == "symlink":
        target = data_root / "untouched.json"
        target.write_text('{"version": 1, "charges": {}}')
        ledger.symlink_to(target)
    else:
        ledger.write_text("{" if damage == "json" else '{"version": 1, "charges": {"x": {}}}')
    before = ledger.read_bytes()
    provider = FakeBatchProvider()
    provider.model = SEAT
    with pytest.raises(AnnotationQuotaBlocked, match="quota_accounting_error"):
        QuotaGatedLLM(provider, gate(), SEAT).complete(
            "annotation", "Annotate", ITEM_SCHEMA, docs(1)
        )
    assert provider.calls == []
    assert ledger.read_bytes() == before


def _process_worker(seat: str, start: Any, release: Any, events: Any, crash: bool) -> None:
    start.wait(7200)

    def called(_: int) -> None:
        if crash:
            os._exit(0)
        events.put(("called", seat))
        if not release.wait(7200):
            raise RuntimeError("test synchronization expired")

    provider = FakeBatchProvider(on_batch=called)
    provider.model = seat
    try:
        QuotaGatedLLM(provider, gate(), seat).complete(
            "annotation", "Annotate", ITEM_SCHEMA, docs(10)
        )
        events.put(("completed", seat))
    except AnnotationQuotaBlocked:
        events.put(("blocked", seat))


def test_processes_cannot_reserve_the_same_bucket_allowance_concurrently(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    write_snapshot(gemini_pct_used=60)
    configure()
    ctx = multiprocessing.get_context("spawn")
    start, release, events = ctx.Event(), ctx.Event(), ctx.Queue()
    workers = [
        ctx.Process(target=_process_worker, args=(seat, start, release, events, False))
        for seat in (SEAT, OTHER)
    ]
    for worker in workers:
        worker.start()
    try:
        start.set()
        outcomes = [events.get(timeout=120), events.get(timeout=120)]
        assert sorted(event for event, _ in outcomes) == ["blocked", "called"]
    finally:
        release.set()
        for worker in workers:
            worker.join(120)
            if worker.is_alive():
                worker.terminate()
                worker.join()
    assert all(worker.exitcode == 0 for worker in workers)
    assert sorted(gate().weekly_used(seat) for seat in (SEAT, OTHER)) == [0, 10]
    assert gate().check_batch(SEAT).allowed is False
    assert gate().check_batch(OTHER).allowed is False
    ledger = json.loads((data_root / STATE_FILE).read_text())
    assert len(ledger["charges"]) == 1


def test_process_exit_leaves_a_durable_reservation(
    data_root: Path, write_snapshot: Callable[..., Path]
) -> None:
    write_snapshot(gemini_pct_used=60)
    configure()
    ctx = multiprocessing.get_context("spawn")
    start, release, events = ctx.Event(), ctx.Event(), ctx.Queue()
    worker = ctx.Process(target=_process_worker, args=(SEAT, start, release, events, True))
    worker.start()
    start.set()
    worker.join(120)
    if worker.is_alive():
        worker.terminate()
        worker.join()
        pytest.fail("worker did not finish")
    assert worker.exitcode == 0
    assert gate().weekly_used(SEAT) == 10
    assert gate().check_batch(OTHER).allowed is False
    # An unconfirmed/crashed call remains charged even after the writer refreshes.
    write_snapshot(as_of=FIXED_NOW.isoformat(), gemini_pct_used=60)
    assert gate().check_batch(OTHER).allowed is False
