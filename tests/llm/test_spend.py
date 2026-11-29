"""Q9b USD money guard: reserve/settle/release, budgets, seat caps, blocks, rollover."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.db.models import LLMCostLedger
from mi.llm.pricing import PriceTable
from mi.llm.spend import (
    BUDGETS_RELPATH,
    BudgetConfigError,
    Budgets,
    SpendGuard,
    load_budgets,
    packaged_budgets,
    period_month,
    period_week,
)
from mi.llm.types import BudgetExceeded, LLMError, QuotaExceeded
from mi.llm.usage import TokenUsage

pytestmark = pytest.mark.db

PRICES = PriceTable.from_mapping(
    {
        "effective_date": "2026-11-18",
        "batch_multiplier": {"acme": 0.5},
        "providers": {
            # $1 per 1M input, $10 per 1M output: 1000 output tokens = $0.01
            "acme": {"m": {"input": 1, "cache_read": 0.1, "cache_write": 1.25, "output": 10}},
            "other": {"m": {"input": 1, "cache_read": 0.1, "cache_write": 1, "output": 10}},
        },
    }
)
CENT = TokenUsage(output=1000)  # $0.01 at PRICES


class Clock:
    def __init__(self, when: datetime) -> None:
        self.when = when

    def __call__(self) -> datetime:
        return self.when


def _guard(
    engine: Engine, budget: Any = "1", clock: Clock | None = None, **more: Any
) -> SpendGuard:
    budgets = Budgets.from_mapping({"monthly_usd": {"acme": budget, **more}})
    return SpendGuard(
        engine,
        prices=PRICES,
        budgets=budgets,
        now=clock or Clock(datetime(2026, 11, 18, 12, tzinfo=UTC)),
    )


def _reserve(guard: SpendGuard, usage: TokenUsage = CENT, **kw: Any) -> Any:
    kw.setdefault("account", "acme")
    kw.setdefault("provider", "acme")
    kw.setdefault("model", "m")
    return guard.reserve(estimate=usage, **kw)


def _rows(engine: Engine) -> list[LLMCostLedger]:
    with Session(engine) as s:
        return list(
            s.scalars(select(LLMCostLedger).order_by(LLMCostLedger.created_at, LLMCostLedger.id))
        )


# --- budgets config ----------------------------------------------------------------------------


def test_packaged_budgets_openai_and_anthropic_200_deepseek_disabled() -> None:
    b = packaged_budgets()  # owner 2026-11-24: USD 200/month each, DeepSeek has no balance
    assert b.monthly("openai") == Decimal(200) and b.monthly("anthropic") == Decimal(200)
    assert b.monthly("deepseek") == 0
    assert b.monthly("never-heard-of") == 0


def test_budget_override_file(data_root: Path) -> None:
    assert load_budgets() == packaged_budgets()
    (data_root / "etc").mkdir()
    (data_root / BUDGETS_RELPATH).write_text(yaml.safe_dump({"monthly_usd": {"anthropic": 25}}))
    b = load_budgets()
    assert b.monthly("anthropic") == Decimal(25)
    assert b.monthly("openai") == 0  # the override replaces the packaged file


@pytest.mark.parametrize(
    "data",
    [
        ["x"],
        {"monthly": {}},
        {"monthly_usd": [1]},
        {"monthly_usd": {"a": -1}},
        {"monthly_usd": {"a": True}},
        {"monthly_usd": {"a": "lots"}},
    ],
)
def test_malformed_budgets_rejected(data: Any) -> None:
    with pytest.raises(BudgetConfigError):
        Budgets.from_mapping(data)


# --- reserve -------------------------------------------------------------------------------------


def test_reserve_writes_a_ledger_row(engine: Engine) -> None:
    guard = _guard(engine)
    usage = TokenUsage(input=2000, output=1000)
    res = _reserve(guard, usage, seat="s1", run_id="run-1")
    # Upper bound (Codex review r2): input at the highest input rate (cache_write 1.25).
    assert res.usd == Decimal("0.012500")
    assert (res.period_month, res.period_week) == ("2026-11", "2026-W47")
    (row,) = _rows(engine)
    assert row.id == res.id and row.entry == "reserve" and row.reservation_id is None
    assert (row.account, row.provider, row.model, row.seat, row.run_id, row.delivery) == (
        "acme",
        "acme",
        "m",
        "s1",
        "run-1",
        "sync",
    )
    assert (row.input_tokens, row.output_tokens) == (2000, 1000)
    assert Decimal(row.usd) == Decimal("0.0125") and row.price_version == PRICES.version


def test_budget_zero_or_missing_means_disabled(engine: Engine) -> None:
    with pytest.raises(BudgetExceeded, match="disabled"):
        _reserve(_guard(engine, budget=0))
    with pytest.raises(BudgetExceeded, match="disabled"):
        _reserve(_guard(engine), account="other", provider="other")  # no budget entry
    assert _rows(engine) == []


def test_missing_price_refuses(engine: Engine) -> None:
    with pytest.raises(BudgetExceeded, match="no price"):
        _reserve(_guard(engine), model="unpriced")
    assert issubclass(BudgetExceeded, QuotaExceeded)
    assert _rows(engine) == []


def test_reservation_that_would_exceed_the_budget_is_refused(engine: Engine) -> None:
    guard = _guard(engine, budget="0.025")
    _reserve(guard)
    _reserve(guard)
    with pytest.raises(BudgetExceeded, match="exceed the 2026-11 budget"):
        _reserve(guard)
    assert len(_rows(engine)) == 2


def test_open_reservations_count_toward_spend(engine: Engine) -> None:
    guard = _guard(engine, budget="0.02")
    first = _reserve(guard)
    _reserve(guard)
    with pytest.raises(BudgetExceeded):
        _reserve(guard)
    guard.release(first, "never sent")
    _reserve(guard)  # released money is free again
    summary = guard.summary().accounts
    (acme,) = [a for a in summary if a.account == "acme"]
    assert acme.reserved_usd == Decimal("0.02") and acme.settled_usd == 0


# --- settle / release ---------------------------------------------------------------------------


def test_settle_from_usage_and_ledger_rows(engine: Engine) -> None:
    guard = _guard(engine)
    res = _reserve(guard, TokenUsage(input=10_000, output=16_000), seat="s1", run_id="r")
    actual = TokenUsage(input=1000, cache_read=4000, cache_write=2000, output=500, reasoning=300)
    usd = guard.settle(res, actual, provider_request_id="req_123")
    # 1000*1 + 4000*0.1 + 2000*1.25 + 500*10 = 1000 + 400 + 2500 + 5000 = 8900 micro-dollars
    assert usd == Decimal("0.008900")
    reserve, settle = _rows(engine)
    assert settle.entry == "settle" and settle.reservation_id == reserve.id
    assert (
        settle.input_tokens,
        settle.cache_read_tokens,
        settle.cache_write_tokens,
        settle.output_tokens,
        settle.reasoning_tokens,
    ) == (1000, 4000, 2000, 500, 300)
    assert Decimal(settle.usd) == usd and settle.price_version == PRICES.version
    assert settle.provider_request_id == "req_123"
    assert (settle.seat, settle.run_id, settle.period_month) == ("s1", "r", "2026-11")
    (acme,) = [a for a in guard.summary().accounts if a.account == "acme"]
    assert (acme.settled_usd, acme.reserved_usd) == (usd, 0)  # the reserve no longer counts


def test_settle_and_release_are_idempotent(engine: Engine) -> None:
    guard = _guard(engine)
    res = _reserve(guard)
    first = guard.settle(res, TokenUsage(output=100))
    again = guard.settle(res.id, TokenUsage(output=999_999))
    assert first == again == Decimal("0.001000")
    guard.release(res, "late release")  # already settled: no-op
    assert [r.entry for r in _rows(engine)] == ["reserve", "settle"]
    other = _reserve(guard)
    guard.release(other, "never sent")
    guard.release(other, "again")
    assert guard.settle(other, TokenUsage(output=100)) == 0  # released: never charged
    assert [r.entry for r in _rows(engine)] == ["reserve", "settle", "reserve", "release"]
    (acme,) = [a for a in guard.summary().accounts if a.account == "acme"]
    assert acme.spent_usd == Decimal("0.001")


def test_settle_unknown_reservation_fails(engine: Engine) -> None:
    import uuid

    from mi.llm.types import LLMError

    with pytest.raises(LLMError):
        _guard(engine).settle(uuid.uuid4(), TokenUsage())


# --- periods ------------------------------------------------------------------------------------


def test_monthly_rollover(engine: Engine) -> None:
    clock = Clock(datetime(2026, 11, 30, 23, 59, tzinfo=UTC))
    guard = _guard(engine, budget="0.01", clock=clock)
    res = _reserve(guard)
    with pytest.raises(BudgetExceeded):
        _reserve(guard)
    clock.when = datetime(2026, 12, 1, 0, 0, 1, tzinfo=UTC)
    # Codex review r8: November's still-open reservation keeps counting after midnight.
    with pytest.raises(BudgetExceeded):
        _reserve(guard)
    guard.settle(res, CENT)  # settled in December: booked to December (Codex review r9)
    rows = _rows(engine)
    assert rows[-1].entry == "settle" and rows[-1].period_month == "2026-12"
    with pytest.raises(BudgetExceeded):  # the November batch's cost stays counted in December
        _reserve(guard)
    assert guard.summary("2026-12").accounts[0].settled_usd == Decimal("0.01")
    assert guard.summary().month == "2026-12"


def test_periods_are_utc() -> None:
    from datetime import timedelta, timezone

    msk = timezone(timedelta(hours=3))
    late = datetime(2026, 12, 1, 1, 0, tzinfo=msk)  # still November in UTC
    assert period_month(late) == "2026-11"
    assert period_week(datetime(2026, 11, 18, tzinfo=UTC)) == "2026-W47"
    assert period_week(datetime(2027, 1, 1, tzinfo=UTC)) == "2026-W53"


def test_seat_weekly_usd_cap(engine: Engine) -> None:
    clock = Clock(datetime(2026, 11, 18, tzinfo=UTC))  # Wednesday, W47
    guard = _guard(engine, budget="10", clock=clock)
    cap = Decimal("0.02")
    _reserve(guard, seat="s1", seat_weekly_usd_cap=cap)
    _reserve(guard, seat="s1", seat_weekly_usd_cap=cap)
    with pytest.raises(BudgetExceeded, match="seat s1"):
        _reserve(guard, seat="s1", seat_weekly_usd_cap=cap)
    _reserve(guard, seat="s2", seat_weekly_usd_cap=cap)  # other seats are unaffected
    _reserve(guard, seat="s1")  # no cap given: only the account budget applies
    clock.when = datetime(2026, 11, 23, tzinfo=UTC)  # Monday, W48
    # Codex review r8: last week's still-open reservations keep counting until settled.
    with pytest.raises(BudgetExceeded, match="seat s1"):
        _reserve(guard, seat="s1", seat_weekly_usd_cap=cap)
    clock.when = datetime(2026, 11, 22, 23, tzinfo=UTC)  # settled back in W47 (Sunday)
    for row in [r for r in _rows(engine) if r.entry == "reserve" and r.seat == "s1"]:
        guard.settle(row.id, CENT)
    clock.when = datetime(2026, 11, 23, tzinfo=UTC)  # Monday, W48: a fresh weekly cap
    _reserve(guard, seat="s1", seat_weekly_usd_cap=cap)
    seats = {s.seat: s for s in guard.summary().seats}
    assert seats["s1"].week == "2026-W48" and seats["s1"].week_usd == Decimal("0.01")
    assert seats["s1"].month_usd == Decimal("0.04")


# --- block / unblock ----------------------------------------------------------------------------


def test_block_stops_the_account_for_the_month(engine: Engine) -> None:
    clock = Clock(datetime(2026, 11, 18, tzinfo=UTC))
    guard = _guard(engine, clock=clock)
    guard.block("acme", "insufficient_quota sk-proj-ABCDEF0123456789GHIJKL")
    with pytest.raises(BudgetExceeded, match="blocked for 2026-11"):
        _reserve(guard)
    (acme,) = [a for a in guard.summary().accounts if a.account == "acme"]
    assert acme.blocked and "insufficient_quota" in (acme.block_reason or "")
    assert "sk-proj-ABCDEF" not in (acme.block_reason or "")  # reasons are redacted
    clock.when = datetime(2026, 12, 1, tzinfo=UTC)
    _reserve(guard)  # a block lasts for its month only
    clock.when = datetime(2026, 11, 20, tzinfo=UTC)
    guard.unblock("acme", "owner topped up")
    _reserve(guard)
    entries = [r.entry for r in _rows(engine)]
    assert entries == ["block", "reserve", "unblock", "reserve"]


def test_a_concurrent_close_never_double_charges(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mi.llm import spend

    guard = _guard(engine)
    res = _reserve(guard)
    first = guard.settle(res, TokenUsage(output=100))
    real = spend._close_row
    seen: list[Any] = []

    def stale(session: Any, rid: Any) -> Any:  # the first check misses the other writer's close
        seen.append(rid)
        return None if len(seen) == 1 else real(session, rid)

    monkeypatch.setattr(spend, "_close_row", stale)
    assert guard.settle(res, TokenUsage(output=999_999)) == first
    seen.clear()
    guard.release(res, "late")
    assert [r.entry for r in _rows(engine)] == ["reserve", "settle"]


def test_budget_override_that_is_a_directory_fails_closed(data_root: Path) -> None:
    (data_root / BUDGETS_RELPATH).mkdir(parents=True)
    with pytest.raises(BudgetConfigError):
        load_budgets()


def test_billing_block_serializes_with_reservation_checks(engine: Engine) -> None:
    from sqlalchemy import event, text

    from mi.llm.spend import _ADVISORY_LOCK_KEY

    guard = _guard(engine)
    lock_available = []

    def observe_block(_conn, _cursor, statement, _params, _context, _many):
        if statement.startswith("INSERT INTO llm_cost_ledger"):
            with engine.connect() as other:
                lock_available.append(
                    other.scalar(
                        text("SELECT pg_try_advisory_xact_lock(:k)"), {"k": _ADVISORY_LOCK_KEY}
                    )
                )

    event.listen(engine, "before_cursor_execute", observe_block)
    try:
        guard.block("acme", "billing exhausted")
    finally:
        event.remove(engine, "before_cursor_execute", observe_block)
    assert lock_available == [False]
    with pytest.raises(BudgetExceeded, match="blocked for"):
        _reserve(guard)


@pytest.mark.parametrize("limit", ["monthly", "weekly"])
def test_reserve_checks_period_after_waiting_for_lock(engine: Engine, limit: str) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from sqlalchemy import event, text

    from mi.llm.spend import _ADVISORY_LOCK_KEY

    sunday = datetime(2026, 5, 31, 23, 59, 59, tzinfo=UTC)
    monday = datetime(2026, 6, 1, tzinfo=UTC)
    clock = Clock(monday)
    guard = _guard(engine, budget="1" if limit == "monthly" else "2", clock=clock)
    options = {"seat": "rollover", "seat_weekly_usd_cap": Decimal(1)}
    full_cap = TokenUsage(output=100_000)
    accepted = _reserve(guard, full_cap, **options)
    assert accepted.usd == 1
    about_to_lock = Event()

    def waiting(_conn, _cursor, statement, _params, _context, _many):
        if "pg_advisory_xact_lock" in statement:
            about_to_lock.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with engine.begin() as lock:
            lock.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": _ADVISORY_LOCK_KEY})
            event.listen(engine, "before_cursor_execute", waiting)
            try:
                clock.when = sunday
                pending = pool.submit(_reserve, guard, full_cap, **options)
                assert about_to_lock.wait(30), "reservation did not reach its advisory lock"
                clock.when = monday
            finally:
                event.remove(engine, "before_cursor_execute", waiting)
        match = "2026-06 budget" if limit == "monthly" else "weekly cap"
        with pytest.raises(BudgetExceeded, match=match):
            pending.result(timeout=30)

    assert guard.seat_week_spent("rollover") == 1
    assert [row.id for row in _rows(engine)] == [accepted.id]


# --- provider Batch API requests (Q9d) ---------------------------------------------------------


def test_batch_reservation_and_settlement_use_batch_rates_in_the_same_budget(
    engine: Engine,
) -> None:
    """A batch request line is reserved and settled at the provider's batch rates, linked to its
    request, and counts in the same monthly budget and seat weekly USD cap as a sync call."""
    guard = _guard(engine, budget="0.02")
    request_id = uuid.uuid4()
    batch = _reserve(
        guard,
        TokenUsage(output=2000),  # $0.02 sync, $0.01 at batch rates
        delivery="batch",
        batch_request_id=request_id,
        seat="bulk",
        seat_weekly_usd_cap=Decimal("0.015"),
    )
    assert batch.delivery == "batch" and batch.usd == Decimal("0.010000")
    with pytest.raises(BudgetExceeded, match="weekly cap"):  # 0.01 + 0.01 > 0.015
        _reserve(guard, seat="bulk", seat_weekly_usd_cap=Decimal("0.015"))
    _reserve(guard)  # sync: 0.01 + 0.01 fits the 0.02 monthly budget
    with pytest.raises(BudgetExceeded, match="exceed the 2026-11 budget"):
        _reserve(guard, delivery="batch")
    usd = guard.settle(batch, TokenUsage(output=1000), provider_batch_id="batch_abc")
    assert usd == Decimal("0.005000")  # half of $0.01
    reserve, settle = [r for r in _rows(engine) if r.batch_request_id == request_id]
    assert (reserve.entry, reserve.delivery, reserve.usd) == ("reserve", "batch", Decimal("0.01"))
    assert (settle.entry, settle.provider_batch_id, settle.usd) == (
        "settle",
        "batch_abc",
        Decimal("0.005"),
    )
    with pytest.raises(LLMError, match="unknown delivery"):
        _reserve(guard, delivery="flex")


def test_a_batch_billing_stop_is_written_once_per_batch_event(engine: Engine) -> None:
    """Polling a batch that reported a billing error again (even after the owner lifted the
    month's stop) never stops the account again for the same batch or request."""
    guard = _guard(engine)
    request_id = uuid.uuid4()
    guard.block("acme", "insufficient_quota", provider_batch_id="batch_1")
    guard.block("acme", "insufficient_quota", provider_batch_id="batch_1")
    guard.block("acme", "billing_error", batch_request_id=request_id)
    guard.block("acme", "billing_error", batch_request_id=request_id)
    blocks = [r for r in _rows(engine) if r.entry == "block"]
    assert [(r.provider_batch_id, r.batch_request_id, r.delivery) for r in blocks] == [
        ("batch_1", None, "batch"),
        (None, request_id, "batch"),
    ]
    guard.unblock("acme", "owner topped up")
    guard.block("acme", "insufficient_quota", provider_batch_id="batch_1")
    _reserve(guard)  # the old batch event does not stop the account again
    guard.block("acme", "insufficient_quota", provider_batch_id="batch_2")
    with pytest.raises(BudgetExceeded, match="blocked"):
        _reserve(guard)
