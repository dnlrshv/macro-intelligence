"""A provider's billing stop covers every route of its account even when its block, or a
release, could not be written (sync-resume-r3 advisor ruling, fixes 1 and 2).

The billing path notes the stop (and a release) in the archived attempt before the ledger write.
Every paid call recovers its account from that record before it reserves
(``SpendGuard.recover_account``: any seat, provider, model or route, the bake-off and extraction
included), and the dispatch lock refuses to send while another attempt's archived stop is
unwritten, so a call that began before the stop was archived does not send after it.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from api_fakes import Recorder, openai_ok, reply
from llm_fakes import SCHEMA, VALID
from sqlalchemy import Engine, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from mi.db.models import LLMCostLedger
from mi.llm import rawlog
from mi.llm.context import call_context
from mi.llm.providers import OpenAIAPI
from mi.llm.router import RouteEntry, Router, Routing
from mi.llm.spend import SpendGuard
from mi.llm.types import AllProvidersFailed, BudgetExceeded, Document

DOCS = [Document("doc-1", "Fed holds rates at 4.25%."), Document("doc-2", "ECB cuts by 25bp.")]
QUOTA = {"error": {"code": "insufficient_quota", "message": "You exceeded your current quota."}}
WAIT_S = 60


def _ledger(engine: Engine) -> list[LLMCostLedger]:
    with Session(engine) as s:
        return list(
            s.scalars(select(LLMCostLedger).order_by(LLMCostLedger.created_at, LLMCostLedger.id))
        )


def _ledger_down(what: str) -> OperationalError:
    return OperationalError(what, {}, Exception(f"{what}: server closed the connection"))


def _fails(what: str) -> Callable[..., Any]:
    def unavailable(*args: Any, **kwargs: Any) -> Any:
        raise _ledger_down(what)

    return unavailable


def _stop_with_failed_block(
    engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
    *,
    status: int = 402,
    seat: str = "seat-a",
) -> tuple[dict[str, Any], LLMCostLedger]:
    """Seat ``seat`` hits the provider's insufficient_quota (HTTP ``status``) and the account
    block cannot be written: the run fails with the database error. Returns the archived
    attempt and its reservation, which is still open."""
    stopped = Recorder(reply(status, QUOTA))
    blocks = [r.id for r in _ledger(engine) if r.entry == "block"]
    with (
        monkeypatch.context() as patch,
        call_context(engine=engine, seat=seat, run_id=f"run-{seat}"),
    ):
        patch.setattr(SpendGuard, "block", _fails("block"))
        with pytest.raises(OperationalError, match="server closed the connection"):
            OpenAIAPI("gpt-6.1-terra", transport=stopped.transport).complete(
                "t", "Classify.", SCHEMA, DOCS
            )
    assert len(stopped.requests) == 1
    (record,) = [r for r in rawlog.read(rawlog.log_path()) if r["seat"] == seat]
    assert "blocked" not in record["response"]["billing_stop"]  # noted, never written
    (reserved,) = [r for r in _ledger(engine) if r.entry == "reserve" and r.seat == seat]
    assert not [r for r in _ledger(engine) if r.reservation_id == reserved.id]
    assert [r.id for r in _ledger(engine) if r.entry == "block"] == blocks  # none written
    return record, reserved


def _openai_route_call(
    engine: Engine, *, seat: str, model: str, transport: httpx.MockTransport, **options: Any
) -> Callable[[], Any]:
    """A paid call of ``seat`` on OpenAI's account, as its runner makes it."""

    def call() -> Any:
        with call_context(engine=engine, seat=seat, run_id=f"run-{seat}"):
            return OpenAIAPI(model, transport=transport, **options).complete(
                "t", "Classify.", SCHEMA, DOCS
            )

    return call


def _router_call(engine: Engine, *, seat: str, transport: httpx.MockTransport) -> Callable[[], Any]:
    """A bake-off or extraction call: through a Router over one API route (``mi eval bakeoff``
    binds ``seat="bakeoff:<route>"``, extraction ``seat="extraction:<stage>"``)."""

    def call() -> Any:
        entry = RouteEntry("openai", "gpt-6.2-sol", "api", {"transport": transport})
        with call_context(engine=engine, seat=seat, run_id=f"run-{seat}"):
            return Router(Routing({"t": (entry,)})).complete("t", "Classify.", SCHEMA, DOCS)

    return call


def _assert_recovered_once(engine: Engine, reserved: LLMCostLedger) -> None:
    """The stop is written once, for the month the provider reported it, and the request it
    stopped (never billed) is released."""
    (block,) = [r for r in _ledger(engine) if r.entry == "block"]
    assert (block.account, block.period_month) == ("openai", reserved.period_month)
    assert "insufficient_quota" in (block.reason or "")
    assert "recovered from the archived attempt" in (block.reason or "")
    (closing,) = [r for r in _ledger(engine) if r.reservation_id == reserved.id]
    assert (closing.entry, Decimal(closing.usd)) == ("release", Decimal(0))
    (account,) = [a for a in SpendGuard(engine).summary().accounts if a.account == "openai"]
    assert account.blocked and account.reserved_usd == 0


@pytest.mark.parametrize(
    "sibling",
    [
        "same_seat",
        "same_seat_after_a_model_edit",  # Gemini-Carbon P1 (2): recovery filtered by model
        "another_seat",
        "another_seat_and_model",
        "bakeoff_route",
        "extraction",
    ],
)
def test_after_a_failed_block_every_route_of_the_account_is_refused_before_sending(
    paid_root: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch, sibling: str
) -> None:
    """GPT-6.2-Sol #1 / Gemini-Carbon P1: after insufficient_quota with a one-time failure
    writing the block, a second route sent a request to OpenAI; recovery was seat-scoped and the
    shared dispatch gate checked committed block rows only. Every paid call now recovers the
    account first: the stop is written and the call is refused before reserving or sending."""
    _, reserved = _stop_with_failed_block(engine, monkeypatch)
    other = Recorder(reply(200, openai_ok(VALID)))
    call = {
        "same_seat": _openai_route_call(
            engine, seat="seat-a", model="gpt-6.1-terra", transport=other.transport
        ),
        "same_seat_after_a_model_edit": _openai_route_call(
            engine, seat="seat-a", model="gpt-6.2-sol", transport=other.transport
        ),
        "another_seat": _openai_route_call(
            engine, seat="seat-b", model="gpt-6.1-terra", transport=other.transport
        ),
        "another_seat_and_model": _openai_route_call(
            engine, seat="seat-b", model="gpt-6.2-sol", transport=other.transport
        ),
        "bakeoff_route": _router_call(engine, seat="bakeoff:sol", transport=other.transport),
        "extraction": _router_call(engine, seat="extraction:triage", transport=other.transport),
    }[sibling]
    with pytest.raises((BudgetExceeded, AllProvidersFailed), match="blocked") as refused:
        call()
    assert other.requests == []
    if isinstance(refused.value, AllProvidersFailed):  # the router's failover sees the guard
        assert refused.value.failures[0][1].startswith("BUDGET:")
    _assert_recovered_once(engine, reserved)
    # Refused before reserving: the ledger holds the stopped call and its recovery only.
    assert [r.entry for r in _ledger(engine)] == ["reserve", "block", "release"]


def test_a_5xx_billing_error_whose_block_failed_is_recovered_and_charged_in_its_period(
    paid_root: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gemini-Carbon P1 (4): a 5xx billing error whose block failed archived neither a charge
    nor a release, and the seat's recovery needed one of them, so the stop was never written
    before stale reconciliation. A 5xx is charged its reservation (the gateway may have billed),
    noted before the block, and the next call writes both."""
    record, reserved = _stop_with_failed_block(engine, monkeypatch, status=503)
    assert Decimal(record["usd"]) == Decimal(reserved.usd)  # the 5xx charge, noted first
    other = Recorder(reply(200, openai_ok(VALID)))
    with pytest.raises(BudgetExceeded, match="blocked"):
        _openai_route_call(engine, seat="seat-b", model="gpt-6.2-sol", transport=other.transport)()
    assert other.requests == []
    (block,) = [r for r in _ledger(engine) if r.entry == "block"]
    assert block.period_month == reserved.period_month
    (closing,) = [r for r in _ledger(engine) if r.reservation_id == reserved.id]
    assert (closing.entry, Decimal(closing.usd)) == ("settle", Decimal(reserved.usd))
    assert (closing.period_month, closing.period_week) == (
        reserved.period_month,
        reserved.period_week,
    )
    assert [r.entry for r in _ledger(engine)] == ["reserve", "block", "settle"]


@contextmanager
def _paused(
    monkeypatch: pytest.MonkeyPatch, where: str, thread_name: str
) -> Iterator[tuple[threading.Event, threading.Event]]:
    """Pause the paid call made by thread ``thread_name`` at ``where`` (``before_reserve``: it
    has recovered the account, not yet reserved; ``before_dispatch``: it has reserved, not yet
    taken the dispatch lock) until the test releases it. Yields (paused, release) events."""
    paused, release = threading.Event(), threading.Event()

    def hold() -> None:
        if threading.current_thread().name == thread_name:
            paused.set()
            assert release.wait(WAIT_S), "the test never released the paused call"

    if where == "before_reserve":
        real_reserve = SpendGuard.reserve

        def reserve(self: SpendGuard, **kwargs: Any) -> Any:
            hold()
            return real_reserve(self, **kwargs)

        monkeypatch.setattr(SpendGuard, "reserve", reserve)
    else:
        real_dispatch = SpendGuard.paid_dispatch

        @contextmanager
        def dispatch(self: SpendGuard, account: str, *args: Any) -> Iterator[None]:
            hold()
            with real_dispatch(self, account, *args):
                yield

        monkeypatch.setattr(SpendGuard, "paid_dispatch", dispatch)
    yield paused, release


def _in_thread(name: str, call: Callable[[], Any]) -> tuple[threading.Thread, dict[str, Any]]:
    """Start ``call`` in thread ``name``; its result or exception lands in the returned dict."""
    outcome: dict[str, Any] = {}

    def run() -> None:
        try:
            outcome["result"] = call()
        except BaseException as exc:  # reported to the test thread
            outcome["error"] = exc

    thread = threading.Thread(target=run, name=name)
    thread.start()
    return thread, outcome


@pytest.mark.parametrize("where", ["before_reserve", "before_dispatch"])
def test_a_sibling_that_began_before_the_failed_block_never_sends_after_the_stop_is_archived(
    paid_root: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """Coordinator (race safety): a sibling dispatch on the account began (recovered the account
    and, for ``before_dispatch``, reserved) before the first call's block failed. The stop is
    then archived, and the sibling continues: the dispatch lock's re-check refuses it before any
    request, and releases its reservation (noted first). The next call writes the stop once."""
    sibling = Recorder(reply(200, openai_ok(VALID)))
    with _paused(monkeypatch, where, "sibling-seat-b") as (paused, release):
        thread, outcome = _in_thread(
            "sibling-seat-b",
            _openai_route_call(
                engine, seat="seat-b", model="gpt-6.2-sol", transport=sibling.transport
            ),
        )
        try:
            assert paused.wait(WAIT_S), "the sibling never reached its pause point"
            # Meanwhile the first call hits insufficient_quota and its block cannot be written:
            # the stop is archived (known) while the sibling is between its checks and its send.
            _, reserved = _stop_with_failed_block(engine, monkeypatch)
        finally:
            release.set()
            thread.join(WAIT_S)
    assert not thread.is_alive()
    assert sibling.requests == [], "the sibling sent after the billing stop was archived"
    assert isinstance(outcome.get("error"), BudgetExceeded), outcome
    assert "blocked" in str(outcome["error"]) and "archived attempt" in str(outcome["error"])
    (sibling_reserve,) = [r for r in _ledger(engine) if r.entry == "reserve" and r.seat == "seat-b"]
    (sibling_close,) = [r for r in _ledger(engine) if r.reservation_id == sibling_reserve.id]
    assert (sibling_close.entry, Decimal(sibling_close.usd)) == ("release", Decimal(0))
    (archived,) = [r for r in rawlog.read(rawlog.log_path()) if r["seat"] == "seat-b"]
    assert archived["response"]["released"] == "billing stop before dispatch"
    # The stop is still only in the archive; the next call on the account writes it, refused.
    assert not [r for r in _ledger(engine) if r.entry == "block"]
    later = Recorder(reply(200, openai_ok(VALID)))
    with pytest.raises(BudgetExceeded, match="blocked"):
        _openai_route_call(
            engine, seat="seat-c", model="gpt-6.1-terra", transport=later.transport
        )()
    assert later.requests == []
    _assert_recovered_once(engine, reserved)
    assert not [r for r in _ledger(engine) if r.seat == "seat-c"]


def test_concurrent_recoveries_of_one_stop_write_it_once(
    paid_root: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two routes recovering the same archived stop at the same time (each in its own
    transaction, under the account's exclusive lock) write one block and one release, and
    neither sends."""
    _, reserved = _stop_with_failed_block(engine, monkeypatch)
    barrier = threading.Barrier(2, timeout=WAIT_S)
    real = SpendGuard.reconcile_sync_reply

    def together(self: SpendGuard, reservation_id: Any, call: Any) -> None:
        barrier.wait()  # both workers have read the archived stop: they reconcile concurrently
        real(self, reservation_id, call)

    monkeypatch.setattr(SpendGuard, "reconcile_sync_reply", together)
    recorders = [Recorder(reply(200, openai_ok(VALID))) for _ in range(2)]
    errors: list[BaseException] = []

    def run(seat: str, rec: Recorder) -> None:
        try:
            _openai_route_call(engine, seat=seat, model="gpt-6.2-sol", transport=rec.transport)()
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=run, args=(f"seat-{n}", rec)) for n, rec in enumerate(recorders)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(WAIT_S)
    assert not any(t.is_alive() for t in threads)
    assert all(rec.requests == [] for rec in recorders)
    assert len(errors) == 2 and all(isinstance(e, BudgetExceeded) for e in errors), errors
    _assert_recovered_once(engine, reserved)
    assert [r.entry for r in _ledger(engine)] == ["reserve", "block", "release"]


def test_a_stop_recovered_in_the_next_month_blocks_only_its_own_month(
    paid_root: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A billing stop is per period. A stop reported on November 30 whose block failed: a
    sibling that reserved in November and dispatches on December 1 is not refused by it (the
    dispatch re-check applies a stop to its own month only), and the next call's recovery writes
    the block for November (the stopped request is released in its own month) and dispatches:
    a stop recovered in a later month blocks nothing new."""
    clock = [datetime(2026, 11, 30, 23, 57, tzinfo=UTC)]
    monkeypatch.setattr(SpendGuard, "now", lambda self: clock[0])
    sibling = Recorder(reply(200, openai_ok(VALID)))
    with _paused(monkeypatch, "before_dispatch", "sibling-seat-b") as (paused, release):
        thread, outcome = _in_thread(
            "sibling-seat-b",
            _openai_route_call(
                engine, seat="seat-b", model="gpt-6.2-sol", transport=sibling.transport
            ),
        )
        try:
            assert paused.wait(WAIT_S), "the sibling never reached its pause point"
            clock[0] = datetime(2026, 11, 30, 23, 58, tzinfo=UTC)
            _, reserved = _stop_with_failed_block(engine, monkeypatch)
            clock[0] = datetime(2026, 12, 1, 0, 5, tzinfo=UTC)
        finally:
            release.set()
            thread.join(WAIT_S)
    assert not thread.is_alive() and "error" not in outcome, outcome
    assert reserved.period_month == "2026-11" and len(sibling.requests) == 1
    december = Recorder(reply(200, openai_ok(VALID)))
    _openai_route_call(engine, seat="seat-c", model="gpt-6.1-terra", transport=december.transport)()
    assert len(december.requests) == 1
    (block,) = [r for r in _ledger(engine) if r.entry == "block"]
    assert block.period_month == "2026-11"
    assert "recovered from the archived attempt" in (block.reason or "")
    (closing,) = [r for r in _ledger(engine) if r.reservation_id == reserved.id]
    assert (closing.entry, closing.period_month, Decimal(closing.usd)) == (
        "release",
        "2026-11",
        Decimal(0),
    )
    summary = {
        month: next(a for a in SpendGuard(engine).summary(month).accounts if a.account == "openai")
        for month in ("2026-11", "2026-12")
    }
    assert summary["2026-11"].blocked and not summary["2026-12"].blocked
    (new,) = [r for r in _ledger(engine) if r.entry == "reserve" and r.seat == "seat-c"]
    assert new.period_month == "2026-12"


@pytest.mark.parametrize("november_recovered_by", ["the_next_paid_call", "an_earlier_recovery"])
def test_recovering_a_prior_month_stop_does_not_suppress_the_current_months_stop(
    paid_root: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch, november_recovered_by: str
) -> None:
    """Gemini-Carbon r4 P1: two workers in flight across a UTC month end both hit
    insufficient_quota while the database refuses their blocks. seat-a's stop is on November 30.
    seat-b recovered the account before that stop was archived, reserved on December 1 (the
    dispatch re-check applies a stop to its own month only) and was stopped too. Recovering the
    November stop (by the next paid call, or earlier by a run's call-index repair) wrote a
    November block stamped after December's stop, and the "block or unblock written since the
    stop" check counted it for December: December's stop was never written and the next paid
    call sent a request to the exhausted account. A block or unblock now suppresses only a stop
    of its own month: both stops are written and the next call is refused before reserving.

    The guard's clock (2025) runs behind the database's, which stamps ``created_at``: every row
    recovery writes is stamped after both stops, as in production."""
    clock = [datetime(2025, 11, 30, 23, 57, tzinfo=UTC)]
    monkeypatch.setattr(SpendGuard, "now", lambda self: clock[0])
    stopped_b = Recorder(reply(402, QUOTA))
    with monkeypatch.context() as patch:
        patch.setattr(SpendGuard, "block", _fails("block"))  # neither block can be written
        with _paused(monkeypatch, "before_reserve", "worker-seat-b") as (paused, release):
            thread, outcome = _in_thread(
                "worker-seat-b",
                _openai_route_call(
                    engine, seat="seat-b", model="gpt-6.2-sol", transport=stopped_b.transport
                ),
            )
            try:
                assert paused.wait(WAIT_S), "seat-b never reached its pause point"
                clock[0] = datetime(2025, 11, 30, 23, 58, tzinfo=UTC)
                record_a, reserved_a = _stop_with_failed_block(engine, monkeypatch, seat="seat-a")
                clock[0] = datetime(2025, 12, 1, 0, 1, tzinfo=UTC)
            finally:
                release.set()
                thread.join(WAIT_S)
    assert not thread.is_alive()
    assert isinstance(outcome.get("error"), OperationalError), outcome
    assert len(stopped_b.requests) == 1  # December's dispatch is not refused by November's stop
    (record_b,) = [r for r in rawlog.read(rawlog.log_path()) if r["seat"] == "seat-b"]
    stop_b = record_b["response"]["billing_stop"]
    assert "blocked" not in stop_b and stop_b["at"].startswith("2025-12-01")
    (reserved_b,) = [r for r in _ledger(engine) if r.entry == "reserve" and r.seat == "seat-b"]
    assert (reserved_a.period_month, reserved_b.period_month) == ("2025-11", "2025-12")
    assert not [r for r in _ledger(engine) if r.entry == "block"]  # both stops only archived
    clock[0] = datetime(2025, 12, 1, 0, 5, tzinfo=UTC)
    if november_recovered_by == "an_earlier_recovery":  # e.g. sync_recovery._repair_call_index
        SpendGuard(engine).reconcile_sync_reply(reserved_a.id, record_a)
        assert [r.period_month for r in _ledger(engine) if r.entry == "block"] == ["2025-11"]
    later = Recorder(reply(200, openai_ok(VALID)))
    with pytest.raises(BudgetExceeded, match="blocked for 2025-12"):
        _openai_route_call(
            engine, seat="seat-c", model="gpt-6.1-terra", transport=later.transport
        )()
    assert later.requests == [], "the next paid call sent after December's billing stop"
    blocks = [r for r in _ledger(engine) if r.entry == "block"]
    assert [r.period_month for r in blocks] == ["2025-11", "2025-12"]
    for block in blocks:
        assert "insufficient_quota" in (block.reason or "")
        assert "recovered from the archived attempt" in (block.reason or "")
    for reserved in (reserved_a, reserved_b):
        (closing,) = [r for r in _ledger(engine) if r.reservation_id == reserved.id]
        assert (closing.entry, closing.period_month, Decimal(closing.usd)) == (
            "release",
            reserved.period_month,
            Decimal(0),
        )
    for month in ("2025-11", "2025-12"):
        (account,) = [
            a for a in SpendGuard(engine).summary(month).accounts if a.account == "openai"
        ]
        assert account.blocked and account.reserved_usd == 0, month
    assert not [r for r in _ledger(engine) if r.seat == "seat-c"]  # refused before reserving


def test_an_operator_unblock_after_the_stop_is_honoured(
    paid_root: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner lifts the stop (``mi annotate budget --unblock``) before any recovery ran: the
    recovered attempt is released, no block is written over the unblock, and calls dispatch.
    The archive is read for the account's other open reservations only (once here, by the
    recovery), never for the call's own reservation."""
    _, reserved = _stop_with_failed_block(engine, monkeypatch)
    SpendGuard(engine).unblock("openai", "owner: credit topped up")
    reads: list[datetime] = []
    real_read_day = rawlog.read_day

    def counted(when: datetime) -> Iterator[dict[str, Any]]:
        reads.append(when)
        return real_read_day(when)

    monkeypatch.setattr(rawlog, "read_day", counted)
    rec = Recorder(reply(200, openai_ok(VALID)))
    _openai_route_call(engine, seat="seat-b", model="gpt-6.2-sol", transport=rec.transport)()
    assert len(rec.requests) == 1
    assert len(reads) == 1
    assert not [r for r in _ledger(engine) if r.entry == "block"]
    (closing,) = [r for r in _ledger(engine) if r.reservation_id == reserved.id]
    assert (closing.entry, Decimal(closing.usd)) == ("release", Decimal(0))
    (account,) = [a for a in SpendGuard(engine).summary().accounts if a.account == "openai"]
    assert not account.blocked


def test_an_unblock_older_than_the_stop_does_not_suppress_it(
    paid_root: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An earlier stop the owner lifted does not hide a later one whose block failed."""
    guard = SpendGuard(engine)
    guard.block("openai", "openai: HTTP 429: insufficient_quota (earlier)")
    guard.unblock("openai", "owner: credit topped up")
    _, reserved = _stop_with_failed_block(engine, monkeypatch)
    rec = Recorder(reply(200, openai_ok(VALID)))
    with pytest.raises(BudgetExceeded, match="blocked"):
        _openai_route_call(engine, seat="seat-b", model="gpt-6.2-sol", transport=rec.transport)()
    assert rec.requests == []
    marks = [r.entry for r in _ledger(engine) if r.entry in ("block", "unblock")]
    assert marks == ["block", "unblock", "block"]
    (account,) = [a for a in SpendGuard(engine).summary().accounts if a.account == "openai"]
    assert account.blocked
    assert "recovered from the archived attempt" in (account.block_reason or "")
    (closing,) = [r for r in _ledger(engine) if r.reservation_id == reserved.id]
    assert closing.entry == "release"


def test_an_unreadable_call_archive_refuses_the_call(
    paid_root: Path, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The archive of the account's open reservations may note a billing stop: when it cannot be
    read, the call is refused before reserving or sending (fail closed)."""
    _stop_with_failed_block(engine, monkeypatch)

    def unreadable(when: datetime) -> Iterator[dict[str, Any]]:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(rawlog, "read_day", unreadable)
    rec = Recorder(reply(200, openai_ok(VALID)))
    with pytest.raises(BudgetExceeded, match="cannot be read"):
        _openai_route_call(engine, seat="seat-b", model="gpt-6.2-sol", transport=rec.transport)()
    assert rec.requests == []
    assert [r.entry for r in _ledger(engine)] == ["reserve"]


# --- fix 2: a request that was never sent is noted as released before its ledger write ---------


@pytest.mark.parametrize("recovery", ["stale_reconciliation", "next_paid_call"])
@pytest.mark.parametrize("case", ["refused_at_the_dispatch_lock", "never_connected"])
def test_a_request_never_sent_whose_release_failed_is_released_not_charged(
    paid_root: Path,
    engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    recovery: str,
) -> None:
    """GPT-6.2-Sol #2: the pre-dispatch billing check refused (or the connection failed), the
    release write failed, and recovery charged the estimate for a request the provider never
    saw. The release is noted in the archived attempt before the ledger write; recovery
    releases it at $0 and writes no block."""
    sent: list[Any] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if case == "never_connected":
            raise httpx.ConnectError("connection refused", request=request)
        return reply(200, openai_ok(VALID))

    real_reserve = SpendGuard.reserve

    def reserve_then_blocked(self: SpendGuard, **kwargs: Any) -> Any:
        reservation = real_reserve(self, **kwargs)
        # Another worker's billing error stops the account between reservation and dispatch.
        SpendGuard(engine).block("openai", "openai: HTTP 429: insufficient_quota (other)")
        return reservation

    with monkeypatch.context() as patch:
        patch.setattr(SpendGuard, "release", _fails("release"))
        if case == "refused_at_the_dispatch_lock":
            patch.setattr(SpendGuard, "reserve", reserve_then_blocked)
        with pytest.raises(OperationalError, match="server closed the connection"):
            _openai_route_call(
                engine,
                seat="seat-a",
                model="gpt-6.1-terra",
                transport=httpx.MockTransport(answer),
            )()
    # The provider never saw the request: refused before the send, or never connected.
    assert len(sent) == (1 if case == "never_connected" else 0)
    (reserved,) = [r for r in _ledger(engine) if r.entry == "reserve"]
    assert not [r for r in _ledger(engine) if r.reservation_id == reserved.id]
    blocks_before = [r.id for r in _ledger(engine) if r.entry == "block"]
    if recovery == "stale_reconciliation":
        later = SpendGuard(engine, now=lambda: reserved.created_at + timedelta(days=40))
        assert later.reconcile_stale(older_than=timedelta(days=1)) == [reserved.id]
    else:
        nxt = Recorder(reply(200, openai_ok(VALID)))
        call = _openai_route_call(
            engine, seat="seat-b", model="gpt-6.2-sol", transport=nxt.transport
        )
        if case == "never_connected":
            call()
            assert len(nxt.requests) == 1
        else:  # the account is blocked by the other worker's stop
            with pytest.raises(BudgetExceeded, match="blocked"):
                call()
            assert nxt.requests == []
    closing = [r for r in _ledger(engine) if r.reservation_id == reserved.id]
    assert [(r.entry, Decimal(r.usd)) for r in closing] == [("release", Decimal(0))]
    assert [r.id for r in _ledger(engine) if r.entry == "block"] == blocks_before
    # Noted in the archived attempt before the release that failed: what recovery released.
    (record,) = [r for r in rawlog.read(rawlog.log_path()) if r["seat"] == "seat-a"]
    expected = (
        "not sent: ConnectError" if case == "never_connected" else "billing stop before dispatch"
    )
    assert record["response"]["released"] == expected and record.get("usd") is None
    assert closing[0].reason is not None and expected in closing[0].reason
