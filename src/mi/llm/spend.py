"""Fail-closed USD money guard for paid API calls, sync and batch (Q9b, Q9d).

Every paid call is bracketed by the append-only ``llm_cost_ledger``:

1. :meth:`SpendGuard.reserve` estimates the cost (rendered prompt bytes + max output tokens at
   full input price) and refuses with :class:`~mi.llm.types.BudgetExceeded` when the model has
   no price, the account's monthly budget is 0/disabled, the account is blocked for the month,
   or the reservation would exceed the account's monthly budget or the seat's weekly USD cap.
2. :meth:`SpendGuard.settle` records the actual cost from the provider's usage, or
   :meth:`SpendGuard.release` frees a reservation whose call was never billed. Each
   reservation closes at most once (a partial unique index), so a restart cannot double-charge.

Spend of an account in a month = settled USD + USD still reserved. Periods are UTC calendar
months and ISO weeks. A provider bills a synchronous call at some moment between its
reservation (made right before dispatch) and the moment MI observes the outcome, so a
settlement counts in every month and ISO week of that span: a call that crosses midnight at a
month or week boundary counts in both periods (fail closed), never only in the later one.

Provider Batch API requests (``delivery="batch"``, ``mi.llm.batch_api``) use the same ledger,
budgets and caps: each request line is reserved before its job is submitted (at batch prices),
stays reserved (counted as spend) while the job is submitted but unsettled, and is settled from
its own usage at the batch rates when its result is ingested. A batch reservation is linked to
its request (``batch_request_id``); its settlement counts in every period from the
reservation's to the one its result was observed (or completed) in, like a sync call's.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import Engine, and_, exists, func, or_, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, aliased

from mi.core.guard import DataRootError
from mi.core.ids import uuid7
from mi.db.models import LLMBatchJob, LLMBatchRequest, LLMCall, LLMCostLedger
from mi.llm import rawlog
from mi.llm.pricing import ModelPrice, PriceTable, PricingError, load_price_table
from mi.llm.sandbox import data_root, read_private, write_private
from mi.llm.secrets import redact, safe_metadata
from mi.llm.types import BudgetExceeded, LLMError, SandboxError
from mi.llm.usage import TokenUsage

BUDGETS_RELPATH = "etc/llm_budgets.yaml"
# Reservations and account blocks share one lock so budget checks see a consistent block.
_ADVISORY_LOCK_KEY = 0x4D49_5139  # "MIQ9"


class BudgetConfigError(LLMError, ValueError):
    """``etc/llm_budgets.yaml`` is malformed."""


@dataclass(frozen=True)
class Budgets:
    """Monthly USD budget per provider account. Missing or 0 means the account is disabled."""

    monthly_usd: Mapping[str, Decimal] = field(default_factory=dict)

    def monthly(self, account: str) -> Decimal:
        return self.monthly_usd.get(account, Decimal(0))

    @classmethod
    def from_mapping(cls, data: Any) -> Budgets:
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise BudgetConfigError("llm_budgets.yaml must be a mapping")
        unknown = set(data) - {"version", "monthly_usd"}
        if unknown:
            raise BudgetConfigError(f"llm_budgets.yaml: unknown keys {sorted(unknown)}")
        raw = data.get("monthly_usd") or {}
        if not isinstance(raw, Mapping):
            raise BudgetConfigError("monthly_usd must map account -> USD")
        out: dict[str, Decimal] = {}
        for account, value in raw.items():
            if isinstance(value, bool) or not isinstance(value, int | float | str):
                raise BudgetConfigError(f"monthly_usd.{account} must be a number")
            try:
                amount = Decimal(str(value))
            except ArithmeticError as exc:
                raise BudgetConfigError(f"monthly_usd.{account} must be a number") from exc
            if not amount.is_finite() or amount < 0:
                raise BudgetConfigError(f"monthly_usd.{account} must be >= 0")
            out[str(account)] = amount
        return cls(out)

    @classmethod
    def from_yaml(cls, text_: str) -> Budgets:
        try:
            return cls.from_mapping(yaml.safe_load(text_))
        except yaml.YAMLError as exc:
            raise BudgetConfigError(f"invalid YAML in llm_budgets.yaml: {exc}") from exc


def packaged_budgets() -> Budgets:
    text_ = resources.files("mi.llm").joinpath("budgets.yaml").read_text(encoding="utf-8")
    return Budgets.from_yaml(text_)


def load_budgets(root: Path | None = None) -> Budgets:
    """The owner's ``etc/llm_budgets.yaml`` when present, else the packaged defaults."""
    root = root or data_root()
    try:
        raw = read_private(root, BUDGETS_RELPATH)
    except (SandboxError, OSError) as exc:  # a symlink, a directory, ...
        raise BudgetConfigError(f"{BUDGETS_RELPATH}: {exc}") from exc
    return Budgets.from_yaml(raw) if raw is not None else packaged_budgets()


def period_month(moment: datetime) -> str:
    return f"{moment.astimezone(UTC):%Y-%m}"


def period_week(moment: datetime) -> str:
    year, week, _ = moment.astimezone(UTC).isocalendar()
    return f"{year}-W{week:02d}"


@dataclass(frozen=True)
class Reservation:
    id: uuid.UUID
    account: str
    provider: str
    model: str
    seat: str | None
    run_id: str | None
    delivery: str
    usd: Decimal
    price_version: str
    period_month: str
    period_week: str


@dataclass(frozen=True)
class AccountSpend:
    account: str
    month: str
    budget_usd: Decimal
    settled_usd: Decimal
    reserved_usd: Decimal
    blocked: bool
    block_reason: str | None = None

    @property
    def spent_usd(self) -> Decimal:
        return self.settled_usd + self.reserved_usd

    @property
    def remaining_usd(self) -> Decimal:
        return max(Decimal(0), self.budget_usd - self.spent_usd)


@dataclass(frozen=True)
class SeatSpend:
    seat: str
    week: str
    month: str
    week_usd: Decimal
    month_usd: Decimal


@dataclass(frozen=True)
class SpendSummary:
    month: str
    week: str
    price_version: str
    accounts: tuple[AccountSpend, ...]
    seats: tuple[SeatSpend, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "month": self.month,
            "week": self.week,
            "price_version": self.price_version,
            "accounts": [
                {
                    "account": a.account,
                    "budget_usd": str(a.budget_usd),
                    "settled_usd": str(a.settled_usd),
                    "reserved_usd": str(a.reserved_usd),
                    "spent_usd": str(a.spent_usd),
                    "remaining_usd": str(a.remaining_usd),
                    "blocked": a.blocked,
                    "block_reason": a.block_reason,
                }
                for a in self.accounts
            ],
            "seats": [
                {
                    "seat": s.seat,
                    "week": s.week,
                    "week_usd": str(s.week_usd),
                    "month_usd": str(s.month_usd),
                }
                for s in self.seats
            ],
        }


class SpendGuard:
    """Reserve/settle/release against the ledger. ``now`` is injectable for tests."""

    def __init__(
        self,
        engine: Engine,
        *,
        prices: PriceTable | None = None,
        budgets: Budgets | None = None,
        now: Any = None,
    ) -> None:
        self.engine = engine
        self._prices = prices
        self._budgets = budgets
        self._now = now

    @property
    def prices(self) -> PriceTable:
        if self._prices is None:
            self._prices = load_price_table()
        return self._prices

    @property
    def budgets(self) -> Budgets:
        if self._budgets is None:
            self._budgets = load_budgets()
        return self._budgets

    def now(self) -> datetime:
        return (self._now() if callable(self._now) else datetime.now(UTC)).astimezone(UTC)

    def price(self, provider_account: str, model: str) -> ModelPrice:
        try:
            return self.prices.price(provider_account, model)
        except PricingError as exc:
            raise BudgetExceeded(str(exc)) from exc

    # --- reserve / settle / release --------------------------------------------------------

    def reserve(
        self,
        *,
        account: str,
        provider: str,
        model: str,
        estimate: TokenUsage,
        seat: str | None = None,
        run_id: str | None = None,
        seat_weekly_usd_cap: Decimal | None = None,
        call_id: uuid.UUID | None = None,
        request_id: str | None = None,
        documents: Sequence[Mapping[str, Any]] = (),
        delivery: str = "sync",
        batch_request_id: uuid.UUID | None = None,
    ) -> Reservation:
        """Insert a reservation for one call (``delivery="sync"``) or one Batch API request
        line (``delivery="batch"``, priced at the provider's batch rates, linked to its
        ``batch_request_id``), or raise BudgetExceeded without touching the ledger.

        ``request_id`` and ``documents`` (``{"id", "content_version", "text_sha256"}`` of the
        documents the call is for) make the reservation the durable record of what may be
        dispatched: a paid call whose reply is never recorded still counts against the seat's
        weekly document cap and holds its documents until it is resolved."""
        if delivery not in ("sync", "batch"):
            raise LLMError(f"unknown delivery {delivery!r}")
        price = self.price(account, model)
        try:
            price.check_bounded(estimate)
        except PricingError as exc:
            raise BudgetExceeded(str(exc)) from exc
        usd = price.upper_bound_cost(estimate, delivery=delivery)
        budget = self.budgets.monthly(account)
        with Session(self.engine) as session, session.begin():
            session.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": _ADVISORY_LOCK_KEY})
            moment = self.now()
            month, week = period_month(moment), period_week(moment)
            if budget <= 0:
                raise BudgetExceeded(
                    f"{account}: monthly USD budget is 0 (disabled); set monthly_usd.{account} "
                    f"in {BUDGETS_RELPATH}"
                )
            _require_unblocked(session, account, month)
            spent = _account_spent(session, account, month)
            if spent + usd > budget:
                raise BudgetExceeded(
                    f"{account}: reserving ${usd} would exceed the {month} budget "
                    f"(${spent} of ${budget} spent or reserved)"
                )
            if seat is not None and seat_weekly_usd_cap is not None:
                seat_spent = _seat_spent(session, seat, week)
                if seat_spent + usd > seat_weekly_usd_cap:
                    raise BudgetExceeded(
                        f"seat {seat}: reserving ${usd} would exceed its weekly cap "
                        f"(${seat_spent} of ${seat_weekly_usd_cap} in {week})"
                    )
            # The id is kept outside the ORM row: committing expires the row's attributes, and
            # the session is closed by the time the Reservation is built.
            reservation_id = uuid7()
            row = LLMCostLedger(
                id=reservation_id,
                entry="reserve",
                account=account,
                provider=provider,
                model=model,
                seat=seat,
                run_id=run_id,
                request_id=request_id,
                delivery=delivery,
                call_id=call_id,
                document_refs=_jsonb_safe([dict(ref) for ref in documents]),
                batch_request_id=batch_request_id,
                usd=usd,
                price_version=self.prices.version,
                period_month=month,
                period_week=week,
                **_token_columns(estimate),
            )
            session.add(row)
        return Reservation(
            id=reservation_id,
            account=account,
            provider=provider,
            model=model,
            seat=seat,
            run_id=run_id,
            delivery=delivery,
            usd=usd,
            price_version=self.prices.version,
            period_month=month,
            period_week=week,
        )

    def settle(
        self,
        reservation: Reservation | uuid.UUID,
        usage: TokenUsage,
        *,
        provider_request_id: str | None = None,
        call_id: uuid.UUID | None = None,
        price: ModelPrice | None = None,
        price_version: str | None = None,
        at_reserved: bool = False,
        billed_at: datetime | None = None,
        provider_batch_id: str | None = None,
        possibly_billed_since: datetime | None = None,
    ) -> Decimal:
        """Record the actual cost; idempotent (a closed reservation returns its recorded USD).
        ``provider_batch_id`` names the provider batch a batch request was billed in.

        ``at_reserved`` charges the full reserved upper bound: for ambiguous outcomes (timeouts,
        errors after sending, 5xx, replies without usage) where the provider may have billed.

        ``price``/``price_version`` settle at the rates the call was priced at (loaded once per
        call; a batch job persists the rates of its submission) instead of re-reading the price
        table; a batch reservation is charged at their batch rates. ``billed_at`` (default:
        now) is when the outcome was observed (or, for a batch request, completed); the charge
        counts in every period from the reservation's to ``billed_at``'s. A batch request's
        provider timestamps can prove it ran no earlier than ``possibly_billed_since`` (its
        batch's creation, or exactly at ``billed_at``): the charge then counts from that
        moment's periods, never before the reservation's."""
        try:
            with Session(self.engine) as session, session.begin():
                reserve = _reserve_row(session, reservation)
                closed = _close_row(session, reserve.id)
                if closed is not None:
                    return _closed_usd(closed)
                usd = self._charge(reserve, usage, price, at_reserved)
                session.add(
                    _close(
                        reserve,
                        "settle",
                        billed_at=billed_at or self.now(),
                        possibly_billed_since=possibly_billed_since,
                        usd=usd,
                        usage=usage,
                        price_version=(
                            (price_version or reserve.price_version)
                            if price
                            else self.prices.version
                        ),
                        provider_request_id=provider_request_id,
                        provider_batch_id=provider_batch_id,
                        call_id=call_id,
                    )
                )
        except IntegrityError as exc:  # a concurrent settle/release closed it first
            return _closed_usd(self._closed_by_race(reservation, exc))
        return usd

    def settlement_amount(
        self,
        reservation: uuid.UUID,
        usage: TokenUsage,
        *,
        price: ModelPrice | None,
        at_reserved: bool,
    ) -> Decimal:
        """What :meth:`settle` would charge (or the recorded charge of a closed reservation):
        a batch call record publishes it before the reservation is closed."""
        with Session(self.engine) as session:
            reserve = _reserve_row(session, reservation)
            closed = _close_row(session, reserve.id)
            if closed is not None:
                return _closed_usd(closed)
            return self._charge(reserve, usage, price, at_reserved)

    def _charge(
        self, reserve: LLMCostLedger, usage: TokenUsage, price: ModelPrice | None, at_reserved: bool
    ) -> Decimal:
        if at_reserved:
            return Decimal(reserve.usd)
        rates = price or self.price(reserve.account, reserve.model)
        return rates.cost(usage, delivery=reserve.delivery)

    def release(
        self,
        reservation: Reservation | uuid.UUID,
        reason: str,
        *,
        provider_batch_id: str | None = None,
    ) -> None:
        """Free a reservation whose call was never billed; idempotent."""
        try:
            with Session(self.engine) as session, session.begin():
                reserve = _reserve_row(session, reservation)
                if _close_row(session, reserve.id) is None:
                    session.add(
                        _close(
                            reserve,
                            "release",
                            usd=Decimal(0),
                            reason=redact(reason),
                            provider_batch_id=provider_batch_id,
                        )
                    )
        except IntegrityError as exc:
            self._closed_by_race(reservation, exc)

    def _closed_by_race(
        self, reservation: Reservation | uuid.UUID, exc: IntegrityError
    ) -> LLMCostLedger:
        rid = reservation.id if isinstance(reservation, Reservation) else reservation
        with Session(self.engine) as session:
            closed = _close_row(session, rid)
        if closed is None:  # not the one-close-per-reservation index: a real error
            raise exc
        return closed

    def reconcile_stale(self, *, older_than: timedelta) -> list[uuid.UUID]:
        """Close sync reservations left open by a crashed worker or a failed ledger write.

        Use the archived or indexed charge when available, and release a request whose archived
        attempt notes that the provider rejected it (writing a billing stop it noted but could
        not write). Otherwise charge the estimate across the possible execution periods.
        """
        now = self.now()
        cutoff = now - older_than
        closed = aliased(LLMCostLedger)
        with Session(self.engine) as session:
            stale = list(
                session.scalars(
                    select(LLMCostLedger).where(
                        LLMCostLedger.entry == "reserve",
                        LLMCostLedger.delivery == "sync",
                        LLMCostLedger.created_at < cutoff,
                        ~exists().where(
                            closed.reservation_id == LLMCostLedger.id,
                            closed.entry.in_(("settle", "release")),
                        ),
                    )
                )
            )
        archived = {reserve.id: call for reserve, call in rawlog.read_sync_calls(stale)}
        return [row.id for row in stale if self._reconcile_sync(row.id, archived.get(row.id), now)]

    def reconcile_sync_reply(self, reservation_id: uuid.UUID, call: Mapping[str, Any]) -> None:
        """Close from a verified archive record even when the reservation is still fresh: at the
        charge it notes, or released when it notes a request that was never billed; a billing
        stop it notes but could not write is written first (any status, 4xx or 5xx)."""
        if (
            call.get("usd") is not None
            or _archived_release(call) is not None
            or _unwritten_billing_stop(call) is not None
        ):
            self._reconcile_sync(reservation_id, call, self.now())

    def recover_account(self, account: str) -> None:
        """Before a reservation on ``account`` (every paid path: any seat, provider, model or
        route): close the account's open sync reservations whose archived attempt settles them,
        writing a billing stop such an attempt notes but could not write, and write a billing
        stop that a prepared batch job's upload or create notes but could not write (its job is
        released by batch recovery).

        A failed block, release or settlement leaves its outcome only in the call log (or the
        batch job's stop note, :func:`note_batch_stop`); this makes
        the provider-wide stop effective for every route at once instead of only the seat that
        hit it. Call it outside any transaction: writing a stop takes the account's exclusive
        lock and the global lock (``_lock_for_mark``), so two workers recovering the same attempt
        write once. An archive that cannot be read refuses the call (fail closed)."""
        month = period_month(self.now())
        with Session(self.engine) as session:
            pending = _open_sync_reservations(session, account, month)
            creates = _open_batch_creates(session, account, month)
        for reserve, call in _archived_attempts(account, pending):
            self.reconcile_sync_reply(reserve.id, call)
        # A batch create the provider refused for billing notes the stop beside the job's request
        # lines before the block; its job stays prepared (reservations open) until recovery.
        for lines_path, reserved_at in creates:
            self.recover_batch_stop(account, lines_path, reserved_at)

    def recover_batch_stop(self, account: str, lines_path: str, reserved_at: datetime) -> None:
        """Write the billing stop a batch job's upload or create noted (:func:`note_batch_stop`)
        but did not write, for the month the provider reported it (``reserved_at`` when the
        note has no time), unless the account was blocked or unblocked for that month since:
        block()'s locks, so two workers recovering the same note write once. A note that cannot
        be read refuses the call (fail closed)."""
        stop = _noted_batch_stop(account, lines_path)
        if stop is None:
            return
        reason, at = stop
        moment = at or reserved_at
        with Session(self.engine) as session, session.begin():
            _lock_for_mark(session, account)
            if not _marked_since(session, account, moment):
                session.add(
                    _mark_row(
                        account, "block", f"{reason} (recovered from the batch create note)", moment
                    )
                )

    def _reconcile_sync(
        self, reservation_id: uuid.UUID, call: Mapping[str, Any] | None, now: datetime
    ) -> bool:
        """Close a reservation from its archived attempt (``call``), its call index or its
        estimate. A billing stop the attempt notes but could not write is written first, in the
        same transaction, for the month the provider reported it."""
        stop = _unwritten_billing_stop(call)
        try:
            with Session(self.engine) as session, session.begin():
                reserve = _reserve_row(session, reservation_id)
                if stop is not None:
                    _lock_for_mark(session, reserve.account)  # block()'s lock order
                if _close_row(session, reserve.id) is not None:
                    return False
                if stop is not None:
                    reason, at = stop
                    moment = at or reserve.created_at
                    if not _marked_since(session, reserve.account, moment):
                        session.add(
                            _mark_row(
                                reserve.account,
                                "block",
                                f"{reason} (recovered from the archived attempt)",
                                moment,
                            )
                        )
                indexed = session.get(LLMCall, reserve.call_id) if reserve.call_id else None
                session.add(_reconciled_sync(reserve, call, indexed, now))
        except IntegrityError as exc:
            self._closed_by_race(reservation_id, exc)
            return False
        return True

    @contextmanager
    def paid_dispatch(self, account: str, reservation: uuid.UUID | None = None) -> Iterator[None]:
        """Hold the account's spend lock from the block check through the provider send.

        The check covers the account's committed block and a billing stop that another open
        reservation's archived attempt, or a prepared batch job's create, notes but could not
        write (``reservation``, the call's own, is not one of them): a call that reserved, or recovered the account, before that
        stop was archived is refused here instead of sending. It only reads, so it never waits
        on itself; :meth:`recover_account` writes the block before the next reservation.

        Classify HTTP responses after exiting. Billing block writers take the exclusive
        account lock before the global budget lock; dispatch never takes the global lock.
        """
        with Session(self.engine) as session, session.begin():
            session.execute(
                text("SELECT pg_advisory_xact_lock_shared(:k, hashtext(:account))"),
                {"k": _ADVISORY_LOCK_KEY, "account": account},
            )
            month = period_month(self.now())
            _require_unblocked(session, account, month)
            _require_no_archived_stop(session, account, month, exclude=reservation)
            yield

    def block(
        self,
        account: str,
        reason: str,
        *,
        at: datetime | None = None,
        batch_request_id: uuid.UUID | None = None,
        provider_batch_id: str | None = None,
    ) -> None:
        """Stop an account for the month of ``at`` (default: now), after a billing or
        insufficient-quota error the provider reported then.

        A billing error a provider batch reported (``provider_batch_id``) or one of its
        requests reported (``batch_request_id``) stops the account once: polling the same
        batch again (or after the owner unblocked the month) never writes it again."""
        self._mark(
            account,
            "block",
            reason,
            at=at,
            batch_request_id=batch_request_id,
            provider_batch_id=provider_batch_id,
        )

    def unblock(self, account: str, reason: str) -> None:
        self._mark(account, "unblock", reason)

    def blocked(self, account: str) -> bool:
        """Whether ``account`` is stopped for the current month: its latest block or unblock of
        the month is a block."""
        with Session(self.engine) as session:
            return _blocked(session, account, period_month(self.now()))[0]

    def _mark(
        self,
        account: str,
        entry: str,
        reason: str,
        *,
        at: datetime | None = None,
        batch_request_id: uuid.UUID | None = None,
        provider_batch_id: str | None = None,
    ) -> None:
        moment = at or self.now()
        batch_event = batch_request_id is not None or provider_batch_id is not None
        with Session(self.engine) as session, session.begin():
            _lock_for_mark(session, account)
            if batch_event and session.scalar(
                select(
                    exists().where(
                        LLMCostLedger.entry == "block",
                        LLMCostLedger.account == account,
                        _same(LLMCostLedger.batch_request_id, batch_request_id),
                        _same(LLMCostLedger.provider_batch_id, provider_batch_id),
                    )
                )
            ):
                return
            session.add(
                _mark_row(
                    account,
                    entry,
                    reason,
                    moment,
                    batch_request_id=batch_request_id,
                    provider_batch_id=provider_batch_id,
                )
            )

    # --- reporting --------------------------------------------------------------------------

    def summary(self, month: str | None = None) -> SpendSummary:
        moment = self.now()
        month = month or period_month(moment)
        week = period_week(moment)
        with Session(self.engine) as session:
            accounts_seen = set(
                session.scalars(
                    select(LLMCostLedger.account)
                    .where(
                        or_(
                            LLMCostLedger.period_month == month,
                            *_period_spend(LLMCostLedger.period_month, month),
                        )
                    )
                    .distinct()
                )
            )
            accounts = sorted(accounts_seen | set(self.budgets.monthly_usd))
            rows = []
            for account in accounts:
                blocked, reason = _blocked(session, account, month)
                settled, reserved = _account_parts(session, account, month)
                rows.append(
                    AccountSpend(
                        account=account,
                        month=month,
                        budget_usd=self.budgets.monthly(account),
                        settled_usd=settled,
                        reserved_usd=reserved,
                        blocked=blocked,
                        block_reason=reason,
                    )
                )
            seats = sorted(
                s
                for s in session.scalars(
                    select(LLMCostLedger.seat)
                    .where(
                        or_(
                            LLMCostLedger.period_month == month,
                            LLMCostLedger.period_week == week,
                            *_period_spend(LLMCostLedger.period_month, month),
                            *_period_spend(LLMCostLedger.period_week, week),
                        ),
                        LLMCostLedger.seat.is_not(None),
                    )
                    .distinct()
                )
                if s
            )
            seat_rows = tuple(
                SeatSpend(
                    seat=s,
                    week=week,
                    month=month,
                    week_usd=_seat_spent(session, s, week),
                    month_usd=_seat_spent(session, s, month, monthly=True),
                )
                for s in seats
            )
            seat_rows = tuple(r for r in seat_rows if r.week_usd or r.month_usd)
        return SpendSummary(month, week, self.prices.version, tuple(rows), seat_rows)

    def seat_week_spent(self, seat: str) -> Decimal:
        with Session(self.engine) as session:
            return _seat_spent(session, seat, period_week(self.now()))


# --- ledger queries ---------------------------------------------------------------------------


def _lock_for_mark(session: Session, account: str) -> None:
    """The locks a block or unblock takes: the account's dispatch lock (exclusive, so no send
    on the account is in flight), then the global reservation lock (a reservation that already
    read the old block state finishes checking capacity before the block can commit and the
    failed call can release its capacity)."""
    session.execute(
        text("SELECT pg_advisory_xact_lock(:k, hashtext(:account))"),
        {"k": _ADVISORY_LOCK_KEY, "account": account},
    )
    session.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": _ADVISORY_LOCK_KEY})


def _same(column: Any, value: Any) -> Any:
    return column.is_(None) if value is None else column == value


def _mark_row(
    account: str,
    entry: str,
    reason: str,
    moment: datetime,
    *,
    batch_request_id: uuid.UUID | None = None,
    provider_batch_id: str | None = None,
) -> LLMCostLedger:
    batch_event = batch_request_id is not None or provider_batch_id is not None
    return LLMCostLedger(
        id=uuid7(),
        entry=entry,
        account=account,
        provider=account,
        model="*",
        delivery="batch" if batch_event else "sync",
        batch_request_id=batch_request_id,
        provider_batch_id=provider_batch_id,
        period_month=period_month(moment),
        period_week=period_week(moment),
        reason=redact(reason)[:2000],
    )


def _marked_since(session: Session, account: str, moment: datetime) -> bool:
    """Whether a block or unblock of ``account`` for the month of ``moment`` was written at or
    after ``moment``: the stop was written after all, or the owner has lifted it since.

    Only marks of that month count, as in :func:`_blocked`: recovering an earlier month's stop
    writes its block now (stamped after a stop of this month noted meanwhile), and that block
    neither stops nor lifts this month."""
    return bool(
        session.scalar(
            select(
                exists().where(
                    LLMCostLedger.account == account,
                    LLMCostLedger.period_month == period_month(moment),
                    LLMCostLedger.entry.in_(("block", "unblock")),
                    LLMCostLedger.created_at >= moment,
                )
            )
        )
    )


def _previous_month(month: str) -> str:
    year, number = (int(part) for part in month.split("-"))
    return f"{year - 1}-12" if number == 1 else f"{year}-{number - 1:02d}"


def _open_sync_reservations(
    session: Session, account: str, month: str, *, exclude: uuid.UUID | None = None
) -> list[LLMCostLedger]:
    """``account``'s open sync reservations of any seat, provider or model, reserved in
    ``month`` or the month before: a call is answered within its timeout of its reservation, so
    only these can note a billing stop for ``month``. Older ones are left to stale
    reconciliation."""
    closed = aliased(LLMCostLedger)
    query = select(LLMCostLedger).where(
        LLMCostLedger.entry == "reserve",
        LLMCostLedger.account == account,
        LLMCostLedger.delivery == "sync",
        LLMCostLedger.call_id.is_not(None),
        LLMCostLedger.period_month >= _previous_month(month),
        ~exists().where(
            closed.reservation_id == LLMCostLedger.id,
            closed.entry.in_(("settle", "release")),
        ),
    )
    if exclude is not None:
        query = query.where(LLMCostLedger.id != exclude)
    return list(session.scalars(query.order_by(LLMCostLedger.created_at, LLMCostLedger.id)))


def _archived_attempts(
    account: str, reservations: Sequence[LLMCostLedger]
) -> list[tuple[LLMCostLedger, dict[str, Any]]]:
    """The archived attempts of ``reservations``. An archive that cannot be read may hide a
    billing stop of the account, so it refuses the call (BudgetExceeded, fail closed)."""
    if not reservations:
        return []
    try:
        return list(rawlog.read_sync_calls(reservations))
    except (OSError, SandboxError) as exc:
        raise BudgetExceeded(
            f"{account}: refused: the call archive of the account's open reservations cannot "
            f"be read ({type(exc).__name__}); it may note a billing stop of the account"
        ) from exc


def _require_no_archived_stop(
    session: Session, account: str, month: str, *, exclude: uuid.UUID | None
) -> None:
    """Refuse when another open reservation's archived attempt, or a prepared batch job's
    create (:func:`note_batch_stop`), notes a billing stop in ``month`` that is not written yet, unless the account was blocked or unblocked for
    ``month`` since (the same rule :meth:`SpendGuard._reconcile_sync` writes the stop by)."""
    pending = _open_sync_reservations(session, account, month, exclude=exclude)
    noted = [
        (stop, reserve.created_at, "an archived attempt")
        for reserve, call in _archived_attempts(account, pending)
        if (stop := _unwritten_billing_stop(call)) is not None
    ]
    noted += [
        (stop, reserved_at, "a prepared batch job's create")
        for lines_path, reserved_at in _open_batch_creates(session, account, month)
        if (stop := _noted_batch_stop(account, lines_path)) is not None
    ]
    for (reason, at), reserved_at, source in noted:
        moment = at or reserved_at
        if period_month(moment) == month and not _marked_since(session, account, moment):
            raise BudgetExceeded(
                f"{account}: blocked for {month}: {reason} (noted by {source} whose block was "
                "not written; it is written before the next reservation)"
            )


def batch_stop_note_path(lines_path: str) -> str:
    """Where a batch job's create notes a billing stop: beside its request lines."""
    return f"{lines_path.removesuffix('.jsonl')}.billing-stop.json"


def note_batch_stop(
    lines_path: str,
    reason: str,
    at: datetime,
    status: int,
    *,
    blocked: bool = False,
    stage: str | None = None,
) -> None:
    """Note (durably, under the guarded data root) that the provider refused the job's upload or
    create with a billing error, before the account block is written (``blocked`` once it is):
    a failed block leaves the stop here for :meth:`SpendGuard.recover_account` and the dispatch
    check, as a sync call's archived attempt does. ``stage`` is the request refused (``upload``:
    the create was never sent; ``create``)."""
    note: dict[str, Any] = {
        "reason": redact(reason),
        "at": at.isoformat(),
        "status": status,
        "blocked": blocked,
    }
    if stage is not None:
        note["stage"] = stage
    write_private(data_root(), batch_stop_note_path(lines_path), json.dumps(note), durable=True)


# What reading a batch job's note can raise: the file (OSError, a symlink: SandboxError, bytes
# that are not UTF-8) or the guarded data root itself (unmounted, read-only: DataRootError).
BATCH_NOTE_READ_ERRORS = (OSError, SandboxError, UnicodeDecodeError, DataRootError)


def read_batch_stop_note(lines_path: str) -> dict[str, Any] | None:
    """The job's billing stop note, if any. A note that is not a JSON object still notes a stop
    (fail closed); a read error (``BATCH_NOTE_READ_ERRORS``) is raised."""
    text_ = read_private(data_root(), batch_stop_note_path(lines_path))
    if text_ is None:
        return None
    try:
        note = json.loads(text_)
    except ValueError:
        note = None
    return note if isinstance(note, dict) else {"reason": "billing stop (unreadable note)"}


def _noted_batch_stop(account: str, lines_path: str) -> tuple[str, datetime | None] | None:
    """``(reason, when)`` of a billing stop the job's create notes but did not write. A note
    that cannot be read (including a guarded data root that is unavailable) may hide the stop,
    so it refuses the call (fail closed)."""
    try:
        note = read_batch_stop_note(lines_path)
    except BATCH_NOTE_READ_ERRORS as exc:
        raise BudgetExceeded(
            f"{account}: refused: the billing stop note of a prepared batch job cannot be read "
            f"({type(exc).__name__}); it may note a billing stop of the account"
        ) from exc
    return _unwritten_billing_stop({"response": {"billing_stop": note}}) if note else None


def _open_batch_creates(session: Session, account: str, month: str) -> list[tuple[str, datetime]]:
    """Request-lines paths of ``account``'s prepared, unsubmitted batch jobs with an open
    reservation from ``month`` or the month before (with their earliest one): only their create
    can have noted a billing stop not written yet. Whatever moves such a job on writes its noted
    stop first (every release of an attempted job, in ``mi.llm.batch_api._release_job``, which
    refuses the release when it cannot; adopting it, in batch recovery, ``cancel`` or ``adopt``;
    estimate settlement), so a failed, cancelled or submitted job's create wrote its stop, or
    never got one."""
    closed = aliased(LLMCostLedger)
    query = (
        select(LLMBatchJob.request_lines_path, func.min(LLMCostLedger.created_at))
        .join(LLMBatchRequest, LLMBatchRequest.job_id == LLMBatchJob.id)
        .join(LLMCostLedger, LLMCostLedger.batch_request_id == LLMBatchRequest.id)
        .where(
            LLMBatchJob.account == account,
            LLMBatchJob.status == "prepared",
            LLMBatchJob.provider_batch_id.is_(None),
            LLMCostLedger.entry == "reserve",
            LLMCostLedger.account == account,
            LLMCostLedger.delivery == "batch",
            LLMCostLedger.period_month >= _previous_month(month),
            ~exists().where(
                closed.reservation_id == LLMCostLedger.id,
                closed.entry.in_(("settle", "release")),
            ),
        )
        .group_by(LLMBatchJob.id, LLMBatchJob.request_lines_path)
        .order_by(func.min(LLMCostLedger.created_at), LLMBatchJob.id)
    )
    return [(path, at) for path, at in session.execute(query)]


def _archived_response(call: Mapping[str, Any] | None) -> Mapping[str, Any]:
    response = call.get("response") if call else None
    return response if isinstance(response, Mapping) else {}


def _archived_release(call: Mapping[str, Any] | None) -> str | None:
    """Why the archived attempt's request was released: it was never billed, because it was
    never sent (refused before dispatch, or no connection) or the provider rejected it before
    inference (an HTTP 4xx)."""
    released = _archived_response(call).get("released")
    return released if isinstance(released, str) and released else None


def _unwritten_billing_stop(
    call: Mapping[str, Any] | None,
) -> tuple[str, datetime | None] | None:
    """``(reason, when)`` of a billing stop the archived attempt notes but did not write."""
    stop = _archived_response(call).get("billing_stop")
    if not isinstance(stop, Mapping) or stop.get("blocked"):
        return None
    try:
        at: datetime | None = datetime.fromisoformat(str(stop.get("at")))
    except ValueError:
        at = None
    if at is not None and at.tzinfo is None:
        at = at.replace(tzinfo=UTC)
    return str(stop.get("reason") or "billing stop"), at


def _reconciled_sync(
    reserve: LLMCostLedger,
    call: Mapping[str, Any] | None,
    indexed: LLMCall | None,
    now: datetime,
) -> LLMCostLedger:
    released = _archived_release(call)
    if released is not None:
        return _close(
            reserve,
            "release",
            usd=Decimal(0),
            reason=redact(f"{released}: never billed (released from the archived attempt)"),
        )
    if call and call.get("usd") is not None:
        response = call["response"]
        stamp = response.get("billed_at")
        billed_at = datetime.fromisoformat(stamp) if stamp else None
        return _close(
            reserve,
            "settle",
            billed_at=billed_at or now,
            usd=Decimal(call["usd"]),
            usage=TokenUsage.from_dict(call.get("usage")),
            price_version=call.get("price_version"),
            provider_request_id=call.get("provider_request_id"),
            reason="stale sync reservation reconciled from its archive",
        )
    if indexed is not None and indexed.usd is not None:
        return _close(
            reserve,
            "settle",
            billed_at=indexed.created_at,
            usd=Decimal(indexed.usd),
            usage=_row_usage(indexed),
            price_version=indexed.price_version,
            provider_request_id=indexed.provider_request_id,
            reason="stale sync reservation reconciled from its call index",
        )
    return _close(
        reserve,
        "settle",
        billed_at=now,
        usd=Decimal(reserve.usd),
        usage=_row_usage(reserve),
        reason="stale sync reservation settled at its estimate",
    )


def _jsonb_safe(value: Any) -> Any:
    """``value`` redacted, with every NUL (which JSONB rejects) replaced by U+FFFD."""
    return _without_nul(redact(value))


def _without_nul(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace("\x00", "\ufffd")
    if isinstance(value, Mapping):
        return {_without_nul(k): _without_nul(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_without_nul(v) for v in value]
    return value


def _row_usage(row: LLMCostLedger | LLMCall) -> TokenUsage:
    return TokenUsage(
        input=row.input_tokens or 0,
        cache_read=row.cache_read_tokens or 0,
        cache_write=row.cache_write_tokens or 0,
        output=row.output_tokens or 0,
        reasoning=row.reasoning_tokens or 0,
    )


def _token_columns(usage: TokenUsage) -> dict[str, int]:
    return {
        "input_tokens": usage.input,
        "cache_read_tokens": usage.cache_read,
        "cache_write_tokens": usage.cache_write,
        "output_tokens": usage.output,
        "reasoning_tokens": usage.reasoning,
    }


def _reserve_row(session: Session, reservation: Reservation | uuid.UUID) -> LLMCostLedger:
    rid = reservation.id if isinstance(reservation, Reservation) else reservation
    row = session.get(LLMCostLedger, rid)
    if row is None or row.entry != "reserve":
        raise LLMError(f"unknown cost reservation {rid}")
    return row


def _closed_usd(closed: LLMCostLedger) -> Decimal:
    return Decimal(closed.usd) if closed.entry == "settle" else Decimal(0)


def _close_row(session: Session, reservation_id: uuid.UUID) -> LLMCostLedger | None:
    return session.scalars(
        select(LLMCostLedger).where(
            LLMCostLedger.reservation_id == reservation_id,
            LLMCostLedger.entry.in_(("settle", "release")),
        )
    ).first()


def _close(
    reserve: LLMCostLedger,
    entry: str,
    *,
    usd: Decimal,
    billed_at: datetime | None = None,
    possibly_billed_since: datetime | None = None,
    usage: TokenUsage | None = None,
    price_version: str | None = None,
    provider_request_id: str | None = None,
    provider_batch_id: str | None = None,
    call_id: uuid.UUID | None = None,
    reason: str | None = None,
) -> LLMCostLedger:
    """The closing row of ``reserve``. A settlement observed at ``billed_at`` belongs to the
    later period; the provider may have billed it at any moment since the reservation, so
    ``possible_*_from`` keep the reservation's periods and :func:`_period_spend` counts the
    charge in every period of that span. ``provider_request_id`` can come from an archived
    attempt: it is kept only as text (``safe_metadata``), so a reply's object id or lone
    surrogate cannot keep its reservation from closing."""
    month, week = reserve.period_month, reserve.period_week
    if billed_at is not None:
        month = max(month, period_month(billed_at))
        week = max(week, period_week(billed_at))
    first_month, first_week = reserve.period_month, reserve.period_week
    if possibly_billed_since is not None:  # proven by the provider (batch requests)
        first_month = min(month, max(first_month, period_month(possibly_billed_since)))
        first_week = min(week, max(first_week, period_week(possibly_billed_since)))
    return LLMCostLedger(
        id=uuid7(),
        entry=entry,
        reservation_id=reserve.id,
        account=reserve.account,
        provider=reserve.provider,
        model=reserve.model,
        seat=reserve.seat,
        run_id=reserve.run_id,
        delivery=reserve.delivery,
        call_id=call_id or reserve.call_id,
        batch_request_id=reserve.batch_request_id,
        provider_batch_id=safe_metadata(provider_batch_id) or reserve.provider_batch_id,
        provider_request_id=safe_metadata(provider_request_id),
        usd=usd,
        price_version=price_version or reserve.price_version,
        period_month=month,
        period_week=week,
        possible_month_from=first_month if first_month < month else None,
        possible_week_from=first_week if first_week < week else None,
        reason=reason,
        **_token_columns(usage or TokenUsage()),
    )


def _period_spend(period_column: Any, period: str) -> tuple[Any, Any]:
    """Predicates for settlements and open reservations that count in a budget period."""
    closed = aliased(LLMCostLedger)
    is_open = and_(
        LLMCostLedger.entry == "reserve",
        period_column <= period,
        ~exists().where(
            closed.reservation_id == LLMCostLedger.id,
            closed.entry.in_(("settle", "release")),
        ),
    )
    possible_from = (
        LLMCostLedger.possible_month_from
        if period_column is LLMCostLedger.period_month
        else LLMCostLedger.possible_week_from
    )
    settled = and_(
        LLMCostLedger.entry == "settle",
        period_column >= period,
        or_(period_column == period, possible_from <= period),
    )
    return settled, is_open


def _parts(
    session: Session, owner: Any, period_column: Any, period: str
) -> tuple[Decimal, Decimal]:
    """Get settled and reserved USD in one snapshot so a concurrent close cannot hide spend."""
    settled, is_open = _period_spend(period_column, period)
    settled_sum = func.coalesce(func.sum(LLMCostLedger.usd).filter(settled), 0)
    reserved_sum = func.coalesce(func.sum(LLMCostLedger.usd).filter(is_open), 0)
    row = session.execute(select(settled_sum, reserved_sum).where(owner)).one()
    return Decimal(row[0] or 0), Decimal(row[1] or 0)


def _account_parts(session: Session, account: str, month: str) -> tuple[Decimal, Decimal]:
    return _parts(session, LLMCostLedger.account == account, LLMCostLedger.period_month, month)


def _account_spent(session: Session, account: str, month: str) -> Decimal:
    return sum(_account_parts(session, account, month), Decimal(0))


def _seat_spent(session: Session, seat: str, period: str, *, monthly: bool = False) -> Decimal:
    column = LLMCostLedger.period_month if monthly else LLMCostLedger.period_week
    return sum(_parts(session, LLMCostLedger.seat == seat, column, period), Decimal(0))


def _blocked(session: Session, account: str, month: str) -> tuple[bool, str | None]:
    last = session.scalars(
        select(LLMCostLedger)
        .where(
            LLMCostLedger.account == account,
            LLMCostLedger.period_month == month,
            LLMCostLedger.entry.in_(("block", "unblock")),
        )
        .order_by(LLMCostLedger.created_at.desc(), LLMCostLedger.id.desc())
    ).first()
    if last is None or last.entry == "unblock":
        return False, None
    return True, last.reason


def _require_unblocked(session: Session, account: str, month: str) -> None:
    blocked, reason = _blocked(session, account, month)
    if blocked:
        raise BudgetExceeded(f"{account}: blocked for {month}: {reason}")
