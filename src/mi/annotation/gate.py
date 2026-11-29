"""Pre-batch quota/policy enforcement gate and ``mi annotate suggest`` engine."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError

from mi.annotation.accounting import AccountingState, QuotaAccounting, QuotaIdentity
from mi.annotation.panel import (
    INITIAL_ROSTER,
    PanelConfig,
    PanelConfigError,
    PanelConfigLoader,
    SeatConfig,
    SeatMode,
    TriggerKind,
    api_provider_class,
    canonical_seat_name,
    check_kill_switch,
)
from mi.core.guard import check_data_root
from mi.core.settings import Settings
from mi.llm.batching import LLM
from mi.llm.billing import billing_account
from mi.llm.providers import REGISTRY, APIProvider, Provider
from mi.llm.quota import (
    MAX_SNAPSHOT_AGE,
    BucketAvailability,
    BuildLaneStatus,
    QuotaSnapshot,
    probe_build_lane,
    read_quota_snapshot,
)
from mi.llm.router import RouteEntry, Router, Routing, preflight_group
from mi.llm.sandbox import SandboxError
from mi.llm.types import (
    AllProvidersFailed,
    Document,
    LLMError,
    LLMResult,
    NotConfigured,
    ProviderUnavailable,
    QuotaExceeded,
    error_text,
)


class AnnotationQuotaBlocked(QuotaExceeded):
    """Raised before an annotation batch when kill switch, mode, build lane, or quota blocks it."""

    def __init__(self, message: str, *, decision: SeatQuotaDecision | None = None) -> None:
        super().__init__(message)
        self.decision = decision


class AnnotationPreflightFailed(AllProvidersFailed):
    """Every route failed preflight before any document inference was attempted."""


class _RouterQuotaBlocked(AnnotationQuotaBlocked, AllProvidersFailed):
    """Raised when router candidates or fallbacks are blocked by annotation seat/quota policy."""

    def __init__(
        self,
        message: str,
        *,
        task: str,
        failures: list[tuple[str, str]],
        decision: SeatQuotaDecision | None = None,
    ) -> None:
        detail = "; ".join(f"{who}: {why}" for who, why in failures)
        full_message = f"{message} (all providers failed for task {task!r}: {detail})"
        Exception.__init__(self, full_message)
        self.decision = decision
        self.task = task
        self.failures = failures


@dataclass(frozen=True)
class SeatQuotaDecision:
    """Outcome of checking whether a seat may run an annotation batch or be suggested."""

    seat: str
    provider: str
    model: str
    mode: SeatMode
    bucket: str
    allowed: bool
    reason: str
    kill_switch_active: bool = False
    kill_switch_path: str | None = None
    build_lane_active: bool = False
    build_lane_reason: str = "ok"
    pct_used: float | None = None
    unused_pct: float = 0.0
    builds_reserved_pct: float = 0.0
    briefs_reserved_pct: float = 0.0
    qa_reserved_pct: float = 0.0
    bucket_reserved_pct: float = 0.0
    seat_reserve_pct: float = 0.0
    total_reserved_pct: float = 0.0
    bucket_available_pct: float = 0.0
    available_pct: float = 0.0
    resets_at: str | None = None
    hours_until_reset: float | None = None
    weekly_cap: int = 0
    weekly_used: int = 0
    remaining_weekly_cap: int = 0
    suggested_docs: int = 0
    max_batch_docs: int = 0
    ask_eligible: bool = False
    ask_reason: str = ""
    # Q9b paid API seats: availability comes from the USD guard, not a quota snapshot.
    cli_mode: str = "cli"
    delivery: str = "sync"
    account: str | None = None
    weekly_usd_cap: float | None = None
    weekly_usd_spent: float | None = None
    weekly_usd_remaining: float | None = None
    account_budget_usd: float | None = None
    account_spent_usd: float | None = None
    account_blocked: bool = False


@dataclass(frozen=True)
class SeatSuggestion:
    """One quota-aware annotation suggestion for ``mi annotate suggest`` (no Telegram buttons)."""

    seat: str
    provider: str
    model: str
    mode: SeatMode
    bucket: str
    pct_used: float
    unused_pct: float
    builds_reserved_pct: float
    briefs_reserved_pct: float
    qa_reserved_pct: float
    bucket_reserved_pct: float
    seat_reserve_pct: float
    available_pct: float
    resets_at: str
    hours_until_reset: float
    weekly_cap: int
    remaining_weekly_cap: int
    suggested_docs: int
    prompt: str


@dataclass(frozen=True)
class SuggestReport:
    """Complete result of ``mi annotate suggest``."""

    as_of: str
    kill_switch_active: bool
    kill_switch_path: str | None
    snapshot_valid: bool
    snapshot_error: str | None
    suggestions: tuple[SeatSuggestion, ...]
    decisions: tuple[SeatQuotaDecision, ...]

    def to_json(self) -> str:
        payload = {
            "as_of": self.as_of,
            "kill_switch_active": self.kill_switch_active,
            "kill_switch_path": self.kill_switch_path,
            "snapshot_valid": self.snapshot_valid,
            "snapshot_error": self.snapshot_error,
            "suggestions": [asdict(s) for s in self.suggestions],
            "seats": [asdict(d) for d in self.decisions],
        }
        return json.dumps(payload, sort_keys=True)

    def render_text(self) -> str:
        if self.kill_switch_active:
            loc = f" ({self.kill_switch_path})" if self.kill_switch_path else ""
            return f"Annotation kill switch is active{loc}; no seats suggested."
        if not self.suggestions:
            return "No seats currently eligible for annotation suggestion."
        return "\n".join(s.prompt for s in self.suggestions)


def _within_active_window(window: str | None, now: datetime) -> bool:
    if window is None:
        return True
    start, end = window.split("-")
    current = now.astimezone(UTC).strftime("%H:%M")
    return (start <= current < end) if start < end else (current >= start or current < end)


def _compute_suggested_docs(
    seat_cfg: SeatConfig,
    available_pct: float | Fraction,
    remaining_weekly_cap: int,
) -> int:
    if available_pct <= 0.0 or remaining_weekly_cap <= 0 or seat_cfg.weekly_cap <= 0:
        return 0
    # Never round up into a reserved share, including repeated tiny calls.
    scaled = int(Fraction(str(available_pct)) * seat_cfg.weekly_cap / 100)
    return min(remaining_weekly_cap, scaled)


def _mode_allows_trigger(mode: SeatMode, trigger: TriggerKind) -> tuple[bool, str]:
    if mode == "off":
        return False, "seat_mode_off"
    if mode == "manual":
        if trigger == "manual":
            return True, "ok"
        return False, "seat_mode_manual_only"
    if mode == "ask":
        if trigger in ("approved", "manual"):
            return True, "ok"
        return False, "seat_mode_ask_requires_approval"
    if mode == "auto":
        return True, "ok"
    return False, "seat_mode_off"


def _snapshot_max_age(panel: PanelConfig) -> timedelta:
    return min(
        timedelta(minutes=min(float(panel.max_snapshot_age_minutes), 30.0)),
        MAX_SNAPSHOT_AGE,
    )


def evaluate_seat_decision(
    seat_cfg: SeatConfig,
    panel: PanelConfig,
    snapshot: QuotaSnapshot,
    *,
    trigger: TriggerKind = "schedule",
    batch_docs: int = 1,
    weekly_used_docs: int = 0,
    pool_share_used: Fraction = Fraction(),
    now: datetime | None = None,
    kill_switch: tuple[bool, Path | None] = (False, None),
    ps_fn: Callable[[], Sequence[str]] | None = None,
) -> SeatQuotaDecision:
    """Evaluate all Q2c gates (kill switch, mode, cap, build lane, snapshot, reservations)."""
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    kill_active, kill_path = kill_switch
    kill_path_str = str(kill_path) if kill_path is not None else None

    pool = seat_cfg.quota_pool
    reservation = panel.reservation_for(pool)
    avail: BucketAvailability = snapshot.evaluate_pool(
        pool,
        now=moment,
        max_age=_snapshot_max_age(panel),
        reservation=reservation,
        seat_reserve_pct=seat_cfg.reserve_pct,
    )
    resets_iso = (
        avail.resets_at.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        if avail.resets_at is not None
        else None
    )

    build_status: BuildLaneStatus = probe_build_lane(
        seat_cfg.provider,
        model=seat_cfg.model,
        config=panel.build_lanes,
        ps_fn=ps_fn,
    )

    used = max(0, int(weekly_used_docs))
    remaining_cap = max(0, seat_cfg.weekly_cap - used)
    charged_pct = pool_share_used * 100
    unused_pct = max(Fraction(), Fraction(str(avail.unused_pct)) - charged_pct)
    bucket_available_pct = max(Fraction(), Fraction(str(avail.bucket_available_pct)) - charged_pct)
    available_pct = max(Fraction(), Fraction(str(avail.available_pct)) - charged_pct)
    suggested_docs = (
        _compute_suggested_docs(seat_cfg, available_pct, remaining_cap)
        if avail.available and not kill_active and not build_status.active
        else 0
    )

    # Determine ask eligibility for `mi annotate suggest`
    ask_eligible = False
    ask_reason = "ok"
    if kill_active:
        ask_reason = "kill_switch"
    elif not _within_active_window(seat_cfg.active_window, moment):
        ask_reason = "outside_active_window"
    elif seat_cfg.mode != "ask":
        ask_reason = f"mode_{seat_cfg.mode}"
    elif remaining_cap <= 0:
        ask_reason = "weekly_cap_exhausted"
    elif build_status.active:
        ask_reason = "build_lane_active"
    elif not avail.available:
        ask_reason = avail.reason
    elif float(unused_pct) + 1e-9 < seat_cfg.ask_min_unused_pct:
        ask_reason = "below_min_unused_pct"
    elif (
        avail.hours_until_reset is None
        or avail.hours_until_reset <= 0.0
        or avail.hours_until_reset - 1e-9 > seat_cfg.ask_reset_within_hours
    ):
        ask_reason = "outside_reset_window"
    elif suggested_docs <= 0:
        ask_reason = "no_suggested_docs"
    else:
        ask_eligible = True

    # Determine batch execution eligibility
    mode_ok, mode_reason = _mode_allows_trigger(seat_cfg.mode, trigger)
    max_batch = (
        min(seat_cfg.batch_size, suggested_docs, remaining_cap)
        if mode_ok and suggested_docs > 0
        else 0
    )
    if kill_active:
        allowed = False
        reason = "kill_switch"
    elif not mode_ok:
        allowed = False
        reason = mode_reason
    elif not _within_active_window(seat_cfg.active_window, moment):
        allowed = False
        reason = "outside_active_window"
    elif remaining_cap <= 0 or batch_docs > remaining_cap:
        allowed = False
        reason = "weekly_cap_exhausted"
    elif build_status.active:
        allowed = False
        reason = "build_lane_active"
    elif not avail.available:
        allowed = False
        reason = avail.reason
    elif suggested_docs <= 0 or batch_docs > suggested_docs:
        allowed = False
        reason = "quota_exhausted"
    elif batch_docs <= 0 or batch_docs > max_batch:
        allowed = False
        reason = "batch_size_exceeded"
    else:
        allowed = True
        reason = "ok"

    return SeatQuotaDecision(
        seat=seat_cfg.name,
        provider=seat_cfg.provider,
        model=seat_cfg.model,
        mode=seat_cfg.mode,
        bucket=pool.display_name,
        allowed=allowed,
        reason=reason,
        kill_switch_active=kill_active,
        kill_switch_path=kill_path_str,
        build_lane_active=build_status.active,
        build_lane_reason=build_status.reason,
        pct_used=avail.pct_used,
        unused_pct=float(unused_pct),
        builds_reserved_pct=avail.builds_reserved_pct,
        briefs_reserved_pct=avail.briefs_reserved_pct,
        qa_reserved_pct=avail.qa_reserved_pct,
        bucket_reserved_pct=avail.bucket_reserved_pct,
        seat_reserve_pct=avail.seat_reserve_pct,
        total_reserved_pct=avail.total_reserved_pct,
        bucket_available_pct=float(bucket_available_pct),
        available_pct=float(available_pct),
        resets_at=resets_iso,
        hours_until_reset=avail.hours_until_reset,
        weekly_cap=seat_cfg.weekly_cap,
        weekly_used=used,
        remaining_weekly_cap=remaining_cap,
        suggested_docs=suggested_docs,
        max_batch_docs=max_batch,
        ask_eligible=ask_eligible,
        ask_reason=ask_reason,
    )


# --- Q9b paid API seats ---------------------------------------------------------------------


def iso_week_start(moment: datetime) -> datetime:
    """Monday 00:00 UTC of ``moment``'s ISO week (the period of seat weekly caps)."""
    day = moment.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    return day - timedelta(days=day.weekday())


def seat_account(seat_cfg: SeatConfig) -> str:
    """The budget account an API seat bills to (``mi.llm.billing``): a first-party provider's
    own account, or the account a generic seat names (else its provider's)."""
    provider = api_provider_class(seat_cfg.provider)
    if provider is not None:
        return billing_account(provider, seat_cfg.billing_options, f"seat {seat_cfg.name!r}")
    if seat_cfg.account:
        return seat_cfg.account
    cls = REGISTRY.get(seat_cfg.provider)
    account = getattr(cls, "account", None)
    return str(account) if account else seat_cfg.provider


@dataclass(frozen=True)
class ApiSeatState:
    """What the gate reads for an API seat: DB doc count this ISO week and the USD ledger."""

    weekly_used_docs: int
    account: str
    month: str
    budget_usd: Decimal
    account_spent_usd: Decimal
    account_blocked: bool
    block_reason: str | None
    weekly_usd_spent: Decimal
    price_error: str | None = None
    error: str | None = None


# Documents counted against an API seat's weekly cap in the ISO week :week (starting :start), in
# one statement (one snapshot, so a concurrent store or settlement cannot hide a document):
#
# - Paid documents count by the ledger, not by when results were stored. Each (request,
#   document) pair of the seat's paid sync reservations that the provider may have billed (not
#   released) counts once, in every ISO week of its request's ledger span: from the
#   reservation's week to the week its settlement was observed in, and in every week while a
#   reservation is still open. The reservation holds the request's document references before
#   dispatch, so a reply lost to a crash or a truncated archive, a paid call not yet replayed, or
#   a billed reply whose repair was refused all count. A call settled in an earlier week keeps
#   its documents there when its results are stored (or replayed) later; a call open across the
#   week boundary or settled in this week counts in this week too. This mirrors the USD spend
#   periods (mi.llm.spend._period_spend).
# - Every other stored annotation attempt of the seat counts by its insert time: attempts with no
#   possibly billed call behind them (a document too large to send, a group whose calls were all
#   released). An attempt stored from a paid call that covered its document is that pair above.
#   A triage seat's stored decisions (Q11a, annotation_triage, stage 'llm') are its attempts:
#   they count the same way. Pre-filter skips (no seat, no call) never count.
#
# A request whose reservations were all settled before :week is irrelevant, so only possibly
# billed reservations that are open, settled in :week or later, or behind an attempt stored since
# :start are read. Week labels are ISO "YYYY-Www" and compare in order as text. Weeks before the
# first reservation are never asked for (the gate reads the current week). seat_revision is
# "<seat>:<revision_tag>:<sha12>" (mi.annotation.store.SeatConfig).
_API_SEAT_WEEK_DOCS = text(
    """
    WITH week_attempts AS MATERIALIZED (
      SELECT a.id, a.document_id::text AS doc_id,
             CASE WHEN jsonb_typeof(er.provenance->'call_ids') = 'array'
                  THEN er.provenance->'call_ids' ELSE '[]'::jsonb END AS call_ids
      FROM annotations a JOIN extraction_runs er ON er.id = a.extraction_run_id
      WHERE a.seat_revision ~ :pattern AND a.created_at >= :start
      UNION ALL
      SELECT t.id, t.document_id::text AS doc_id,
             CASE WHEN jsonb_typeof(t.provenance->'call_ids') = 'array'
                  THEN t.provenance->'call_ids' ELSE '[]'::jsonb END AS call_ids
      FROM annotation_triage t
      WHERE t.stage = 'llm' AND t.seat_revision ~ :pattern AND t.created_at >= :start
    ),
    attempt_calls AS MATERIALIZED (
      SELECT DISTINCT c.call_id FROM week_attempts w
      CROSS JOIN LATERAL jsonb_array_elements_text(w.call_ids) AS c(call_id)
    ),
    paid AS MATERIALIZED (
      SELECT r.call_id::text AS call_id,
             COALESCE(r.request_id, r.id::text) AS request_key,
             CASE WHEN jsonb_typeof(r.document_refs) = 'array'
                  THEN r.document_refs ELSE '[]'::jsonb END AS refs,
             (closing.id IS NULL OR closing.period_week >= :week) AS in_week
      FROM llm_cost_ledger r
      LEFT JOIN llm_cost_ledger closing
        ON closing.reservation_id = r.id AND closing.entry IN ('settle', 'release')
      WHERE r.entry = 'reserve' AND r.seat = :seat
        AND (closing.id IS NULL OR closing.entry = 'settle')
        AND (closing.id IS NULL OR closing.period_week >= :week
             OR r.call_id::text IN (SELECT call_id FROM attempt_calls))
    ),
    paid_documents AS MATERIALIZED (
      SELECT DISTINCT p.call_id, p.request_key, p.in_week, ref->>'id' AS doc_id
      FROM paid p CROSS JOIN LATERAL jsonb_array_elements(p.refs) AS ref
      WHERE ref->>'id' IS NOT NULL
    ),
    attempts_of_paid_calls AS (
      SELECT DISTINCT w.id FROM week_attempts w
      CROSS JOIN LATERAL jsonb_array_elements_text(w.call_ids) AS c(call_id)
      JOIN paid_documents d ON d.call_id = c.call_id AND d.doc_id = w.doc_id
    )
    SELECT
      (SELECT count(*) FROM (
        SELECT DISTINCT request_key, doc_id FROM paid_documents
        WHERE request_key IN (SELECT request_key FROM paid WHERE in_week)) AS counted)
      + (SELECT count(*) FROM week_attempts)
      - (SELECT count(*) FROM attempts_of_paid_calls)
    """
)


def api_seat_weekly_docs(engine: Engine, seat: str, now: datetime) -> int:
    """Documents counted against ``seat``'s weekly doc cap in ``now``'s ISO week: each document
    of its possibly billed paid requests whose ledger span reaches the week, plus its other
    stored attempts of the week (see ``_API_SEAT_WEEK_DOCS``)."""
    from mi.llm.spend import period_week

    seat = canonical_seat_name(seat)  # as the ledger, the call log and storage spell it
    params = {
        "seat": seat,
        "pattern": "^" + re.escape(seat) + r":[^:]+:[0-9a-f]{12}$",
        "start": iso_week_start(now),
        "week": period_week(now),
    }
    with engine.connect() as conn:
        count = conn.execute(_API_SEAT_WEEK_DOCS, params).scalar()
    return int(count or 0)


def read_api_seat_state(engine: Engine, seat_cfg: SeatConfig, now: datetime) -> ApiSeatState:
    """Read the DB doc count and the ledger for an API seat; errors fail closed."""
    from mi.llm.pricing import PricingError
    from mi.llm.spend import SpendGuard, period_month

    account = seat_account(seat_cfg)
    month = period_month(now)
    try:
        guard = SpendGuard(engine, now=lambda: now)
        used = api_seat_weekly_docs(engine, seat_cfg.name, now)
        budget = guard.budgets.monthly(account)
        summary = guard.summary(month)
        row = next((a for a in summary.accounts if a.account == account), None)
        price_error = None
        try:
            guard.prices.price(account, seat_cfg.model)
        except PricingError as exc:
            price_error = str(exc)
        return ApiSeatState(
            weekly_used_docs=used,
            account=account,
            month=month,
            budget_usd=budget,
            account_spent_usd=row.spent_usd if row is not None else Decimal(0),
            account_blocked=row.blocked if row is not None else False,
            block_reason=row.block_reason if row is not None else None,
            weekly_usd_spent=guard.seat_week_spent(seat_cfg.name),
            price_error=price_error,
        )
    except (SQLAlchemyError, LLMError, OSError, ValueError) as exc:
        return ApiSeatState(
            weekly_used_docs=0,
            account=account,
            month=month,
            budget_usd=Decimal(0),
            account_spent_usd=Decimal(0),
            account_blocked=False,
            block_reason=None,
            weekly_usd_spent=Decimal(0),
            error=f"{type(exc).__name__}: {exc}",
        )


def _api_money_block(seat_cfg: SeatConfig, state: ApiSeatState | None) -> str | None:
    """Why the USD guard would refuse this seat right now (``None`` = it may spend)."""
    if state is None:
        return "cost_ledger_unavailable"
    if state.error is not None:
        return "cost_ledger_error"
    if state.account_blocked:
        return "billing_blocked"
    if state.budget_usd <= 0:
        return "budget_disabled"
    if state.price_error is not None:
        return "no_price"
    if state.account_spent_usd >= state.budget_usd:
        return "budget_exhausted"
    cap = seat_cfg.weekly_usd_cap
    if cap is not None and state.weekly_usd_spent >= Decimal(str(cap)):
        return "weekly_usd_cap_exhausted"
    return None


def evaluate_api_seat_decision(
    seat_cfg: SeatConfig,
    state: ApiSeatState | None,
    *,
    trigger: TriggerKind = "schedule",
    batch_docs: int = 1,
    weekly_used_docs: int = 0,
    now: datetime | None = None,
    kill_switch: tuple[bool, Path | None] = (False, None),
) -> SeatQuotaDecision:
    """Gate a paid API seat: kill switch, mode/trigger, active window, ledger availability,
    weekly doc cap (stored attempts and paid calls this ISO week, see
    :func:`api_seat_weekly_docs`) and the USD guard (account block, monthly
    budget, price, seat weekly USD cap). The subscription snapshot and build lanes do not
    apply; the provider's reservation still enforces the exact estimate before each call."""
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    kill_active, kill_path = kill_switch
    in_window = _within_active_window(seat_cfg.active_window, moment)
    used = max(0, int(weekly_used_docs), state.weekly_used_docs if state else 0)
    remaining_cap = max(0, seat_cfg.weekly_cap - used)
    money_block = _api_money_block(seat_cfg, state)
    cap = seat_cfg.weekly_usd_cap
    spent = state.weekly_usd_spent if state is not None else None
    usd_remaining = (
        max(Decimal(0), Decimal(str(cap)) - spent)
        if cap is not None and spent is not None
        else None
    )
    pct_used: float | None = None
    if cap is not None and spent is not None:
        pct_used = 100.0 if cap <= 0 else min(100.0, float(spent / Decimal(str(cap)) * 100))
    unused = 100.0 - pct_used if pct_used is not None else 0.0
    resets_at = iso_week_start(moment) + timedelta(days=7)
    suggested_docs = (
        remaining_cap if money_block is None and not kill_active and seat_cfg.weekly_cap > 0 else 0
    )
    mode_ok, mode_reason = _mode_allows_trigger(seat_cfg.mode, trigger)
    max_batch = min(seat_cfg.batch_size, suggested_docs) if mode_ok else 0

    if kill_active:
        allowed, reason = False, "kill_switch"
    elif not mode_ok:
        allowed, reason = False, mode_reason
    elif not in_window:
        allowed, reason = False, "outside_active_window"
    elif state is None:
        allowed, reason = False, "cost_ledger_unavailable"
    elif remaining_cap <= 0 or batch_docs > remaining_cap:
        allowed, reason = False, "weekly_cap_exhausted"
    elif money_block is not None:
        allowed, reason = False, money_block
    elif batch_docs <= 0 or batch_docs > max_batch:
        allowed, reason = False, "batch_size_exceeded"
    else:
        allowed, reason = True, "ok"

    if kill_active:
        ask_reason = "kill_switch"
    elif not in_window:
        ask_reason = "outside_active_window"
    elif seat_cfg.mode != "ask":
        ask_reason = f"mode_{seat_cfg.mode}"
    elif remaining_cap <= 0:
        ask_reason = "weekly_cap_exhausted"
    elif money_block is not None:
        ask_reason = money_block
    elif suggested_docs <= 0:
        ask_reason = "no_suggested_docs"
    else:
        ask_reason = "ok"
    account = state.account if state is not None else seat_account(seat_cfg)
    return SeatQuotaDecision(
        seat=seat_cfg.name,
        provider=seat_cfg.provider,
        model=seat_cfg.model,
        mode=seat_cfg.mode,
        bucket=f"{account} API",
        allowed=allowed,
        reason=reason,
        kill_switch_active=kill_active,
        kill_switch_path=str(kill_path) if kill_path is not None else None,
        pct_used=pct_used,
        unused_pct=unused,
        bucket_available_pct=unused,
        available_pct=unused,
        resets_at=resets_at.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        hours_until_reset=(resets_at - moment).total_seconds() / 3600,
        weekly_cap=seat_cfg.weekly_cap,
        weekly_used=used,
        remaining_weekly_cap=remaining_cap,
        suggested_docs=suggested_docs,
        max_batch_docs=max_batch,
        ask_eligible=ask_reason == "ok",
        ask_reason=ask_reason,
        cli_mode=seat_cfg.cli_mode,
        delivery=seat_cfg.delivery,
        account=account,
        weekly_usd_cap=cap,
        weekly_usd_spent=float(spent) if spent is not None else None,
        weekly_usd_remaining=float(usd_remaining) if usd_remaining is not None else None,
        account_budget_usd=float(state.budget_usd) if state is not None else None,
        account_spent_usd=float(state.account_spent_usd) if state is not None else None,
        account_blocked=bool(state.account_blocked) if state is not None else False,
    )


def _api_suggestion_prompt(decision: SeatQuotaDecision) -> str:
    budget = decision.account_budget_usd or 0.0
    spent = decision.account_spent_usd or 0.0
    return (
        f"{decision.bucket}: ${decision.weekly_usd_remaining or 0.0:.2f} of "
        f"${decision.weekly_usd_cap or 0.0:.2f} weekly seat cap left "
        f"(account {decision.account}: ${max(0.0, budget - spent):.2f} of ${budget:.2f} "
        f"left this month), resets {decision.resets_at}. "
        f"Annotate ~{decision.suggested_docs} docs with {decision.seat} now? (paid API)"
    )


def _canonical_provider(provider: str) -> str:
    p = provider.strip().lower()
    if p == "google":
        return "agy"
    return p


def _matches_seat_target(
    provider: str,
    model: str,
    seat_decision: SeatQuotaDecision,
) -> bool:
    return (
        _canonical_provider(provider) == _canonical_provider(seat_decision.provider)
        and model.strip().lower() == seat_decision.model.strip().lower()
    )


class AnnotationQuotaGate:
    """Stateful coordinator that enforces Q2c before every batch and powers ``mi annotate suggest``.

    On every batch or suggestion tick:
    1. Verifies the data-root guard.
    2. Hot-reloads ``<MI_DATA_ROOT>/etc/annotation_panel.yaml`` if changed.
    3. Checks the global kill-switch file under ``MI_DATA_ROOT``.
    4. Checks build-lane lock-file and process probes for the target provider.
    5. Reads and validates ``MI_QUOTA_STATUS_PATH`` (missing or >30 min old fails closed).
    6. Applies bucket reservations (builds, briefs, Q&A) and per-seat reserve/weekly cap.
    """

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        quota_status_path: str | Path | None = None,
        ps_fn: Callable[[], Sequence[str]] | None = None,
        now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
        weekly_used: Mapping[str, int] | None = None,
        engine: Engine | None = None,
    ) -> None:
        self.settings = settings
        # Q9b: API seats read their weekly doc count and USD spend from the database.
        self.engine = engine
        self.quota_status_path = quota_status_path
        if quota_status_path is None and settings is not None:
            self.quota_status_path = settings.quota_status_path
        self.ps_fn = ps_fn
        self.now_fn = now_fn
        self.config_loader = PanelConfigLoader(settings)
        self._initial_weekly_used: dict[str, int] = {
            str(k): int(v) for k, v in (weekly_used or {}).items()
        }
        self.accounting = QuotaAccounting(settings)

    @contextmanager
    def _locked_accounting(
        self, *, now: datetime | None = None
    ) -> Iterator[tuple[Path, AccountingState]]:
        moment = (now or self.now_fn()).astimezone(UTC)
        try:
            with self.accounting.locked() as (root, state):
                if self._initial_weekly_used:
                    panel = self.config_loader.load()
                    snapshot = read_quota_snapshot(self.quota_status_path)
                    changed = False
                    imported = []
                    for name, count in self._initial_weekly_used.items():
                        seat_name = canonical_seat_name(name)
                        if seat_name not in panel.seats and seat_name not in INITIAL_ROSTER:
                            continue
                        cfg = panel.seat(seat_name)
                        identity = QuotaIdentity.from_snapshot(
                            cfg, snapshot, now=moment, max_age=_snapshot_max_age(panel)
                        )
                        changed = state.seed(cfg, identity, count) or changed
                        if identity.as_of and identity.reset:
                            imported.append(name)
                    if changed:
                        self.accounting.save(root, state, now=moment)
                    for name in imported:
                        self._initial_weekly_used.pop(name)
                yield root, state
        except PanelConfigError:
            raise
        except (OSError, ValueError, SandboxError) as exc:
            raise AnnotationQuotaBlocked("quota_accounting_error") from exc

    def _evaluate(
        self,
        seat_cfg: SeatConfig,
        panel: PanelConfig,
        snapshot: QuotaSnapshot,
        *,
        state: AccountingState,
        weekly_used_docs: int | None = None,
        **kwargs: Any,
    ) -> SeatQuotaDecision:
        identity = QuotaIdentity.from_snapshot(seat_cfg, snapshot)
        used = state.weekly_used(seat_cfg.name, identity)
        return evaluate_seat_decision(
            seat_cfg,
            panel,
            snapshot,
            weekly_used_docs=max(used, weekly_used_docs or 0),
            pool_share_used=state.pool_share_used(identity),
            **kwargs,
        )

    def _seat_cfg(self, panel: PanelConfig, seat: str) -> SeatConfig:
        name = canonical_seat_name(seat)
        return panel.seats.get(
            name,
            INITIAL_ROSTER.get(
                name,
                SeatConfig(name=name, provider="unknown", model=name, mode="off"),
            ),
        )

    def _check_api_batch(
        self,
        seat_cfg: SeatConfig,
        panel: PanelConfig,
        *,
        trigger: TriggerKind = "schedule",
        batch_docs: int = 1,
        weekly_used_docs: int | None = None,
        now: datetime | None = None,
        kill_switch: tuple[bool, Path | None] | None = None,
    ) -> SeatQuotaDecision:
        """API seats: no quota snapshot, no build lane, no file accounting (see
        :func:`evaluate_api_seat_decision`)."""
        moment = (now or self.now_fn()).astimezone(UTC)
        check_data_root(self.settings or Settings())
        if kill_switch is None:
            kill_switch = check_kill_switch(settings=self.settings, panel=panel)
        state = (
            read_api_seat_state(self.engine, seat_cfg, moment) if self.engine is not None else None
        )
        return evaluate_api_seat_decision(
            seat_cfg,
            state,
            trigger=trigger,
            batch_docs=batch_docs,
            weekly_used_docs=weekly_used_docs or 0,
            now=moment,
            kill_switch=kill_switch,
        )

    def weekly_used(self, seat: str) -> int:
        panel = self.config_loader.load()
        cfg = self._seat_cfg(panel, seat)
        if cfg.is_api:
            if self.engine is None:
                raise AnnotationQuotaBlocked("cost_ledger_unavailable")
            return api_seat_weekly_docs(self.engine, cfg.name, self.now_fn())
        identity = QuotaIdentity.from_snapshot(
            panel.seat(seat), read_quota_snapshot(self.quota_status_path)
        )
        with self._locked_accounting() as (_, state):
            return state.weekly_used(cfg.name, identity)

    def record_completed_docs(self, seat: str, count: int) -> int:
        """Import completed work; QuotaGatedLLM uses an atomic reservation instead."""
        if type(count) is not int or count < 0:
            raise ValueError("count must be a non-negative integer")
        if count == 0:
            return self.weekly_used(seat)
        moment = self.now_fn().astimezone(UTC)
        panel = self.config_loader.load()
        cfg = panel.seat(seat)
        if cfg.is_api:  # API seats count their attempts from the database
            raise AnnotationQuotaBlocked("api seats count completed docs from the database")
        identity = QuotaIdentity.from_snapshot(
            cfg,
            read_quota_snapshot(self.quota_status_path),
            now=moment,
            max_age=_snapshot_max_age(panel),
        )
        if not identity.as_of or not identity.reset or cfg.weekly_cap <= 0:
            raise AnnotationQuotaBlocked("cannot account work without a quota window and cap")
        with self._locked_accounting(now=moment) as (root, state):
            token = state.reserve(cfg, identity, count)
            state.charges[token].completed_at = moment.isoformat()
            self.accounting.save(root, state, now=moment)
            return state.weekly_used(cfg.name, identity)

    @contextmanager
    def reserve_batch(
        self,
        seat: str,
        *,
        trigger: TriggerKind,
        batch_docs: int,
        provider: str,
        model: str,
    ) -> Iterator[None]:
        """Atomically check and persist an in-flight charge before spending provider work."""
        moment = self.now_fn().astimezone(UTC)
        panel = self.config_loader.load()
        api_cfg = self._seat_cfg(panel, seat)
        if api_cfg.is_api:
            # The USD reservation is made by the provider (SpendGuard.reserve) right before the
            # HTTP call; docs are counted from stored attempts and those reservations.
            decision = self._check_api_batch(
                api_cfg, panel, trigger=trigger, batch_docs=batch_docs, now=moment
            )
            if not decision.allowed:
                raise AnnotationQuotaBlocked(
                    f"annotation batch blocked for seat {seat!r}: {decision.reason}",
                    decision=decision,
                )
            if not _matches_seat_target(provider, model, decision):
                raise AnnotationQuotaBlocked("seat_provider_mismatch", decision=decision)
            yield
            return
        with self._locked_accounting(now=moment) as (root, state):
            decision, cfg, snapshot = self._check_batch(
                seat,
                trigger=trigger,
                batch_docs=batch_docs,
                state=state,
                now=moment,
            )
            if not decision.allowed:
                raise AnnotationQuotaBlocked(
                    f"annotation batch blocked for seat {seat!r}: {decision.reason}",
                    decision=decision,
                )
            if not _matches_seat_target(provider, model, decision):
                raise AnnotationQuotaBlocked("seat_provider_mismatch", decision=decision)
            identity = QuotaIdentity.from_snapshot(cfg, snapshot, now=moment)
            token = state.reserve(cfg, identity, batch_docs)
            self.accounting.save(root, state, now=moment)
        # Once completion starts, an error cannot prove the request was not accepted.
        # Exceptions retain the pending charge across retries, restarts and refreshes.
        yield
        with self._locked_accounting() as (root, state):
            if token in state.charges:
                state.charges[token].completed_at = self.now_fn().astimezone(UTC).isoformat()
            self.accounting.save(root, state, now=self.now_fn())

    def check_batch(
        self,
        seat: str,
        *,
        trigger: TriggerKind = "schedule",
        batch_docs: int = 1,
        weekly_used_docs: int | None = None,
        now: datetime | None = None,
    ) -> SeatQuotaDecision:
        """Advisory check; reserve_batch atomically authorizes and reserves actual work."""
        moment = (now or self.now_fn()).astimezone(UTC)
        panel = self.config_loader.load()
        seat_cfg = self._seat_cfg(panel, seat)
        if seat_cfg.is_api:
            return self._check_api_batch(
                seat_cfg,
                panel,
                trigger=trigger,
                batch_docs=batch_docs,
                weekly_used_docs=weekly_used_docs,
                now=moment,
            )
        with self._locked_accounting(now=moment) as (_, state):
            decision, _, _ = self._check_batch(
                seat,
                trigger=trigger,
                batch_docs=batch_docs,
                weekly_used_docs=weekly_used_docs,
                now=moment,
                state=state,
            )
            return decision

    def _check_batch(
        self,
        seat: str,
        *,
        state: AccountingState,
        trigger: TriggerKind = "schedule",
        batch_docs: int = 1,
        weekly_used_docs: int | None = None,
        now: datetime | None = None,
    ) -> tuple[SeatQuotaDecision, SeatConfig, QuotaSnapshot]:
        check_data_root(self.settings or Settings())
        panel = self.config_loader.load()
        kill_state = check_kill_switch(settings=self.settings, panel=panel)
        snapshot = read_quota_snapshot(self.quota_status_path)
        seat_cfg = self._seat_cfg(panel, seat)
        decision = self._evaluate(
            seat_cfg,
            panel,
            snapshot,
            trigger=trigger,
            batch_docs=batch_docs,
            state=state,
            weekly_used_docs=weekly_used_docs,
            now=now or self.now_fn(),
            kill_switch=kill_state,
            ps_fn=self.ps_fn,
        )
        return decision, seat_cfg, snapshot

    def require_batch(
        self,
        seat: str,
        *,
        trigger: TriggerKind = "schedule",
        batch_docs: int = 1,
        weekly_used_docs: int | None = None,
        now: datetime | None = None,
    ) -> SeatQuotaDecision:
        """Return an allowed ``SeatQuotaDecision`` or raise :class:`AnnotationQuotaBlocked`."""
        decision = self.check_batch(
            seat,
            trigger=trigger,
            batch_docs=batch_docs,
            weekly_used_docs=weekly_used_docs,
            now=now,
        )
        if not decision.allowed:
            detail = decision.reason
            if decision.max_batch_docs > 0 and batch_docs > decision.max_batch_docs:
                detail = (
                    f"{decision.reason} (batch_docs={batch_docs} exceeds "
                    f"max_batch_docs={decision.max_batch_docs}, "
                    f"suggested_docs={decision.suggested_docs})"
                )
            raise AnnotationQuotaBlocked(
                f"annotation batch blocked for seat {seat!r}: {detail}",
                decision=decision,
            )
        return decision

    def check_route_candidate(
        self,
        seat: str,
        provider: str,
        model: str,
        *,
        trigger: TriggerKind = "schedule",
        batch_docs: int = 1,
        weekly_used_docs: int | None = None,
        now: datetime | None = None,
    ) -> SeatQuotaDecision:
        """Evaluate policy for a specific ``(provider, model)`` route candidate under ``seat``."""
        moment = now or self.now_fn()
        seat_decision = self.check_batch(
            seat,
            trigger=trigger,
            batch_docs=batch_docs,
            weekly_used_docs=weekly_used_docs,
            now=moment,
        )
        if _matches_seat_target(provider, model, seat_decision):
            return seat_decision

        panel = self.config_loader.load()
        kill_state = check_kill_switch(settings=self.settings, panel=panel)
        snapshot = read_quota_snapshot(self.quota_status_path)

        candidate_cfg: SeatConfig | None = None
        for cfg in panel.seats.values():
            if (
                _canonical_provider(cfg.provider) == _canonical_provider(provider)
                and cfg.model.strip().lower() == model.strip().lower()
            ):
                candidate_cfg = cfg
                break
        if candidate_cfg is None:
            candidate_cfg = SeatConfig(
                name=f"{provider}/{model}",
                provider=provider,
                model=model,
                mode="off",
            )

        if candidate_cfg.is_api:
            cand_decision = self._check_api_batch(
                candidate_cfg,
                panel,
                trigger=trigger,
                batch_docs=batch_docs,
                now=moment,
                kill_switch=kill_state,
            )
        else:
            with self._locked_accounting(now=moment) as (_, state):
                cand_decision = self._evaluate(
                    candidate_cfg,
                    panel,
                    snapshot,
                    trigger=trigger,
                    batch_docs=batch_docs,
                    state=state,
                    now=moment,
                    kill_switch=kill_state,
                    ps_fn=self.ps_fn,
                )
        if cand_decision.kill_switch_active:
            block_reason = "kill_switch"
        elif cand_decision.build_lane_active:
            block_reason = "build_lane_active"
        elif cand_decision.pct_used is not None and cand_decision.unused_pct <= 0.0:
            block_reason = "quota_exhausted"
        elif cand_decision.pct_used is not None and cand_decision.available_pct <= 0.0:
            block_reason = "quota_reserved"
        elif not cand_decision.allowed and cand_decision.reason not in (
            "seat_mode_off",
            "seat_mode_manual_only",
            "seat_mode_ask_requires_approval",
        ):
            block_reason = cand_decision.reason
        else:
            block_reason = "seat_provider_mismatch"

        return SeatQuotaDecision(
            seat=seat,
            provider=cand_decision.provider,
            model=cand_decision.model,
            mode=cand_decision.mode,
            bucket=cand_decision.bucket,
            allowed=False,
            reason=block_reason,
            kill_switch_active=cand_decision.kill_switch_active,
            kill_switch_path=cand_decision.kill_switch_path,
            build_lane_active=cand_decision.build_lane_active,
            build_lane_reason=cand_decision.build_lane_reason,
            pct_used=cand_decision.pct_used,
            unused_pct=cand_decision.unused_pct,
            builds_reserved_pct=cand_decision.builds_reserved_pct,
            briefs_reserved_pct=cand_decision.briefs_reserved_pct,
            qa_reserved_pct=cand_decision.qa_reserved_pct,
            bucket_reserved_pct=cand_decision.bucket_reserved_pct,
            seat_reserve_pct=cand_decision.seat_reserve_pct,
            total_reserved_pct=cand_decision.total_reserved_pct,
            bucket_available_pct=cand_decision.bucket_available_pct,
            available_pct=cand_decision.available_pct,
            resets_at=cand_decision.resets_at,
            hours_until_reset=cand_decision.hours_until_reset,
            weekly_cap=cand_decision.weekly_cap,
            weekly_used=cand_decision.weekly_used,
            remaining_weekly_cap=cand_decision.remaining_weekly_cap,
            suggested_docs=0,
            max_batch_docs=0,
            ask_eligible=False,
            ask_reason=cand_decision.ask_reason,
        )

    def require_route_candidate(
        self,
        seat: str,
        provider: str,
        model: str,
        *,
        trigger: TriggerKind = "schedule",
        batch_docs: int = 1,
        weekly_used_docs: int | None = None,
        now: datetime | None = None,
        label: str | None = None,
    ) -> SeatQuotaDecision:
        """Enforce both seat target matching and provider/quota policy for a route candidate."""
        cand_decision = self.check_route_candidate(
            seat,
            provider,
            model,
            trigger=trigger,
            batch_docs=batch_docs,
            weekly_used_docs=weekly_used_docs,
            now=now,
        )
        if not cand_decision.allowed:
            reasons: list[str] = [cand_decision.reason]
            if cand_decision.build_lane_active and "build_lane_active" not in reasons:
                reasons.append("build_lane_active")
            if (
                cand_decision.pct_used is not None
                and cand_decision.unused_pct <= 0.0
                and "quota_exhausted" not in reasons
            ):
                reasons.append("quota_exhausted")
            elif (
                cand_decision.pct_used is not None
                and cand_decision.available_pct <= 0.0
                and "quota_reserved" not in reasons
            ):
                reasons.append("quota_reserved")
            if "seat_provider_mismatch" not in reasons:
                reasons.append("seat_provider_mismatch")
            route_desc = label or f"{provider}/{model}"
            raise AnnotationQuotaBlocked(
                f"annotation batch blocked for seat {seat!r} on route {route_desc}: "
                f"{', '.join(reasons)}",
                decision=cand_decision,
            )
        return cand_decision

    def suggest(
        self,
        *,
        seat: str | None = None,
        now: datetime | None = None,
    ) -> SuggestReport:
        """Evaluate seats and build the ``mi annotate suggest`` report."""
        moment = (now or self.now_fn()).astimezone(UTC)
        check_data_root(self.settings or Settings())
        panel = self.config_loader.load()
        kill_active, kill_path = check_kill_switch(settings=self.settings, panel=panel)
        snapshot = read_quota_snapshot(self.quota_status_path)

        if seat is not None:
            name = canonical_seat_name(seat)
            if name not in panel.seats and name not in INITIAL_ROSTER:
                raise KeyError(f"unknown annotation seat {seat!r}")
            target_seats = [panel.seat(name)]
        else:
            target_seats = list(panel.seats.values())

        decisions: list[SeatQuotaDecision] = []
        suggestions: list[SeatSuggestion] = []

        with self._locked_accounting(now=moment) as (_, state):
            accounting_state = state
        for seat_cfg in target_seats:
            if seat_cfg.is_api:
                decision = self._check_api_batch(
                    seat_cfg,
                    panel,
                    trigger="approved",
                    batch_docs=1,
                    now=moment,
                    kill_switch=(kill_active, kill_path),
                )
            else:
                decision = self._evaluate(
                    seat_cfg,
                    panel,
                    snapshot,
                    trigger="approved",
                    batch_docs=1,
                    state=accounting_state,
                    now=moment,
                    kill_switch=(kill_active, kill_path),
                    ps_fn=self.ps_fn,
                )
            decisions.append(decision)
            if decision.ask_eligible and seat_cfg.is_api:
                assert decision.pct_used is not None
                assert decision.resets_at is not None
                assert decision.hours_until_reset is not None
                suggestions.append(
                    SeatSuggestion(
                        seat=decision.seat,
                        provider=decision.provider,
                        model=decision.model,
                        mode=decision.mode,
                        bucket=decision.bucket,
                        pct_used=decision.pct_used,
                        unused_pct=decision.unused_pct,
                        builds_reserved_pct=0.0,
                        briefs_reserved_pct=0.0,
                        qa_reserved_pct=0.0,
                        bucket_reserved_pct=0.0,
                        seat_reserve_pct=0.0,
                        available_pct=decision.available_pct,
                        resets_at=decision.resets_at,
                        hours_until_reset=decision.hours_until_reset,
                        weekly_cap=decision.weekly_cap,
                        remaining_weekly_cap=decision.remaining_weekly_cap,
                        suggested_docs=decision.suggested_docs,
                        prompt=_api_suggestion_prompt(decision),
                    )
                )
            elif decision.ask_eligible:
                assert decision.pct_used is not None
                assert decision.resets_at is not None
                assert decision.hours_until_reset is not None
                prompt = (
                    f"{decision.bucket}: {decision.unused_pct:g}% left "
                    f"({decision.available_pct:g}% spare after reserve), "
                    f"resets {decision.resets_at} (in {decision.hours_until_reset:.1f}h). "
                    f"Annotate ~{decision.suggested_docs} docs with {decision.seat} now?"
                )
                suggestions.append(
                    SeatSuggestion(
                        seat=decision.seat,
                        provider=decision.provider,
                        model=decision.model,
                        mode=decision.mode,
                        bucket=decision.bucket,
                        pct_used=decision.pct_used,
                        unused_pct=decision.unused_pct,
                        builds_reserved_pct=decision.builds_reserved_pct,
                        briefs_reserved_pct=decision.briefs_reserved_pct,
                        qa_reserved_pct=decision.qa_reserved_pct,
                        bucket_reserved_pct=decision.bucket_reserved_pct,
                        seat_reserve_pct=decision.seat_reserve_pct,
                        available_pct=decision.available_pct,
                        resets_at=decision.resets_at,
                        hours_until_reset=decision.hours_until_reset,
                        weekly_cap=decision.weekly_cap,
                        remaining_weekly_cap=decision.remaining_weekly_cap,
                        suggested_docs=decision.suggested_docs,
                        prompt=prompt,
                    )
                )

        as_of_iso = moment.replace(microsecond=0).isoformat().replace("+00:00", "Z")
        return SuggestReport(
            as_of=as_of_iso,
            kill_switch_active=kill_active,
            kill_switch_path=str(kill_path) if kill_path is not None else None,
            snapshot_valid=snapshot.valid,
            snapshot_error=snapshot.error,
            suggestions=tuple(suggestions),
            decisions=tuple(decisions),
        )


def _probe(provider: Provider) -> str:
    """Per-batch preflight. A paid API seat is not probed with a (billed) model call: its key
    file and the cost ledger are checked locally, and the real call still reserves USD before
    any network I/O, failing cleanly on auth/billing errors."""
    if isinstance(provider, APIProvider):
        try:
            provider.check_configured()
        except NotConfigured:
            return "NOT_CONFIGURED"
        return "OK"
    return provider.probe()


class QuotaGatedLLM:
    """Wraps a ``mi.llm`` provider or router to enforce ``AnnotationQuotaGate`` before every batch.

    Compatible with :func:`mi.llm.complete_batched`: ``complete_batched`` calls ``preflight``
    before each 5–15 document batch, so ``QuotaGatedLLM`` checks hot-reloaded seat mode, kill
    switch, build-lane activity probes, fresh quota snapshot, reservations, and weekly cap
    before every batch.

    Direct LLM implementations must expose ``provider`` (or ``name``) and ``model`` so
    their route can be authorized before spending work.
    """

    def __init__(
        self,
        inner: LLM,
        gate: AnnotationQuotaGate,
        seat: str,
        *,
        trigger: TriggerKind = "schedule",
    ) -> None:
        self.inner = inner
        self.gate = gate
        self.seat = seat
        self.trigger = trigger
        self.batch_checks: list[SeatQuotaDecision] = []
        self._preflight_blocked: AnnotationQuotaBlocked | None = None

    def _check_inner_provider(self, batch_docs: int) -> tuple[str, str]:
        if isinstance(self.inner, Provider):
            self.gate.require_route_candidate(
                self.seat,
                self.inner.name,
                self.inner.model,
                trigger=self.trigger,
                batch_docs=batch_docs,
                label=self.inner.label,
            )
            return self.inner.name, self.inner.model
        prov = getattr(self.inner, "provider", getattr(self.inner, "name", None))
        mod = getattr(self.inner, "model", None)
        if (
            not isinstance(prov, str)
            or not prov.strip()
            or not isinstance(mod, str)
            or not mod.strip()
        ):
            raise ValueError(
                "quota-gated LLM must expose provider and model before calling the provider"
            )
        self.gate.require_route_candidate(
            self.seat,
            prov,
            mod,
            trigger=self.trigger,
            batch_docs=batch_docs,
        )
        return prov, mod

    def preflight(self, task: str) -> QuotaGatedLLM:
        decision = self.gate.require_batch(
            self.seat,
            trigger=self.trigger,
            batch_docs=1,
        )
        self.batch_checks.append(decision)
        if isinstance(self.inner, Router):
            statuses: dict[tuple[str, ...], str] = {}
            shared: dict[tuple[str, ...], str] = {}
            usable: list[RouteEntry] = []
            failures: list[tuple[str, str]] = []
            last_blocked: AnnotationQuotaBlocked | None = None
            for entry in self.inner.routing.route(task):
                try:
                    self.gate.require_route_candidate(
                        self.seat,
                        entry.provider,
                        entry.model,
                        trigger=self.trigger,
                        batch_docs=1,
                        label=entry.label,
                    )
                except AnnotationQuotaBlocked as exc:
                    last_blocked = exc
                    failures.append((entry.label, f"QUOTA: {error_text(exc)}"))
                    continue
                try:
                    provider = entry.build()
                    backend = preflight_group(provider)
                    key = (*backend, provider.model)
                    if key not in statuses:
                        statuses[key] = shared.get(backend) or _probe(provider)
                        if statuses[key] in {"OK", "AUTH_EXPIRED", "NOT_CONFIGURED"}:
                            shared[backend] = statuses[key]
                    status = statuses[key]
                except ValueError:
                    status = "ERROR"
                if status == "OK":
                    usable.append(entry)
                else:
                    failures.append((entry.label, f"{status}: preflight"))
            if not usable:
                if last_blocked is not None:
                    raise _RouterQuotaBlocked(
                        str(last_blocked),
                        task=task,
                        failures=failures,
                        decision=last_blocked.decision,
                    ) from last_blocked
                raise AnnotationPreflightFailed(task, failures)
            selected: LLM = Router(Routing({task: tuple(usable)}))
            selected._preflight_failures = failures
            wrapped = QuotaGatedLLM(
                selected,
                self.gate,
                self.seat,
                trigger=self.trigger,
            )
            wrapped.batch_checks = self.batch_checks
            wrapped._preflight_blocked = last_blocked
            return wrapped

        self._check_inner_provider(batch_docs=1)
        if isinstance(self.inner, APIProvider):
            status = _probe(self.inner)
            if status != "OK":
                raise AnnotationPreflightFailed(task, [(self.inner.label, f"{status}: preflight")])
            chosen: LLM = self.inner
        else:
            chosen = self.inner.preflight(task)
        wrapped = QuotaGatedLLM(
            chosen,
            self.gate,
            self.seat,
            trigger=self.trigger,
        )
        wrapped.batch_checks = self.batch_checks
        return wrapped

    def complete(
        self,
        task: str,
        prompt: str,
        json_schema: Mapping[str, Any],
        documents: Sequence[Document | Mapping[str, Any]] | None = None,
    ) -> LLMResult:
        doc_count = len(documents) if documents is not None else 0
        batch_docs = max(1, doc_count)
        self.gate.require_batch(
            self.seat,
            trigger=self.trigger,
            batch_docs=batch_docs,
        )
        if isinstance(self.inner, Router):
            failures = list(self.inner._preflight_failures)
            last_blocked: AnnotationQuotaBlocked | None = self._preflight_blocked
            result: LLMResult | None = None
            for entry in self.inner.routing.route(task):
                try:
                    self.gate.require_route_candidate(
                        self.seat,
                        entry.provider,
                        entry.model,
                        trigger=self.trigger,
                        batch_docs=batch_docs,
                        label=entry.label,
                    )
                except AnnotationQuotaBlocked as exc:
                    last_blocked = exc
                    failures.append((entry.label, f"QUOTA: {error_text(exc)}"))
                    continue
                try:
                    candidate = entry.build()
                    candidate.check_configured()  # Known local failures precede any reservation.
                    with self.gate.reserve_batch(
                        self.seat,
                        trigger=self.trigger,
                        batch_docs=batch_docs,
                        provider=entry.provider,
                        model=entry.model,
                    ):
                        candidate_result = candidate.complete(task, prompt, json_schema, documents)
                    result = candidate_result
                    break
                except AnnotationQuotaBlocked as exc:
                    last_blocked = exc
                    failures.append((entry.label, f"QUOTA: {error_text(exc)}"))
                except (ProviderUnavailable, NotConfigured) as exc:
                    status = getattr(exc, "status", "NOT_CONFIGURED")
                    failures.append((entry.label, f"{status}: {error_text(exc)}"))
            if result is None:
                if last_blocked is not None:
                    raise _RouterQuotaBlocked(
                        str(last_blocked),
                        task=task,
                        failures=failures,
                        decision=last_blocked.decision,
                    ) from last_blocked
                raise AllProvidersFailed(task, failures)
            return result

        provider, model = self._check_inner_provider(batch_docs=batch_docs)
        if isinstance(self.inner, Provider):
            self.inner.check_configured()
        with self.gate.reserve_batch(
            self.seat,
            trigger=self.trigger,
            batch_docs=batch_docs,
            provider=provider,
            model=model,
        ):
            return self.inner.complete(task, prompt, json_schema, documents)
