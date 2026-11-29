"""Point-in-time reads of ingested market data through dated registry bindings.

No provider is called by a resolution job. Providers populate ``prices`` and
``macro_vintages``; these reads retain the exact observations used by the scorer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from mi.db.models import MacroVintage, Price, SeriesBinding, Target
from mi.scoring import ScoringDataError, TargetSpec, first_print
from mi.scoring.timestamps import utc_instant

MARKET_KINDS = ("forward", "ois", "breakeven")


def json_value(value: Any) -> Any:
    """Strict JSON (no NaN), including scoring dataclass/frame scalar values."""
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [json_value(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, datetime | pd.Timestamp):
        # These are already typed instants. Avoid invoking the scoring library's
        # full text-column parser separately for every point in a snapshot.
        stamp = pd.Timestamp(value)
        return (
            stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
        ).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def bindings(session: Session, target_id: str, made_at: pd.Timestamp, calcs: tuple[str, ...]):
    """Highest priority first; a binding is valid on both inclusive boundary dates.

    Freeze the mapping at the call date, rather than silently remapping an old call to
    today's symbol. IDs break priority ties deterministically.
    """
    day = made_at.date()
    return session.scalars(
        select(SeriesBinding)
        .where(
            SeriesBinding.target_id == target_id,
            SeriesBinding.calc.in_(calcs),
            or_(SeriesBinding.valid_from.is_(None), SeriesBinding.valid_from <= day),
            or_(SeriesBinding.valid_to.is_(None), SeriesBinding.valid_to >= day),
        )
        .order_by(SeriesBinding.priority.desc(), SeriesBinding.id)
    ).all()


def binding_snapshot(binding: SeriesBinding) -> dict:
    return json_value(
        {
            "series_id": str(binding.id),
            **{
                k: getattr(binding, k)
                for k in (
                    "target_id",
                    "vendor",
                    "symbol",
                    "calc",
                    "valid_from",
                    "valid_to",
                    "quote_direction",
                    "unit",
                    "priority",
                )
            },
        }
    )


def target_spec(target: Target, binding: SeriesBinding) -> TargetSpec:
    # Registry prose describes the target, not an enum. The machine override is useful
    # for unusual proxies. Yield-up on a bond total-return proxy means price-down.
    sign = target.meta.get("resolution_sign")
    if sign is None:
        sign = -1 if target.kind in {"yield", "rate"} and binding.calc == "total_return" else 1
    try:
        return TargetSpec(sign, binding.quote_direction)
    except ValueError as exc:
        raise ScoringDataError(f"invalid target/binding sign convention: {exc}") from exc


def price_level_scale(target: Target, binding: SeriesBinding, source_unit: str | None) -> float:
    """Require an explicit mapping to this instrument and total-return rebasing.

    Unit names alone cannot identify a price scale: e.g. an index and its rebased
    ETF proxy may both say "index points". A binding-specific factor also makes an
    identity conversion explicit, rather than inferring one from matching text.
    """
    conversions = target.meta.get("price_level_conversions")
    conversion = conversions.get(str(binding.id)) if isinstance(conversions, dict) else None
    if not isinstance(conversion, dict):
        raise ScoringDataError(
            "numeric target and total-return proxy have incompatible units/scale; "
            "explicit level conversion required for selected binding"
        )
    factor = conversion.get("factor")
    if (
        not source_unit
        or not binding.unit
        or conversion.get("source_unit") != source_unit
        or type(factor) not in (int, float)
        or not math.isfinite(factor)
        or factor <= 0
    ):
        raise ScoringDataError(
            "invalid explicit level conversion: incompatible units or factor for selected binding"
        )
    return float(factor)


def price_series(session: Session, binding: SeriesBinding, cutoff: pd.Timestamp):
    rows = session.scalars(
        select(Price)
        .where(
            Price.vendor == binding.vendor,
            Price.symbol == binding.symbol,
            Price.field == "total_return",
            Price.as_of <= cutoff,
            Price.known_at <= cutoff,
        )
        .order_by(Price.as_of, Price.known_at.desc())
    ).all()
    points = {}
    for row in rows:
        points.setdefault(row.as_of, row)
    selected = list(points.values())
    snapshot = {
        **binding_snapshot(binding),
        "cutoff": cutoff.isoformat(),
        "observations": [
            json_value(
                {
                    "as_of": p.as_of,
                    "known_at": p.known_at,
                    "vintage": p.known_at,
                    "field": p.field,
                    "value": p.value,
                    "currency": p.currency,
                }
            )
            for p in selected
        ],
    }
    series = pd.Series(
        [p.value for p in selected],
        index=pd.DatetimeIndex([p.as_of for p in selected], tz="UTC"),
        dtype=float,
    )
    return series, snapshot


def require_fresh_anchors(series: pd.Series, made_at: pd.Timestamp, end: pd.Timestamp) -> None:
    """EOD proxies must cover both dates; do not carry a delisted price indefinitely."""
    for at in (made_at, end):
        anchor = series.index[series.index <= at]
        if not len(anchor) or at - anchor[-1] > pd.Timedelta(days=7):
            raise ScoringDataError(f"no EOD observation within seven days before {at}")
    if series.index[-1] < end:
        raise ScoringDataError("total-return history does not yet cover the horizon")


@dataclass(frozen=True)
class MarketPath:
    kind: str
    value: float
    snapshot: dict


def market_paths(session: Session, target_id: str, made_at: pd.Timestamp, end: pd.Timestamp):
    """Quotes use as_of=maturity, known_at=quote time, field=forward/ois/breakeven.

    Levels must already be expressed in the outcome binding's units. Only exact
    maturities are used; there is no implicit interpolation or extrapolation.
    """
    paths = {}
    for binding in bindings(session, target_id, made_at, MARKET_KINDS):
        if binding.calc in paths:
            continue
        row = session.scalar(
            select(Price)
            .where(
                Price.vendor == binding.vendor,
                Price.symbol == binding.symbol,
                Price.field == binding.calc,
                Price.as_of == end,
                Price.known_at <= made_at,
            )
            .order_by(Price.known_at.desc())
            .limit(1)
        )
        if row is not None and math.isfinite(row.value):
            paths[binding.calc] = MarketPath(
                binding.calc,
                row.value,
                {
                    **binding_snapshot(binding),
                    **json_value(
                        {
                            "as_of": row.as_of,
                            "known_at": row.known_at,
                            "vintage": row.known_at,
                            "value": row.value,
                        }
                    ),
                },
            )
    return list(paths.values())


def macro_period(target: Target, end: pd.Timestamp, explicit: object = None) -> date:
    if explicit is not None:
        if not isinstance(explicit, str):
            raise ScoringDataError("invalid forecast.meta.period; use YYYY-MM-DD")
        try:
            return date.fromisoformat(explicit)
        except ValueError as exc:
            raise ScoringDataError("invalid forecast.meta.period; use YYYY-MM-DD") from exc
    if target.reference_period == "monthly":
        return date(end.year, end.month, 1)
    if target.reference_period == "quarterly":
        return date(end.year, ((end.month - 1) // 3) * 3 + 1, 1)
    if target.reference_period in {"annual", "yearly"}:
        return date(end.year, 1, 1)
    if target.reference_period in {"daily", "daily close", "policy decision date"}:
        return end.date()
    raise ScoringDataError("macro reference period is unspecified; supply forecast.meta.period")


def macro_table(session: Session, binding: SeriesBinding, cutoff: pd.Timestamp):
    rows = session.scalars(
        select(MacroVintage)
        .where(
            MacroVintage.vendor == binding.vendor,
            MacroVintage.series == binding.symbol,
            MacroVintage.known_at <= cutoff,
            MacroVintage.vintage_date <= cutoff.date(),
        )
        .order_by(MacroVintage.period, MacroVintage.known_at, MacroVintage.vintage_date)
    ).all()
    frame = pd.DataFrame(
        [
            {
                "period": p.period,
                "known_at": p.known_at,
                "value": p.value,
                "vintage": p.vintage_date,
                "unit": p.unit,
            }
            for p in rows
        ],
        columns=["period", "known_at", "value", "vintage", "unit"],
    )
    return frame, {
        **binding_snapshot(binding),
        "cutoff": cutoff.isoformat(),
        "observations": json_value(frame.to_dict("records")),
    }


def macro_actual(frame: pd.DataFrame, period: date, calc: str):
    value, released = first_print(frame, period)
    if calc == "yoy":
        prior = period.replace(year=period.year - 1)
        old, old_at = first_print(frame, prior)
        if old <= 0 or utc_instant(old_at, "known_at") > utc_instant(released, "known_at"):
            raise ScoringDataError("year-ago first print unavailable at the current first print")
        value = (value / old - 1) * 100
    return value, utc_instant(released, "known_at")
