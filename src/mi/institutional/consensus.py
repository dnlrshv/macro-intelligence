"""Point-in-time external consensus over institutional forecast vintages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from statistics import median

from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.db.models import Forecast, Institution
from mi.institutional.loaders import period_end as forecast_period_end


@dataclass(frozen=True, slots=True)
class Consensus:
    target_id: str
    period_end: datetime
    as_of: datetime
    value: float | None
    n_forecasts: int
    forecasts: tuple[Forecast, ...]


def _as_of(value: date | datetime) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("as_of must be timezone-aware")
        return value.astimezone(UTC)
    return datetime.combine(value, time.max, tzinfo=UTC)


def _period_identity(value: date | datetime | str) -> tuple[datetime, str]:
    if isinstance(value, str):
        raw = value.strip().upper()
        if re.fullmatch(r"\d{4}", raw):
            identity = raw
        elif match := re.fullmatch(r"(\d{4})-?Q([1-4])", raw):
            identity = f"{match[1]}Q{match[2]}"
        elif match := re.fullmatch(r"(\d{4})-?(?:M)?(\d{2})", raw):
            identity = f"{match[1]}-{match[2]}"
        else:
            raise ValueError(f"unsupported period identity {value!r}")
        return forecast_period_end(identity), identity
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("period_end must be timezone-aware")
        day = value.astimezone(UTC).date()
    else:
        day = value
    if day.month == 12 and day.day == 31:
        identity = f"{day.year:04d}"
    elif day.month in (3, 6, 9, 12) and day.day == (31 if day.month in (3, 12) else 30):
        identity = f"{day.year:04d}Q{(day.month - 1) // 3 + 1}"
    else:
        identity = f"{day.year:04d}-{day.month:02d}"
    return forecast_period_end(identity), identity


def get_consensus(
    session: Session,
    *,
    target_id: str,
    period_end: date | datetime | str,
    as_of: date | datetime,
) -> Consensus:
    """Return the median latest-per-provider forecast known by ``as_of``.

    ``period_end`` selects the forecast period, while the independent ``made_at`` cutoff
    ensures later vintages cannot leak into historical consensus queries.
    """
    cutoff = _as_of(as_of)
    end, identity = _period_identity(period_end)
    rows = list(
        session.scalars(
            select(Forecast)
            .join(Institution, Institution.id == Forecast.institution_id)
            .where(
                Forecast.target_id == target_id,
                Forecast.horizon_end == end,
                Forecast.made_at <= cutoff,
                Forecast.meta["institutional"].as_boolean().is_(True),
            )
            .order_by(Forecast.made_at.desc(), Forecast.id.desc())
        ).all()
    )
    latest: dict[tuple[str, str], Forecast] = {}
    for row in rows:
        try:
            row_identity = _period_identity(str((row.meta or {}).get("period", "")))[1]
        except ValueError:
            continue
        if row_identity != identity:
            continue
        provider = str((row.meta or {}).get("provider", ""))
        key = (str(row.institution_id), provider)
        latest.setdefault(key, row)
    forecasts = tuple(latest.values())
    values = [float(row.value_level) for row in forecasts if row.value_level is not None]
    return Consensus(
        target_id=target_id,
        period_end=end,
        as_of=cutoff,
        value=median(values) if values else None,
        n_forecasts=len(values),
        forecasts=forecasts,
    )
