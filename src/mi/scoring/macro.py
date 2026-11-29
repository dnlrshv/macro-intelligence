"""Macro release forecasts: error versus the first print, never a revised vintage.

Release times (`known_at`) and `made_at` are compared in UTC, naive ones taken as UTC, so vintages
may mix naive and aware times, as datetimes or text (read as in `mi.scoring.timestamps`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mi.scoring.information import CONSENSUS, InformationScore, information_score
from mi.scoring.policy import DEFAULT_POLICY, ScoringPolicy
from mi.scoring.series import ScoringDataError
from mi.scoring.timestamps import parse_timestamps, utc_instant


def first_print(
    vintages: pd.DataFrame,
    period: object,
    *,
    period_col: str = "period",
    known_col: str = "known_at",
    value_col: str = "value",
) -> tuple[float, pd.Timestamp]:
    """Value and release time of the earliest vintage for `period` (ALFRED-style table).

    The earliest release is the earliest instant in UTC. `known_col` is read whole, every period
    at once, so the period asked for cannot change how a date in it reads; the release time comes
    back as the table gives it (naive stays naive). The earliest release is chosen before looking
    at values: a missing or non-finite value there means the first print is unavailable, never
    that a later revision stands in for it.
    """
    missing = {period_col, known_col, value_col} - set(vintages.columns)
    if missing:
        raise ValueError(f"vintages missing columns {sorted(missing)}")
    table = vintages.reset_index(drop=True)  # positional: vintages may repeat index labels
    parsed = parse_timestamps(table[known_col])
    known = pd.to_datetime(parsed, utc=True)
    rows = table[(table[period_col] == period) & known.notna()]
    if rows.empty:
        raise ScoringDataError(f"no vintage for period {period!r}")
    released = known[rows.index]
    first_at = released.min()
    first = rows[released == first_at]
    values = first[value_col].astype(float)
    if not np.isfinite(values.to_numpy()).all():
        raise ScoringDataError(
            f"first print for period {period!r} (released {first_at}) is missing or non-finite"
        )
    if values.nunique() > 1:
        raise ValueError(f"conflicting first-print values for period {period!r}")
    return float(values.iloc[0]), parsed.loc[first.index[0]]


@dataclass(frozen=True)
class MacroScore:
    period: object
    first_print: float
    first_print_at: pd.Timestamp
    error: float  # forecast - first print
    abs_error: float
    information: InformationScore | None  # versus external consensus, judged on the first print
    policy_version: str


def macro_forecast_error(
    forecast_value: float,
    vintages: pd.DataFrame,
    period: object,
    consensus: float | None = None,
    scale: float = 1.0,
    made_at: pd.Timestamp | None = None,
    policy: ScoringPolicy = DEFAULT_POLICY,
) -> MacroScore:
    if not math.isfinite(float(forecast_value)):
        raise ValueError("forecast_value must be finite")
    value, at = first_print(vintages, period)
    if made_at is not None and utc_instant(at, "known_at") <= utc_instant(made_at, "made_at"):
        raise ScoringDataError(
            f"first print for {period!r} was known at {at}, before the forecast ({made_at})"
        )
    info = (
        None
        if consensus is None
        else information_score(forecast_value, consensus, value, scale, CONSENSUS, policy)
    )
    err = float(forecast_value) - value
    return MacroScore(
        period=period,
        first_print=value,
        first_print_at=at,
        error=err,
        abs_error=abs(err),
        information=info,
        policy_version=policy.policy_version,
    )
