"""Price/total-return series helpers shared by the scoring metrics.

Conventions:
- A series is a `pd.Series` of positive levels on a sorted `DatetimeIndex` (NaNs dropped).
- The anchor observation for a forecast is the last one at or before `made_at`; everything
  "ex-ante" uses observations up to and including the anchor only.
- A horizon is either an `int` number of observations, or a `pd.DateOffset`/`pd.Timedelta`
  added to `made_at`; the end observation is the last one at or before `made_at + horizon`.
- `h` in `sqrt(h)` is the number of observations between anchor and end, matching the
  per-observation trailing volatility.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mi.scoring.timestamps import parse_timestamp

Horizon = int | pd.DateOffset | pd.Timedelta


class ScoringDataError(ValueError):
    """The supplied data cannot resolve the requested score (missing history, horizon not over)."""


def _sign_value(value: int | str, field: str) -> int:
    if isinstance(value, str):
        mapping = {"direct": 1, "inverse": -1, "+1": 1, "-1": -1, "positive": 1, "negative": -1}
        if value.lower() not in mapping:
            raise ValueError(f"{field} must be +1/-1 or one of {sorted(mapping)}")
        return mapping[value.lower()]
    if value not in (1, -1) or isinstance(value, bool):
        raise ValueError(f"{field} must be +1 or -1")
    return int(value)


@dataclass(frozen=True)
class TargetSpec:
    """How a forecast's direction on a target maps onto its resolution series.

    `sign_convention`: +1 when "target up" means the proxy series goes up; -1 when it goes down
    (e.g. a yield target resolved on a bond total-return index).
    `quote_direction`: +1 for a direct quote, -1 for an inverted quote (e.g. a JPY call resolved
    on USDJPY).
    """

    sign_convention: int | str = 1
    quote_direction: int | str = 1

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "sign_convention", _sign_value(self.sign_convention, "sign_convention")
        )
        object.__setattr__(
            self, "quote_direction", _sign_value(self.quote_direction, "quote_direction")
        )

    @property
    def series_sign(self) -> int:
        return int(self.sign_convention) * int(self.quote_direction)

    def series_direction(self, direction: int) -> int:
        return check_direction(direction) * self.series_sign


DIRECT = TargetSpec()


def check_direction(direction: int) -> int:
    if direction not in (1, -1) or isinstance(direction, bool):
        raise ValueError("direction must be +1 (up) or -1 (down)")
    return int(direction)


def clean_series(series: pd.Series, name: str = "series") -> pd.Series:
    if not isinstance(series, pd.Series):
        raise TypeError(f"{name} must be a pandas Series")
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError(f"{name} must have a DatetimeIndex")
    s = series.dropna().astype(float)
    if not s.index.is_monotonic_increasing:
        s = s.sort_index()
    if s.index.has_duplicates:
        raise ValueError(f"{name} has duplicate timestamps")
    if len(s) == 0:
        raise ScoringDataError(f"{name} is empty")
    if not np.isfinite(s.to_numpy()).all():
        raise ValueError(f"{name} must be finite (NaNs are dropped, infinities are rejected)")
    if (s.to_numpy() <= 0).any():
        raise ValueError(f"{name} must be strictly positive (levels / total-return index)")
    return s


def anchor_position(index: pd.DatetimeIndex, made_at: pd.Timestamp) -> int:
    pos = int(index.searchsorted(parse_timestamp(made_at, "made_at"), side="right")) - 1
    if pos < 0:
        raise ScoringDataError(f"no observation at or before made_at={made_at}")
    return pos


def scale_horizon(horizon: Horizon, k: int) -> Horizon:
    if isinstance(horizon, bool):
        raise TypeError("horizon must not be bool")
    if isinstance(horizon, int | np.integer):
        return int(horizon) * k
    return horizon * k


def end_position(
    index: pd.DatetimeIndex, start_pos: int, made_at: pd.Timestamp, horizon: Horizon
) -> int | None:
    """Position of the horizon-end observation, or None if the horizon is not yet observed."""
    made_at = parse_timestamp(made_at, "made_at")
    if isinstance(horizon, bool):
        raise TypeError("horizon must not be bool")
    if isinstance(horizon, int | np.integer):
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        end = start_pos + int(horizon)
        return end if end < len(index) else None
    end_ts = made_at + horizon
    if end_ts <= made_at:
        raise ValueError("horizon must be positive")
    if end_ts > index[-1]:
        return None
    return int(index.searchsorted(end_ts, side="right")) - 1


def horizon_window_returns(series: pd.Series, horizon: Horizon) -> np.ndarray:
    """Simple returns over every complete `horizon` window starting at each observation."""
    s = clean_series(series, "history")
    v = s.to_numpy()
    if isinstance(horizon, bool):
        raise TypeError("horizon must not be bool")
    if isinstance(horizon, int | np.integer):
        h = int(horizon)
        if h <= 0:
            raise ValueError("horizon must be positive")
        if h >= len(v):
            return np.array([], dtype=float)
        return v[h:] / v[:-h] - 1.0
    ends = s.index + horizon
    n_valid = int((ends <= s.index[-1]).sum())
    if n_valid == 0:
        return np.array([], dtype=float)
    end_pos = s.index.searchsorted(ends[:n_valid], side="right") - 1
    return v[end_pos] / v[:n_valid] - 1.0


def log_returns(values: np.ndarray) -> np.ndarray:
    return np.diff(np.log(values))


def trailing_vol(values: np.ndarray, pos: int, window: int) -> float:
    """Std (ddof=1) of the `window` per-observation log returns ending at `pos` (ex-ante)."""
    if pos < window:
        raise ScoringDataError(
            f"need {window} returns before the anchor for trailing vol, have {pos}"
        )
    r = log_returns(values[pos - window : pos + 1])
    sigma = float(np.std(r, ddof=1))
    if not math.isfinite(sigma) or sigma <= 0:
        raise ScoringDataError("trailing volatility is zero or undefined")
    return sigma


def trailing_difference_vol(
    values: np.ndarray, pos: int, window: int = 60, min_observations: int = 20
) -> float:
    """Sample std of daily level differences strictly before ``pos``.

    Unlike ``trailing_vol``, ``pos`` is an exclusive boundary (the reaction anchor).
    Levels may be negative or zero. Callers convert yield levels to basis points first.
    At most ``window`` differences use ``window + 1`` levels; gaps are never dropped.
    """
    for name, value in (("pos", pos), ("window", window), ("min_observations", min_observations)):
        if isinstance(value, bool) or not isinstance(value, int | np.integer):
            raise ValueError(f"{name} must be an integer")
    levels = np.asarray(values, dtype=float)
    if levels.ndim != 1 or not 0 <= pos <= len(levels):
        raise ValueError("values must be one-dimensional and pos within [0, len(values)]")
    if not 2 <= min_observations <= window:
        raise ValueError("need 2 <= min_observations <= window")
    count = min(window, max(0, pos - 1))
    if count < min_observations:
        raise ScoringDataError(f"need {min_observations} daily changes before anchor, have {count}")
    history = levels[pos - count - 1 : pos]
    if not np.isfinite(history).all():
        raise ScoringDataError("trailing history contains missing or nonfinite levels")
    sigma = float(np.std(np.diff(history), ddof=1))
    if not math.isfinite(sigma) or sigma <= 0:
        raise ScoringDataError("trailing volatility is zero or undefined")
    return sigma


@dataclass(frozen=True)
class Window:
    """Resolved [anchor, end] window of a forecast on one series."""

    start_pos: int
    end_pos: int
    start_at: pd.Timestamp
    end_at: pd.Timestamp

    @property
    def h(self) -> int:
        return self.end_pos - self.start_pos


def resolve_window(series: pd.Series, made_at: pd.Timestamp, horizon: Horizon) -> Window | None:
    s = series
    made_at = parse_timestamp(made_at, "made_at")
    start = anchor_position(s.index, made_at)
    end = end_position(s.index, start, made_at, horizon)
    if end is None:
        return None
    if end <= start:
        raise ScoringDataError("horizon contains no observation after the anchor")
    return Window(start, end, s.index[start], s.index[end])
