"""B. Value: ex-ante volatility-normalised excess return of the implied position.

    z = s * (R_realised - R_benchmark_or_forward) / (sigma_trailing_at_made_at * sqrt(h))

`R_realised` is the simple return of the total-return series over the horizon, `s` is the
implied position sign (forecast direction x target `sign_convention` x `quote_direction`), sigma
is the std of the `policy.vol_window` (60) per-observation log returns ending at the made_at
anchor, and `h` is the number of observations in the horizon. The benchmark is a total-return
series (its return over the same dates), a scalar forward/carry-implied return over the horizon,
or None (zero). Max adverse excursion is a diagnostic and never enters `z`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mi.scoring.policy import DEFAULT_POLICY, ScoringPolicy
from mi.scoring.series import (
    DIRECT,
    Horizon,
    ScoringDataError,
    TargetSpec,
    anchor_position,
    clean_series,
    resolve_window,
    trailing_vol,
)


@dataclass(frozen=True)
class ValueScore:
    position_sign: int
    realised_return: float
    benchmark_return: float
    excess_return: float  # signed for the implied position
    sigma: float  # per-observation, ex-ante
    h: int
    z: float
    mae: float  # max adverse excursion of the position, as a positive fraction
    mae_z: float
    resolved_at: pd.Timestamp
    policy_version: str


def _benchmark_return(
    benchmark: pd.Series | float | None, start_at: pd.Timestamp, end_at: pd.Timestamp
) -> float:
    if benchmark is None:
        return 0.0
    if isinstance(benchmark, pd.Series):
        b = clean_series(benchmark, "benchmark")
        v = b.to_numpy()
        i0 = anchor_position(b.index, start_at)
        i1 = anchor_position(b.index, end_at)
        if end_at > b.index[-1]:
            raise ScoringDataError("benchmark series does not cover the horizon end")
        return float(v[i1] / v[i0] - 1.0)
    r = float(benchmark)
    if not math.isfinite(r):
        raise ValueError("benchmark return must be finite")
    return r


def value_score(
    tr: pd.Series,
    made_at: pd.Timestamp,
    horizon: Horizon,
    direction: int,
    target: TargetSpec = DIRECT,
    benchmark: pd.Series | float | None = None,
    policy: ScoringPolicy = DEFAULT_POLICY,
) -> ValueScore:
    s = clean_series(tr, "total-return series")
    sign = target.series_direction(direction)
    w = resolve_window(s, made_at, horizon)
    if w is None:
        raise ScoringDataError(f"horizon from {made_at} is not yet observed in the series")
    v = s.to_numpy()
    sigma = trailing_vol(v, w.start_pos, policy.vol_window)
    realised = float(v[w.end_pos] / v[w.start_pos] - 1.0)
    bench = _benchmark_return(benchmark, w.start_at, w.end_at)
    excess = sign * (realised - bench)
    scale = sigma * math.sqrt(w.h)
    path = sign * (v[w.start_pos : w.end_pos + 1] / v[w.start_pos] - 1.0)
    mae = float(max(0.0, -np.min(path)))
    return ValueScore(
        position_sign=sign,
        realised_return=realised,
        benchmark_return=bench,
        excess_return=excess,
        sigma=sigma,
        h=w.h,
        z=excess / scale,
        mae=mae,
        mae_z=mae / scale,
        resolved_at=w.end_at,
        policy_version=policy.policy_version,
    )
