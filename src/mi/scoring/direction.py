"""A. Direction skill: hit at the stated (1x) horizon minus the base rate of that sign.

The base rate is the share of all complete `horizon` windows in the supplied history whose
series move had the forecast's sign, so a permabull on a rising index scores ~0 skill even with
a ~0.7 raw hit rate. Hits at 2x/3x are "early" diagnostics only: they set the right/early/wrong
label but never touch `skill`, which is the only number that enters the rank.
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
    clean_series,
    horizon_window_returns,
    resolve_window,
    scale_horizon,
)

RIGHT = "right"
EARLY = "early"
WRONG = "wrong"


def base_rate(history: pd.Series, horizon: Horizon, series_direction: int) -> float:
    """Share of `horizon` windows in `history` whose move had sign `series_direction`."""
    rets = horizon_window_returns(history, horizon)
    if rets.size == 0:
        raise ScoringDataError("history is shorter than one horizon; base rate undefined")
    return float(np.mean(np.sign(rets) == series_direction))


def realised_hit(
    series: pd.Series, made_at: pd.Timestamp, horizon: Horizon, series_direction: int
) -> float:
    """1.0/0.0 if the series moved in `series_direction` over the horizon; NaN if unresolved."""
    s = clean_series(series)
    w = resolve_window(s, made_at, horizon)
    if w is None:
        return math.nan
    v = s.to_numpy()
    return float(np.sign(v[w.end_pos] / v[w.start_pos] - 1.0) == series_direction)


@dataclass(frozen=True)
class DirectionScore:
    hit: float
    base_rate: float
    skill: float
    early_hits: dict[int, float]
    label: str
    resolved_at: pd.Timestamp
    policy_version: str

    @property
    def rank_score(self) -> float:
        """The only direction number that enters the leaderboard: 1x skill."""
        return self.skill


def direction_score(
    series: pd.Series,
    made_at: pd.Timestamp,
    horizon: Horizon,
    direction: int,
    target: TargetSpec = DIRECT,
    history: pd.Series | None = None,
    policy: ScoringPolicy = DEFAULT_POLICY,
) -> DirectionScore:
    """Score a direction call. `history` (default: `series`) supplies the base rate."""
    s = clean_series(series)
    sd = target.series_direction(direction)
    w = resolve_window(s, made_at, horizon)
    if w is None:
        raise ScoringDataError(f"horizon from {made_at} is not yet observed in the series")
    hit = realised_hit(s, made_at, horizon, sd)
    br = base_rate(s if history is None else history, horizon, sd)
    early = {
        k: realised_hit(s, made_at, scale_horizon(horizon, k), sd) for k in policy.early_multiples
    }
    if hit == 1.0:
        label = RIGHT
    elif any(v == 1.0 for v in early.values()):
        label = EARLY
    else:
        label = WRONG
    return DirectionScore(
        hit=hit,
        base_rate=br,
        skill=hit - br,
        early_hits=early,
        label=label,
        resolved_at=w.end_at,
        policy_version=policy.policy_version,
    )
