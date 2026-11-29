"""Turn direction forecasts into leaderboard trial rows.

- Conditional forecasts are scored only if the condition was met by its deadline; otherwise
  they are void (or pending while the deadline is open) and never reach the leaderboard.
- Horizonless views are soft-scored at `policy.soft_horizons_months` (3/6/12m) in their own
  `soft_*` columns and enter the rank only through `rank_score`; the leaderboard applies
  `policy.horizonless_weight` to them (`weight` here is the per-kind base weight, 1.0).
- Every row carries `policy_version`; the columns (`trial_schema`) are the same with no forecasts.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mi.scoring.direction import base_rate, direction_score, realised_hit
from mi.scoring.policy import DEFAULT_POLICY, PRIMARY_TIER, ScoringPolicy
from mi.scoring.series import DIRECT, Horizon, TargetSpec, check_direction, clean_series
from mi.scoring.timestamps import (
    parse_timestamp,
    parse_timestamps,
    utc_instant,
    validate_timestamp,
)

SCORED = "scored"
PENDING_HORIZON = "pending_horizon"
PENDING_CONDITION = "pending_condition"
VOID_CONDITION_UNMET = "void_condition_unmet"

UNCONDITIONAL = "unconditional"
CONDITION_MET = "met"
CONDITION_UNMET = "unmet"
CONDITION_PENDING = "pending"


def condition_status(
    deadline: pd.Timestamp | None,
    met_at: pd.Timestamp | None,
    as_of: pd.Timestamp,
) -> str:
    """`met` only if the condition occurred (as known at `as_of`) on or before its deadline."""
    as_of = utc_instant(as_of, "as_of")
    if deadline is None and met_at is None:
        return UNCONDITIONAL
    if deadline is None:
        raise ValueError("a conditional forecast needs a condition deadline")
    deadline = utc_instant(deadline, "condition_deadline")
    if met_at is not None:
        met_at = utc_instant(met_at, "condition_met_at")
        if met_at <= as_of:
            return CONDITION_MET if met_at <= deadline else CONDITION_UNMET
    return CONDITION_PENDING if as_of < deadline else CONDITION_UNMET


def soft_columns(policy: ScoringPolicy = DEFAULT_POLICY) -> list[str]:
    cols = []
    for m in policy.soft_horizons_months:
        cols += [f"soft_{m}m_hit", f"soft_{m}m_base_rate", f"soft_{m}m_skill"]
    return [*cols, "soft_skill", "soft_n_resolved", "soft_weight"]


def trial_schema(policy: ScoringPolicy = DEFAULT_POLICY) -> dict[str, str]:
    """Columns of `score_direction_forecasts` in order, with their dtype when there are no rows."""
    text, num, ts = "str", "float64", "datetime64[ns]"
    return {
        "forecast_key": text,
        "forecaster": text,
        "institution": text,
        "target": text,
        "sighting_tier": text,
        "made_at": ts,
        "is_horizonless": "bool",
        "condition": text,
        "probability": num,
        "hit": num,
        "base_rate": num,
        "skill": num,
        "label": text,
        **{f"early_{k}x": num for k in policy.early_multiples},
        **dict.fromkeys(soft_columns(policy), num),
        "rank_score": num,
        "weight": num,
        "outcome": num,
        "policy_version": text,
        "resolve_at": ts,
        "status": text,
    }


def soft_direction_scores(
    series: pd.Series,
    made_at: pd.Timestamp,
    direction: int,
    target: TargetSpec = DIRECT,
    history: pd.Series | None = None,
    policy: ScoringPolicy = DEFAULT_POLICY,
) -> dict[str, float]:
    """Soft direction skill of a horizonless view at each soft horizon (NaN if unresolved)."""
    s = clean_series(series)
    sd = target.series_direction(direction)
    out: dict[str, float] = {}
    skills = []
    for m in policy.soft_horizons_months:
        h = pd.DateOffset(months=m)
        hit = realised_hit(s, made_at, h, sd)
        br = (
            base_rate(s if history is None else history, h, sd) if not math.isnan(hit) else math.nan
        )
        out[f"soft_{m}m_hit"] = hit
        out[f"soft_{m}m_base_rate"] = br
        out[f"soft_{m}m_skill"] = hit - br
        if not math.isnan(hit):
            skills.append(hit - br)
    out["soft_skill"] = float(np.mean(skills)) if skills else math.nan
    out["soft_n_resolved"] = float(len(skills))
    out["soft_weight"] = policy.horizonless_weight
    return out


@dataclass(frozen=True)
class DirectionForecast:
    forecast_key: str
    forecaster: str
    target: str
    made_at: pd.Timestamp
    direction: int
    horizon: Horizon | None = None  # None: horizonless view
    institution: str | None = None
    sighting_tier: str = PRIMARY_TIER
    condition_deadline: pd.Timestamp | None = None
    condition_met_at: pd.Timestamp | None = None
    probability: float | None = None  # stated probability that the direction is right

    def __post_init__(self) -> None:
        # Validate at the producer boundary, but retain text: a batch's first numeric date
        # determines the order of ambiguous dates, which cannot be fixed at construction.
        for name in ("made_at", "condition_deadline", "condition_met_at"):
            value = getattr(self, name)
            if isinstance(value, str):
                validate_timestamp(value, name)


def _window_end(made_at: pd.Timestamp, horizon: Horizon, s: pd.Series) -> pd.Timestamp:
    if isinstance(horizon, int | np.integer):
        pos = int(s.index.searchsorted(made_at, side="right")) - 1 + int(horizon)
        return s.index[pos] if pos < len(s) else pd.NaT
    return made_at + horizon


def score_direction_forecasts(
    forecasts: Iterable[DirectionForecast],
    series: Mapping[str, pd.Series],
    targets: Mapping[str, TargetSpec] | None = None,
    history: Mapping[str, pd.Series] | None = None,
    as_of: pd.Timestamp | None = None,
    policy: ScoringPolicy = DEFAULT_POLICY,
) -> pd.DataFrame:
    """One row per forecast. Series and explicit `history` are truncated at `as_of` so nothing
    later can leak in."""
    targets = targets or {}
    history = history or {}
    as_of = None if as_of is None else parse_timestamp(as_of, "as_of")
    forecasts = list(forecasts)
    times = {
        name: parse_timestamps(pd.Series([getattr(f, name) for f in forecasts], name=name))
        for name in ("made_at", "condition_deadline", "condition_met_at")
    }
    rows = []
    for i, f in enumerate(forecasts):
        check_direction(f.direction)
        made_at = times["made_at"].iloc[i]
        s = clean_series(series[f.target], f"series[{f.target}]")
        cutoff = s.index[-1] if as_of is None else as_of
        s = s[s.index <= cutoff]
        spec = targets.get(f.target, DIRECT)
        hist = history.get(f.target)
        if hist is not None:
            hist = clean_series(hist, f"history[{f.target}]")
            hist = hist[hist.index <= cutoff]
        horizonless = f.horizon is None
        row: dict[str, object] = {
            "forecast_key": f.forecast_key,
            "forecaster": f.forecaster,
            "institution": f.institution,
            "target": f.target,
            "sighting_tier": f.sighting_tier,
            "made_at": made_at,
            "is_horizonless": horizonless,
            "condition": condition_status(
                None if f.condition_deadline is None else times["condition_deadline"].iloc[i],
                None if f.condition_met_at is None else times["condition_met_at"].iloc[i],
                cutoff,
            ),
            "probability": math.nan if f.probability is None else float(f.probability),
            "hit": math.nan,
            "base_rate": math.nan,
            "skill": math.nan,
            "label": None,
            **{f"early_{k}x": math.nan for k in policy.early_multiples},
            **dict.fromkeys(soft_columns(policy), math.nan),
            "rank_score": math.nan,
            "weight": 1.0,
            "outcome": math.nan,
            "policy_version": policy.policy_version,
        }
        longest = pd.DateOffset(months=max(policy.soft_horizons_months))
        row["resolve_at"] = made_at + longest if horizonless else _window_end(made_at, f.horizon, s)
        if row["condition"] == CONDITION_UNMET:
            row["status"] = VOID_CONDITION_UNMET
        elif row["condition"] == CONDITION_PENDING:
            row["status"] = PENDING_CONDITION
        elif horizonless:
            soft = soft_direction_scores(s, made_at, f.direction, spec, hist, policy)
            row.update(soft)
            row["rank_score"] = soft["soft_skill"]
            row["status"] = SCORED if soft["soft_n_resolved"] > 0 else PENDING_HORIZON
        else:
            end = row["resolve_at"]
            if pd.isna(end) or end > s.index[-1]:
                row["status"] = PENDING_HORIZON
            else:
                d = direction_score(s, made_at, f.horizon, f.direction, spec, hist, policy)
                row.update(
                    hit=d.hit,
                    base_rate=d.base_rate,
                    skill=d.skill,
                    label=d.label,
                    resolve_at=d.resolved_at,
                    rank_score=d.rank_score,
                    outcome=d.hit,
                    status=SCORED,
                    **{f"early_{k}x": v for k, v in d.early_hits.items()},
                )
        rows.append(row)
    if not rows:
        schema = trial_schema(policy)
        return pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in schema.items()})
    return pd.DataFrame(rows)
