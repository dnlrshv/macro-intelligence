"""Single stocks: price-target terminal error and touch, ratings versus the sector index.

A target "touch" is only informative relative to how likely a random walk was to touch it, so
the touch is normalised by the driftless Brownian barrier-hit probability

    p = 2 * Phi(-|ln(K / S0)| / (sigma * sqrt(h)))

with sigma the ex-ante per-observation log volatility at made_at, and `touch_skill = touched - p`.
Touches are detected on the supplied observations (typically daily closes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mi.scoring.policy import DEFAULT_POLICY, ScoringPolicy
from mi.scoring.series import (
    Horizon,
    ScoringDataError,
    clean_series,
    resolve_window,
    trailing_vol,
)


def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def barrier_hit_probability(s0: float, k: float, sigma: float, h: float) -> float:
    """P(driftless log-Brownian path from s0 touches k within h), per-step vol sigma.

    Every input must be finite and positive: a missing (NaN) or infinite price, volatility or
    horizon raises instead of coming out as a certain (1.0) or impossible (0.0) touch.
    """
    for name, v in {"s0": s0, "k": k, "sigma": sigma, "h": h}.items():
        if not (math.isfinite(v) and v > 0):
            raise ValueError(f"{name} must be finite and positive, got {v!r}")
    b = abs(math.log(k) - math.log(s0))  # not log(k / s0): the ratio can overflow or underflow
    return min(1.0, 2.0 * norm_cdf(-b / (sigma * math.sqrt(h))))


@dataclass(frozen=True)
class PriceTargetScore:
    s0: float
    target_price: float
    implied_direction: int  # +1 if the target is above S0
    sigma: float
    h: int
    touched: bool
    touch_probability: float
    touch_skill: float  # touched - touch_probability
    terminal_price: float
    terminal_log_error: float  # ln(S_T / K)
    terminal_pct_error: float  # S_T / K - 1
    terminal_error_z: float  # ln(S_T / K) / (sigma * sqrt(h))
    direction_hit: float
    resolved_at: pd.Timestamp
    policy_version: str


def price_target_score(
    prices: pd.Series,
    made_at: pd.Timestamp,
    horizon: Horizon,
    target_price: float,
    policy: ScoringPolicy = DEFAULT_POLICY,
) -> PriceTargetScore:
    s = clean_series(prices, "prices")
    if not (math.isfinite(target_price) and target_price > 0):
        raise ValueError("target_price must be positive")
    w = resolve_window(s, made_at, horizon)
    if w is None:
        raise ScoringDataError(f"horizon from {made_at} is not yet observed in the series")
    v = s.to_numpy()
    s0, st, k = float(v[w.start_pos]), float(v[w.end_pos]), float(target_price)
    sigma = trailing_vol(v, w.start_pos, policy.vol_window)
    path = v[w.start_pos + 1 : w.end_pos + 1]
    implied = 1 if k >= s0 else -1
    touched = bool(np.max(path) >= k) if implied == 1 else bool(np.min(path) <= k)
    if k == s0:
        touched = True
    p = barrier_hit_probability(s0, k, sigma, w.h)
    log_err = math.log(st / k)
    return PriceTargetScore(
        s0=s0,
        target_price=k,
        implied_direction=implied,
        sigma=sigma,
        h=w.h,
        touched=touched,
        touch_probability=p,
        touch_skill=float(touched) - p,
        terminal_price=st,
        terminal_log_error=log_err,
        terminal_pct_error=st / k - 1.0,
        terminal_error_z=log_err / (sigma * math.sqrt(w.h)),
        direction_hit=float(math.copysign(1, st - s0) == implied and st != s0),
        resolved_at=w.end_at,
        policy_version=policy.policy_version,
    )


RATING_SIGNS: dict[str, int] = {
    "strong_buy": 1,
    "buy": 1,
    "outperform": 1,
    "overweight": 1,
    "accumulate": 1,
    "add": 1,
    "hold": 0,
    "neutral": 0,
    "market_perform": 0,
    "equal_weight": 0,
    "sector_perform": 0,
    "reduce": -1,
    "underweight": -1,
    "underperform": -1,
    "sell": -1,
    "strong_sell": -1,
}


def rating_sign(rating: str | int) -> int:
    if isinstance(rating, str):
        key = rating.strip().lower().replace("-", "_").replace(" ", "_")
        if key not in RATING_SIGNS:
            raise ValueError(f"unknown rating {rating!r}")
        return RATING_SIGNS[key]
    if rating not in (-1, 0, 1) or isinstance(rating, bool):
        raise ValueError("numeric rating must be -1, 0 or 1")
    return int(rating)


@dataclass(frozen=True)
class RatingScore:
    rating_sign: int
    stock_return: float
    sector_return: float
    relative_return: float  # stock - sector
    sigma_rel: float  # ex-ante per-observation vol of log(stock / sector)
    h: int
    relative_z: float
    signed_z: float  # rating_sign * relative_z (0 for hold)
    hit: float
    weight: float  # policy.rating_weight: ratings rank with low weight
    resolved_at: pd.Timestamp
    policy_version: str


def rating_score(
    stock_tr: pd.Series,
    sector_tr: pd.Series,
    made_at: pd.Timestamp,
    horizon: Horizon,
    rating: str | int,
    policy: ScoringPolicy = DEFAULT_POLICY,
) -> RatingScore:
    """Rating scored on the stock's total return relative to its sector index."""
    sign = rating_sign(rating)
    joined = pd.concat(
        [clean_series(stock_tr, "stock"), clean_series(sector_tr, "sector")], axis=1, join="inner"
    )
    if joined.empty:
        raise ScoringDataError("stock and sector series share no dates")
    stock, sector = joined.iloc[:, 0], joined.iloc[:, 1]
    w = resolve_window(stock, made_at, horizon)
    if w is None:
        raise ScoringDataError(f"horizon from {made_at} is not yet observed in the series")
    sv, xv = stock.to_numpy(), sector.to_numpy()
    r_stock = float(sv[w.end_pos] / sv[w.start_pos] - 1.0)
    r_sector = float(xv[w.end_pos] / xv[w.start_pos] - 1.0)
    rel = r_stock - r_sector
    sigma_rel = trailing_vol(sv / xv, w.start_pos, policy.vol_window)
    rel_z = rel / (sigma_rel * math.sqrt(w.h))
    if sign == 0:
        hit = float(abs(rel_z) <= policy.hold_band_z)
    else:
        hit = float(rel != 0 and math.copysign(1, rel) == sign)
    return RatingScore(
        rating_sign=sign,
        stock_return=r_stock,
        sector_return=r_sector,
        relative_return=rel,
        sigma_rel=sigma_rel,
        h=w.h,
        relative_z=rel_z,
        signed_z=sign * rel_z,
        hit=hit,
        weight=policy.rating_weight,
        resolved_at=w.end_at,
        policy_version=policy.policy_version,
    )
