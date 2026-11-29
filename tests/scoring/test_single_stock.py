import math

import numpy as np
import pandas as pd
import pytest

from mi.scoring.policy import ScoringPolicy
from mi.scoring.single_stock import (
    barrier_hit_probability,
    norm_cdf,
    price_target_score,
    rating_score,
)


def test_barrier_formula_closed_form_values():
    sigma, h = 0.02, 100  # sigma * sqrt(h) = 0.2
    k = 100 * math.exp(0.2)
    assert barrier_hit_probability(100, k, sigma, h) == pytest.approx(2 * norm_cdf(-1.0))
    assert barrier_hit_probability(100, k, sigma, h) == pytest.approx(0.3173105, abs=1e-6)
    # Symmetric in log distance: a downside target the same distance away is equally likely.
    assert barrier_hit_probability(100, 100 * math.exp(-0.2), sigma, h) == pytest.approx(
        barrier_hit_probability(100, k, sigma, h)
    )
    assert barrier_hit_probability(100, 100, sigma, h) == 1.0
    assert barrier_hit_probability(100, 1e6, sigma, h) < 1e-6


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("arg", ["s0", "k", "sigma", "h"])
def test_barrier_rejects_missing_or_infinite_inputs(arg, bad):
    """A missing (NaN) or infinite input must raise, not come out as a valid-looking probability:
    NaN prices used to give a certain touch (min(1.0, nan) is 1.0), an infinite target 0.0 and an
    infinite volatility or horizon 1.0."""
    args = {"s0": 100.0, "k": 110.0, "sigma": 0.02, "h": 100.0}
    with pytest.raises(ValueError, match=f"{arg} must be finite and positive"):
        barrier_hit_probability(**{**args, arg: bad})


def test_barrier_handles_extreme_finite_prices():
    # The price ratio would underflow to 0 (log domain error) or overflow to infinity.
    assert barrier_hit_probability(1e300, 1e-300, 0.02, 100) == 0.0
    assert barrier_hit_probability(1e-300, 1e300, 0.02, 100) == 0.0
    assert barrier_hit_probability(1e300, 1e300, 0.02, 100) == 1.0


def test_barrier_probability_matches_monte_carlo():
    rng = np.random.default_rng(42)
    n_paths, n_steps, sigma = 4000, 1000, 0.01
    paths = np.cumsum(rng.normal(0, sigma, (n_paths, n_steps)), axis=1)
    b = 0.25  # ln(K/S0)
    mc = np.mean(paths.max(axis=1) >= b)
    p = barrier_hit_probability(1.0, math.exp(b), sigma, n_steps)
    assert p == pytest.approx(2 * norm_cdf(-b / (sigma * math.sqrt(n_steps))))
    assert mc == pytest.approx(p, abs=0.03)  # discrete monitoring sits slightly below


def _stock(post, n_pre=80, seed=0, sigma=0.02, s0=100.0) -> tuple[pd.Series, pd.Timestamp]:
    rng = np.random.default_rng(seed)
    pre = np.exp(np.cumsum(rng.normal(0, sigma, n_pre)))
    pre = s0 * pre / pre[-1]
    vals = np.concatenate([pre, np.asarray(post, dtype=float)])
    s = pd.Series(vals, index=pd.bdate_range("2021-01-04", periods=len(vals)))
    return s, s.index[n_pre - 1]


def test_price_target_touch_normalised_by_barrier_probability():
    s, made_at = _stock([105, 112, 125, 118, 110])
    far = price_target_score(s, made_at, 5, 124.0)
    assert far.touched
    p = barrier_hit_probability(100.0, 124.0, far.sigma, 5)
    assert far.touch_probability == pytest.approx(p)
    assert far.touch_skill == pytest.approx(1.0 - p)
    near = price_target_score(s, made_at, 5, 101.0)
    assert near.touched
    assert near.touch_skill < far.touch_skill  # touching an easy target is worth little
    assert near.touch_skill == pytest.approx(1.0 - near.touch_probability)
    missed = price_target_score(s, made_at, 5, 130.0)
    assert not missed.touched
    assert missed.touch_skill == pytest.approx(-missed.touch_probability)


def test_downside_target_touch():
    s, made_at = _stock([97, 88, 92, 95])
    sc = price_target_score(s, made_at, 4, 90.0)
    assert sc.implied_direction == -1
    assert sc.touched
    assert sc.direction_hit == 1.0


def test_terminal_error_reported():
    s, made_at = _stock([105, 112, 125, 118, 110])
    sc = price_target_score(s, made_at, 5, 124.0)
    assert sc.terminal_price == 110.0
    assert sc.terminal_log_error == pytest.approx(math.log(110 / 124))
    assert sc.terminal_pct_error == pytest.approx(110 / 124 - 1)
    assert sc.terminal_error_z == pytest.approx(math.log(110 / 124) / (sc.sigma * math.sqrt(5)))
    assert sc.direction_hit == 1.0


def _pair(stock_post, sector_post, n_pre=80):
    rng = np.random.default_rng(5)
    base = np.exp(np.cumsum(rng.normal(0, 0.01, n_pre)))
    stock_pre = 100 * base * np.exp(np.cumsum(rng.normal(0, 0.01, n_pre)))
    stock_pre = 100 * stock_pre / stock_pre[-1]
    sector_pre = 100 * base / base[-1]
    idx = pd.bdate_range("2021-01-04", periods=n_pre + len(stock_post))
    stock = pd.Series(np.concatenate([stock_pre, stock_post]), index=idx)
    sector = pd.Series(np.concatenate([sector_pre, sector_post]), index=idx)
    return stock, sector, idx[n_pre - 1]


def test_rating_scored_versus_sector_not_absolute():
    stock, sector, made_at = _pair([104, 110], [108, 115])  # stock +10%, sector +15%
    buy = rating_score(stock, sector, made_at, 2, "Buy")
    assert buy.stock_return == pytest.approx(0.10)
    assert buy.relative_return == pytest.approx(-0.05)
    assert buy.hit == 0.0  # up in absolute terms, but lagged the sector
    assert buy.signed_z < 0
    sell = rating_score(stock, sector, made_at, 2, "underweight")
    assert sell.hit == 1.0
    assert sell.signed_z == pytest.approx(-buy.signed_z)
    assert buy.weight == ScoringPolicy().rating_weight
    assert (
        rating_score(stock, sector, made_at, 2, 1, ScoringPolicy(rating_weight=0.1)).weight == 0.1
    )


def test_hold_rating_uses_band_in_vol_units():
    stock, sector, made_at = _pair([100.2, 100.1], [100.0, 100.0])
    hold = rating_score(stock, sector, made_at, 2, "neutral")
    assert hold.rating_sign == 0
    assert hold.signed_z == 0
    assert hold.hit == 1.0
    stock2, sector2, made2 = _pair([110.0, 120.0], [100.0, 100.0])
    assert rating_score(stock2, sector2, made2, 2, "hold").hit == 0.0


def test_unknown_rating_rejected():
    stock, sector, made_at = _pair([100.0], [100.0])
    with pytest.raises(ValueError):
        rating_score(stock, sector, made_at, 1, "moonshot")
