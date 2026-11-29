import math

import numpy as np
import pandas as pd
import pytest

from mi.scoring.policy import ScoringPolicy
from mi.scoring.series import ScoringDataError, TargetSpec
from mi.scoring.value import value_score


def _with_history(post_log_path, seed=0, n_pre=200, sigma=0.01, s0=100.0) -> tuple[pd.Series, int]:
    rng = np.random.default_rng(seed)
    pre = np.exp(np.cumsum(rng.normal(0, sigma, n_pre)))
    pre = s0 * pre / pre[-1]
    post = s0 * np.exp(np.asarray(post_log_path, dtype=float))
    s = pd.Series(
        np.concatenate([pre, post]), index=pd.bdate_range("2019-01-01", periods=n_pre + len(post))
    )
    return s, n_pre - 1


def _expected_sigma(s, pos, window=60):
    r = np.diff(np.log(s.to_numpy()[pos - window : pos + 1]))
    return np.std(r, ddof=1)


def test_z_formula_matches_definition():
    s, a = _with_history(np.linspace(0, np.log(1.1), 21)[1:])
    made_at = s.index[a]
    sc = value_score(s, made_at, 20, +1)
    sigma = _expected_sigma(s, a)
    assert sc.sigma == pytest.approx(sigma)
    assert sc.h == 20
    assert sc.realised_return == pytest.approx(0.1)
    assert sc.z == pytest.approx(0.1 / (sigma * math.sqrt(20)))
    assert sc.resolved_at == s.index[a + 20]


def test_benchmark_series_and_forward_scalar_are_subtracted():
    s, a = _with_history(np.linspace(0, np.log(1.1), 21)[1:])
    made_at = s.index[a]
    bench = pd.Series(np.linspace(50, 52, len(s)), index=s.index)  # benchmark TR
    b_ret = bench.iloc[a + 20] / bench.iloc[a] - 1
    sc = value_score(s, made_at, 20, +1, benchmark=bench)
    assert sc.benchmark_return == pytest.approx(b_ret)
    assert sc.z == pytest.approx((0.1 - b_ret) / (sc.sigma * math.sqrt(20)))
    fwd = value_score(s, made_at, 20, +1, benchmark=0.03)  # forward-implied return
    assert fwd.excess_return == pytest.approx(0.07)
    assert fwd.z == pytest.approx(0.07 / (fwd.sigma * math.sqrt(20)))


def test_short_and_inverted_quote_flip_position_sign():
    s, a = _with_history(np.linspace(0, np.log(0.9), 21)[1:])  # USDJPY -10%
    made_at = s.index[a]
    long_usd = value_score(s, made_at, 20, +1)
    jpy_bull = value_score(s, made_at, 20, +1, target=TargetSpec(quote_direction="inverse"))
    usd_bear = value_score(s, made_at, 20, -1)
    assert long_usd.z < 0
    assert jpy_bull.position_sign == -1
    assert jpy_bull.z == pytest.approx(-long_usd.z)
    assert usd_bear.z == pytest.approx(jpy_bull.z)
    # Short position: forward benchmark enters with the position sign too.
    fwd = value_score(s, made_at, 20, -1, benchmark=-0.02)
    assert fwd.excess_return == pytest.approx(-(-0.1 - -0.02))


def test_sigma_is_ex_ante_future_volatility_does_not_leak():
    calm, a = _with_history(np.linspace(0, 0.05, 41)[1:])
    wild = calm.copy()
    rng = np.random.default_rng(1)
    wild.iloc[a + 1 : a + 20] *= np.exp(rng.normal(0, 0.2, 19))  # post-made_at turbulence
    made_at = calm.index[a]
    assert value_score(wild, made_at, 40, +1).sigma == value_score(calm, made_at, 40, +1).sigma
    # A pre-made_at change does move sigma.
    pre = calm.copy()
    pre.iloc[a - 10] *= 1.3
    assert value_score(pre, made_at, 40, +1).sigma != value_score(calm, made_at, 40, +1).sigma


def test_vol_window_from_policy_and_insufficient_history():
    s, a = _with_history(np.linspace(0, 0.05, 11)[1:], n_pre=70)
    made_at = s.index[a]
    sc = value_score(s, made_at, 10, +1, policy=ScoringPolicy(vol_window=20))
    assert sc.sigma == pytest.approx(_expected_sigma(s, a, 20))
    with pytest.raises(ScoringDataError):
        value_score(s, made_at, 10, +1, policy=ScoringPolicy(vol_window=100))


def test_mae_is_worst_interim_loss_of_the_position():
    path = np.log([0.9, 0.7, 0.8, 1.2])
    s, a = _with_history(path)
    long = value_score(s, s.index[a], 4, +1)
    assert long.mae == pytest.approx(0.3)
    assert long.mae_z == pytest.approx(0.3 / (long.sigma * 2))
    short = value_score(s, s.index[a], 4, -1)
    assert short.mae == pytest.approx(0.2)
    never_under = value_score(s, s.index[a], 1, -1)
    assert never_under.mae == 0.0


def test_oil_2020_high_value_high_mae():
    """Bullish oil call in early March 2020: crash first, big payoff by the horizon."""
    rng = np.random.default_rng(2020)
    pre = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, 250)))
    s0 = pre[-1]
    t = np.arange(1, 127)
    post_log = np.interp(t, [0, 30, 126], [0.0, np.log(0.45), np.log(1.6)])
    values = np.concatenate([pre, s0 * np.exp(post_log)])
    tr = pd.Series(values, index=pd.bdate_range("2019-03-11", periods=len(values)))
    made_at = tr.index[len(pre) - 1]
    sc = value_score(tr, made_at, 126, +1)
    assert sc.realised_return == pytest.approx(0.6)
    assert sc.z > 2.0  # high value
    assert sc.mae == pytest.approx(0.55)  # high adverse excursion
    assert sc.mae_z > 2.0
    # MAE is diagnostic only: the same terminal outcome with a smooth path scores identical z.
    smooth = np.concatenate([pre, s0 * np.exp(np.linspace(0, np.log(1.6), 127)[1:])])
    sc_smooth = value_score(pd.Series(smooth, index=tr.index), made_at, 126, +1)
    assert sc_smooth.z == pytest.approx(sc.z)
    assert sc_smooth.mae == 0.0


def test_unresolved_and_policy_version():
    s, a = _with_history([0.01, 0.02])
    with pytest.raises(ScoringDataError):
        value_score(s, s.index[a], 5, +1)
    sc = value_score(s, s.index[a], 2, +1, policy=ScoringPolicy(policy_version="v-b"))
    assert sc.policy_version == "v-b"


def test_infinite_terminal_level_rejected():
    s, a = _with_history([0.01])
    s.iloc[-1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        value_score(s, s.index[a], 1, +1)
