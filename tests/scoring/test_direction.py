import numpy as np
import pandas as pd
import pytest

from mi.scoring.direction import EARLY, RIGHT, WRONG, base_rate, direction_score
from mi.scoring.policy import ScoringPolicy
from mi.scoring.series import ScoringDataError, TargetSpec


def test_base_rate_counts_sign_over_all_history_windows(series):
    s = series([1, 2, 3, 2, 3])  # 1-step moves: + + - +
    assert base_rate(s, 1, +1) == pytest.approx(0.75)
    assert base_rate(s, 1, -1) == pytest.approx(0.25)
    assert base_rate(s, 2, +1) == pytest.approx(1 / 3)  # 1->3 up, 2->2 and 3->3 flat


def test_base_rate_flat_windows_are_not_hits(series):
    s = series([1, 2, 1, 2])  # 2-step moves: 1->1 flat, 2->2 flat
    assert base_rate(s, 2, +1) == 0.0
    assert base_rate(s, 2, -1) == 0.0


def test_skill_is_hit_minus_base_rate_and_uses_supplied_history(series):
    s = series([100, 101, 102, 103, 110])
    history = series([1, 2, 1, 2, 1, 2, 1], start="1990-01-01")  # up 50% of 1-step windows
    sc = direction_score(s, s.index[3], 1, +1, history=history)
    assert sc.hit == 1.0
    assert sc.base_rate == pytest.approx(0.5)
    assert sc.skill == pytest.approx(0.5)
    assert sc.rank_score == sc.skill
    # Without explicit history the base rate comes from the series itself (all up -> 1.0).
    assert direction_score(s, s.index[3], 1, +1).skill == pytest.approx(0.0)


def test_permabull_control_raw_hit_about_0_7_skill_about_0(random_walk):
    # 30 years of a drifting equity index; a permabull calls "up over 12m" every month.
    s = random_walk(252 * 30, mu=0.0003, sigma=0.01, seed=3)
    made = s.index[:-252:21]
    bull = [direction_score(s, t, 252, +1) for t in made]
    raw_hit = np.mean([x.hit for x in bull])
    skill = np.mean([x.skill for x in bull])
    assert 0.65 <= raw_hit <= 0.75
    assert abs(skill) < 0.05
    # The permabear is symmetric: low raw hit, still ~0 skill.
    bear = [direction_score(s, t, 252, -1) for t in made]
    assert np.mean([x.hit for x in bear]) < 0.4
    assert abs(np.mean([x.skill for x in bear])) < 0.05
    # An oracle (always the realised sign) has clearly positive skill.
    oracle = []
    for t in made:
        up = direction_score(s, t, 252, +1)
        oracle.append(up if up.hit == 1.0 else direction_score(s, t, 252, -1))
    assert np.mean([x.skill for x in oracle]) > 0.3


def _currie_path(recovers: bool) -> tuple[pd.Series, pd.Timestamp]:
    """Commodity TR: 10y of history, then a bullish call that is wrong at 1x/2x horizon.

    With `recovers` the price is above the call level at 3x (the call was "early").
    """
    rng = np.random.default_rng(2022)
    pre = 100 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, 2520)))
    s0 = pre[-1]
    knots_t = [0, 126, 252, 378]
    knots_y = [0.0, -0.25, -0.10, 0.20 if recovers else -0.30]
    post_log = np.interp(np.arange(1, 379), knots_t, knots_y)
    values = np.concatenate([pre, s0 * np.exp(post_log)])
    s = pd.Series(values, index=pd.bdate_range("2012-11-01", periods=len(values)))
    return s, s.index[len(pre) - 1]


def test_currie_2022_wrong_at_1x_early_at_3x_not_rewarded():
    s, made_at = _currie_path(recovers=True)
    history = s[:made_at]  # ex-ante base rate, identical across counterfactual futures
    sc = direction_score(s, made_at, 126, +1, history=history)
    assert sc.hit == 0.0
    assert sc.early_hits == {2: 0.0, 3: 1.0}
    assert sc.label == EARLY
    assert sc.skill < 0
    assert sc.skill == pytest.approx(-sc.base_rate)
    # Counterfactual where the 3x recovery never happens: label changes, rank score does not.
    s_no, made_no = _currie_path(recovers=False)
    sc_no = direction_score(s_no, made_no, 126, +1, history=s_no[:made_no])
    assert sc_no.label == WRONG
    assert sc_no.rank_score == sc.rank_score


def test_right_label_and_early_multiples_follow_policy(series):
    s = series([100, 101, 99, 98, 97, 96, 120])
    sc = direction_score(s, s.index[0], 1, +1)
    assert sc.label == RIGHT
    late = direction_score(s, s.index[1], 1, +1, policy=ScoringPolicy(early_multiples=(5,)))
    assert late.hit == 0.0
    assert late.early_hits == {5: 1.0}
    assert late.label == EARLY


def test_early_hit_is_nan_when_multiple_not_yet_observed(series):
    s = series([100, 90, 80])
    sc = direction_score(s, s.index[0], 1, +1)
    assert np.isnan(sc.early_hits[3])
    assert sc.label == WRONG


def test_inverted_quote_and_sign_convention(series):
    usdjpy = series([150, 148, 145, 140])  # USDJPY falls = JPY strengthens
    jpy = TargetSpec(quote_direction="inverse")
    assert direction_score(usdjpy, usdjpy.index[0], 3, +1, target=jpy).hit == 1.0
    assert direction_score(usdjpy, usdjpy.index[0], 3, +1).hit == 0.0
    bond_tr = series([100, 101, 102, 103])  # bond TR up = yields down
    yields = TargetSpec(sign_convention=-1)
    assert direction_score(bond_tr, bond_tr.index[0], 3, -1, target=yields).hit == 1.0
    # Both inversions cancel.
    both = TargetSpec(sign_convention=-1, quote_direction=-1)
    assert both.series_sign == 1


def test_calendar_horizon(series):
    s = pd.Series(
        [100.0, 105.0, 95.0], index=pd.to_datetime(["2020-01-15", "2020-04-15", "2020-07-15"])
    )
    sc = direction_score(s, pd.Timestamp("2020-01-15"), pd.DateOffset(months=3), +1)
    assert sc.hit == 1.0
    assert sc.resolved_at == pd.Timestamp("2020-04-15")
    assert sc.early_hits[2] == 0.0  # 6 months: 95 < 100


def test_unresolved_horizon_raises(series):
    s = series([100, 101])
    with pytest.raises(ScoringDataError):
        direction_score(s, s.index[0], 5, +1)


def test_score_carries_policy_version(series):
    s = series([1, 2, 3])
    sc = direction_score(s, s.index[0], 1, +1, policy=ScoringPolicy(policy_version="x/9"))
    assert sc.policy_version == "x/9"


@pytest.mark.parametrize("bad", [0, 2, True])
def test_invalid_direction_rejected(series, bad):
    s = series([1, 2, 3])
    with pytest.raises(ValueError):
        direction_score(s, s.index[0], 1, bad)


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_nonfinite_levels_rejected(series, bad):
    s = series([100.0, bad, 110.0, 120.0])
    with pytest.raises(ValueError, match="finite"):
        direction_score(s, s.index[0], 1, +1)
    ok = series([100.0, 105.0, 110.0, 120.0])
    with pytest.raises(ValueError, match="finite"):
        direction_score(ok, ok.index[0], 1, +1, history=s)
