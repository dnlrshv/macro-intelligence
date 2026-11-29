import numpy as np
import pandas as pd
import pytest

from mi.scoring.calibration import brier_decomposition, brier_score, reliability_bins
from mi.scoring.leaderboard import calibration_table, leaderboard
from mi.scoring.policy import ScoringPolicy


def test_brier_known_values():
    assert brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert brier_score([0.8, 0.3, 0.5], [1, 0, 1]) == pytest.approx((0.04 + 0.09 + 0.25) / 3)
    assert brier_score([0.5] * 4, [1, 0, 1, 0]) == 0.25


def test_reliability_bins_counts_and_frequencies():
    p = [0.05, 0.15, 0.12, 0.95, 1.0, 0.91]
    o = [0, 1, 0, 1, 1, 0]
    bins = reliability_bins(p, o, ScoringPolicy(reliability_bins=10))
    assert len(bins) == 10
    assert bins["n"].sum() == 6
    b1 = bins.loc[bins["bin"] == 1].iloc[0]
    assert b1["n"] == 2
    assert b1["mean_forecast"] == pytest.approx(0.135)
    assert b1["observed_freq"] == pytest.approx(0.5)
    b9 = bins.loc[bins["bin"] == 9].iloc[0]  # p = 1.0 lands in the top bin
    assert b9["n"] == 3
    assert b9["observed_freq"] == pytest.approx(2 / 3)
    assert np.isnan(bins.loc[bins["bin"] == 5, "mean_forecast"].iloc[0])
    assert (bins["policy_version"] == ScoringPolicy().policy_version).all()


def test_brier_decomposition_identity_for_bin_constant_forecasts():
    rng = np.random.default_rng(0)
    p = rng.choice([0.15, 0.45, 0.85], size=2000)
    o = (rng.random(2000) < p).astype(int)
    d = brier_decomposition(p, o)
    assert d["brier"] == pytest.approx(d["reliability"] - d["resolution"] + d["uncertainty"])
    assert d["reliability"] < 0.01  # well calibrated by construction


@pytest.mark.parametrize(("p", "o"), [([1.2], [1]), ([0.5], [2]), ([], []), ([0.5, 0.5], [1])])
def test_calibration_input_validation(p, o):
    with pytest.raises(ValueError):
        brier_score(p, o)


def test_calibration_table_per_forecaster_dedupes_and_skips_non_probability_calls():
    trials = pd.DataFrame(
        {
            "forecast_key": ["a1", "a1", "a2", "b1", "b2"],
            "forecaster": ["a", "a", "a", "b", "b"],
            "rank_score": [0.1, 0.1, -0.2, 0.3, 0.0],
            "probability": [0.9, 0.9, 0.2, 0.7, np.nan],
            "outcome": [1, 1, 0, 0, 1],
            "policy_version": ScoringPolicy().policy_version,
        }
    )
    t = calibration_table(trials, "forecaster", ScoringPolicy(reliability_bins=5))
    assert set(t["forecaster"]) == {"a", "b"}
    assert t.loc[t["forecaster"] == "a", "n"].sum() == 2  # duplicate sighting counted once
    assert t.loc[t["forecaster"] == "b", "n"].sum() == 1


def _probability_calls() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "forecast_key": [f"a{i}" for i in range(6)],
            "forecaster": "a",
            "rank_score": [0.1, -0.1] * 3,
            "probability": 0.9,
            "outcome": 1.0,
            "policy_version": ScoringPolicy().policy_version,
        }
    )


@pytest.mark.parametrize("api", [leaderboard, calibration_table])
@pytest.mark.parametrize("field", ["probability", "outcome"])
@pytest.mark.parametrize("bad", [np.inf, -np.inf, 2.0])
def test_bad_probability_data_is_rejected_not_filtered_out(api, field, bad):
    t = _probability_calls()
    t.loc[0, field] = bad
    with pytest.raises(ValueError, match=f"{field} must be"):
        api(t)
    other = "outcome" if field == "probability" else "probability"
    t.loc[0, other] = np.nan  # also when the row would not count as a probability call
    with pytest.raises(ValueError, match=f"{field} must be"):
        api(t)


@pytest.mark.parametrize("field", ["probability", "outcome"])
def test_nan_probability_or_outcome_means_no_probability_call(field):
    t = _probability_calls()
    t.loc[0, field] = np.nan
    a = leaderboard(t, policy=ScoringPolicy(n_bootstrap=10)).set_index("forecaster").loc["a"]
    assert a["n"] == 6 and a["n_prob"] == 5
    assert a["brier"] == pytest.approx(0.01)
    assert calibration_table(t)["n"].sum() == 5
