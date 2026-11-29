import importlib
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from mi.scoring.calibration import RELIABILITY_COLUMNS
from mi.scoring.forecasts import DirectionForecast, score_direction_forecasts
from mi.scoring.leaderboard import (
    STRATUM_ALL,
    _ranks,
    calibration_table,
    correlation_matrix,
    dedupe_trials,
    effective_sample_size,
    leaderboard,
)
from mi.scoring.policy import PRIMARY_TIER, THIRD_PARTY_TIER, ScoringPolicy

V = ScoringPolicy().policy_version
T = pd.Timestamp


def _trials(scores_by_forecaster: dict[str, list[float]], **extra) -> pd.DataFrame:
    rows = []
    for f, scores in scores_by_forecaster.items():
        for i, s in enumerate(scores):
            made = T("2000-01-03") + pd.Timedelta(days=400 * i)  # non-overlapping windows
            rows.append(
                {
                    "forecast_key": f"{f}-{i}",
                    "forecaster": f,
                    "institution": f"inst-{f}",
                    "target": "spx",
                    "made_at": made,
                    "resolve_at": made + pd.Timedelta(days=365),
                    "sighting_tier": PRIMARY_TIER,
                    "rank_score": s,
                    "policy_version": V,
                    **extra,
                }
            )
    return pd.DataFrame(rows)


def _all(lb: pd.DataFrame) -> pd.DataFrame:
    return lb[lb["stratum"] == STRATUM_ALL].set_index("forecaster")


def _field(seed=0, k=12, n=40) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    return {f"f{i}": list(rng.normal(0.02 * i - 0.1, 0.4, n)) for i in range(k)}


def test_shrinkage_on_small_n_pulls_harder_toward_mean():
    field = _field()
    field["lucky"] = [0.6, 0.6, 0.6]  # three great calls
    field["steady"] = list(np.full(60, 0.6) + np.tile([0.05, -0.05], 30))
    lb = _all(leaderboard(_trials(field), policy=ScoringPolicy(n_bootstrap=200)))
    mu = np.average(_trials(field)["rank_score"])
    lucky, steady = lb.loc["lucky"], lb.loc["steady"]
    assert lucky["raw_score"] == pytest.approx(0.6)
    assert steady["raw_score"] == pytest.approx(0.6)
    assert mu < lucky["shrunk_score"] < steady["shrunk_score"] <= steady["raw_score"]
    pull_small = (lucky["raw_score"] - lucky["shrunk_score"]) / (lucky["raw_score"] - mu)
    pull_big = (steady["raw_score"] - steady["shrunk_score"]) / (steady["raw_score"] - mu)
    assert pull_small > 0.5 > pull_big


def test_no_between_variance_shrinks_everyone_to_the_mean():
    rng = np.random.default_rng(3)
    field = {f"f{i}": list(rng.normal(0.0, 0.5, 30)) for i in range(8)}  # identical skill
    lb = _all(leaderboard(_trials(field), policy=ScoringPolicy(n_bootstrap=50)))
    assert lb["shrunk_score"].std() < 0.25 * lb["raw_score"].std()


def test_minimum_n_per_cell_excludes_from_rank_but_reports():
    field = _field(k=5)
    field["lucky"] = [0.9, 0.9, 0.9]
    lb = _all(leaderboard(_trials(field), policy=ScoringPolicy(min_n=5, n_bootstrap=100)))
    assert not lb.loc["lucky", "eligible"]
    assert np.isnan(lb.loc["lucky", "rank"])
    assert np.isfinite(lb.loc["lucky", "shrunk_score"])
    ranked = lb[lb["eligible"]]
    assert sorted(ranked["rank"]) == list(range(1, len(ranked) + 1))
    lb_all = _all(leaderboard(_trials(field), policy=ScoringPolicy(min_n=3, n_bootstrap=100)))
    assert lb_all.loc["lucky", "eligible"]


def test_bootstrap_rank_intervals_bracket_ranks_and_are_reproducible():
    field = _field(k=6, n=30)
    field["noisy"] = list(np.random.default_rng(9).normal(0.0, 2.0, 6))
    pol = ScoringPolicy(n_bootstrap=400, seed=7)
    lb1 = leaderboard(_trials(field), policy=pol)
    lb2 = leaderboard(_trials(field), policy=pol)
    pd.testing.assert_frame_equal(lb1, lb2)
    a = _all(lb1)
    assert (a["rank_lo"] <= a["rank"]).all()
    assert (a["rank"] <= a["rank_hi"]).all()
    width = a["rank_hi"] - a["rank_lo"]
    assert width.loc["noisy"] >= width.median()
    # A clearly dominant forecaster has a tight interval at the top.
    field["star"] = list(np.full(40, 2.0) + np.tile([0.01, -0.01], 20))
    s = _all(leaderboard(_trials(field), policy=pol)).loc["star"]
    assert s["rank"] == 1 and s["rank_hi"] == 1


def test_one_call_one_trial_dedupes_sightings_and_keeps_best_tier_at_same_time():
    t = _trials({"a": [0.5, 0.1, -0.1, 0.2, 0.3]})
    syndicated = pd.concat([t.iloc[[0]]] * 3, ignore_index=True)
    syndicated["sighting_tier"] = [THIRD_PARTY_TIER, PRIMARY_TIER, THIRD_PARTY_TIER]
    trials = pd.concat([t, syndicated], ignore_index=True)
    trials.loc[trials.index[:5], "sighting_tier"] = THIRD_PARTY_TIER
    d = dedupe_trials(trials)
    assert len(d) == 5
    assert d.loc[d["forecast_key"] == "a-0", "sighting_tier"].item() == PRIMARY_TIER
    lb = leaderboard(trials, policy=ScoringPolicy(n_bootstrap=20)).set_index("stratum")
    assert lb.loc[STRATUM_ALL, "n"] == 5
    assert lb.loc[PRIMARY_TIER, "n"] == 1
    assert lb.loc[THIRD_PARTY_TIER, "n"] == 4


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "dtype", [None, "object", "str", "string", "string[python]", "string[pyarrow]", "category"]
)
def test_later_primary_restatement_cannot_replace_first_scored_call(reverse, dtype):
    prices = pd.Series([100.0, 90.0, 110.0, 100.0], index=pd.date_range("2020-01-01", periods=4))
    forecasts = [
        DirectionForecast(
            "repeat",
            "a",
            "spx",
            prices.index[i],
            1,
            horizon=1,
            sighting_tier=tier,
            probability=0.8,
        )
        for i, tier in enumerate([THIRD_PARTY_TIER, PRIMARY_TIER])
    ]
    trials = score_direction_forecasts(forecasts, {"spx": prices})
    assert trials["rank_score"].tolist() == pytest.approx([-1 / 3, 2 / 3])
    if dtype is not None:
        trials["made_at"] = pd.Series(
            ["2020-01-01T01:00+01:00", "2020-01-01T19:00-05:00"], dtype=dtype
        )
    expected = trials.iloc[[0]].reset_index(drop=True)
    if reverse:
        trials = trials.iloc[::-1]
    pd.testing.assert_frame_equal(dedupe_trials(trials), expected)
    lb = leaderboard(trials)
    assert _all(lb).loc["a", "n"] == 1
    assert _all(lb).loc["a", "raw_score"] == pytest.approx(-1 / 3)
    assert set(lb["stratum"]) == {STRATUM_ALL, THIRD_PARTY_TIER}
    pd.testing.assert_frame_equal(lb, leaderboard(expected))
    pd.testing.assert_frame_equal(calibration_table(trials), calibration_table(expected))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("status", ["void_condition_unmet", "pending_condition", "pending_horizon"])
@pytest.mark.parametrize(
    "dtype", [None, "object", "str", "string", "string[python]", "string[pyarrow]", "category"]
)
def test_first_unscored_sighting_cannot_be_replaced_by_later_scored_primary(reverse, status, dtype):
    prices = pd.Series([100.0, 90.0, 110.0, 100.0], index=pd.date_range("2020-01-01", periods=4))
    forecasts = [
        DirectionForecast(
            "repeat",
            "a",
            "spx",
            prices.index[0],
            1,
            horizon=1,
            sighting_tier=THIRD_PARTY_TIER,
            condition_deadline=prices.index[0],
            probability=0.8,
        ),
        DirectionForecast(
            "repeat",
            "a",
            "spx",
            prices.index[1],
            1,
            horizon=1,
            probability=0.8,
        ),
    ]
    trials = score_direction_forecasts(forecasts, {"spx": prices})
    assert trials["status"].tolist() == ["void_condition_unmet", "scored"]
    assert trials.loc[1, "rank_score"] == pytest.approx(2 / 3)
    trials.loc[0, "status"] = status
    if dtype is not None:
        trials["made_at"] = pd.Series(
            ["2020-01-01T01:00+01:00", "2020-01-01T19:00-05:00"], dtype=dtype
        )
    expected = trials.iloc[[0]].reset_index(drop=True)
    if reverse:
        trials = trials.iloc[::-1]
    pd.testing.assert_frame_equal(dedupe_trials(trials), expected)
    assert leaderboard(trials).empty
    assert calibration_table(trials).empty
    # Other keys must still contribute exactly once to scores, strata and calibration.
    control = trials[trials["status"] == "scored"].assign(
        forecast_key="independent", rank_score=-0.25, probability=0.3, outcome=0.0
    )
    combined = pd.concat([trials, control], ignore_index=True)
    lb = leaderboard(combined)
    assert _all(lb).loc["a", "n"] == 1
    assert _all(lb).loc["a", "raw_score"] == -0.25
    assert _all(lb).loc["a", "brier"] == pytest.approx(0.09)
    pd.testing.assert_frame_equal(lb, leaderboard(control))
    pd.testing.assert_frame_equal(calibration_table(combined), calibration_table(control))


@pytest.mark.parametrize("api", [leaderboard, calibration_table])
@pytest.mark.parametrize("status", ["scored", "void_condition_unmet"])
def test_invalid_scored_duplicate_still_rejects_before_dedupe(api, status):
    trials = _trials({"a": [0.25, 0.75]}, probability=0.8, outcome=1.0)
    trials = trials.assign(forecast_key="repeat", status=[status, "scored"])
    trials.loc[1, "probability"] = 1.1
    with pytest.raises(ValueError, match="probability must be"):
        api(trials)


def test_strata_by_sighting_tier_are_scored_separately():
    t = _trials({"a": [0.5] * 6 + [-0.5] * 6, "b": [0.0] * 12})
    t["sighting_tier"] = [PRIMARY_TIER] * 6 + [THIRD_PARTY_TIER] * 6 + [PRIMARY_TIER] * 12
    lb = leaderboard(t, policy=ScoringPolicy(n_bootstrap=20)).set_index(["stratum", "forecaster"])
    assert list(lb.index.get_level_values(0).unique()) == [
        STRATUM_ALL,
        PRIMARY_TIER,
        THIRD_PARTY_TIER,
    ]
    assert lb.loc[(STRATUM_ALL, "a"), "raw_score"] == pytest.approx(0.0)
    assert lb.loc[(PRIMARY_TIER, "a"), "raw_score"] == pytest.approx(0.5)
    assert lb.loc[(THIRD_PARTY_TIER, "a"), "raw_score"] == pytest.approx(-0.5)
    assert (THIRD_PARTY_TIER, "b") not in lb.index


def _windows(spec):
    return pd.DataFrame(
        [
            {
                "target": tgt,
                "institution": inst,
                "made_at": T("2020-01-01") + pd.Timedelta(days=a),
                "resolve_at": T("2020-01-01") + pd.Timedelta(days=b),
            }
            for tgt, inst, a, b in spec
        ]
    )


def test_effective_sample_size_independent_overlap_and_house_views():
    indep = _windows([("spx", "x", 0, 100), ("spx", "y", 200, 300), ("oil", "x", 0, 100)])
    assert effective_sample_size(indep) == pytest.approx(3.0)
    overlap = _windows([("spx", "x", 0, 100), ("spx", "y", 50, 150)])
    assert correlation_matrix(overlap)[0, 1] == pytest.approx(0.5)
    assert effective_sample_size(overlap) == pytest.approx(4 / 3)
    # Same institution, same target, overlapping windows: house view -> one effective call.
    house = _windows([("spx", "gs", 0, 100), ("spx", "gs", 10, 110), ("spx", "gs", 20, 120)])
    assert effective_sample_size(house) == pytest.approx(1.0)
    partial = ScoringPolicy(institution_rho=0.5)
    assert 1.0 < effective_sample_size(house, policy=partial) < 3.0
    # The same forecaster's own overlapping calls only get the overlap correlation.
    own = house.assign(forecaster="solo")
    assert correlation_matrix(own)[0, 1] == pytest.approx(0.9)
    assert effective_sample_size(own) > 1.0
    assert effective_sample_size(house.assign(forecaster=["a", "b", "c"])) == pytest.approx(1.0)
    # Different targets are never pooled, even within one institution.
    assert effective_sample_size(_windows([("spx", "gs", 0, 100), ("oil", "gs", 0, 100)])) == 2.0
    # Weights: Kish ESS when independent.
    assert effective_sample_size(indep.iloc[:2], np.array([1.0, 0.25])) == pytest.approx(
        1.25**2 / (1 + 0.0625)
    )


def test_ess_with_correlated_house_views_widens_shrinkage():
    rng = np.random.default_rng(4)
    field = _trials({f"f{i}": list(rng.normal(0.0, 0.4, 20)) for i in range(16)})
    field["institution"] = [f"bank{i % 8}" for i in range(len(field))]
    # 20 analysts at one house restate the same call in the same week: one effective trial.
    house = _trials({f"gs-{i}": [0.6] for i in range(20)})
    house["institution"] = "gs"
    house["made_at"] = T("2010-01-04") + pd.to_timedelta(np.arange(20), unit="D")
    house["resolve_at"] = house["made_at"] + pd.Timedelta(days=365)
    indep = _trials({"ms": [0.6] * 20})  # 20 calls, non-overlapping windows
    indep["institution"] = "ms"
    trials = pd.concat([field, house, indep], ignore_index=True)
    lb = leaderboard(trials, by="institution", policy=ScoringPolicy(n_bootstrap=50))
    lb = lb[lb["stratum"] == STRATUM_ALL].set_index("institution")
    assert lb.loc["gs", "n"] == lb.loc["ms", "n"] == 20
    assert lb.loc["ms", "ess"] == pytest.approx(20)
    assert lb.loc["gs", "ess"] == pytest.approx(1.0)
    assert lb.loc["gs", "raw_score"] == lb.loc["ms", "raw_score"]
    assert lb.loc["gs", "shrunk_score"] < lb.loc["ms", "shrunk_score"]


def test_tied_cells_share_rank():
    t = _trials({"a": [0.2] * 5, "b": [0.2] * 5, "c": [-0.1] * 5})
    lb = _all(leaderboard(t, policy=ScoringPolicy(n_bootstrap=20)))
    assert lb.loc["a", "rank"] == lb.loc["b", "rank"] == 1
    assert lb.loc["c", "rank"] == 3


def test_horizonless_weight_and_separate_columns():
    t = _trials({"a": [0.0] * 6 + [1.0] * 4})
    t["is_horizonless"] = [False] * 6 + [True] * 4
    a = _all(leaderboard(t, policy=ScoringPolicy(horizonless_weight=0.25, n_bootstrap=20))).loc["a"]
    assert a["n_horizon"] == 6 and a["n_horizonless"] == 4
    assert a["primary_score"] == 0.0
    assert a["soft_score"] == 1.0
    assert a["raw_score"] == pytest.approx(1.0 / (6 + 1.0))  # 4 * 0.25 weight
    off = _all(leaderboard(t, policy=ScoringPolicy(horizonless_weight=0.0, n_bootstrap=20))).loc[
        "a"
    ]
    assert off["raw_score"] == 0.0
    assert off["n"] == 6
    assert off["soft_score"] == 1.0  # still reported


def test_base_weight_column_is_respected():
    t = _trials({"a": [1.0, 0.0]})
    t["weight"] = [0.5, 1.0]  # e.g. a rating call at rating_weight
    a = _all(leaderboard(t, policy=ScoringPolicy(n_bootstrap=10, min_n=1))).loc["a"]
    assert a["raw_score"] == pytest.approx(0.5 / 1.5)


def test_policy_version_required_and_not_mixed():
    t = _trials({"a": [0.1, 0.2]})
    lb = leaderboard(t, policy=ScoringPolicy(n_bootstrap=10))
    assert (lb["policy_version"] == V).all()
    with pytest.raises(ValueError, match="rescore"):
        leaderboard(t, policy=ScoringPolicy(policy_version="other"))
    mixed = t.copy()
    mixed.loc[0, "policy_version"] = "old"
    with pytest.raises(ValueError, match="rescore"):
        leaderboard(mixed)
    with pytest.raises(ValueError, match="policy_version"):
        leaderboard(t.drop(columns="policy_version"))


def test_only_scored_rows_enter_and_brier_per_cell():
    t = _trials({"a": [0.1, 0.2, 0.3, 0.4]})
    t["status"] = ["scored", "scored", "scored", "void_condition_unmet"]
    t["probability"] = [0.9, 0.6, np.nan, 0.9]
    t["outcome"] = [1.0, 0.0, 1.0, 0.0]
    a = _all(leaderboard(t, policy=ScoringPolicy(n_bootstrap=10))).loc["a"]
    assert a["n"] == 3
    assert a["n_prob"] == 2
    assert a["brier"] == pytest.approx((0.01 + 0.36) / 2)


def test_group_by_institution_and_multiple_columns():
    t = _trials({"a": [0.1] * 3, "b": [0.3] * 3})
    t["institution"] = "same"
    lb = leaderboard(t, by="institution", policy=ScoringPolicy(n_bootstrap=10, min_n=1))
    assert lb.loc[lb["stratum"] == STRATUM_ALL, "n"].item() == 6
    lb2 = leaderboard(t, by=["institution", "forecaster"], policy=ScoringPolicy(n_bootstrap=10))
    assert len(lb2[lb2["stratum"] == STRATUM_ALL]) == 2


@pytest.mark.parametrize("api", [leaderboard, calibration_table])
@pytest.mark.parametrize("by", ["forecaster", ["institution", "forecaster"]])
@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_categorical_grouping_ignores_unused_categories_and_keeps_nulls(api, by, ordered, missing):
    trials = _trials({"a": [0.1, 0.2], "b": [0.3, 0.4]}, probability=0.8, outcome=1.0)
    trials["sighting_tier"] = [PRIMARY_TIER, PRIMARY_TIER, THIRD_PARTY_TIER, THIRD_PARTY_TIER]
    if missing:
        trials.loc[trials["forecaster"] == "b", ["forecaster", "institution"]] = None
    categorical = trials.copy()
    for col in ["institution", "forecaster"]:
        categories = [*sorted(trials[col].dropna().unique()), "unused"]
        categorical[col] = pd.Categorical(trials[col], categories=categories, ordered=ordered)
    actual = api(categorical, by=by)
    pd.testing.assert_frame_equal(actual, api(trials, by=by))
    assert "unused" not in actual["forecaster"].dropna().tolist()
    assert actual["forecaster"].isna().any() == missing


def _currie_series(recovers: bool) -> pd.Series:
    rng = np.random.default_rng(2022)
    pre = 100 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, 2520)))
    post = np.interp(
        np.arange(1, 379), [0, 126, 252, 378], [0, -0.25, -0.1, 0.2 if recovers else -0.3]
    )
    values = np.concatenate([pre, pre[-1] * np.exp(post)])
    return pd.Series(values, index=pd.bdate_range("2012-11-01", periods=len(values)))


def test_end_to_end_early_never_ranks_and_permabull_scores_zero(random_walk):
    """Currie-style early call earns nothing over a plain wrong call; permabull ~0, oracle > 0."""
    early_s, wrong_s = _currie_series(True), _currie_series(False)
    made = early_s.index[2519]
    hist = {"cmdty_early": early_s[:made], "cmdty_wrong": wrong_s[:made]}
    fcs = [
        DirectionForecast("c-early", "currie", "cmdty_early", made, +1, 126, "gs"),
        DirectionForecast("c-wrong", "twin", "cmdty_wrong", made, +1, 126, "gs2"),
    ]
    spx = random_walk(252 * 20, mu=0.0003, sigma=0.01, seed=3)
    for i, t in enumerate(spx.index[:-252:21]):
        fcs.append(DirectionForecast(f"bull-{i}", "permabull", "spx", t, +1, 252, "bank"))
        up = spx.iloc[spx.index.get_loc(t) + 252] > spx.loc[t]
        fcs.append(DirectionForecast(f"oracle-{i}", "oracle", "spx", t, 1 if up else -1, 252, "o"))
    trials = score_direction_forecasts(
        fcs, {"cmdty_early": early_s, "cmdty_wrong": wrong_s, "spx": spx}, history=hist
    )
    by_key = trials.set_index("forecast_key")
    assert by_key.loc["c-early", "label"] == "early"
    assert by_key.loc["c-wrong", "label"] == "wrong"
    lb = _all(leaderboard(trials, policy=ScoringPolicy(min_n=1, n_bootstrap=100)))
    assert lb.loc["currie", "raw_score"] == lb.loc["twin", "raw_score"] < 0
    assert abs(lb.loc["permabull", "raw_score"]) < 0.05
    assert lb.loc["oracle", "raw_score"] > 0.3
    assert lb.loc["oracle", "rank"] == 1
    # Monthly 12m calls overlap heavily: far fewer effective trials than calls.
    assert lb.loc["permabull", "ess"] < 0.25 * lb.loc["permabull", "n"]


def test_chunked_ess_matches_dense_correlation_matrix():
    from mi.scoring.leaderboard import _Structure

    rng = np.random.default_rng(12)
    n = 300
    a = rng.integers(0, 2000, n)
    cell = pd.DataFrame(
        {
            "target": rng.choice(["spx", "oil", None], n),
            "institution": rng.choice(["gs", "ms", None], n),
            "forecaster": rng.choice(["p", "q", "r", "s"], n),
            "made_at": T("2000-01-01") + pd.to_timedelta(a, unit="D"),
            "resolve_at": T("2000-01-01") + pd.to_timedelta(a + rng.integers(30, 400, n), unit="D"),
        }
    )
    w = rng.uniform(0.1, 1.0, n)
    rho = correlation_matrix(cell)
    assert np.allclose(rho, rho.T)
    dense = w @ rho @ w
    st = _Structure.of(cell)
    for chunk in (1, 7, 256):
        assert st.quad_form(w, 1.0, chunk=chunk) == pytest.approx(dense)
    assert effective_sample_size(cell, w) == pytest.approx(w.sum() ** 2 / dense)


def _rolling(shifts: dict[str, float], n: int, step_days: int, horizon_days: int) -> pd.DataFrame:
    rows = []
    for f, shift in shifts.items():
        for i in range(n):
            made = T("2000-01-01") + pd.Timedelta(days=step_days * i)
            rows.append(
                {
                    "forecast_key": f"{f}{i}",
                    "forecaster": f,
                    "institution": f,
                    "target": f,
                    "made_at": made,
                    "resolve_at": made + pd.Timedelta(days=horizon_days),
                    "rank_score": (-0.5 if i % 2 else 0.5) + shift,
                    "policy_version": V,
                }
            )
    return pd.DataFrame(rows)


def test_connected_rolling_horizons_do_not_claim_certain_ranks():
    """Monthly 12m calls form one overlap chain; it must not resample as a single unit.

    Each forecaster's 120 overlapping calls are worth ~10 independent ones (ESS), so a mean is
    known to about 0.5 / sqrt(10) ~ 0.16 and c, d lead a, b by only ~1.6 standard errors of the
    difference: c and d are probably, not certainly, first and last, and a and b may reach those
    ranks too. With disjoint windows (ESS 120) the same scores do give c and d certain ranks."""
    shifts = {"a": 0.0, "b": 0.01, "c": 0.35, "d": -0.35}
    pol = ScoringPolicy(n_bootstrap=1000)
    rolling = _all(leaderboard(_rolling(shifts, 120, 30, 365), policy=pol))
    disjoint = _all(leaderboard(_rolling(shifts, 120, 30, 20), policy=pol))
    assert rolling.loc["a", "ess"] < 0.1 * rolling.loc["a", "n"]
    assert list(rolling["rank"]) == list(disjoint["rank"]) == [3, 2, 1, 4]
    for f in ("a", "b"):  # near-tied: the interval spans both ranks
        assert rolling.loc[f, "rank_lo"] <= 2 and rolling.loc[f, "rank_hi"] >= 3
        assert disjoint.loc[f, "rank_lo"] == 2 and disjoint.loc[f, "rank_hi"] == 3
    # Overlap must not make intervals narrower than the same calls with disjoint windows.
    width = rolling["rank_hi"] - rolling["rank_lo"]
    assert (width >= disjoint["rank_hi"] - disjoint["rank_lo"]).all()
    assert disjoint.loc["c", "rank_hi"] == 1 and disjoint.loc["d", "rank_lo"] == 4
    assert rolling.loc["c", "rank_lo"] == 1 and rolling.loc["c", "rank_hi"] >= 2
    assert rolling.loc["d", "rank_hi"] == 4 and rolling.loc["d", "rank_lo"] <= 3


def test_too_few_independent_blocks_reports_no_rank_interval():
    # Six calls a day apart at a 12m horizon: one block, so no sampling uncertainty estimate.
    t = _rolling({"a": 0.0, "b": 0.3}, 6, 1, 365)
    lb = _all(leaderboard(t, policy=ScoringPolicy(n_bootstrap=200)))
    assert lb["eligible"].all() and lb["rank"].notna().all()
    assert lb["rank_lo"].isna().all() and lb["rank_hi"].isna().all()
    lb = _all(leaderboard(t, policy=ScoringPolicy(n_bootstrap=200, min_bootstrap_clusters=2)))
    assert lb["rank_lo"].isna().all()
    spaced = _all(leaderboard(_rolling({"a": 0.0, "b": 0.3}, 6, 400, 365)))
    assert spaced["rank_lo"].notna().all() and spaced["rank_hi"].notna().all()


def test_utc_aware_trials_rank_like_naive_ones(series):
    s = series([100.0, 110.0, 90.0, 95.0, 97.0, 99.0])
    utc = s.tz_localize("UTC")
    fcs = [DirectionForecast(f"x{i}", "a", "x", s.index[i], 1, 1) for i in range(5)]
    naive_trials = score_direction_forecasts(fcs, {"x": s})
    fcs_utc = [DirectionForecast(f"x{i}", "a", "x", utc.index[i], 1, 1) for i in range(5)]
    utc_trials = score_direction_forecasts(fcs_utc, {"x": utc})
    pol = ScoringPolicy(n_bootstrap=20)
    cols = ["n", "ess", "raw_score", "rank"]
    pd.testing.assert_frame_equal(
        leaderboard(utc_trials, policy=pol)[cols], leaderboard(naive_trials, policy=pol)[cols]
    )
    windows = _windows([("spx", "x", 0, 100), ("spx", "y", 50, 150)])
    aware = windows.assign(
        made_at=windows["made_at"].dt.tz_localize("UTC"),
        resolve_at=windows["resolve_at"].dt.tz_localize("UTC").dt.tz_convert("Asia/Tokyo"),
    )
    assert effective_sample_size(aware) == pytest.approx(effective_sample_size(windows))
    assert np.allclose(correlation_matrix(aware), correlation_matrix(windows))


def _mixed_zone_trials(build: str) -> pd.DataFrame:
    """Six scored calls on a naive-indexed series and six on a UTC one, from one scoring run or
    concatenated from a run per target (index labels repeat)."""
    idx = pd.date_range("2020-01-01", periods=16)
    naive = pd.Series([100.0, 102.0, 99.0, 104.0] * 4, index=idx)
    series = {"naive": naive, "aware": naive.tz_localize("UTC")}
    fcs = {
        name: [
            DirectionForecast(f"{name}{i}", name, name, s.index[i], 1, 1, probability=0.7)
            for i in range(6)
        ]
        for name, s in series.items()
    }
    if build == "one_run":
        return score_direction_forecasts([*fcs["naive"], *fcs["aware"]], series)
    return pd.concat([score_direction_forecasts(f, series) for f in fcs.values()])


@pytest.mark.parametrize("build", ["one_run", "concatenated_runs"])
def test_mixed_naive_and_aware_trials_rank_and_calibrate_in_utc(build):
    """One target's series has a naive index and another's a UTC index, so the trials mix naive
    and aware made_at values, whether scored in one run or concatenated from a run per target.
    Deduplication, ranking and calibration must treat them as if all were converted to UTC,
    not fail to sort naive against aware values."""
    trials = _mixed_zone_trials(build)
    assert len(trials) == 12 and (trials["status"] == "scored").all()
    assert trials["made_at"].dtype == object  # naive and aware values side by side
    utc = trials.assign(
        made_at=pd.to_datetime(trials["made_at"], utc=True),
        resolve_at=pd.to_datetime(trials["resolve_at"], utc=True),
    )
    # Every key is unique: all 12 calls are kept, with their own timestamps.
    expected = trials.sort_values("forecast_key").reset_index(drop=True)
    pd.testing.assert_frame_equal(dedupe_trials(trials), expected)
    lb = leaderboard(trials)
    a = _all(lb)
    assert list(a["n"]) == [6, 6] and list(a["ess"]) == pytest.approx([6.0, 6.0])
    assert list(a["rank"]) == [1, 1]
    pd.testing.assert_frame_equal(lb, leaderboard(utc))
    cal = calibration_table(trials)
    assert cal["n"].sum() == 12
    pd.testing.assert_frame_equal(cal, calibration_table(utc))


def test_mixed_time_zone_sightings_keep_earliest_utc_instant_before_tier():
    """Sightings of one call stamped in naive, UTC, Tokyo or New York time: the earliest instant
    wins, naive stamps taken as UTC. Wall-clock or input order would keep
    the other sighting of `aware` and `naive`. The kept rows keep their own stamps."""
    sightings = [
        ("tier", THIRD_PARTY_TIER, T("2020-01-01 00:00", tz="UTC")),  # earlier, worse tier
        ("tier", PRIMARY_TIER, T("2020-01-02 00:00")),
        ("aware", THIRD_PARTY_TIER, T("2020-01-01 09:00")),  # 09:00 UTC
        ("aware", THIRD_PARTY_TIER, T("2020-01-01 10:00", tz="Asia/Tokyo")),  # 01:00 UTC
        ("naive", THIRD_PARTY_TIER, T("2019-12-31 23:00", tz="America/New_York")),  # 04:00 UTC
        ("naive", THIRD_PARTY_TIER, T("2020-01-01 03:00")),  # 03:00 UTC
    ]
    t = pd.DataFrame(sightings, columns=["forecast_key", "sighting_tier", "made_at"])
    kept = dedupe_trials(t).set_index("forecast_key")
    assert kept["made_at"].map(pd.Timestamp.isoformat).to_dict() == {
        "aware": "2020-01-01T10:00:00+09:00",
        "naive": "2020-01-01T03:00:00",
        "tier": "2020-01-01T00:00:00+00:00",
    }
    assert kept.loc["tier", "sighting_tier"] == THIRD_PARTY_TIER
    lb = leaderboard(t.assign(forecaster="f", rank_score=0.1, policy_version=V))
    assert lb.set_index("stratum")["n"].to_dict() == {
        STRATUM_ALL: 3,
        THIRD_PARTY_TIER: 3,
    }
    # Overlap windows follow the same convention: a naive and a Tokyo window, half overlapping.
    pair = pd.DataFrame(
        {
            "target": "spx",
            "made_at": [T("2020-01-01"), T("2020-01-06 09:00", tz="Asia/Tokyo")],
            "resolve_at": [T("2020-01-11"), T("2020-01-16 09:00", tz="Asia/Tokyo")],
        }
    )
    assert correlation_matrix(pair)[0, 1] == pytest.approx(0.5)


def _two_calls(made_at: list) -> pd.DataFrame:
    """Two calls with unique keys and no target or resolve_at: only deduplication reads made_at."""
    return pd.DataFrame(
        {
            "forecast_key": ["a1", "a2"],
            "forecaster": "a",
            "made_at": made_at,
            "rank_score": [0.25, -0.25],
            "probability": 0.75,
            "outcome": [1.0, 0.0],
            "policy_version": V,
        }
    )


@pytest.mark.parametrize(
    "made_at",
    [
        ["2020-01-01T00:00:00", "2020-01-02T00:00:00+00:00"],
        ["2020-01-01", "2020-01-02T00:00:00Z"],
        ["2020-01-01 09:00:00+09:00", "2020-01-01T19:00:00.000-05:00"],
        ["2020-01-01T00:00:00Z", "Thu, 02 Jan 2020 00:00:00 +0000"],  # and an RFC 2822 date
    ],
    ids=["naive_and_offset", "date_only_and_z", "space_and_milliseconds", "iso_and_rfc2822"],
)
def test_text_timestamps_in_mixed_forms_pass_every_api(made_at):
    """made_at as text in two forms, for 1 and 2 Jan 2020 UTC. Reading every string in the format
    of the first string rejected these valid tables in all three APIs, though no key repeats."""
    t = _two_calls(made_at)
    stamps = _two_calls([T("2020-01-01", tz="UTC"), T("2020-01-02", tz="UTC")])
    pd.testing.assert_frame_equal(dedupe_trials(t), t)  # the text comes back as it was
    pd.testing.assert_frame_equal(leaderboard(t), leaderboard(stamps))
    pd.testing.assert_frame_equal(calibration_table(t), calibration_table(stamps))


def _iso_text(stamp: pd.Timestamp, form: int) -> str:
    """A UTC midnight as ISO 8601 text in one of six forms."""
    return [
        stamp.tz_localize(None).isoformat(),  # naive, taken as UTC
        stamp.isoformat(),  # +00:00
        stamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
        str(stamp.tz_convert("Asia/Tokyo")),  # space separator, +09:00
        stamp.tz_convert("America/New_York").isoformat(timespec="milliseconds"),
        stamp.strftime("%Y-%m-%d"),  # date only
    ][form % 6]


def test_text_windows_in_mixed_iso_forms_rank_and_calibrate_like_timestamps():
    """made_at and resolve_at as ISO 8601 text in a different form on every row. Deduplication
    returns the text as it was; overlap ESS, ranks, rank intervals and calibration equal those of
    the same trials as UTC timestamps."""
    rows = []
    for f, shift in (("a", 0.2), ("b", -0.2)):
        for i in range(6):
            made = T("2020-01-01", tz="UTC") + pd.Timedelta(days=30 * i)
            rows.append(
                {
                    "forecast_key": f"{f}{i}",
                    "forecaster": f,
                    "target": "spx",
                    "made_at": made,
                    "resolve_at": made + pd.Timedelta(days=90),  # overlapping windows
                    "rank_score": shift + (0.3 if i % 2 else -0.3),
                    "probability": 0.7,
                    "outcome": float(i % 2),
                    "policy_version": V,
                }
            )
    stamps = pd.DataFrame(rows)
    text = stamps.assign(
        made_at=[_iso_text(s, i) for i, s in enumerate(stamps["made_at"])],
        resolve_at=[_iso_text(s, i + 3) for i, s in enumerate(stamps["resolve_at"])],
    )
    pd.testing.assert_frame_equal(dedupe_trials(text), text)  # keys already in order
    lb = leaderboard(text)
    assert (_all(lb)["ess"] < 6).all()  # the windows were read
    pd.testing.assert_frame_equal(lb, leaderboard(stamps))
    pd.testing.assert_frame_equal(calibration_table(text), calibration_table(stamps))
    np.testing.assert_allclose(correlation_matrix(text), correlation_matrix(stamps))


def test_timestamp_and_text_sightings_keep_earliest_utc_instant_before_tier():
    """One made_at column holding timestamps, ISO 8601 text in several forms and RFC 2822 dates.
    The earliest instant in UTC wins before tier: text order, wall-clock order or input
    order would keep the other sighting of `offset`, `date`, `zulu` and `rfc`. Kept rows keep
    their own value and type."""
    sightings = [
        ("tier", PRIMARY_TIER, T("2020-01-02 00:00")),
        ("tier", THIRD_PARTY_TIER, "Wed, 01 Jan 2020 00:00:00 +0000"),  # earlier, worse tier
        ("offset", THIRD_PARTY_TIER, T("2020-01-01 03:00", tz="UTC")),
        ("offset", THIRD_PARTY_TIER, "2020-01-01T10:00:00+09:00"),  # 01:00 UTC
        ("date", THIRD_PARTY_TIER, "2020-01-01"),  # 00:00 UTC
        ("date", THIRD_PARTY_TIER, "2020-01-01T05:00:00+09:00"),  # 20:00 UTC on 31 Dec
        ("zulu", THIRD_PARTY_TIER, "2020-01-01T23:45:00Z"),
        ("zulu", THIRD_PARTY_TIER, "2020-01-02 00:30:00+01:00"),  # 23:30 UTC on 1 Jan
        ("rfc", THIRD_PARTY_TIER, "2020-01-01T03:00:00Z"),
        ("rfc", THIRD_PARTY_TIER, "Wed, 01 Jan 2020 11:00:00 +0900"),  # 02:00 UTC
    ]
    columns = ["forecast_key", "sighting_tier", "made_at"]
    t = pd.DataFrame(sightings, columns=columns, index=[0, 1] * 5)  # concatenated: labels repeat
    kept = dedupe_trials(t).set_index("forecast_key")
    assert kept["made_at"].to_dict() == {
        "date": "2020-01-01T05:00:00+09:00",
        "offset": "2020-01-01T10:00:00+09:00",
        "rfc": "Wed, 01 Jan 2020 11:00:00 +0900",
        "tier": "Wed, 01 Jan 2020 00:00:00 +0000",
        "zulu": "2020-01-02 00:30:00+01:00",
    }
    assert isinstance(kept.loc["tier", "made_at"], str)
    assert kept.loc["tier", "sighting_tier"] == THIRD_PARTY_TIER
    trials = t.assign(
        forecaster="f", rank_score=0.1, probability=0.6, outcome=1.0, policy_version=V
    )
    lb = leaderboard(trials)
    assert lb.set_index("stratum")["n"].to_dict() == {
        STRATUM_ALL: 5,
        THIRD_PARTY_TIER: 5,
    }
    assert calibration_table(trials)["n"].sum() == 5
    # Windows mixing text and timestamps: a date-only and a Tokyo window, half overlapping.
    pair = pd.DataFrame(
        {
            "target": "spx",
            "made_at": ["2020-01-01", T("2020-01-06 09:00", tz="Asia/Tokyo")],
            "resolve_at": ["2020-01-11T00:00:00Z", "2020-01-16 09:00:00+09:00"],
        }
    )
    assert correlation_matrix(pair)[0, 1] == pytest.approx(0.5)


@pytest.mark.parametrize("build", ["one_run", "concatenated_runs"])
@pytest.mark.parametrize("write", [pd.Timestamp.isoformat, str], ids=["isoformat", "str"])
def test_mixed_zone_trials_written_as_text_score_like_the_timestamps(write, build):
    """The naive and UTC trials above with made_at and resolve_at written out as text, as a CSV or
    JSON round trip would: naive rows come out without an offset, UTC rows with one. Every API
    reads them as the timestamps they were and returns the text unchanged."""
    trials = _mixed_zone_trials(build)
    text = trials.assign(
        made_at=trials["made_at"].map(write), resolve_at=trials["resolve_at"].map(write)
    )
    before = text.copy()
    assert text["made_at"].str.endswith("+00:00").sum() == 6
    kept = dedupe_trials(text)
    pd.testing.assert_frame_equal(kept, text.sort_values("forecast_key").reset_index(drop=True))
    stamp_cols = ["made_at", "resolve_at"]
    pd.testing.assert_frame_equal(
        kept.drop(columns=stamp_cols), dedupe_trials(trials).drop(columns=stamp_cols)
    )
    pd.testing.assert_frame_equal(leaderboard(text), leaderboard(trials))
    pd.testing.assert_frame_equal(calibration_table(text), calibration_table(trials))
    pd.testing.assert_frame_equal(text, before)


@pytest.mark.filterwarnings("ignore:Could not infer format:UserWarning")
@pytest.mark.parametrize(
    ("values", "bad"),
    [
        (["2020-01-01", "2020-02-30"], "2020-02-30"),  # no such day
        (["2020-01-01T00:00:00Z", "soon"], "soon"),
        (["Jan 2, 2020", "Jam 3, 2020"], "Jam 3, 2020"),  # a typo in other text
        (["01/02/2020", "13/02/2020"], "13/02/2020"),  # month first, then day first
        (["13/01/2020", "01/13/2020"], "01/13/2020"),  # day first, then month first
        (["01/02/20", "13/02/20"], "13/02/20"),  # the same with two-digit years
        (["2020-01-01", "12"], "12"),  # no year: pandas would fill one in
        (["2020-01-01", "Jan 12"], "Jan 12"),  # year 1
        (["2020-01-01", "10:00"], "10:00"),  # today
        (["01/02/2020", "13/01 2020"], "13/01 2020"),  # mixed separators, wrong order
        (["2020-01-01", "10:00 Jan 2"], "10:00 Jan 2"),
        (["2020-01-01", "10:00 January 2"], "10:00 January 2"),
        (["2020-01-01", "10:00 2 Jan"], "10:00 2 Jan"),
    ],
    ids=[
        "no_such_day",
        "not_a_date",
        "typo",
        "ambiguous_formats",
        "day_then_month_first",
        "two_digit_years",
        "number_only",
        "no_year",
        "time_only",
        "mixed_separators",
        "time_before_short_month",
        "time_before_full_month",
        "time_before_day_month",
    ],
)
def test_unreadable_timestamps_raise_naming_the_column_and_value(values, bad):
    """A malformed timestamp, a numeric date that only fits the other day/month order than the
    column's first one, or text without a year raises a clear error in every API instead of
    sorting as text, turning into a missing value or being read the other way round. It names the
    value that cannot be read, not the ones around it."""
    t = _two_calls(values)
    for api in (dedupe_trials, leaderboard, calibration_table):
        with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
            api(t)
    windows = t.assign(made_at="2020-01-01", target="spx", resolve_at=values)
    with pytest.raises(ValueError, match=rf"^resolve_at .*cannot read {re.escape(str([bad]))}$"):
        leaderboard(windows)


def _sightings(made_at: list) -> pd.DataFrame:
    """Call a1, then two sightings of call a2 with different scores: the earlier one is kept."""
    return pd.DataFrame(
        {
            "forecast_key": ["a1", "a2", "a2"],
            "forecaster": "a",
            "made_at": made_at,
            "rank_score": [0.25, -0.5, 0.75],
            "probability": [0.75, 0.6, 0.9],
            "outcome": [1.0, 0.0, 1.0],
            "policy_version": V,
        }
    )


@pytest.mark.parametrize(
    ("later", "earlier"),
    [
        ("3 February 2020", "January 2, 2020"),
        ("February 3 2020", "January 2, 2020"),
        ("Mon, 03 Feb 2020 00:00:00 +0000", "Jan 2, 2020"),  # RFC 2822
        ("02/03/2020", "Jan 2, 2020"),  # the only numeric date: month first, as pandas reads it
        ("00:00 3 Feb 20", "00:00 2 Jan 20"),
        ("2020-02-03 00", "2020-01-02 00"),
    ],
    ids=["day_month_name", "month_name_day", "rfc2822", "numeric", "two_digit_year", "year_first"],
)
def test_dates_in_forms_that_fix_them_mix_with_timestamps_in_every_api(later, earlier):
    """A timestamp, then a2's two sightings as text in different forms, the later one first. Each
    form fixes its date, but reading every string that is not ISO 8601 in the format of the first
    one rejected these tables, which the base read, in all three APIs. The earlier sighting must
    win, as with timestamps, and come back as written."""
    t = _sightings([T("2020-01-01"), later, earlier])
    utc = [T("2020-01-01", tz="UTC"), T("2020-02-03", tz="UTC"), T("2020-01-02", tz="UTC")]
    stamps = _sightings(utc)
    pd.testing.assert_frame_equal(dedupe_trials(t), t.iloc[[0, 2]].reset_index(drop=True))
    pd.testing.assert_frame_equal(leaderboard(t), leaderboard(stamps))
    pd.testing.assert_frame_equal(calibration_table(t), calibration_table(stamps))


@pytest.mark.parametrize(
    "february",
    ["01/02/2020", "01/02-2020", "01/02  2020", "01/02\t2020", "01 / 02 - 2020"],
)
def test_numeric_dates_behind_a_timestamp_keep_one_day_month_order(february):
    """Behind a timestamp the base read each string alone, month first unless impossible:
    13/01/2020 as 13 January but 01/02/2020 as 2 January, so a2's later sighting won; 01/02/2020
    and 13/02/2020 as 2 January and 13 February. A column's numeric dates are read in the order
    of the first of them, and one that only fits the other order raises."""
    day_first = _sightings([T("2020-01-01"), "13/01/2020", february])
    utc = [T("2020-01-01", tz="UTC"), T("2020-01-13", tz="UTC"), T("2020-02-01", tz="UTC")]
    stamps = _sightings(utc)
    kept = dedupe_trials(day_first)
    pd.testing.assert_frame_equal(kept, day_first.iloc[[0, 1]].reset_index(drop=True))
    pd.testing.assert_frame_equal(leaderboard(day_first), leaderboard(stamps))
    pd.testing.assert_frame_equal(calibration_table(day_first), calibration_table(stamps))
    both_orders = _sightings([T("2020-01-01"), "01/02/2020", "13/02/2020"])
    for api in (dedupe_trials, leaderboard, calibration_table):
        with pytest.raises(ValueError, match=r"^made_at .*cannot read \['13/02/2020'\]$"):
            api(both_orders)


@pytest.mark.parametrize(
    "bad",
    [
        "13/01  2020",
        "13 / 01 - 2020",
        "10:00 +0100 Jan 2",
        "10:00 -0200 Jan 2",
        "10:00 +01 Jan 2",
        "10:00 GMT+01 Jan 2",
        "10:00 UTC+01 Jan 2",
        "10:00 +0100",
        "10:00 +0100 01/02",
        "10:00:0 +0100 Jan 2",
        "10:00:00,12 +0100 Jan 2",
        "10:00:0 +0100 01/02",
        "10:00:00,12 +0100 01/02",
        "10:00:0 +0100",
        "10:00:00,12 +0100",
        "10:00:0 a.m. +0100 Jan 2",
        "10:00:0 a.m. +0100 01/02",
        "10:00:0 a.m. +0100",
        "10:00:0.12 a.m. +0100 Jan 2",
        "10:00:0,12 p.m. +0100 01/02",
        "10:00Z +0100 Jan 2",
        "10:00Z +0100 01/02",
        "10:00Z +0100",
    ],
)
def test_invalid_timestamps_in_filtered_rows_still_raise(bad):
    t = _two_calls(["01/02/2020", bad]).assign(status=["scored", "pending_horizon"])
    t.loc[1, "rank_score"] = np.nan
    for api in (dedupe_trials, leaderboard, calibration_table):
        with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
            api(t)
    windows = t.assign(made_at="2020-01-01", target="spx", resolve_at=t["made_at"])
    with pytest.raises(ValueError, match=rf"^resolve_at .*cannot read {re.escape(str([bad]))}$"):
        leaderboard(windows)


@pytest.mark.parametrize(
    ("clock", "utc_clock"),
    [
        ("10:00:0", "09:00:00"),
        ("10:00:00,12", "09:00:00.12"),
        ("10:00:0 a.m.", "09:00:00"),
        ("10:00:0.12 a.m.", "09:00:00.12"),
        ("10:00:00,12 a.m.", "09:00:00.12"),
        ("10:00:00,12 p.m.", "21:00:00.12"),
        ("10:00:00,12Z", "10:00:00.12"),
    ],
)
@pytest.mark.parametrize("form", ["{clock} +0100 Jan 2 20", "Jan 2 2020 {clock} +0100"])
def test_complete_clocks_preserve_dedupe_ranking_and_calibration(clock, utc_clock, form):
    later = form.format(clock=clock)
    at = pd.Timestamp(f"2020-01-02 {utc_clock}", tz="UTC")
    earlier = at - pd.Timedelta(milliseconds=10)
    # Losing the comma fraction would keep the later sighting and change both scores.
    t = _sightings(["2020-01-01", later, earlier.isoformat()])
    stamps = t.assign(made_at=pd.to_datetime(["2020-01-01", at, earlier], utc=True))
    pd.testing.assert_frame_equal(dedupe_trials(t), t.iloc[[0, 2]].reset_index(drop=True))
    pd.testing.assert_frame_equal(leaderboard(t), leaderboard(stamps))
    pd.testing.assert_frame_equal(calibration_table(t), calibration_table(stamps))


@pytest.mark.parametrize("clock", ["10AM", "10a.m.", "10h00m"])
@pytest.mark.parametrize("date", ["02 / 01  2020", "Jan 2 2020", "2020-01-02"])
@pytest.mark.parametrize("form", ["{clock} +0100 {date}", "{date} {clock} UTC +0100"])
def test_compact_clock_column_order_keeps_earliest_sighting(clock, date, form):
    t = _sightings(["2020-01-01", "13/01/2020", form.format(clock=clock, date=date)])
    hour = 10 if date == "02 / 01  2020" and form.startswith("{date}") else 9
    stamps = t.assign(
        made_at=pd.to_datetime(
            ["2020-01-01", "2020-01-13", f"2020-01-02 {hour}:00"], format="mixed", utc=True
        )
    )
    pd.testing.assert_frame_equal(dedupe_trials(t), t.iloc[[0, 2]].reset_index(drop=True))
    pd.testing.assert_frame_equal(leaderboard(t), leaderboard(stamps))
    pd.testing.assert_frame_equal(calibration_table(t), calibration_table(stamps))


@pytest.mark.parametrize(
    ("later", "utc_clock"),
    [
        ("10AM Jan 2 2020 +0100", "09:00"),
        ("10a.m. Jan 2 2020 +0100", "09:00"),
        ("10h00m Jan 2 2020 +0100", "09:00"),
        ("10h00 +0100 Jan 2 2020", "09:00"),
        ("Jan 2 2020 10h30", "10:30"),
        ("10h00m30 Jan 2 2020 +0100", "09:00:30"),
        ("Jan 2 2020 30m15", "15:30"),
        ("Jan 2 2020 30s", "00:00:30"),
    ],
)
def test_calendar_year_and_unit_clocks_preserve_dedupe_ranking_and_calibration(later, utc_clock):
    at = pd.Timestamp(f"2020-01-02 {utc_clock}", tz="UTC")
    earlier = at - pd.Timedelta(milliseconds=10)
    t = _sightings(["2020-01-01", later, earlier.isoformat()]).assign(
        target="spx", institution="i", resolve_at=[later, "2020-01-20", "2020-01-20"]
    )
    stamps = t.assign(
        made_at=pd.to_datetime(["2020-01-01", at, earlier], utc=True),
        resolve_at=pd.to_datetime([at, "2020-01-20", "2020-01-20"], utc=True),
    )
    pd.testing.assert_frame_equal(dedupe_trials(t), t.iloc[[0, 2]].reset_index(drop=True))
    pd.testing.assert_frame_equal(leaderboard(t), leaderboard(stamps))
    pd.testing.assert_frame_equal(calibration_table(t), calibration_table(stamps))
    bad = later.replace("2020 ", "").replace(" 2020", "")
    for api in (dedupe_trials, leaderboard, calibration_table):
        invalid = t.copy()
        invalid.loc[1, "made_at"] = bad
        with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
            api(invalid)
    invalid = t.copy()
    invalid.loc[0, "resolve_at"] = bad
    with pytest.raises(ValueError, match=rf"^resolve_at .*cannot read {re.escape(str([bad]))}$"):
        leaderboard(invalid)


@pytest.mark.parametrize("api", [dedupe_trials, leaderboard, calibration_table])
def test_spaced_final_clock_field_and_offset_preserve_trial_selection(api):
    later = "Jan 2 2020 30m 15 +0100"
    at = T("2020-01-02 14:30", tz="UTC")
    earlier = at - pd.Timedelta(milliseconds=10)
    t = _sightings(["2020-01-01", later, earlier.isoformat()]).assign(
        target="spx", resolve_at=[later, "2020-01-20", "2020-01-20"]
    )
    stamps = t.assign(
        made_at=pd.to_datetime(["2020-01-01", at, earlier], utc=True),
        resolve_at=pd.to_datetime([at, "2020-01-20", "2020-01-20"], utc=True),
    )
    expected = t.iloc[[0, 2]].reset_index(drop=True) if api is dedupe_trials else api(stamps)
    pd.testing.assert_frame_equal(api(t), expected)
    bad = "Jan 2 30m 15 +0100"
    invalid = t.assign(made_at=["2020-01-01", bad, earlier.isoformat()])
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([bad]))}$"):
        api(invalid)


@pytest.mark.parametrize("relative", ["now", "today"])
@pytest.mark.parametrize("api", [dedupe_trials, leaderboard, calibration_table])
@pytest.mark.parametrize("status", ["scored", "pending_horizon"])
def test_relative_trial_times_reject_before_filtering(relative, api, status):
    t = _two_calls(["2020-01-01", relative]).assign(status=["scored", status])
    with pytest.raises(ValueError, match=rf"^made_at .*cannot read {re.escape(str([relative]))}$"):
        api(t)


@pytest.mark.parametrize("relative", ["now", "today"])
@pytest.mark.parametrize("api", [leaderboard, correlation_matrix, effective_sample_size])
def test_relative_window_end_times_reject(relative, api):
    t = _two_calls(["2020-01-01", "2020-01-02"]).assign(
        target="spx", resolve_at=["2020-01-03", relative]
    )
    with pytest.raises(
        ValueError, match=rf"^resolve_at .*cannot read {re.escape(str([relative]))}$"
    ):
        api(t)


def _day_first_windows() -> pd.DataFrame:
    """A primary call on 13-14 January, the only date here that cannot be month first, then
    third-party calls by a and b on the 1st-2nd and the 3rd-4th of February to July: one-day
    windows, all written day first."""
    rows = [("p", "p", PRIMARY_TIER, "13/01/2020", "14/01/2020", 0.0)]
    for f, day, shift in (("a", 1, 0.3), ("b", 3, -0.3)):
        for m in range(2, 8):
            made, resolve = f"{day:02d}/{m:02d}/2020", f"{day + 1:02d}/{m:02d}/2020"
            rows.append((f"{f}{m}", f, THIRD_PARTY_TIER, made, resolve, shift + 0.2 * (-1) ** m))
    columns = ["forecast_key", "forecaster", "sighting_tier", "made_at", "resolve_at", "rank_score"]
    return pd.DataFrame(rows, columns=columns).assign(target="x", policy_version=V)


def test_day_first_windows_read_the_same_in_every_stratum():
    """Read stratum by stratum, the third-party calls lost the 13 January call that shows the text
    is day first: 01/02/2020-02/02/2020 became 2 January-2 February, each window overlapped the
    next, and a's and b's ESS fell from 6 to about 1, losing their rank intervals. Text and UTC
    timestamps must give the same table, in every stratum."""
    text = _day_first_windows()
    stamps = text.assign(
        made_at=pd.to_datetime(text["made_at"], dayfirst=True, utc=True),
        resolve_at=pd.to_datetime(text["resolve_at"], dayfirst=True, utc=True),
    )
    lb = leaderboard(text)
    third = lb[lb["stratum"] == THIRD_PARTY_TIER].set_index("forecaster")
    assert list(third["ess"]) == pytest.approx([6.0, 6.0])  # disjoint one-day windows
    assert list(third["rank"]) == [1, 2] and third["rank_lo"].notna().all()
    pd.testing.assert_frame_equal(lb, leaderboard(stamps))
    # The smallest case: the 13 January call and two calls by the same forecaster.
    three, three_stamps = (t.iloc[[0, 1, 2]].assign(forecaster="a") for t in (text, stamps))
    lb = leaderboard(three)
    assert lb.set_index("stratum").loc[THIRD_PARTY_TIER, "ess"] == pytest.approx(2.0)
    pd.testing.assert_frame_equal(lb, leaderboard(three_stamps))


def test_rows_left_out_still_set_how_text_dates_read():
    """Day-first made_at whose only telling date, 13 January, is on a pending call. Read with the
    scored rows alone, call k's sightings on 1 February and 2 January swapped places, so ranking
    and calibration kept the later one. They must keep 2 January, as dedupe_trials does on the
    whole table and as with timestamps."""
    t = pd.DataFrame(
        {
            "forecast_key": ["p", "k", "k"],
            "forecaster": "a",
            "status": ["pending_horizon", "scored", "scored"],
            "made_at": ["13/01/2020", "01/02/2020", "02/01/2020"],
            "rank_score": [np.nan, -0.5, 0.5],
            "probability": [0.5, 0.2, 0.9],
            "outcome": 1.0,
            "policy_version": V,
        }
    )
    stamps = t.assign(made_at=pd.to_datetime(t["made_at"], dayfirst=True))
    assert dedupe_trials(t)["probability"].tolist() == [0.9, 0.5]  # k on 2 January, then p
    lb = leaderboard(t)
    assert _all(lb).loc["a", "raw_score"] == 0.5
    pd.testing.assert_frame_equal(lb, leaderboard(stamps))
    pd.testing.assert_frame_equal(calibration_table(t), calibration_table(stamps))


@pytest.mark.parametrize(
    "status", ["pending_horizon", "pending_condition", "void_condition_unmet", None]
)
def test_no_scored_trials_returns_empty_table(status):
    t = _trials({"a": [0.1, 0.2, 0.3, 0.4, 0.5]})
    columns = list(leaderboard(t, policy=ScoringPolicy(n_bootstrap=10)).columns)
    t = t.iloc[:0] if status is None else t.assign(status=status, rank_score=np.nan)
    lb = leaderboard(t)
    assert lb.empty
    assert list(lb.columns) == columns


def test_infinite_rank_score_is_rejected_not_dropped():
    t = _trials({"a": [0.1, 0.2, 0.3, 0.4, np.inf]})
    with pytest.raises(ValueError, match="infinite"):
        leaderboard(t)


def test_nan_rank_score_on_scored_trial_is_rejected_not_dropped():
    one = _trials({"a": [np.nan]})
    for t in (one, one.assign(status="scored")):
        with pytest.raises(ValueError, match="finite rank_score"):
            leaderboard(t)
        with pytest.raises(ValueError, match="finite rank_score"):
            calibration_table(t.assign(probability=0.9, outcome=1.0))
    # Pending and void trials carry NaN scores: they are filtered out before validation.
    t = _trials({"a": [0.1, 0.2, 0.3, 0.4, 0.5, np.nan, np.nan]})
    t["status"] = ["scored"] * 5 + ["pending_horizon", "void_condition_unmet"]
    assert _all(leaderboard(t, policy=ScoringPolicy(n_bootstrap=20))).loc["a", "n"] == 5


@pytest.mark.parametrize("bad", [np.inf, np.nan, -1.0])
def test_invalid_weight_is_rejected_before_any_arithmetic(bad):
    t = _trials({"a": [0.5, -0.5] * 3, "b": [1.0, 0.0] * 3})
    t["weight"] = 1.0
    t.loc[0, "weight"] = bad
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no RuntimeWarning from inf/NaN arithmetic first
        with pytest.raises(ValueError, match="weights must be finite and non-negative"):
            leaderboard(t)


def test_ranks_refuse_non_finite_scores():
    # A NaN score would sort last and come out as rank 1.
    with pytest.raises(ValueError, match="non-finite"):
        _ranks(np.array([[0.1], [np.nan], [-0.2]]))


def test_tied_scores_span_their_positions():
    from mi.scoring.leaderboard import _rank_span

    # Columns: all three tied, two tied first, no tie.
    scores = np.array([[0.0, 0.3, 0.3], [0.0, 0.3, 0.1], [0.0, -0.2, -0.2]])
    best, worst = _rank_span(scores)
    assert best.tolist() == [[1, 1, 1], [1, 1, 2], [1, 3, 3]]
    assert worst.tolist() == [[3, 2, 1], [3, 2, 2], [3, 3, 3]]
    assert (_ranks(scores) == best).all()  # point ranks stay competition ranks
    with pytest.raises(ValueError, match="non-finite"):
        _rank_span(np.array([[0.1], [np.inf]]))


def _support_mix(b_step: int, b_shift: float) -> pd.DataFrame:
    """a, c, d: 120 independent calls each; b: six 12m calls `b_step` days apart."""
    wide = _rolling({"a": 0.0, "c": 2.0, "d": -2.0}, 120, 400, 365)
    return pd.concat([wide, _rolling({"b": b_shift}, 6, b_step, 365)], ignore_index=True)


@pytest.mark.parametrize("b_shift", [0.1, 0.45])
def test_unresampleable_competitor_still_widens_other_intervals(b_shift):
    """b's six calls a day apart are one bootstrap block: b gets no interval of its own, but its
    uncertainty still enters every replicate, so a cannot look certain against it."""
    pol = ScoringPolicy(n_bootstrap=1000)
    overlap = _all(leaderboard(_support_mix(1, b_shift), policy=pol))
    spaced = _all(leaderboard(_support_mix(400, b_shift), policy=pol))
    assert overlap.loc["b", "ess"] < 1.01 and spaced.loc["b", "ess"] == pytest.approx(6.0)
    assert overlap.loc["b", "rank"] == 2 and np.isnan(overlap.loc["b", "rank_lo"])
    assert overlap.loc["a", "rank_lo"] == 2 and overlap.loc["a", "rank_hi"] == 3
    # More dependence in b can only widen the other cells' intervals, never narrow them.
    width = (overlap["rank_hi"] - overlap["rank_lo"]).drop("b")
    assert (width >= (spaced["rank_hi"] - spaced["rank_lo"]).drop("b")).all()
    assert overlap.loc["c", "rank_hi"] == 1 and overlap.loc["d", "rank_lo"] == 4


@pytest.mark.parametrize(("horizon", "b_shift"), [(360, 0.01), (365, 0.05)])
def test_identical_blocks_do_not_freeze_rank_intervals(horizon, b_shift):
    """Monthly calls at a ~12m horizon: every block holds the same alternating pattern, so
    resampling blocks (barely) moves a cell's mean although its scores vary. The near-tied pair
    must stay uncertain, as it is when the same calls have disjoint windows; with ESS ~10 per
    forecaster, c and d (~1.6 standard errors away) do not bound a and b to ranks 2-3 either."""
    from mi.scoring.leaderboard import _Structure

    shifts = {"a": 0.0, "b": b_shift, "c": 0.35, "d": -0.35}
    pol = ScoringPolicy(n_bootstrap=1000)
    t = _rolling(shifts, 120, 30, horizon)
    assert all(_Structure.of(g).clusters().max() + 1 == 10 for _, g in t.groupby("forecaster"))
    rolling = _all(leaderboard(t, policy=pol))
    disjoint = _all(leaderboard(_rolling(shifts, 120, 30, 20), policy=pol))
    assert list(rolling["rank"]) == list(disjoint["rank"]) == [3, 2, 1, 4]
    for f in ("a", "b"):
        assert disjoint.loc[f, "rank_lo"] == 2 and disjoint.loc[f, "rank_hi"] == 3
        assert rolling.loc[f, "rank_lo"] <= 2 and rolling.loc[f, "rank_hi"] >= 3
    width = rolling["rank_hi"] - rolling["rank_lo"]
    assert (width >= disjoint["rank_hi"] - disjoint["rank_lo"]).all()


def _overlap_mix(n_b: int, b_step: int, b_shift: float) -> pd.DataFrame:
    """a, c, d: 120 independent calls each, shifted 0, +2 and -2; b: `n_b` 360-day calls `b_step`
    days apart, scored like the others and shifted by `b_shift`."""
    wide = _rolling({"a": 0.0, "c": 2.0, "d": -2.0}, 120, 400, 365)
    return pd.concat([wide, _rolling({"b": b_shift}, n_b, b_step, 360)], ignore_index=True)


@pytest.mark.parametrize(("n_b", "b_shift"), [(60, 0.2), (60, 0.3), (120, 0.2)])
def test_supported_identical_overlap_blocks_keep_their_ess_uncertainty(n_b, b_shift):
    """b's monthly 360-day calls fall into n_b / 12 identical blocks: enough for an interval of its
    own, yet resampling them never moves b's mean. That mean is still only as certain as b's ESS
    (~5 or ~10, not n_b) says, so neither b nor its neighbour a gets a certain rank; with the same
    scores on independent calls both do. Far-off c and d stay certain either way."""
    from mi.scoring.leaderboard import _Structure

    pol = ScoringPolicy(n_bootstrap=1000)
    overlap = _overlap_mix(n_b, 30, b_shift)
    b = overlap[overlap["forecaster"] == "b"]
    blocks = _Structure.of(b).clusters()
    assert blocks.max() + 1 == n_b // 12 >= pol.min_bootstrap_clusters
    per_block = b.groupby(blocks)["rank_score"].agg(["size", "sum"])
    assert (per_block == per_block.iloc[0]).all().all()  # identical blocks
    lb = _all(leaderboard(overlap, policy=pol))
    indep = _all(leaderboard(_overlap_mix(n_b, 400, b_shift), policy=pol))
    assert lb.loc["b", "ess"] < 0.1 * n_b and indep.loc["b", "ess"] == pytest.approx(n_b)
    for t in (lb, indep):
        assert list(t["rank"]) == [3, 2, 1, 4]
        assert t.loc["c", "rank_lo"] == t.loc["c", "rank_hi"] == 1
        assert t.loc["d", "rank_lo"] == t.loc["d", "rank_hi"] == 4
    assert indep.loc["a", "rank_lo"] == indep.loc["a", "rank_hi"] == 3
    assert indep.loc["b", "rank_lo"] == indep.loc["b", "rank_hi"] == 2
    for f in ("a", "b"):
        assert lb.loc[f, "rank_lo"] == 2 and lb.loc[f, "rank_hi"] == 3


def test_support_threshold_only_withholds_a_cells_own_interval():
    """Whether b's identical overlap blocks are enough for an interval of its own (4 or 5 blocks,
    threshold 5 or 6) decides only that: a's rank is just as uncertain against b either way."""
    pol = ScoringPolicy(n_bootstrap=1000)
    five = _overlap_mix(60, 30, 0.2)
    shown = _all(leaderboard(five, policy=pol))
    withheld = _all(
        leaderboard(five, policy=ScoringPolicy(n_bootstrap=1000, min_bootstrap_clusters=6))
    )
    four = _all(leaderboard(_overlap_mix(48, 30, 0.2), policy=pol))
    assert shown.loc["b", "rank_lo"] == 2 and shown.loc["b", "rank_hi"] == 3
    assert withheld.loc["b", ["rank_lo", "rank_hi"]].isna().all()
    assert four.loc["b", ["rank_lo", "rank_hi"]].isna().all()
    cols = ["rank", "rank_lo", "rank_hi"]
    pd.testing.assert_frame_equal(shown.drop(index="b")[cols], withheld.drop(index="b")[cols])
    for t in (shown, withheld, four):
        assert t.loc["a", "rank_lo"] == 2 and t.loc["a", "rank_hi"] == 3


def test_constant_score_competitor_is_not_treated_as_certain():
    """b's six independent calls all score 0.1, so resampling never moves b; its mean is still
    uncertain (pooled within-cell noise), and so is a's rank against it."""
    wide = _rolling({"a": 0.0, "c": 2.0, "d": -2.0}, 120, 400, 365)
    flat = _rolling({"b": 0.0}, 6, 400, 365).assign(rank_score=0.1)
    lb = _all(leaderboard(pd.concat([wide, flat]), policy=ScoringPolicy(n_bootstrap=1000)))
    for f in ("a", "b"):
        assert lb.loc[f, "rank_lo"] == 2 and lb.loc[f, "rank_hi"] == 3


def test_no_score_variation_anywhere_gives_no_rank_interval():
    t = _trials({"a": [0.3] * 6, "b": [0.29] * 6, "c": [-0.7] * 6})
    lb = _all(leaderboard(t))
    assert list(lb["rank"]) == [1, 2, 3]
    assert lb["rank_lo"].isna().all() and lb["rank_hi"].isna().all()
    # One varying cell gives a noise estimate, which the constant cells share.
    t.loc[t.index[-1], "rank_score"] = -0.6
    lb = _all(leaderboard(t))
    assert list(lb["rank_lo"]) == [1, 1, 3] and list(lb["rank_hi"]) == [2, 2, 3]


def _record_replicates(monkeypatch) -> list[tuple[np.ndarray, np.ndarray]]:
    """Record the bootstrap's replicate cell means and shrunk scores, (k, B) each."""
    module = importlib.import_module("mi.scoring.leaderboard")  # not the `leaderboard` function
    shrink, seen = module._shrink, []

    def spy(m, ss, denom, sw, ess):
        out = shrink(m, ss, denom, sw, ess)
        if m.shape[1] > 1:  # the replicates, not the point estimate
            seen.append((m.copy(), out.copy()))
        return out

    monkeypatch.setattr(module, "_shrink", spy)
    return seen


@pytest.mark.parametrize(
    ("n", "step", "horizon", "ess"),
    [(60, 30, 360, 5.354487), (6, 400, 365, 6.0)],
    ids=["overlapping", "independent"],
)
def test_shrinkage_ties_leave_the_rank_order_open(n, step, horizon, ess, monkeypatch):
    """a leads b by 0.4, but each is worth only ~5-6 independent calls: 60 monthly 360-day calls
    in five identical blocks, or six independent calls. About one replicate in ten draws b's mean
    above a's, and in over a third the between-cell variance estimate is zero, so shrinkage ties a
    and b at the mean. That tie leaves their order open; counted as both being first, it made a's
    interval [1, 1]. a's interval must reach rank 2, while the point ranks stay 1 and 2."""
    from mi.scoring.leaderboard import _Structure

    pol = ScoringPolicy()
    t = _rolling({"a": 0.2, "b": -0.2}, n, step, horizon)
    for _, g in t.groupby("forecaster"):  # enough blocks for intervals of their own
        assert _Structure.of(g).clusters().max() + 1 >= pol.min_bootstrap_clusters
    seen = _record_replicates(monkeypatch)
    lb = _all(leaderboard(t, policy=pol))
    ((means, shrunk),) = seen
    reversed_draws = means[0] < means[1]
    assert reversed_draws.mean() > 0.05
    assert (np.ptp(shrunk, axis=0) == 0).mean() > 0.3
    # Shrinkage leaves every reversed draw with a second or tied with b, never strictly first.
    assert (shrunk[1, reversed_draws] >= shrunk[0, reversed_draws]).all()
    assert list(lb["ess"]) == pytest.approx([ess, ess])
    assert list(lb["rank"]) == [1, 2]
    assert lb.loc["a", "rank_lo"] == 1 and lb.loc["a", "rank_hi"] == 2
    assert lb.loc["b", "rank_lo"] == 1 and lb.loc["b", "rank_hi"] == 2
    # Far apart, the same calls never swap or tie, and both ranks stay certain.
    apart = _all(leaderboard(_rolling({"a": 1.0, "b": -1.0}, n, step, horizon), policy=pol))
    assert list(apart["rank"]) == list(apart["rank_lo"]) == list(apart["rank_hi"]) == [1, 2]


def test_rank_intervals_are_pinned_to_the_policy_version():
    """Rank intervals that change for the same trials need a new policy_version, like a changed
    default (test_policy.py): update the version together with these values. Under 1.1.0 the
    first board gave a [3, 3] and b [2, 2] (b's overlapping calls floored at independent-call
    variance) and the second a [1, 1] (shrinkage ties counted as first)."""
    assert V == "p3-scoring/1.2.2"
    cols = ["rank", "rank_lo", "rank_hi"]
    mix = _all(leaderboard(_overlap_mix(60, 30, 0.2)))[cols]
    tied = _all(leaderboard(_rolling({"a": 0.2, "b": -0.2}, 60, 30, 360)))[cols]
    assert mix.to_numpy().tolist() == [[3, 2, 3], [2, 2, 3], [1, 1, 1], [4, 4, 4]]
    assert tied.to_numpy().tolist() == [[1, 1, 2], [2, 1, 2]]


def test_empty_forecast_list_flows_through_ranking_and_calibration():
    trials = score_direction_forecasts([], {})
    lb = leaderboard(trials)
    assert lb.empty
    assert list(lb.columns) == list(leaderboard(_trials({"a": [0.1, 0.2]})).columns)
    cal = calibration_table(trials, by=["institution", "forecaster"])
    assert cal.empty
    assert list(cal.columns) == ["institution", "forecaster", *RELIABILITY_COLUMNS]
