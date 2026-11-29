import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from mi.scoring.direction import direction_score
from mi.scoring.forecasts import (
    CONDITION_MET,
    CONDITION_PENDING,
    CONDITION_UNMET,
    PENDING_CONDITION,
    PENDING_HORIZON,
    SCORED,
    UNCONDITIONAL,
    VOID_CONDITION_UNMET,
    DirectionForecast,
    condition_status,
    score_direction_forecasts,
    soft_columns,
    soft_direction_scores,
    trial_schema,
)
from mi.scoring.policy import ScoringPolicy
from mi.scoring.timestamps import to_utc

T = pd.Timestamp


@pytest.fixture
def spx(random_walk):
    return random_walk(252 * 6, mu=0.0003, sigma=0.01, seed=8, start="2015-01-01")


def test_condition_status_matrix():
    d = T("2021-06-30")
    assert condition_status(None, None, T("2021-01-01")) == UNCONDITIONAL
    assert condition_status(d, T("2021-03-01"), T("2021-12-31")) == CONDITION_MET
    assert condition_status(d, T("2021-08-01"), T("2021-12-31")) == CONDITION_UNMET
    assert condition_status(d, None, T("2021-12-31")) == CONDITION_UNMET
    assert condition_status(d, None, T("2021-05-01")) == CONDITION_PENDING
    # A met_at later than as_of is not yet known: no look-ahead.
    assert condition_status(d, T("2021-05-15"), T("2021-05-01")) == CONDITION_PENDING
    with pytest.raises(ValueError):
        condition_status(None, T("2021-03-01"), T("2021-12-31"))


def _fc(key, **kw):
    base = {"forecaster": "a", "target": "spx", "made_at": T("2018-01-02"), "direction": 1}
    base.update(kw)
    return DirectionForecast(forecast_key=key, **base)


def test_conditional_scored_only_if_condition_met_by_deadline(spx):
    deadline = T("2018-03-01")
    fcs = [
        _fc("met", horizon=63, condition_deadline=deadline, condition_met_at=T("2018-02-01")),
        _fc("late", horizon=63, condition_deadline=deadline, condition_met_at=T("2018-04-01")),
        _fc("never", horizon=63, condition_deadline=deadline),
        _fc("plain", horizon=63),
    ]
    out = score_direction_forecasts(fcs, {"spx": spx}).set_index("forecast_key")
    assert out.loc["met", "status"] == SCORED
    assert out.loc["met", "rank_score"] == pytest.approx(out.loc["plain", "rank_score"])
    for key in ("late", "never"):
        assert out.loc[key, "status"] == VOID_CONDITION_UNMET
        assert math.isnan(out.loc[key, "rank_score"])
        assert math.isnan(out.loc[key, "hit"])


def test_conditional_pending_while_deadline_open(spx):
    fc = _fc("p", horizon=21, condition_deadline=T("2030-01-01"))
    out = score_direction_forecasts([fc], {"spx": spx}, as_of=T("2019-01-02"))
    assert out.loc[0, "status"] == PENDING_CONDITION
    assert math.isnan(out.loc[0, "rank_score"])


def test_horizonless_view_soft_scored_at_3_6_12m_in_separate_columns(spx):
    made_at = T("2017-03-01")
    soft = soft_direction_scores(spx, made_at, +1)
    for m in (3, 6, 12):
        expected = direction_score(spx, made_at, pd.DateOffset(months=m), +1)
        assert soft[f"soft_{m}m_hit"] == expected.hit
        assert soft[f"soft_{m}m_base_rate"] == pytest.approx(expected.base_rate)
        assert soft[f"soft_{m}m_skill"] == pytest.approx(expected.skill)
    assert soft["soft_skill"] == pytest.approx(
        np.mean([soft["soft_3m_skill"], soft["soft_6m_skill"], soft["soft_12m_skill"]])
    )
    assert soft["soft_weight"] == ScoringPolicy().horizonless_weight

    out = score_direction_forecasts(
        [_fc("hl", made_at=made_at), _fc("h", made_at=made_at, horizon=63)], {"spx": spx}
    ).set_index("forecast_key")
    assert set(soft_columns()) <= set(out.columns)
    hl, h = out.loc["hl"], out.loc["h"]
    assert hl["is_horizonless"]
    assert hl["status"] == SCORED
    assert math.isnan(hl["skill"])  # primary columns stay empty for horizonless views
    assert hl["rank_score"] == pytest.approx(soft["soft_skill"])
    assert hl["soft_weight"] == ScoringPolicy().horizonless_weight
    assert hl["weight"] == h["weight"] == 1.0  # leaderboard applies the horizonless weight
    assert math.isnan(h["soft_skill"])
    assert hl["resolve_at"] == made_at + pd.DateOffset(months=12)


def test_horizonless_weight_and_horizons_configurable(spx):
    pol = ScoringPolicy(horizonless_weight=0.1, soft_horizons_months=(1, 24))
    out = score_direction_forecasts([_fc("hl", made_at=T("2016-01-04"))], {"spx": spx}, policy=pol)
    assert out.loc[0, "soft_weight"] == 0.1
    assert {"soft_1m_skill", "soft_24m_skill"} <= set(out.columns)
    assert "soft_3m_skill" not in out.columns


def test_horizonless_partially_resolved_uses_resolved_soft_horizons(spx):
    as_of = T("2018-06-01")
    out = score_direction_forecasts([_fc("hl", made_at=T("2018-01-02"))], {"spx": spx}, as_of=as_of)
    row = out.loc[0]
    assert row["status"] == SCORED
    assert row["soft_n_resolved"] == 1
    assert math.isnan(row["soft_6m_skill"])
    assert row["rank_score"] == pytest.approx(row["soft_3m_skill"])


def test_as_of_truncates_series_and_marks_pending(spx):
    fc = _fc("x", made_at=T("2019-01-02"), horizon=252)
    out = score_direction_forecasts([fc], {"spx": spx}, as_of=T("2019-06-01"))
    assert out.loc[0, "status"] == PENDING_HORIZON
    assert math.isnan(out.loc[0, "rank_score"])


def test_rows_carry_policy_version_early_and_probability_outcome(spx):
    pol = ScoringPolicy(policy_version="fc/3")
    fc = _fc("p", horizon=21, probability=0.8)
    out = score_direction_forecasts([fc], {"spx": spx}, policy=pol)
    row = out.loc[0]
    assert row["policy_version"] == "fc/3"
    assert {"early_2x", "early_3x", "label"} <= set(out.columns)
    assert row["outcome"] == row["hit"]
    assert row["probability"] == 0.8


@pytest.mark.parametrize("horizon", [1, None])
def test_as_of_truncates_explicit_history(series, horizon):
    s = series([100.0, 110.0, 100.0, 90.0, 80.0, 70.0] * 10)
    as_of = s.index[30]
    fc = _fc("x", made_at=s.index[0], horizon=horizon)
    pol = ScoringPolicy(soft_horizons_months=(1,))
    full = score_direction_forecasts([fc], {"spx": s}, history={"spx": s}, as_of=as_of, policy=pol)
    cut = score_direction_forecasts(
        [fc], {"spx": s}, history={"spx": s[:as_of]}, as_of=as_of, policy=pol
    )
    assert full.loc[0, "status"] == SCORED
    assert full.loc[0, "rank_score"] == cut.loc[0, "rank_score"]


def test_no_forecasts_still_returns_the_trial_schema(spx):
    empty = score_direction_forecasts([], {})
    assert empty.empty
    fcs = [
        _fc("h", horizon=21, probability=0.6, institution="gs"),
        _fc("hl"),
        _fc("p", horizon=10**6),
        _fc("v", horizon=21, condition_deadline=T("2018-03-01")),
    ]
    full = score_direction_forecasts(fcs, {"spx": spx})
    assert list(empty.columns) == list(full.columns) == list(trial_schema())
    for col in empty.columns:
        if pd.api.types.is_datetime64_any_dtype(full[col]):  # unit follows the input timestamps
            assert pd.api.types.is_datetime64_any_dtype(empty[col])
        else:
            assert empty[col].dtype == full[col].dtype, col
    policy = ScoringPolicy(early_multiples=(4,), soft_horizons_months=(1,))
    assert list(score_direction_forecasts([], {}, policy=policy).columns) == list(
        score_direction_forecasts(fcs, {"spx": spx}, policy=policy).columns
    )


@pytest.mark.parametrize("horizon", [1, pd.Timedelta(days=1), None])
@pytest.mark.parametrize("zone", ["", " +0100", " -0200"])
@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("13/01/2020", "02/01/2020", "2020-01-02"),
        ("13 / 01 2020", "10:00 02/01-2020", "2020-01-02 10:00"),
        ("10:00 13/01-2020", "02 / 01  2020", "2020-01-02"),
        ("01/13/2020", "10:00 02 / 01-2020", "2020-02-01 10:00"),
    ],
)
def test_forecast_batch_preserves_shared_date_order(first, second, expected, zone, horizon):
    s = pd.Series(np.exp(np.arange(800) / 1000), index=pd.date_range("2019-01-01", periods=800))
    # Offset-only text without a clock is not a supported date form.
    if zone:
        first += " 10:00" if not first.startswith("10:") else ""
        second += " 10:00" if not second.startswith("10:") else ""
        expected += " 10:00" if "10:00" not in expected else ""
        s = s.tz_localize("UTC")
    texts = [first + zone, second + zone]
    fcs = [_fc(str(i), made_at=text, horizon=horizon) for i, text in enumerate(texts)]
    # Construction validates text but must retain it so the batch can establish date order.
    assert [f.made_at for f in fcs] == texts
    actual = score_direction_forecasts(iter(fcs), {"spx": s})
    times = to_utc(pd.Series(texts))
    if not zone:
        times = times.dt.tz_localize(None)
    else:
        times = times.dt.tz_convert(pd.Timestamp(expected + zone).tz)
    typed = [replace(f, made_at=at) for f, at in zip(fcs, times, strict=True)]
    pd.testing.assert_frame_equal(actual, score_direction_forecasts(typed, {"spx": s}))
    assert actual.loc[1, "made_at"] == pd.Timestamp(expected + zone)


def test_forecast_conditions_use_whole_column_date_order():
    s = pd.Series(np.arange(100) + 100.0, index=pd.date_range("2020-01-01", periods=100))
    fcs = [
        _fc(
            "anchor",
            made_at="2020-01-01",
            horizon=1,
            condition_deadline="13/01/2020",
            condition_met_at="13/01/2020",
        ),
        _fc(
            "late",
            made_at="2020-01-01",
            horizon=1,
            condition_deadline="02 / 01-2020",
            condition_met_at="03/01/2020",
        ),
    ]
    actual = score_direction_forecasts(fcs, {"spx": s}, as_of="2020-01-15")
    assert actual["status"].tolist() == [SCORED, VOID_CONDITION_UNMET]
    assert actual["condition"].tolist() == [CONDITION_MET, CONDITION_UNMET]


@pytest.mark.parametrize("field", ["made_at", "condition_deadline", "condition_met_at"])
def test_forecast_columns_reject_conflicting_numeric_date_orders(field):
    fcs = [_fc(str(i), **{field: text}) for i, text in enumerate(["01/02/2020", "13/01/2020"])]
    with pytest.raises(ValueError, match=rf"^{field} .*cannot read"):
        score_direction_forecasts(fcs, {})
