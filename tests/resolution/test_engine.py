from __future__ import annotations

import json
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from mi.db.models import ForecastType, MacroVintage, Price, Resolution, Score, SeriesBinding, Target
from mi.resolution import resolve
from mi.scoring import DEFAULT_POLICY, direction_score, value_score
from tests.resolution.conftest import forecast, level_conversion, prices, quote, target

pytestmark = pytest.mark.db
T = lambda value: pd.Timestamp(value, tz="UTC")  # noqa: E731


def rows(db, f):
    with Session(db) as s:
        return s.scalars(
            select(Resolution)
            .where(Resolution.forecast_id == f.id)
            .order_by(Resolution.created_at, Resolution.id)
        ).all()


def scores(db, f):
    with Session(db) as s:
        return s.scalars(select(Score).where(Score.forecast_id == f.id)).all()


def test_oil_2020_uses_total_returns_and_ex_ante_history_not_negative_spot(db):
    t = target(db)
    f = forecast(db, t, direction=-1)
    series = prices(db, t, anchors={"2020-01-01": 100, "2020-04-01": 30})
    with Session(db) as s, s.begin():
        s.add(
            Price(
                vendor="fixture",
                symbol=t.id,
                field="close",
                value=-37,
                as_of=T("2020-04-01"),
                known_at=T("2020-04-01"),
            )
        )
    result = resolve(db, as_of="2020-04-02")
    assert (result.attempted, result.resolved) == (1, 1)
    r = rows(db, f)[0]
    assert r.outcome == "right" and r.outcome_value == 30
    expected = direction_score(
        series[: T("2020-04-02")],
        T("2020-01-01"),
        pd.Timedelta(days=91),
        -1,
        history=series[: T("2020-01-01")],
    )
    metrics = {s.metric: s for s in scores(db, f)}
    assert metrics["direction"].value == expected.skill
    assert metrics["rank"].value == expected.skill
    value = value_score(series[: T("2020-04-02")], T("2020-01-01"), pd.Timedelta(days=91), -1)
    assert metrics["value"].value == value.z
    assert metrics["value"].details["mae"] == value.mae
    snap = r.input_snapshot
    assert snap["binding"]["series_id"]
    assert snap["series"]["calc"] == "total_return"
    assert {"as_of", "known_at", "vintage", "value"} <= snap["series"]["observations"][0].keys()
    assert (
        max(p["known_at"] for p in snap["history"]["observations"]) <= T("2020-01-01").isoformat()
    )
    assert all(s.policy_version == DEFAULT_POLICY.policy_version for s in metrics.values())
    json.dumps(snap, allow_nan=False)


def test_currie_2022_checks_2x_3x_later_without_changing_primary_skill(db):
    from mi.db.models import Institution, Person
    from mi.resolution.pages import forecaster_page

    t = target(db)
    with Session(db) as s, s.begin():
        person, house = Person(name="Jeff Currie"), Institution(name="Goldman Sachs")
        s.add_all([person, house])
        s.flush()
        person_id, house_id = person.id, house.id
    f = forecast(
        db, t, made="2022-06-01", end="2022-12-01", person_id=person_id, institution_id=house_id
    )
    prices(
        db,
        t,
        end="2024-01-02",
        anchors={"2022-06-01": 100, "2022-12-01": 80, "2023-06-02": 90, "2023-12-02": 120},
    )
    assert resolve(db, as_of="2022-12-02").attempted == 1
    primary = rows(db, f)[0]
    assert primary.outcome == "wrong"
    primary_snapshot = primary.input_snapshot
    rank = next(s.value for s in scores(db, f) if s.metric == "rank")
    assert resolve(db, as_of="2023-06-03").attempted == 1
    assert resolve(db, as_of="2023-12-03").attempted == 1
    resolutions = {r.horizon_mult: r for r in rows(db, f)}
    assert {k: r.outcome for k, r in resolutions.items()} == {1: "wrong", 2: "wrong", 3: "right"}
    assert resolutions[1].input_snapshot == primary_snapshot
    ranked = [s for s in scores(db, f) if s.metric == "rank"]
    assert len(ranked) == 1 and ranked[0].value == rank
    assert all(
        s.details["rank_eligible"] is False for s in scores(db, f) if s.metric == "diagnostic_hit"
    )
    assert resolve(db, as_of="2024-01-01").attempted == 0
    page = forecaster_page(db, str(person_id), as_of="2024-01-01")
    assert page["calls"][0]["label"] == "early"
    assert page["calls"][0]["status"] == "wrong"
    assert all(r["n"] == 1 for r in page["record"])


def test_permabull_has_perfect_hit_rate_and_zero_direction_skill(db):
    t = target(db, kind="index")
    f = forecast(db, t)
    prices(db, t, rising=True)
    resolve(db, as_of="2020-04-02")
    d = next(s for s in scores(db, f) if s.metric == "direction")
    assert d.details["hit"] == d.details["base_rate"] == 1
    assert d.value == 0


def test_due_explicit_and_soft_calendar_horizons_ignore_inferred_end(db):
    t = target(db)
    f = forecast(db, t, made="2020-01-31", end=None, horizon_end=T("2020-02-01"))
    prices(db, t)
    assert resolve(db, as_of="2020-04-29").attempted == 0
    assert resolve(db, as_of="2020-04-30").attempted == 1
    assert [r.soft_horizon_months for r in rows(db, f)] == [3]
    assert resolve(db, as_of="2020-07-31").attempted == 1
    assert resolve(db, as_of="2021-01-31").attempted == 1
    assert {r.soft_horizon_months for r in rows(db, f)} == {3, 6, 12}
    assert all(r.horizon_mult is None for r in rows(db, f))
    assert all(r.input_snapshot["policy"]["horizonless_weight"] == 0.25 for r in rows(db, f))


def test_dated_binding_is_frozen_at_call_date_with_sign_and_quote_direction(db):
    t = target(db, kind="yield")
    f = forecast(db, t)
    prices(db, t, anchors={"2020-01-01": 100, "2020-04-01": 120})
    with Session(db) as s, s.begin():
        old = s.scalar(select(SeriesBinding).where(SeriesBinding.target_id == t.id))
        old.valid_from = date(2020, 1, 1)
        old.valid_to = date(2020, 1, 1)
        old.quote_direction = "inverse"  # yield sign -1 times quote -1 = +1
        old_id = str(old.id)
        s.add(
            SeriesBinding(
                target_id=t.id,
                vendor="wrong",
                symbol="new",
                calc="total_return",
                valid_from=date(2020, 1, 2),
                priority=100,
            )
        )
    resolve(db, as_of="2020-04-02")
    r = rows(db, f)[0]
    assert r.outcome == "right" and r.input_snapshot["binding"]["series_id"] == old_id


@pytest.mark.parametrize(
    "problem", ["no_binding", "no_prices", "delisted", "nonpositive", "unmapped"]
)
def test_unresolvable_calls_remain_counted_with_reason_and_snapshot(db, problem):
    t = target(db)
    f = forecast(db, t)
    with Session(db) as s, s.begin():
        if problem == "no_binding":
            s.delete(s.scalar(select(SeriesBinding).where(SeriesBinding.target_id == t.id)))
        if problem == "unmapped":
            from mi.db.models import Forecast

            row = s.get(Forecast, f.id)
            row.target_id, row.unresolved_target_text = None, "Unmapped delisted share"
    if problem == "delisted":
        prices(db, t, end="2020-02-01")
    if problem == "nonpositive":
        prices(db, t, anchors={"2020-03-01": 0})
    result = resolve(db, as_of="2020-04-02")
    assert result.unresolvable == 1
    r = rows(db, f)[0]
    assert r.outcome == "unresolvable" and r.input_snapshot["reason"]
    assert scores(db, f) == []


def test_missing_data_retry_preserves_failed_attempt_and_freezes_success(db):
    t = target(db)
    f = forecast(db, t)
    assert resolve(db, as_of="2020-04-02").unresolvable == 1
    assert resolve(db, as_of="2020-04-02").attempted == 0
    prices(db, t)
    assert resolve(db, as_of="2020-04-03").resolved == 1
    before = rows(db, f)[1].input_snapshot
    with Session(db) as s, s.begin():
        s.add(
            Price(
                vendor="fixture",
                symbol=t.id,
                field="total_return",
                value=999,
                as_of=T("2020-04-01"),
                known_at=T("2020-04-04"),
            )
        )
    assert resolve(db, as_of="2020-04-05").attempted == 0
    assert rows(db, f)[1].input_snapshot == before
    assert len(rows(db, f)) == 2


def test_future_prices_revisions_and_market_quotes_cannot_leak(db):
    t = target(db)
    f = forecast(db, t)
    prices(db, t, anchors={"2020-01-01": 100, "2020-04-01": 90})
    quote(db, t, value=110, made="2020-01-02")  # learned after forecast
    with Session(db) as s, s.begin():
        s.add(
            Price(
                vendor="fixture",
                symbol=t.id,
                field="total_return",
                value=200,
                as_of=T("2020-04-01"),
                known_at=T("2020-04-10"),
            )
        )
        # A future observation even if its known_at has a malformed early timestamp.
        s.add(
            Price(
                vendor="fixture",
                symbol=t.id,
                field="total_return",
                value=1e9,
                as_of=T("2025-01-01"),
                known_at=T("2019-01-01"),
            )
        )
    resolve(db, as_of="2020-04-02")
    r = rows(db, f)[0]
    assert r.outcome == "wrong" and r.outcome_value == 90
    assert r.input_snapshot["market_paths"] == []
    assert all(p["value"] != 1e9 for p in r.input_snapshot["series"]["observations"])


@pytest.mark.parametrize("kind", ["forward", "ois", "breakeven"])
def test_market_as_forecaster_persists_quotes_and_library_scores(db, kind):
    t = target(db)
    f = forecast(db, t, direction=-1)
    series = prices(db, t, anchors={"2020-01-01": 100, "2020-04-01": 120})
    quote(db, t, kind=kind, value=110)
    resolve(db, as_of="2020-04-02")
    metrics = {s.metric: s for s in scores(db, f)}
    market = metrics[f"market:{kind}"]
    expected = direction_score(
        series[: T("2020-04-02")],
        T("2020-01-01"),
        pd.Timedelta(days=91),
        1,
        history=series[: T("2020-01-01")],
    )
    assert market.value == expected.skill and market.details["hit"] == 1
    assert market.details["reference"]["known_at"] == T("2019-12-31").isoformat()
    assert metrics[f"information:{kind}"].value == 0  # bearish call lost versus market path
    assert metrics["value"].details["benchmark_return"] == pytest.approx(
        0.1 if kind == "forward" else 0
    )


def add_macro(db, t, period, values):
    with Session(db) as s, s.begin():
        s.add_all(
            [
                MacroVintage(
                    vendor="fixture",
                    series=t.id,
                    period=date.fromisoformat(period),
                    vintage_date=date.fromisoformat(at[:10]),
                    known_at=T(at),
                    value=value,
                )
                for at, value in values
            ]
        )


def test_macro_first_print_not_revision_and_market_ois_error(db):
    t = target(db, kind="macro", unit="percent")
    f = forecast(db, t, forecast_type=ForecastType.LEVEL, direction=None, value_level=2)
    add_macro(db, t, "2020-04-01", [("2020-04-15", 1), ("2020-05-15", 2)])
    quote(db, t, kind="ois", value=1.5)
    assert resolve(db, as_of="2020-04-02").unresolvable == 1
    assert resolve(db, as_of="2020-05-20").resolved == 1
    r = rows(db, f)[-1]
    assert r.outcome_value == 1
    assert r.input_snapshot["first_print_at"] == T("2020-04-15").isoformat()
    assert r.input_snapshot["series"]["observations"][0]["vintage"] == "2020-04-15"
    metrics = {s.metric: s for s in scores(db, f)}
    assert metrics["macro_error"].value == 1
    assert metrics["market:ois"].value == -0.5
    assert metrics["information:ois"].value == -0.5


def test_missing_first_macro_print_never_falls_through_to_revision(db):
    t = target(db, kind="macro")
    f = forecast(db, t, forecast_type=ForecastType.LEVEL, direction=None, value_level=2)
    add_macro(db, t, "2020-04-01", [("2020-04-15", None), ("2020-05-15", 2)])
    result = resolve(db, as_of="2020-05-20")
    assert result.unresolvable == 1
    assert "first print" in rows(db, f)[0].input_snapshot["reason"]


def test_macro_yoy_uses_both_first_prints_and_preserves_inputs(db):
    t = target(db, kind="macro", unit="percent year over year")
    f = forecast(db, t, forecast_type=ForecastType.LEVEL, direction=None, value_level=5)
    with Session(db) as s, s.begin():
        s.scalar(select(SeriesBinding).where(SeriesBinding.target_id == t.id)).calc = "yoy"
    add_macro(db, t, "2019-04-01", [("2019-04-15", 100), ("2020-05-15", 110)])
    add_macro(db, t, "2020-04-01", [("2020-04-15", 105), ("2020-05-15", 120)])
    resolve(db, as_of="2020-05-20")
    r = rows(db, f)[0]
    assert r.outcome_value == pytest.approx(5)
    assert next(s.value for s in scores(db, f) if s.metric == "macro_error") == pytest.approx(0)
    assert len(r.input_snapshot["series"]["observations"]) == 4


@pytest.mark.parametrize(
    ("meta", "deadline", "expected"),
    [
        ({}, "2020-05-01", "pending_condition"),
        ({}, "2020-03-01", "void_condition_unmet"),
        (
            {"condition_met_at": None, "condition_known_at": None},
            "2020-03-01",
            "void_condition_unmet",
        ),
        ({"condition_met_at": "2020-02-01"}, "2020-03-01", "right"),
        (
            {"condition_met_at": "2020-02-01", "condition_known_at": None},
            "2020-03-01",
            "right",
        ),
        (
            {
                "condition_met_at": "2020-02-01T01:00:00+01:00",
                "condition_known_at": "2020-04-02T01:00:00+01:00",
            },
            "2020-03-01",
            "right",
        ),
        (
            {"condition_met_at": "2020-02-01", "condition_known_at": "2020-05-01"},
            "2020-05-01",
            "pending_condition",
        ),
        ({}, None, "pending_condition"),
    ],
)
def test_conditions_require_dated_evidence_without_guessing_text(db, meta, deadline, expected):
    t = target(db)
    f = forecast(
        db,
        t,
        condition_text="if cuts occur",
        meta=meta,
        condition_deadline=None if deadline is None else T(deadline),
    )
    prices(db, t, rising=True)
    resolve(db, as_of="2020-04-02")
    assert rows(db, f)[0].outcome == expected
    assert bool(scores(db, f)) is (expected == "right")


@pytest.mark.parametrize("field", ["condition_met_at", "condition_known_at"])
@pytest.mark.parametrize(
    "evidence",
    [
        True,
        False,
        [],
        ["2020-02-01"],
        {},
        {"at": "2020-02-01"},
        0,
        1.2,
        "",
        "NaT",
        "nan",
        "bad",
        "2020-02-30",
    ],
)
def test_malformed_condition_metadata_preserves_valid_calls_before_and_after(db, field, evidence):
    t = target(db)
    prices(db, t, rising=True)
    before = forecast(db, t)
    meta = {"condition_met_at": "2020-02-01", "condition_known_at": "2020-02-02"}
    meta[field] = evidence
    bad = forecast(
        db, t, condition_text="if cuts occur", condition_deadline=T("2020-03-01"), meta=meta
    )
    after = forecast(db, t)
    assert before.id < bad.id < after.id  # resolve processes calls in this order

    result = resolve(db, as_of="2020-04-02")

    assert (result.attempted, result.resolved, result.unresolvable) == (3, 2, 1)
    failed = rows(db, bad)
    assert len(failed) == 1
    assert failed[0].outcome == "unresolvable"
    assert "invalid condition evidence" in failed[0].input_snapshot["reason"]
    assert field in failed[0].input_snapshot["reason"]
    assert failed[0].input_snapshot["forecast"]["meta"] == meta
    assert scores(db, bad) == []
    for good in (before, after):
        assert len(rows(db, good)) == 1
        assert rows(db, good)[0].outcome == "right"
        assert next(s.value for s in scores(db, good) if s.metric == "rank") == 0
    assert resolve(db, as_of="2020-04-02").attempted == 0


@pytest.mark.parametrize("field", ["condition_met_at", "condition_known_at"])
@pytest.mark.parametrize("deadline", [None, "2020-03-01"])
def test_malformed_condition_evidence_is_validated_before_pending_checks(db, field, deadline):
    t = target(db)
    meta = {"condition_met_at": "2020-02-01", "condition_known_at": "2020-05-01"}
    meta[field] = True
    f = forecast(
        db,
        t,
        condition_text="if cuts occur",
        condition_deadline=None if deadline is None else T(deadline),
        meta=meta,
    )
    assert resolve(db, as_of="2020-04-02").unresolvable == 1
    assert field in rows(db, f)[0].input_snapshot["reason"]
    assert scores(db, f) == []


def test_policy_rescoring_is_versioned_and_parameter_changes_require_new_version(db):
    t = target(db)
    f = forecast(db, t)
    prices(db, t)
    resolve(db, as_of="2020-04-02")
    with pytest.raises(ValueError, match="policy_version"):
        resolve(db, as_of="2020-04-03", policy=replace(DEFAULT_POLICY, vol_window=30))
    policy = replace(DEFAULT_POLICY, policy_version="resolution/test-v2", vol_window=30)
    assert resolve(db, as_of="2020-04-03", policy=policy).resolved == 1
    assert {r.policy_version for r in rows(db, f)} == {
        DEFAULT_POLICY.policy_version,
        policy.policy_version,
    }
    with Session(db) as s:
        assert (
            s.scalar(
                select(func.count())
                .select_from(Score)
                .where(Score.forecast_id == f.id, Score.metric == "rank")
            )
            == 2
        )


def test_probability_and_relative_forecasts_use_calibration_and_sector_library(db):
    t, sector = target(db), target(db)
    prices(db, t, anchors={"2020-01-01": 100, "2020-04-01": 130})
    prices(db, sector, anchors={"2020-01-01": 100, "2020-04-01": 110}, seed=9)
    p = forecast(db, t, forecast_type=ForecastType.PROBABILITY, probability=0.8)
    relative = forecast(db, t, forecast_type=ForecastType.RELATIVE, relative_target_id=sector.id)
    resolve(db, as_of="2020-04-02")
    assert next(s.value for s in scores(db, p) if s.metric == "brier") == pytest.approx(0.04)
    rating = next(s for s in scores(db, relative) if s.metric == "rating")
    assert rating.details["relative_return"] == pytest.approx(0.2)
    assert "relative" in rows(db, relative)[0].input_snapshot


@pytest.mark.parametrize("kind", [ForecastType.LEVEL, ForecastType.RANGE])
def test_numeric_price_targets_persist_terminal_and_touch_metrics(db, kind):
    t = target(db)
    level_conversion(db, t)
    f = forecast(
        db,
        t,
        forecast_type=kind,
        direction=None,
        value_level=120,
        value_low=115,
        value_high=125,
        value_unit="index",
    )
    prices(db, t, anchors={"2020-01-01": 100, "2020-04-01": 120})
    resolve(db, as_of="2020-04-02")
    score = next(s for s in scores(db, f) if s.metric == "price_target")
    assert score.details["terminal_error_z"] == 0
    assert score.details["touched"] is True
    assert 0 <= score.details["touch_probability"] <= 1
    if kind == ForecastType.RANGE:
        assert next(s.value for s in scores(db, f) if s.metric == "range_coverage") == 1


def test_macro_direction_negative_rates_uses_first_print_signs_and_ex_ante_base_rate(db):
    t = target(db, kind="macro", unit="percent")
    f = forecast(db, t, direction=-1)
    for month, value in [
        ("2019-01-01", -1),
        ("2019-04-01", -2),
        ("2019-07-01", -1),
        ("2019-10-01", -2),
    ]:
        add_macro(db, t, month, [(str(pd.Timestamp(month) + pd.Timedelta(days=14))[:10], value)])
    add_macro(db, t, "2020-04-01", [("2020-04-15", -3), ("2020-05-15", -1)])
    quote(db, t, kind="ois", value=-2.5)
    resolve(db, as_of="2020-05-20")
    r = rows(db, f)[0]
    assert r.outcome == "right" and r.outcome_value == -3
    d = next(s for s in scores(db, f) if s.metric == "direction")
    assert d.details["hit"] == 1 and 0 <= d.details["base_rate"] <= 1
    assert next(s.value for s in scores(db, f) if s.metric == "market:ois") == d.value
    assert all(
        p["known_at"] <= T("2020-01-01").isoformat()
        for p in r.input_snapshot["direction_history"]["observations"]
    )


def test_zero_length_horizon_is_counted_as_unresolvable_without_aborting_job(db):
    t = target(db)
    f = forecast(db, t, end="2020-01-01")
    assert resolve(db, as_of="2020-01-01").unresolvable == 3
    assert all("horizon must be after" in r.input_snapshot["reason"] for r in rows(db, f))


def test_retrospective_calls_do_not_enter_scores(db):
    t = target(db)
    f = forecast(db, t, retrospective=True)
    prices(db, t)
    assert resolve(db, as_of="2020-04-02").void == 1
    assert rows(db, f)[0].outcome == "excluded_retrospective"
    assert scores(db, f) == []


@pytest.mark.parametrize("kind", ["macro", "rate", "yield"])
def test_macro_relative_calls_compare_first_print_spread_changes(db, kind):
    t, other = target(db, kind=kind, unit="percent"), target(db, kind=kind, unit="percent")
    with Session(db) as s, s.begin():
        for binding in s.scalars(
            select(SeriesBinding).where(SeriesBinding.target_id.in_([t.id, other.id]))
        ):
            binding.calc = "first_print"
    f = forecast(db, t, forecast_type=ForecastType.RELATIVE, relative_target_id=other.id)
    for month, value in [
        ("2019-01-01", -1),
        ("2019-04-01", -2),
        ("2019-07-01", -1),
        ("2019-10-01", -2),
    ]:
        at = str(pd.Timestamp(month) + pd.Timedelta(days=14))[:10]
        add_macro(db, t, month, [(at, value)])
        add_macro(db, other, month, [(at, 1)])
    add_macro(db, t, "2020-04-01", [("2020-04-15", 2), ("2020-05-15", -4)])
    add_macro(db, other, "2020-04-01", [("2020-04-16", 1), ("2020-05-16", 4)])
    resolve(db, as_of="2020-05-20")
    r = rows(db, f)[0]
    assert r.outcome == "right" and r.outcome_value == 1
    assert r.input_snapshot["leg_actuals"] == [2, 1]
    assert "relative" in r.input_snapshot
    assert next(s for s in scores(db, f) if s.metric == "direction").details["hit"] == 1


def test_concurrent_resolution_jobs_persist_one_success_per_horizon(scratch_dsn):
    from concurrent.futures import ThreadPoolExecutor

    from mi.db import migrate
    from mi.db.engine import make_engine

    # Workers need committed rows on separate connections. Isolate their database
    # so teardown can remove it without mutating append-only prices.
    migrate.upgrade(scratch_dsn)
    engine = make_engine(scratch_dsn)
    try:
        t = target(engine)
        f = forecast(engine, t)
        prices(engine, t)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: resolve(engine, as_of="2020-04-02"), range(2)))
        assert sorted(r.attempted for r in results) == [0, 1]
        assert len(rows(engine, f)) == 1
        assert len([s for s in scores(engine, f) if s.metric == "rank"]) == 1
    finally:
        engine.dispose()


def test_missing_trailing_vol_does_not_discard_resolved_direction_skill(db):
    t = target(db)
    f = forecast(db, t, end="2020-01-11")
    prices(db, t, start="2019-12-10", end="2020-01-12")
    assert resolve(db, as_of="2020-01-12").resolved == 1
    metrics = {s.metric: s for s in scores(db, f)}
    assert metrics["rank"].value is not None
    assert metrics["value"].value is None and metrics["value"].details["status"] == "unscorable"


def test_flat_price_forecast_is_an_exact_zero_change_event(db):
    t = target(db)
    f = forecast(db, t, direction=0)
    prices(db, t, rising=True, anchors={"2020-01-01": 100, "2020-04-01": 100})
    resolve(db, as_of="2020-04-02")
    score = next(s for s in scores(db, f) if s.metric == "direction")
    assert score.details["hit"] == 1 and score.details["base_rate"] == 0
    assert score.value == 1


@pytest.mark.parametrize("kind", ["macro", "commodity"])
@pytest.mark.parametrize("operator, brier", [("above", 0.04), ("below", 0.64)])
def test_probability_threshold_events_use_brier_with_defined_operator(db, kind, operator, brier):
    t = target(db, kind=kind)
    if kind != "macro":
        level_conversion(db, t)
    f = forecast(
        db,
        t,
        forecast_type=ForecastType.PROBABILITY,
        direction=None,
        probability=0.8,
        value_level=2 if kind == "macro" else 110,
        meta={"event_operator": operator},
    )
    if kind == "macro":
        add_macro(db, t, "2020-04-01", [("2020-04-15", 3)])
    else:
        prices(db, t, anchors={"2020-04-01": 120})
    resolve(db, as_of="2020-04-20")
    metrics = {s.metric: s for s in scores(db, f)}
    assert metrics["brier"].value == pytest.approx(brier)
    assert metrics["rank"].details["rank_metric"] == "probability"


@pytest.mark.parametrize("kind", ["macro", "commodity"])
@pytest.mark.parametrize(
    "operator",
    [None, True, 1, 1.2, [], ["above"], {}, {"name": "above"}, "", "invalid"],
)
def test_malformed_probability_operator_does_not_abort_batch(db, kind, operator):
    t = target(db, kind=kind)
    if kind == "macro":
        add_macro(db, t, "2020-04-01", [("2020-04-15", 3)])
    else:
        level_conversion(db, t)
        prices(db, t, start="2019-12-31", end="2020-04-02", anchors={"2020-04-01": 120})
    kw = {
        "forecast_type": ForecastType.PROBABILITY,
        "direction": None,
        "probability": 0.8,
        "value_level": 2 if kind == "macro" else 110,
    }
    before = forecast(db, t, meta={"event_operator": "above"}, **kw)
    bad = forecast(db, t, meta={"event_operator": operator}, **kw)
    after = forecast(db, t, meta={"event_operator": "below"}, **kw)
    # resolve() orders by ID: exercise both rollback of earlier scores and continuation.
    assert before.id < bad.id < after.id

    result = resolve(db, as_of="2020-04-20")

    assert (result.attempted, result.resolved, result.unresolvable) == (3, 2, 1)
    failed = rows(db, bad)
    assert len(failed) == 1 and failed[0].outcome == "unresolvable"
    assert "meta.event_operator=above/below" in failed[0].input_snapshot["reason"]
    assert failed[0].input_snapshot["forecast"]["meta"]["event_operator"] == operator
    assert scores(db, bad) == []
    for good, outcome, brier in ((before, "right", 0.04), (after, "wrong", 0.64)):
        resolved = rows(db, good)
        assert len(resolved) == 1 and resolved[0].outcome == outcome
        metrics = {s.metric: s for s in scores(db, good)}
        assert set(metrics) == {"brier", "rank"}
        assert metrics["brier"].value == pytest.approx(brier)
        assert metrics["rank"].value == pytest.approx(-brier)


def test_price_target_unit_mismatch_is_explicitly_unresolvable(db):
    t = target(db)
    level_conversion(db, t)
    f = forecast(
        db,
        t,
        forecast_type=ForecastType.LEVEL,
        value_level=100,
        direction=None,
        value_unit="USD per barrel",
    )
    prices(db, t)
    resolve(db, as_of="2020-04-02")
    assert rows(db, f)[0].outcome == "unresolvable"
    assert "incompatible units" in rows(db, f)[0].input_snapshot["reason"]


@pytest.mark.parametrize("kind", ["level", "range", "threshold_event", "range_event"])
def test_seeded_spx_numeric_targets_cannot_use_spy_proxy_scale(db, kind):
    from mi.registry.loader import load_registry

    load_registry(db)
    with Session(db) as s:
        t = s.get(Target, "INDEX.SPX")
        binding = s.scalar(
            select(SeriesBinding).where(
                SeriesBinding.target_id == t.id, SeriesBinding.calc == "total_return"
            )
        )
        assert t.unit == binding.unit == "index points"
        assert binding.symbol == "SPY"
    f = forecast(
        db,
        t,
        forecast_type=ForecastType.LEVEL
        if kind == "level"
        else ForecastType.RANGE
        if kind == "range"
        else ForecastType.PROBABILITY,
        direction=None,
        value_level=5500 if kind in {"level", "threshold_event"} else None,
        value_low=5400 if kind in {"range", "range_event"} else None,
        value_high=5600 if kind in {"range", "range_event"} else None,
        probability=0.8 if kind.endswith("event") else None,
        meta={"event_operator": "above"},
    )
    directional = forecast(db, t)
    prices(db, t, vendor="yahoo", symbol="SPY", anchors={"2020-01-01": 100, "2020-04-01": 110})
    result = resolve(db, as_of="2020-04-02")
    assert result.unresolvable == result.resolved == 1
    r = rows(db, f)[0]
    assert r.outcome == "unresolvable"
    assert "explicit level conversion" in r.input_snapshot["reason"]
    assert scores(db, f) == []
    assert rows(db, directional)[0].outcome == "right"


@pytest.mark.parametrize("kind", ["level", "range", "threshold_event", "range_event"])
def test_numeric_price_events_apply_explicit_binding_level_conversion(db, kind):
    t = target(db, unit="index points")
    binding_id = level_conversion(db, t, factor=0.02)
    f = forecast(
        db,
        t,
        forecast_type=ForecastType.LEVEL
        if kind == "level"
        else ForecastType.RANGE
        if kind == "range"
        else ForecastType.PROBABILITY,
        direction=None,
        value_level=5500 if kind == "level" else 5400 if kind == "threshold_event" else None,
        value_low=5400 if kind in {"range", "range_event"} else None,
        value_high=5600 if kind in {"range", "range_event"} else None,
        probability=0.8 if kind.endswith("event") else None,
        meta={"event_operator": "above"},
    )
    prices(db, t, anchors={"2020-01-01": 100, "2020-04-01": 110})
    if kind in {"level", "range"}:
        quote(db, t, value=105)
    resolve(db, as_of="2020-04-02")
    r = rows(db, f)[0]
    assert r.outcome == "right"
    assert r.input_snapshot["level_conversion"] == {
        "binding_id": binding_id,
        "source_unit": "index points",
        "outcome_unit": "index points",
        "factor": 0.02,
    }
    assert r.input_snapshot["forecast"]["value_level"] == f.value_level
    metrics = {s.metric: s for s in scores(db, f)}
    if kind in {"level", "range"}:
        assert metrics["price_target"].details["terminal_error_z"] == 0
        assert metrics["market:forward"].details["expected"] == 105
        assert metrics["information:forward"].value == 5
    if kind == "range":
        assert metrics["range_coverage"].value == 1
        assert metrics["range_coverage"].details == {"low": 108, "high": 112, "actual": 110}
    if kind.endswith("event"):
        assert metrics["brier"].value == pytest.approx(0.04)


@pytest.mark.parametrize("problem", ["binding", "unit", "zero", "negative", "string", "bool"])
def test_invalid_level_conversions_cannot_authorize_proxy_scoring(db, problem):
    t = target(db)
    factor = {"zero": 0, "negative": -1, "string": "1", "bool": True}.get(problem, 1)
    binding_id = level_conversion(db, t, factor=factor)
    with Session(db) as s, s.begin():
        row = s.get(Target, t.id)
        conversion = {"source_unit": "other" if problem == "unit" else t.unit, "factor": factor}
        row.meta = {
            "price_level_conversions": {
                "another-binding" if problem == "binding" else binding_id: conversion,
            }
        }
    f = forecast(db, t, forecast_type=ForecastType.LEVEL, direction=None, value_level=110)
    prices(db, t, anchors={"2020-01-01": 100, "2020-04-01": 110})
    assert resolve(db, as_of="2020-04-02").unresolvable == 1
    assert rows(db, f)[0].outcome == "unresolvable"
    assert scores(db, f) == []


@pytest.mark.parametrize("problem", ["negative_target", "nonfinite", "bad_condition", "bad_sign"])
def test_invalid_forecast_data_is_counted_without_aborting_other_calls(db, problem):
    t = target(db, meta={"resolution_sign": "sideways"} if problem == "bad_sign" else {})
    if problem == "negative_target":
        level_conversion(db, t)
    kw = {
        "negative_target": {"forecast_type": ForecastType.LEVEL, "value_level": -10},
        "nonfinite": {"forecast_type": ForecastType.LEVEL, "value_level": float("inf")},
        "bad_condition": {
            "condition_text": "if cuts",
            "condition_deadline": T("2020-03-01"),
            "meta": {"condition_met_at": "not-a-time"},
        },
        "bad_sign": {},
    }[problem]
    bad = forecast(db, t, **kw)
    prices(db, t)
    good_target = target(db)
    good = forecast(db, good_target)
    prices(db, good_target)
    result = resolve(db, as_of="2020-04-02")
    assert result.unresolvable == result.resolved == 1
    assert rows(db, bad)[0].input_snapshot["reason"]
    assert rows(db, good)[0].outcome in {"right", "wrong"}


def test_value_and_anchor_use_call_time_vintages_despite_later_history_revisions(db):
    t = target(db)
    f = forecast(db, t)
    original = prices(db, t, anchors={"2020-01-01": 100, "2020-04-01": 120})
    with Session(db) as s, s.begin():
        s.add_all(
            [
                Price(
                    vendor="fixture",
                    symbol=t.id,
                    field="total_return",
                    value=value,
                    as_of=T(at),
                    known_at=T("2020-02-01"),
                )
                for at, value in [("2019-12-10", 1000), ("2020-01-01", 200)]
            ]
        )
    resolve(db, as_of="2020-04-02")
    expected = value_score(original[: T("2020-04-02")], T("2020-01-01"), pd.Timedelta(days=91), 1)
    value = next(s for s in scores(db, f) if s.metric == "value")
    assert value.value == expected.z
    assert value.details["sigma"] == expected.sigma
    assert value.details["realised_return"] == pytest.approx(0.2)
    assert rows(db, f)[0].outcome == "right"


def test_numeric_price_target_market_benchmark_uses_same_terminal_error_metric(db):
    from mi.resolution.leaderboard import trials
    from mi.scoring import price_target_score

    t = target(db)
    level_conversion(db, t)
    f = forecast(
        db, t, forecast_type=ForecastType.LEVEL, direction=None, value_level=120, value_unit="index"
    )
    series = prices(db, t, anchors={"2020-01-01": 100, "2020-04-01": 120})
    quote(db, t, value=110)
    resolve(db, as_of="2020-04-02")
    expected = price_target_score(
        series[: T("2020-04-02")], T("2020-01-01"), pd.Timedelta(days=91), 110
    )
    metrics = {s.metric: s for s in scores(db, f)}
    assert metrics["market:forward"].value == -abs(expected.terminal_error_z)
    assert metrics["market:forward"].details["rank_metric"] == "price_target"
    assert metrics["information:forward"].value == 10
    with Session(db) as s:
        frame = trials(s, as_of="2020-04-02")
    assert set(frame[frame.forecaster == "market:forward"].metric) == {"price_target"}


@pytest.mark.parametrize(
    ("kind", "period"), [("rate", "policy decision date"), ("yield", "daily close")]
)
def test_raw_rate_and_yield_bindings_use_first_prints_with_ois_benchmarks(db, kind, period):
    t = target(db, kind=kind, unit="percent", reference_period=period)
    with Session(db) as s, s.begin():
        s.scalar(select(SeriesBinding).where(SeriesBinding.target_id == t.id)).calc = "close"
    f = forecast(db, t, forecast_type=ForecastType.LEVEL, direction=None, value_level=2)
    add_macro(db, t, "2020-04-01", [("2020-04-02", 1), ("2020-05-02", 2)])
    quote(db, t, kind="ois", value=1.5)
    resolve(db, as_of="2020-05-03")
    assert rows(db, f)[0].outcome_value == 1
    metrics = {s.metric: s for s in scores(db, f)}
    assert metrics["macro_error"].value == 1
    assert metrics["market:ois"].value == -0.5


@pytest.mark.parametrize("field", ["period", "relative_period"])
@pytest.mark.parametrize(
    "period",
    [20200401, 0, True, False, 1.2, [], ["2020-04-01"], {}, {"day": 1}, "", "bad", "2020-02-30"],
)
def test_malformed_period_metadata_does_not_abort_other_resolutions(db, field, period):
    t = target(db, kind="macro")
    add_macro(db, t, "2020-04-01", [("2020-04-15", 3)])
    good_target = target(db, kind="macro")
    add_macro(db, good_target, "2020-04-01", [("2020-04-15", 3)])
    good = forecast(
        db, good_target, forecast_type=ForecastType.LEVEL, direction=None, value_level=2
    )
    kw = {"forecast_type": ForecastType.LEVEL, "direction": None, "value_level": 2}
    if field == "relative_period":
        other = target(db, kind="macro")
        add_macro(db, other, "2020-04-01", [("2020-04-15", 1)])
        kw = {"forecast_type": ForecastType.RELATIVE, "relative_target_id": other.id}
    bad = forecast(db, t, meta={field: period}, **kw)
    result = resolve(db, as_of="2020-04-20")
    assert (result.attempted, result.resolved, result.unresolvable) == (2, 1, 1)
    assert rows(db, bad)[0].outcome == "unresolvable"
    assert "invalid forecast.meta.period" in rows(db, bad)[0].input_snapshot["reason"]
    assert scores(db, bad) == []
    assert rows(db, good)[0].outcome == "resolved"
    assert next(s.value for s in scores(db, good) if s.metric == "macro_error") == -1


def test_valid_explicit_period_overrides_horizon_period(db):
    t = target(db, kind="macro")
    f = forecast(
        db,
        t,
        forecast_type=ForecastType.LEVEL,
        direction=None,
        value_level=2,
        meta={"period": "2020-03-01"},
    )
    add_macro(db, t, "2020-03-01", [("2020-03-15", 3)])
    assert resolve(db, as_of="2020-04-20").resolved == 1
    assert rows(db, f)[0].input_snapshot["period"] == "2020-03-01"
    assert next(s.value for s in scores(db, f) if s.metric == "macro_error") == -1
