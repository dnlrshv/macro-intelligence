import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from mi.labels.calendars import MOEX_2026, US_2025_2026, Suspension
from mi.labels.policy import (
    HORIZONS,
    Asset,
    LabelKey,
    LabelPolicy,
    LevelSeries,
    Point,
    PriceVintage,
    ReturnKey,
    measure,
)

CAL = US_2025_2026
VINTAGE = PriceVintage("fixture/v1", datetime(2027, 1, 1, tzinfo=UTC))
AS_OF = VINTAGE.cutoff


def series(kind="price", unit="price", basis="main_open", count=160, values=None, asset="SPX"):
    if values is None:
        changes = np.tile([0.01, -0.02, 0.03, -0.01], count // 4 + 1)[:count]
        values = 100 * np.exp(np.cumsum(changes))
    return LevelSeries(
        Asset(asset, kind, unit, basis),
        tuple(
            Point(at, float(value), at)
            for at, value in zip(CAL.opens[: len(values)], values, strict=True)
        ),
    )


def key(data, pos=80, h=3, calendar=CAL, **kwargs):
    fields = {
        "asset": data.asset.id,
        "anchor": calendar.opens[pos],
        "horizon": h,
        "policy_version": "reaction-label/1.0.0",
        "calendar_version": calendar.version,
        "price_vintage": VINTAGE,
    }
    fields.update(kwargs)
    return ReturnKey(**fields)


def evaluate(data, pos=80, h=3, **kwargs):
    return measure(key(data, pos, h), CAL, data, evaluated_at=AS_OF, **kwargs)


def test_exact_horizons_and_session_index_not_calendar_days():
    assert HORIZONS == (1, 3, 5, 10, 20, 60)
    data = series()
    for h in HORIZONS:
        result = evaluate(data, h=h)
        assert result.raw == pytest.approx(data.points[80 + h].value / data.points[80].value - 1)
        assert result.matured is True
    # Carter closure and a weekend do not count as observations.
    result = evaluate(data, pos=4, h=1)
    assert CAL.opens[4].date().isoformat() == "2025-01-08"
    assert CAL.opens[5].date().isoformat() == "2025-01-10"
    assert result.raw == pytest.approx(data.points[5].value / data.points[4].value - 1)


@pytest.mark.parametrize("h", [0, 2, 4, 30, 61, True, 1.0, "3"])
def test_other_horizons_rejected(h):
    with pytest.raises(ValueError, match="horizon"):
        key(series(), h=h)


def test_prices_are_simple_returns_with_existing_log_sigma_and_sqrt_h():
    data = series()
    result = evaluate(data)
    levels = np.array([p.value for p in data.points])
    sigma = np.std(np.diff(np.log(levels[19:80])), ddof=1)
    assert result.unit == "fraction"
    assert result.sigma == pytest.approx(sigma)
    assert result.scaled == pytest.approx(result.raw / (sigma * math.sqrt(3)))
    assert result.excess is None and result.excess_reason == "not_applicable"
    assert result.raw_reason is None and result.scaled_reason is None


@pytest.mark.parametrize("unit,factor", [("percent", 100), ("fraction", 10000), ("bp", 1)])
def test_yields_preserve_bp_change_allow_negative_zero_and_scale_daily_bp(unit, factor):
    bp = np.cumsum(np.tile([-2.0, 3.0, -1.0, 4.0], 40)) - 100
    bp[80:84] = [0, -5, 8, 25]
    data = series("yield", unit, "main_open", values=bp / factor, asset="UST10Y")
    result = evaluate(data)
    sigma = np.std(np.diff(bp[19:80]), ddof=1)
    assert result.unit == "bp"
    assert result.raw == pytest.approx(25)
    assert result.sigma == pytest.approx(sigma)
    assert result.scaled == pytest.approx(25 / (sigma * math.sqrt(3)))


@pytest.mark.parametrize("kind,unit", [("price", "price"), ("yield", "bp")])
def test_anchor_future_and_old_history_cannot_change_sigma(kind, unit):
    data = series(kind, unit)
    baseline = evaluate(data)
    changed = replace(
        data,
        points=tuple(
            replace(p, value=p.value * (3 if i >= 80 or i < 19 else 1))
            for i, p in enumerate(data.points)
        ),
    )
    assert evaluate(changed).sigma == baseline.sigma
    changed = replace(
        data,
        points=tuple(
            replace(p, value=p.value * (3 if i == 79 else 1)) for i, p in enumerate(data.points)
        ),
    )
    assert evaluate(changed).sigma != baseline.sigma


@pytest.mark.parametrize("pos,ok", [(20, False), (21, True), (60, True), (61, True)])
@pytest.mark.parametrize("kind,unit", [("price", "price"), ("yield", "bp")])
def test_minimum_twenty_changes_and_default_sixty(kind, unit, pos, ok):
    data = series(kind, unit)
    result = evaluate(data, pos=pos)
    assert result.raw is not None
    if ok:
        pre = np.array([p.value for p in data.points[max(0, pos - 61) : pos]])
        expected = np.std(np.diff(pre if kind == "yield" else np.log(pre)), ddof=1)
        assert result.sigma == pytest.approx(expected)
        assert result.scaled_reason is None
    else:
        assert result.scaled is None
        assert result.scaled_reason == "insufficient_volatility_history"


def test_missing_history_is_not_compressed_or_filled_and_raw_survives():
    data = series("yield", "bp")
    data = replace(data, points=tuple(p for i, p in enumerate(data.points) if i != 70))
    result = evaluate(data)
    assert result.raw is not None
    assert result.scaled is None and result.scaled_reason == "volatility_history_missing"


def test_history_revisions_not_known_at_observed_vintage_never_leak():
    data = series("yield", "bp")
    later = AS_OF + timedelta(microseconds=1)
    revised = replace(
        data, points=(*data.points, replace(data.points[70], value=90000, known_at=later))
    )
    assert evaluate(revised).sigma == evaluate(data).sigma
    only_late = replace(
        data,
        points=tuple(
            replace(p, known_at=later) if i == 70 else p for i, p in enumerate(data.points)
        ),
    )
    assert evaluate(only_late).scaled_reason == "volatility_history_missing"


@pytest.mark.parametrize("kind,unit", [("price", "price"), ("yield", "bp")])
@pytest.mark.parametrize("feed", ["backfill", "t_plus_one"])
def test_trailing_history_allows_late_ingestion_within_observed_vintage(kind, unit, feed):
    data = series(kind, unit)
    delayed = replace(
        data,
        points=tuple(
            replace(p, known_at=AS_OF if feed == "backfill" else p.at + timedelta(days=1, hours=6))
            for p in data.points
        ),
    )
    result = evaluate(delayed)
    baseline = evaluate(data)
    assert delayed.points[79].known_at > CAL.opens[80]
    assert result.raw == baseline.raw
    assert result.sigma == pytest.approx(baseline.sigma)
    assert result.scaled == pytest.approx(baseline.scaled)
    assert result.scaled_reason is None


@pytest.mark.parametrize("limit", ["vintage", "evaluation"])
def test_history_revision_cutoff_is_inclusive_and_uses_both_vintage_and_evaluation(limit):
    data = series("yield", "bp")
    cutoff = CAL.opens[83] + timedelta(hours=1)
    revision = replace(data.points[70], value=90000, known_at=cutoff)
    revised = replace(data, points=(*data.points, revision))
    vintage = replace(VINTAGE, cutoff=cutoff) if limit == "vintage" else VINTAGE
    evaluated_at = AS_OF if limit == "vintage" else cutoff
    k = key(revised, price_vintage=vintage)
    result = measure(k, CAL, revised, evaluated_at=evaluated_at)
    levels = [p.value if i != 70 else revision.value for i, p in enumerate(data.points[19:80], 19)]
    assert result.sigma == pytest.approx(np.std(np.diff(levels), ddof=1))
    assert result.sigma != evaluate(data).sigma
    too_late = replace(
        revised,
        points=(*data.points, replace(revision, known_at=cutoff + timedelta(microseconds=1))),
    )
    assert measure(k, CAL, too_late, evaluated_at=evaluated_at).sigma == evaluate(data).sigma


@pytest.mark.parametrize("ex_pos,factor", [(80, 0.5), (82, 0.9)])
def test_equity_history_and_endpoints_share_post_action_adjustment_vintage(ex_pos, factor):
    eq = series("equity", "price", "dividend_adjusted_open", asset="STOCK")
    adjusted_values = [p.value * (factor if i < ex_pos else 1) for i, p in enumerate(eq.points)]
    materialized_at = CAL.opens[83] + timedelta(hours=1)
    adjusted = replace(
        eq,
        points=tuple(
            replace(p, value=value, known_at=materialized_at)
            for p, value in zip(eq.points, adjusted_values, strict=True)
        ),
    )
    bench = series()
    result = evaluate(adjusted, benchmark=bench)
    expected_raw = adjusted_values[83] / adjusted_values[80] - 1
    sigma = np.std(np.diff(np.log(adjusted_values[19:80])), ddof=1)
    assert result.raw == pytest.approx(expected_raw)
    assert result.sigma == pytest.approx(sigma)
    assert result.scaled == pytest.approx(
        (expected_raw - evaluate(bench).raw) / (sigma * math.sqrt(3))
    )
    assert result.scaled_reason is None


@pytest.mark.parametrize("kind,unit", [("price", "price"), ("yield", "bp")])
def test_zero_volatility_does_not_erase_raw(kind, unit):
    data = series(kind, unit, values=np.full(160, 100.0))
    result = evaluate(data)
    assert result.raw == 0
    assert result.scaled is None and result.scaled_reason == "volatility_zero_or_undefined"


@pytest.mark.parametrize("pos,reason", [(80, "anchor_missing"), (83, "end_missing")])
def test_matured_missing_endpoints_have_explicit_reason(pos, reason):
    data = series()
    data = replace(data, points=tuple(p for i, p in enumerate(data.points) if i != pos))
    result = evaluate(data)
    assert result.matured is True
    assert result.raw is None and result.raw_reason == reason
    assert result.scaled_reason == reason


def test_maturity_is_explicit_time_and_independent_of_data_presence():
    data = series()
    k = key(data)
    result = measure(k, CAL, data, evaluated_at=CAL.opens[82])
    assert result.matured is False and result.raw_reason == "not_matured"
    result = measure(k, CAL, data, evaluated_at=CAL.opens[83])
    assert result.matured is True and result.raw is not None
    result = measure(key(data, pos=len(CAL.opens) - 1), CAL, data, evaluated_at=AS_OF)
    assert result.matured is None and result.raw_reason == "calendar_out_of_range"


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan"), None])
def test_price_invalid_levels_never_become_returns(value):
    data = series()
    data = replace(
        data,
        points=tuple(replace(p, value=value) if i == 80 else p for i, p in enumerate(data.points)),
    )
    assert evaluate(data).raw_reason == "invalid_level"


def test_price_vintage_selects_known_revision_and_reports_unknown():
    data = series()
    new = replace(data.points[83], value=500, known_at=AS_OF + timedelta(days=1))
    revised = replace(data, points=(*data.points, new))
    assert evaluate(revised).raw == evaluate(data).raw
    later = replace(VINTAGE, id="fixture/v2", cutoff=new.known_at)
    result = measure(key(revised, price_vintage=later), CAL, revised, evaluated_at=new.known_at)
    assert result.raw == pytest.approx(500 / data.points[80].value - 1)
    unknown = replace(
        data,
        points=tuple(
            replace(p, known_at=new.known_at) if i == 83 else p for i, p in enumerate(data.points)
        ),
    )
    assert evaluate(unknown).raw_reason == "not_known_at_vintage"


@pytest.mark.parametrize("calendar,benchmark_id", [(CAL, "SPX"), (MOEX_2026, "IMOEX")])
def test_dividend_adjusted_opens_and_same_instant_equity_benchmark(calendar, benchmark_id):
    # Raw ex-date open 90 with dividend adjustment 0.9 at the prior open => zero reaction.
    eq = LevelSeries(
        Asset("STOCK", "equity", "price", "dividend_adjusted_open"),
        tuple(Point(at, 90.0, at) for at in calendar.opens[:160]),
    )
    bench = LevelSeries(
        Asset(benchmark_id, "price", "price", "main_open"),
        tuple(Point(at, 100 + i, at) for i, at in enumerate(calendar.opens[:160])),
    )
    k = key(eq, calendar=calendar)
    result = measure(k, calendar, eq, evaluated_at=AS_OF, benchmark=bench)
    assert result.raw == 0
    assert result.excess == pytest.approx(-(183 / 180 - 1))
    bad = replace(eq, asset=replace(eq.asset, basis="unadjusted_open"))
    assert measure(k, calendar, bad, evaluated_at=AS_OF, benchmark=bench).raw_reason == (
        "corporate_action_basis_unavailable"
    )
    bad = replace(eq, asset=replace(eq.asset, basis="adj_close"))
    assert measure(k, calendar, bad, evaluated_at=AS_OF, benchmark=bench).raw is None


def test_equity_scaled_excess_and_missing_wrong_or_unaligned_benchmark():
    eq = series("equity", "price", "dividend_adjusted_open", asset="STOCK")
    bench = series(values=np.linspace(90, 100, 160))
    result = evaluate(eq, benchmark=bench)
    assert result.scaled == pytest.approx(result.excess / (result.sigma * math.sqrt(3)))
    assert evaluate(eq).excess_reason == "benchmark_missing"
    assert evaluate(eq).raw is not None
    wrong = replace(bench, asset=replace(bench.asset, id="MCFTR"))
    assert evaluate(eq, benchmark=wrong).excess_reason == "benchmark_mismatch"
    shifted = replace(
        bench, points=tuple(replace(p, at=p.at + timedelta(minutes=1)) for p in bench.points)
    )
    assert evaluate(eq, benchmark=shifted).excess_reason == "benchmark_missing"


def test_suspension_at_endpoint_is_explicit_and_grid_does_not_shift():
    data = series()
    halt = Suspension("SPX", CAL.opens[83], CAL.opens[84], "test halt")
    calendar = replace(CAL, version="test/halting-v1", suspensions=(halt,))
    result = measure(key(data, calendar=calendar), calendar, data, evaluated_at=AS_OF)
    assert result.matured is True and result.raw_reason == "suspended"
    # An interior suspension does not change h or fabricate a new end date.
    halt = replace(halt, start=CAL.opens[81], end=CAL.opens[82])
    calendar = replace(calendar, suspensions=(halt,))
    assert (
        measure(key(data, calendar=calendar), calendar, data, evaluated_at=AS_OF).raw
        == evaluate(data).raw
    )


def test_return_identity_is_separable_and_every_label_dimension_is_versioned():
    k = key(series())
    a = LabelKey("doc-a", 1, k)
    b = LabelKey("doc-b", 2, k)
    assert a != b and a.returns == b.returns
    assert a != replace(a, document_revision=2)
    for changed in (
        replace(k, asset="DXY"),
        replace(k, horizon=5),
        replace(k, policy_version="reaction-label/2"),
        replace(k, price_vintage=replace(VINTAGE, id="fixture/v2")),
        replace(k, anchor=CAL.opens[81]),
        replace(k, calendar_version="cal/2"),
    ):
        assert a != replace(a, returns=changed)
    assert len({a, b}) == 2


def test_invalid_configuration_and_duplicate_revisions_are_rejected():
    with pytest.raises(ValueError):
        PriceVintage("x", datetime(2026, 1, 1))
    with pytest.raises(ValueError):
        LabelKey("doc", 0, key(series()))
    with pytest.raises(ValueError):
        Asset("UST", "yield", "price", "main_open")
    with pytest.raises(ValueError):
        Point(datetime(2026, 1, 1), 1, AS_OF)
    with pytest.raises(ValueError):
        LabelPolicy(vol_window=30)
    data = series()
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(replace(data, points=(*data.points, data.points[0])))
    for k in (
        replace(key(data), calendar_version="wrong"),
        replace(key(data), policy_version="wrong"),
        replace(key(data), asset="wrong"),
    ):
        with pytest.raises(ValueError):
            measure(k, CAL, data, evaluated_at=AS_OF)


def test_nonfinite_benchmark_arithmetic_keeps_raw_with_explicit_reason():
    eq = series("equity", "price", "dividend_adjusted_open", asset="STOCK")
    bench = series()
    bench = replace(
        bench,
        points=tuple(
            replace(p, value=1e-308 if i == 80 else 1e308) if i in (80, 83) else p
            for i, p in enumerate(bench.points)
        ),
    )
    result = evaluate(eq, benchmark=bench)
    assert result.raw is not None
    assert result.excess is None and result.excess_reason == "invalid_level"
    assert result.scaled is None and result.scaled_reason == "invalid_level"


def test_custom_volatility_window_requires_and_uses_new_policy_identity():
    data = series("yield", "bp")
    policy = LabelPolicy(version="reaction-label/fixture-30", vol_window=30)
    k = replace(key(data), policy_version=policy.version)
    result = measure(k, CAL, data, evaluated_at=AS_OF, policy=policy)
    expected = np.std(np.diff([p.value for p in data.points[49:80]]), ddof=1)
    assert result.sigma == pytest.approx(expected)


def test_pure_policy_has_no_network_database_or_filesystem_side_effects(monkeypatch, tmp_path):
    import builtins
    import socket
    from pathlib import Path

    import sqlalchemy

    data = series()
    k = key(data)

    def forbidden(*args, **kwargs):
        pytest.fail("pure label policy attempted I/O")

    with monkeypatch.context() as patch:
        patch.setenv("MI_DATA_ROOT", str(tmp_path / "guarded-test-root"))
        patch.setattr(builtins, "open", forbidden)
        patch.setattr(Path, "open", forbidden)
        patch.setattr(Path, "mkdir", forbidden)
        patch.setattr(socket, "socket", forbidden)
        patch.setattr(sqlalchemy, "create_engine", forbidden)
        assert measure(k, CAL, data, evaluated_at=AS_OF).raw is not None
    assert list(tmp_path.iterdir()) == []


def test_nonfinite_scaled_arithmetic_keeps_raw_with_explicit_reason():
    data = series()
    data = replace(
        data,
        points=tuple(
            replace(p, value=1.0 if i == 80 else 1e308) if i in (80, 83) else p
            for i, p in enumerate(data.points)
        ),
    )
    result = evaluate(data)
    assert result.raw == 1e308
    assert result.scaled is None and result.scaled_reason == "nonfinite_measurement"


def test_reaction_null_reason_invariant_is_enforced():
    result = evaluate(series())
    with pytest.raises(ValueError):
        replace(result, raw=None)
    with pytest.raises(ValueError):
        replace(result, scaled_reason="insufficient_volatility_history")


def test_evaluation_time_cannot_use_a_later_known_endpoint_in_a_later_vintage():
    data = series()
    data = replace(
        data,
        points=tuple(
            replace(p, known_at=CAL.opens[83] + timedelta(hours=1)) if i == 83 else p
            for i, p in enumerate(data.points)
        ),
    )
    result = measure(key(data), CAL, data, evaluated_at=CAL.opens[83])
    assert result.matured is True
    assert result.raw is None and result.raw_reason == "not_known_at_vintage"
