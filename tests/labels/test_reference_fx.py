import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from mi.labels.calendars import MOEX_2026, US_2025_2026
from mi.labels.policy import (
    Asset,
    LevelSeries,
    Point,
    PriceVintage,
    ReferenceFixing,
    ReturnKey,
    measure,
    reference_sample,
)

CAL = MOEX_2026
VINTAGE = PriceVintage("fixture/cbr-v1", datetime(2027, 1, 1, tzinfo=UTC))
AT = CAL.opens[80]


def fixing(**kwargs):
    fields = {
        "valid_from": AT - timedelta(hours=10),
        "valid_until": AT + timedelta(days=1),
        "value": 100.0,
        "published_at": AT - timedelta(days=1),
        "known_at": AT - timedelta(days=1),
    }
    fields.update(kwargs)
    return ReferenceFixing(**fields)


def test_reference_fx_uses_effective_interval_and_can_span_weekend_without_new_open():
    sample = fixing(valid_from=AT - timedelta(days=3), valid_until=AT + timedelta(days=1))
    assert reference_sample((sample,), AT, VINTAGE).value == 100
    assert (
        reference_sample((sample,), sample.valid_until, VINTAGE).reason
        == "reference_fixing_missing"
    )
    assert (
        reference_sample((sample,), sample.valid_from, VINTAGE).reason == "reference_not_available"
    )


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"published_at": None}, "reference_availability_unknown"),
        ({"published_at": AT + timedelta(seconds=1)}, "reference_not_available"),
        ({"known_at": VINTAGE.cutoff + timedelta(seconds=1)}, "not_known_at_vintage"),
        ({"valid_until": AT}, "reference_fixing_missing"),
        ({"value": -1}, "invalid_level"),
    ],
)
def test_reference_missing_availability_is_never_inferred(changes, reason):
    result = reference_sample((fixing(**changes),), AT, VINTAGE)
    assert result.value is None and result.reason == reason


def test_reference_revision_requires_both_vintage_and_actual_publication():
    first = fixing()
    revised = replace(first, value=110, known_at=AT, published_at=AT)
    assert reference_sample((first, revised), AT, VINTAGE).value == 110
    assert (
        reference_sample(
            (first, revised), AT, replace(VINTAGE, cutoff=AT - timedelta(seconds=1))
        ).value
        == 100
    )
    late = replace(revised, published_at=AT + timedelta(seconds=1))
    assert reference_sample((first, late), AT, VINTAGE).value == 100


@pytest.mark.parametrize("backfill", [False, True])
def test_reference_fx_is_sampled_on_moex_grid_and_scales_only_pre_anchor_fixings(backfill):
    values = 100 * np.exp(np.cumsum(np.tile([0.01, -0.02, 0.03, -0.01], 40)))
    fixings = tuple(
        ReferenceFixing(
            at - timedelta(hours=10),
            at + timedelta(hours=14),
            float(value),
            at - timedelta(days=1),
            VINTAGE.cutoff if backfill else at - timedelta(days=1),
        )
        for at, value in zip(CAL.opens[:160], values, strict=True)
    )
    data = LevelSeries(
        Asset("CBR:USD/RUB", "reference_fx", "price", "reference_fixing"), fixings=fixings
    )
    k = ReturnKey(data.asset.id, AT, 3, "reaction-label/1.0.0", CAL.version, VINTAGE)
    result = measure(k, CAL, data, evaluated_at=VINTAGE.cutoff)
    sigma = np.std(np.diff(np.log(values[19:80])), ddof=1)
    assert result.raw == pytest.approx(values[83] / values[80] - 1)
    assert result.sigma == pytest.approx(sigma)
    assert result.scaled == pytest.approx(result.raw / (sigma * np.sqrt(3)))
    unavailable = replace(
        data,
        fixings=tuple(
            replace(f, published_at=None) if i == 83 else f for i, f in enumerate(fixings)
        ),
    )
    assert (
        measure(k, CAL, unavailable, evaluated_at=VINTAGE.cutoff).raw_reason
        == "reference_availability_unknown"
    )
    history_gap = replace(data, fixings=tuple(f for i, f in enumerate(fixings) if i != 70))
    gap = measure(k, CAL, history_gap, evaluated_at=VINTAGE.cutoff)
    assert gap.raw == result.raw and gap.scaled_reason == "volatility_history_missing"
    for published_at in (None, CAL.opens[70] + timedelta(microseconds=1)):
        unpublished_history = replace(
            data,
            fixings=tuple(
                replace(f, published_at=published_at) if i == 70 else f
                for i, f in enumerate(fixings)
            ),
        )
        missing = measure(k, CAL, unpublished_history, evaluated_at=VINTAGE.cutoff)
        assert missing.raw == result.raw
        assert missing.scaled is None and missing.scaled_reason == "volatility_history_missing"
    with pytest.raises(ValueError, match="MOEX"):
        measure(
            replace(k, calendar_version=US_2025_2026.version),
            US_2025_2026,
            data,
            evaluated_at=VINTAGE.cutoff,
        )


def test_fixing_shape_requires_availability_intervals_and_no_overlapping_revisions():
    with pytest.raises(ValueError):
        fixing(valid_until=AT - timedelta(hours=11))
    with pytest.raises(ValueError):
        fixing(published_at=datetime(2026, 1, 1))
    asset = Asset("CBR", "reference_fx", "price", "reference_fixing")
    with pytest.raises(ValueError):
        LevelSeries(asset, points=(Point(AT, 100, AT),))
    with pytest.raises(ValueError, match="overlap"):
        LevelSeries(asset, fixings=(fixing(), fixing(valid_from=AT)))


@pytest.mark.parametrize(
    "fixture",
    json.loads((Path(__file__).parent / "fixtures/measurements.json").read_text()),
    ids=lambda f: f["name"],
)
def test_normative_measurement_fixtures(fixture):
    asset = Asset(fixture["name"], fixture["kind"], fixture["unit"], fixture["basis"])
    data = LevelSeries(
        asset,
        (
            Point(CAL.opens[0], fixture["start"], CAL.opens[0]),
            Point(CAL.opens[1], fixture["end"], CAL.opens[1]),
        ),
    )
    k = ReturnKey(asset.id, CAL.opens[0], 1, "reaction-label/1.0.0", CAL.version, VINTAGE)
    result = measure(k, CAL, data, evaluated_at=VINTAGE.cutoff)
    assert result.raw == pytest.approx(fixture["expected"])
    assert result.unit == fixture["outcome_unit"]
    assert result.scaled is None
    assert result.scaled_reason in ("insufficient_volatility_history", "benchmark_missing")
