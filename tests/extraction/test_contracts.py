from copy import deepcopy
from datetime import UTC, datetime, timedelta

import pytest
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as SchemaError
from pydantic import ValidationError

from mi.extraction.contracts import (
    EXTRACTION_SCHEMA,
    TRIAGE_SCHEMA,
    ForecastPayload,
    validate_forecast,
)

NOW = datetime(2026, 1, 2, tzinfo=UTC)


def forecast(**changes):
    return {
        "forecaster": {"person": "Jane Doe", "institution": "Example Bank", "role": "strategist"},
        "sighting_tier": "third_party_quote",
        "target_text": "US.CPI.YOY",
        "forecast_type": "direction",
        "direction": -1,
        "made_at": NOW.isoformat(),
        "horizon_end": "2026-12-31T00:00:00Z",
        "horizon_explicit": True,
        "quote": "Inflation will fall.",
        "char_start": 3,
        "char_end": 23,
        "retrospective": False,
        **changes,
    }


def test_schemas_require_all_triage_fields_and_view_fields():
    assert set(TRIAGE_SCHEMA["required"]) == {
        "summary",
        "key_points",
        "doc_type",
        "region_tags",
        "sector_tags",
        "asset_tags",
        "has_forecasts",
    }
    assert set(EXTRACTION_SCHEMA["required"]) == {"views", "forecasts"}
    Draft202012Validator.check_schema(TRIAGE_SCHEMA)
    Draft202012Validator.check_schema(EXTRACTION_SCHEMA)
    with pytest.raises(SchemaError):
        Draft202012Validator(EXTRACTION_SCHEMA).validate(
            {"views": [{"subject": "oil"}], "forecasts": []}
        )


@pytest.mark.parametrize("days", [-8, 8])
def test_hindsight_guard_rejects_both_sides_of_window(days):
    payload = ForecastPayload.model_validate(
        forecast(made_at=(NOW + timedelta(days=days)).isoformat())
    )
    with pytest.raises(ValueError, match="made_at"):
        validate_forecast(payload, "xxxInflation will fall.", NOW, False, window_days=7)


def test_hindsight_window_is_configurable_and_inclusive():
    payload = ForecastPayload.model_validate(
        forecast(made_at=(NOW + timedelta(days=8)).isoformat())
    )
    validate_forecast(payload, "xxxInflation will fall.", NOW, False, window_days=8)
    with pytest.raises(ValueError, match="window_days"):
        validate_forecast(payload, "xxxInflation will fall.", NOW, False, window_days=-1)


@pytest.mark.parametrize(
    "quote,start,end",
    [
        ("Inflation will fall.", 3, 22),
        ("Inflation will rise.", 3, 23),
        ("Inflation will fall.", 0, 20),
        ("Inflation will fall.", 3, 999),
    ],
)
def test_quotes_must_match_exact_half_open_character_offsets(quote, start, end):
    with pytest.raises(ValueError, match="quote"):
        validate_forecast(
            ForecastPayload.model_validate(forecast(quote=quote, char_start=start, char_end=end)),
            "xxxInflation will fall.",
            NOW,
            False,
        )


def test_offsets_count_unicode_characters():
    payload = ForecastPayload.model_validate(forecast(char_start=2, char_end=22))
    validate_forecast(payload, "€🙂Inflation will fall.", NOW, False)


def test_retrospective_bypasses_date_guard_but_backfill_never_infers_horizon():
    payload = ForecastPayload.model_validate(
        forecast(made_at="2020-01-01T00:00:00Z", retrospective=True)
    )
    validate_forecast(payload, "xxxInflation will fall.", NOW, True)
    inferred = payload.model_copy(update={"horizon_explicit": False})
    with pytest.raises(ValueError, match="backfill"):
        validate_forecast(inferred, "xxxInflation will fall.", NOW, True)
    horizonless = inferred.model_copy(update={"horizon_end": None})
    validate_forecast(horizonless, "xxxInflation will fall.", NOW, True)


def test_missing_publication_date_cannot_pass_prospective_guard():
    payload = ForecastPayload.model_validate(forecast())
    with pytest.raises(ValueError, match="published_at"):
        validate_forecast(payload, "xxxInflation will fall.", None, False)


@pytest.mark.parametrize(
    "change",
    [
        {"made_at": "2026-01-02T00:00:00"},
        {"horizon_end": "2026-01-01T00:00:00Z"},
        {"horizon_explicit": True, "horizon_end": None},
        {"direction": None},
        {"forecast_type": "level", "value_level": None},
        {"forecast_type": "range", "value_low": 3, "value_high": 2},
        {"forecast_type": "range", "value_low": 2},
        {"forecast_type": "probability", "probability": 1.01},
        {"forecast_type": "relative", "relative_target_text": None},
        {"conviction": -0.1},
        {"forecaster": {"person": None, "institution": None}},
        {"char_start": -1},
        {"char_end": 3},
        {"quote": ""},
        {"target_text": "  "},
        {"direction": True},
        {"condition_deadline": "2026-02-01T00:00:00Z"},
    ],
)
def test_invalid_forecast_fields_rejected(change):
    with pytest.raises(ValidationError):
        ForecastPayload.model_validate(forecast(**deepcopy(change)))


@pytest.mark.parametrize(
    "change",
    [
        {"forecast_type": "direction", "direction": 0},
        {"forecast_type": "level", "value_level": 100.5},
        {"forecast_type": "range", "value_low": 90, "value_high": 110},
        {"forecast_type": "probability", "probability": 0.4},
        {"forecast_type": "relative", "relative_target_text": "GOLD", "direction": 1},
        {"horizon_explicit": False},
        {"horizon_explicit": False, "horizon_end": None},
        {
            "condition_text": "If the Fed cuts",
            "condition_deadline": "2026-06-30T00:00:00Z",
            "conviction": 0.8,
        },
    ],
)
def test_all_forecast_types_horizons_conditions_and_values_supported(change):
    payload = ForecastPayload.model_validate(forecast(**change))
    validate_forecast(payload, "xxxInflation will fall.", NOW, False)
