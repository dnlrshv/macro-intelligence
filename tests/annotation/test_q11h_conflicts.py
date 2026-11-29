"""Trial 4 conflict comparisons use the full signal identity."""

from mi.annotation.validation import validate_annotation_v2
from tests.annotation.test_q11a_validation import annotation, entity


def _row(quote, *, direction, confidence, signal_type, measure, kind="ticker"):
    return entity(
        quote,
        kind=kind,
        unresolved_text="Mechel",
        canonical_id="EQ.MOEX.MTLR",
        direction=direction,
        confidence=confidence,
        signal_type=signal_type,
        measure=measure,
        expected_horizon="unspecified",
    )


def test_distinct_positioning_and_actual_survive():
    text = "Mechel net income fell. Mechel switch to common shares."
    rows = [
        _row(
            "Mechel net income fell.",
            direction=-1,
            confidence=0.94,
            signal_type="actual",
            measure="net income",
        ),
        _row(
            "Mechel switch to common shares.",
            direction=1,
            confidence=0.67,
            signal_type="positioning",
            measure="allocation",
        ),
    ]
    result = validate_annotation_v2(
        annotation(*rows),
        text,
        schema_version="v4",
        resolve_signal_target=lambda i, e: "EQ.MOEX.MTLR",
    )
    assert result.kept_indexes == [0, 1]


def test_opposite_actual_synonyms_conflict_for_non_security():
    text = "Mechel declined. Mechel recovered."
    rows = [
        _row(
            "Mechel declined.",
            direction=-1,
            confidence=0.95,
            signal_type="actual",
            measure="Net Income",
            kind="sector",
        ),
        _row(
            "Mechel recovered.",
            direction=1,
            confidence=0.65,
            signal_type="actual",
            measure="чистая прибыль",
            kind="sector",
        ),
    ]
    result = validate_annotation_v2(
        annotation(*rows), text, schema_version="v4", resolve_signal_target=lambda i, e: "OKVED2:35"
    )
    assert result.kept_indexes == [0]
    assert result.dropped[0]["reason"] == "conflicting_calls"


def test_same_key_opposite_forecasts_conflict():
    text = "Mechel rises. Mechel falls."
    rows = [
        _row(
            "Mechel rises.", direction=1, confidence=0.75, signal_type="forecast", measure="price"
        ),
        _row(
            "Mechel falls.", direction=-1, confidence=0.5, signal_type="forecast", measure="price"
        ),
    ]
    result = validate_annotation_v2(
        annotation(*rows),
        text,
        schema_version="v4",
        resolve_signal_target=lambda i, e: "EQ.MOEX.MTLR",
    )
    assert result.kept_indexes == [0]
    assert result.dropped[0]["reason"] == "conflicting_calls"


def test_sector_opposite_actuals_same_measure_conflict():
    text = "Electricity supply declined. Electricity supply recovered."
    rows = [
        entity(
            "Electricity supply declined.",
            kind="sector",
            unresolved_text="Electricity supply",
            canonical_id="OKVED2:35",
            signal_type="actual",
            measure="electricity supply",
            direction=-1,
            confidence=0.95,
        ),
        entity(
            "Electricity supply recovered.",
            kind="sector",
            unresolved_text="Electricity supply",
            canonical_id="OKVED2:35",
            signal_type="actual",
            measure="electricity supply",
            direction=1,
            confidence=0.65,
        ),
    ]
    result = validate_annotation_v2(
        annotation(*rows), text, schema_version="v4", resolve_signal_target=lambda i, e: "OKVED2:35"
    )
    assert result.kept_indexes == [0]
    assert result.dropped[0]["reason"] == "conflicting_calls"
