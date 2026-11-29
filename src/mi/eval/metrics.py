"""Field-level extraction metrics with Wilson score intervals."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from math import sqrt
from typing import Any

FIELDS = ("target", "direction", "horizon_months", "forecaster", "condition", "quote")


def evaluation_documents(documents: Sequence[Any]) -> list[Any]:
    """Use only the explicit held-out partition when split labels are present."""
    if any(getattr(doc, "split", None) is not None for doc in documents):
        held_out = [doc for doc in documents if getattr(doc, "split", None) == "test"]
        if not held_out:
            raise ValueError("split-marked eval set has no test documents")
        return held_out
    return list(documents)


@dataclass(frozen=True)
class FieldMetric:
    correct: int
    total: int
    accuracy: float
    wilson_low: float
    wilson_high: float


def wilson_interval(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = correct / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    margin = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return max(0.0, center - margin), min(1.0, center + margin)


def _norm(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, Mapping):
        parts = [f"{key}={_norm(value[key])}" for key in sorted(value) if value[key] is not None]
        return " ".join(part for part in parts if part.split("=", 1)[-1])
    return " ".join(str(value).casefold().split())


def _forecaster_norm(value: Any) -> str:
    """Canonicalize a name and the production forecaster object to the same identity."""
    if isinstance(value, Mapping):
        return " ".join(
            f"{key}={_norm(value.get(key))}"
            for key in ("person", "institution", "role")
            if _norm(value.get(key))
        )
    normalized = _norm(value)
    return f"person={normalized}" if normalized else ""


def _tokens(value: Any) -> set[str]:
    return set(re.findall(r"\w+", _norm(value)))


def _quote_overlap(expected: Any, actual: Any) -> float:
    a, b = _tokens(expected), _tokens(actual)
    return len(a & b) / len(a | b) if a | b else 1.0


def _matches(expected: Mapping[str, Any], actual: Mapping[str, Any], field: str) -> bool:
    left, right = expected.get(field), actual.get(field)
    if field == "horizon_months":
        if left is None or right is None:
            return left is right
        return abs(float(left) - float(right)) <= 0.25 * float(left)
    if field == "quote":
        return _quote_overlap(left, right) >= 0.5
    if field == "direction":
        return type(left) is type(right) and left == right
    if field == "forecaster":
        return _forecaster_norm(left) == _forecaster_norm(right)
    return _norm(left) == _norm(right)


def _pairs(
    gold: Sequence[Mapping[str, Any]], pred: Sequence[Mapping[str, Any]]
) -> list[tuple[Any, Any]]:
    """Pair forecasts by strongest shared target, then retain unmatched items as errors."""
    remaining_gold = set(range(len(gold)))
    remaining_pred = set(range(len(pred)))
    pairs: list[tuple[Any, Any]] = []
    # Reserve every exact target match before assigning any fallback pair.
    for gold_index, wanted in enumerate(gold):
        match = next(
            (
                pred_index
                for pred_index in sorted(remaining_pred)
                if _norm(wanted.get("target")) == _norm(pred[pred_index].get("target"))
            ),
            None,
        )
        if match is not None:
            pairs.append((wanted, pred[match]))
            remaining_gold.remove(gold_index)
            remaining_pred.remove(match)
    unmatched_gold, unmatched_pred = sorted(remaining_gold), sorted(remaining_pred)
    paired = min(len(unmatched_gold), len(unmatched_pred))
    for gold_index, pred_index in zip(
        unmatched_gold[:paired], unmatched_pred[:paired], strict=False
    ):
        pairs.append((gold[gold_index], pred[pred_index]))
    pairs.extend((gold[i], None) for i in unmatched_gold[paired:])
    pairs.extend((None, pred[i]) for i in unmatched_pred[paired:])
    return pairs


def evaluate(gold: Sequence[Any], predictions: Mapping[str, Any]) -> dict[str, Any]:
    """Score field values on target-aligned forecast pairs and report trap false positives."""
    _require_prediction_coverage(gold, predictions)
    counts = {field: [0, 0] for field in FIELDS}
    trap_docs = trap_fp = 0
    for doc in gold:
        expected = [f.model_dump() if hasattr(f, "model_dump") else dict(f) for f in doc.forecasts]
        row = predictions.get(doc.id, {})
        actual = row.get("forecasts", []) if isinstance(row, Mapping) else []
        if not expected:
            trap_docs += 1
            trap_fp += bool(actual)
        for left, right in _pairs(expected, actual):
            for field in FIELDS:
                counts[field][1] += 1
                counts[field][0] += bool(
                    left is not None and right is not None and _matches(left, right, field)
                )
    result: dict[str, Any] = {}
    for field, (correct, total) in counts.items():
        low, high = wilson_interval(correct, total)
        result[field] = asdict(
            FieldMetric(correct, total, correct / total if total else 0.0, low, high)
        )
    result["trap_false_positive_rate"] = {
        "false_positives": trap_fp,
        "trap_documents": trap_docs,
        "rate": trap_fp / trap_docs if trap_docs else 0.0,
        "wilson_low": wilson_interval(trap_fp, trap_docs)[0],
        "wilson_high": wilson_interval(trap_fp, trap_docs)[1],
    }
    result["ranking_eligible"] = False
    return result


def _cohen_kappa(expected: Sequence[Any], actual: Sequence[Any]) -> float:
    total = len(expected)
    if not total:
        return 0.0
    labels = set(expected) | set(actual)
    observed = sum(left == right for left, right in zip(expected, actual, strict=True)) / total
    expected_agreement = sum(
        (expected.count(label) / total) * (actual.count(label) / total) for label in labels
    )
    if expected_agreement == 1:
        return 1.0 if observed == 1 else 0.0
    return (observed - expected_agreement) / (1 - expected_agreement)


def _pearson(expected: Sequence[float], actual: Sequence[float]) -> float:
    if len(expected) < 2:
        return 0.0
    left_mean = sum(expected) / len(expected)
    right_mean = sum(actual) / len(actual)
    left = [value - left_mean for value in expected]
    right = [value - right_mean for value in actual]
    denominator = sqrt(sum(value * value for value in left) * sum(value * value for value in right))
    return (
        sum(a * b for a, b in zip(left, right, strict=True)) / denominator if denominator else 0.0
    )


def _require_prediction_coverage(gold: Sequence[Any], predictions: Mapping[str, Any]) -> None:
    missing = sorted(str(doc.id) for doc in gold if str(doc.id) not in predictions)
    if missing:
        raise ValueError(f"predictions are missing documents: {', '.join(missing)}")


def _entity_pairs(
    gold: Sequence[Mapping[str, Any]], pred: Sequence[Mapping[str, Any]]
) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    """Reserve identity/horizon matches, then pair by identity without dropping repeats."""

    def identity(entity: Mapping[str, Any]) -> tuple[Any, Any]:
        return entity.get("kind"), entity.get("canonical_id") or entity.get("unresolved_text")

    remaining_gold = set(range(len(gold)))
    remaining_pred = set(range(len(pred)))
    pairs = []
    for require_horizon in (True, False):
        for gold_index in sorted(remaining_gold):
            left = gold[gold_index]
            match = next(
                (
                    index
                    for index in sorted(remaining_pred)
                    if identity(left) == identity(pred[index])
                    and (
                        not require_horizon
                        or left.get("expected_horizon") == pred[index].get("expected_horizon")
                    )
                ),
                None,
            )
            if match is not None:
                pairs.append((left, pred[match]))
                remaining_gold.remove(gold_index)
                remaining_pred.remove(match)
    pairs.extend((gold[index], {}) for index in sorted(remaining_gold))
    pairs.extend(({}, pred[index]) for index in sorted(remaining_pred))
    return pairs


def evaluate_annotations(gold: Sequence[Any], predictions: Mapping[str, Any]) -> dict[str, Any]:
    """Score annotation fields with kappa for categorical and correlation for numeric data."""
    _require_prediction_coverage(gold, predictions)
    categorical: dict[str, tuple[list[Any], list[Any]]] = {
        field: ([], [])
        for field in (
            "event_type",
            "summary_en",
            "entity.kind",
            "entity.canonical_id",
            "entity.expected_horizon",
            "entity.direction",
            "entity.unresolved_text",
            "entity.evidence_quote",
        )
    }
    numeric: dict[str, tuple[list[float], list[float]]] = {
        field: ([], [])
        for field in ("surprise", "entity.magnitude", "entity.sentiment", "entity.confidence")
    }
    binary_expected: list[bool] = []
    binary_actual: list[bool] = []
    for doc in gold:
        expected = doc.annotation or {}
        row = predictions.get(doc.id, {})
        actual = row.get("annotation", row) if isinstance(row, Mapping) else {}
        if not isinstance(actual, Mapping):
            actual = {}
        for field in ("event_type",):
            if field in expected:
                categorical[field][0].append(expected[field])
                categorical[field][1].append(actual.get(field, "<missing>"))
        if "summary_en" in expected:
            categorical["summary_en"][0].append(expected["summary_en"])
            categorical["summary_en"][1].append(actual.get("summary_en", "<missing>"))
        if "is_new_information" in expected:
            binary_expected.append(bool(expected["is_new_information"]))
            binary_actual.append(actual.get("is_new_information") is True)
        if "surprise" in expected:
            numeric["surprise"][0].append(float(expected["surprise"]))
            numeric["surprise"][1].append(
                float(actual["surprise"]) if actual.get("surprise") is not None else 0.0
            )
        for left, right in _entity_pairs(expected.get("entities", []), actual.get("entities", [])):
            for field in ("kind", "expected_horizon"):
                if left.get(field) is not None or right.get(field) is not None:
                    key = f"entity.{field}"
                    categorical[key][0].append(left.get(field, "<missing>"))
                    categorical[key][1].append(right.get(field, "<missing>"))
            for field in ("canonical_id", "unresolved_text", "evidence_quote"):
                if left.get(field) is not None or right.get(field) is not None:
                    key = f"entity.{field}"
                    categorical[key][0].append(left.get(field, "<missing>"))
                    categorical[key][1].append(right.get(field, "<missing>"))
            if left.get("direction") is not None or right.get("direction") is not None:
                categorical["entity.direction"][0].append(left.get("direction", "<missing>"))
                categorical["entity.direction"][1].append(right.get("direction", "<missing>"))
            for field in ("magnitude", "sentiment", "confidence"):
                if left.get(field) is not None or right.get(field) is not None:
                    key = f"entity.{field}"
                    numeric[key][0].append(
                        float(left[field]) if left.get(field) is not None else 0.0
                    )
                    numeric[key][1].append(
                        float(right[field]) if right.get(field) is not None else 0.0
                    )
    result: dict[str, Any] = {}
    for field, (expected, actual) in categorical.items():
        result[field] = {
            "metric": "cohen_kappa",
            "value": _cohen_kappa(expected, actual),
            "total": len(expected),
        }
    for field, (expected, actual) in numeric.items():
        result[field] = {
            "metric": "pearson_correlation",
            "value": _pearson(expected, actual),
            "total": len(expected),
        }
    correct = sum(left == right for left, right in zip(binary_expected, binary_actual, strict=True))
    low, high = wilson_interval(correct, len(binary_expected))
    result["is_new_information"] = {
        "metric": "binary_accuracy",
        "correct": correct,
        "total": len(binary_expected),
        "accuracy": correct / len(binary_expected) if binary_expected else 0.0,
        "wilson_low": low,
        "wilson_high": high,
    }
    result["ranking_eligible"] = False
    return result
