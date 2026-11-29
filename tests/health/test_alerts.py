"""Alert thresholds: equality, missing backlog age, per-stage overrides, hook (no DB needed)."""

from __future__ import annotations

import math

import pytest

from mi.health import (
    STAGES,
    Alert,
    AlertThresholds,
    HealthReport,
    StageHealth,
    evaluate_alerts,
    run_alerts,
)
from tests.health.conftest import NOW

HOUR = 3600.0


def report(**ages: float | None) -> HealthReport:
    stages = tuple(
        StageHealth(
            stage=name,
            description="",
            eligible=10,
            processed=10 if ages.get(name) is None else 4,
            oldest_unprocessed_at=None,
            oldest_unprocessed_age_seconds=ages.get(name),
        )
        for name in STAGES
    )
    return HealthReport(generated_at=NOW, stages=stages, sources=())


def test_age_above_threshold_alerts() -> None:
    result = evaluate_alerts(report(parsed=2 * HOUR + 1), AlertThresholds(default_seconds=2 * HOUR))
    assert result.triggered
    (alert,) = result.alerts
    assert (alert.stage, alert.age_seconds, alert.threshold_seconds) == (
        "parsed",
        2 * HOUR + 1,
        2 * HOUR,
    )
    assert "parsed" in alert.message and (alert.processed, alert.eligible) == (4, 10)


def test_age_equal_to_threshold_does_not_alert() -> None:
    result = evaluate_alerts(report(parsed=2 * HOUR), AlertThresholds(default_seconds=2 * HOUR))
    assert not result.triggered and result.alerts == ()


def test_age_below_threshold_does_not_alert() -> None:
    assert not evaluate_alerts(
        report(parsed=HOUR), AlertThresholds(default_seconds=2 * HOUR)
    ).triggered


def test_missing_backlog_age_never_alerts_even_at_zero_threshold() -> None:
    result = evaluate_alerts(report(), AlertThresholds(default_seconds=0))
    assert not result.triggered
    assert result.checked == STAGES  # they were checked, just nothing to report


def test_zero_age_with_zero_threshold_does_not_alert() -> None:
    assert not evaluate_alerts(report(parsed=0.0), AlertThresholds(default_seconds=0)).triggered


def test_no_threshold_means_nothing_is_checked() -> None:
    result = evaluate_alerts(report(parsed=10_000 * HOUR), AlertThresholds())
    assert not result.triggered and result.checked == ()


def test_per_stage_threshold_overrides_default_and_can_disable() -> None:
    th = AlertThresholds(
        default_seconds=HOUR, per_stage_seconds={"parsed": 5 * HOUR, "scored": None}
    )
    rep = report(collected=2 * HOUR, parsed=2 * HOUR, scored=99 * HOUR)
    result = evaluate_alerts(rep, th)
    assert [a.stage for a in result.alerts] == ["collected"]
    assert "scored" not in result.checked


def test_alerts_come_in_stage_order() -> None:
    rep = report(scored=5 * HOUR, collected=5 * HOUR, triaged=5 * HOUR)
    result = evaluate_alerts(rep, AlertThresholds(default_seconds=HOUR))
    assert [a.stage for a in result.alerts] == ["collected", "triaged", "scored"]


def test_hook_called_once_per_alert() -> None:
    seen: list[Alert] = []
    rep = report(parsed=5 * HOUR, extracted=5 * HOUR, resolved=HOUR)
    result = run_alerts(rep, AlertThresholds(default_seconds=2 * HOUR), seen.append)
    assert seen == list(result.alerts)
    assert [a.stage for a in seen] == ["parsed", "extracted"]


def test_hook_not_called_without_alerts() -> None:
    seen: list[Alert] = []
    run_alerts(report(parsed=HOUR), AlertThresholds(default_seconds=2 * HOUR), seen.append)
    assert seen == []


def test_run_alerts_without_hook_is_pure() -> None:
    result = run_alerts(report(parsed=5 * HOUR), AlertThresholds(default_seconds=HOUR))
    assert result.triggered


def test_hook_errors_propagate() -> None:
    def boom(_: Alert) -> None:
        raise RuntimeError("pager down")

    with pytest.raises(RuntimeError, match="pager down"):
        run_alerts(report(parsed=5 * HOUR), AlertThresholds(default_seconds=HOUR), boom)


def test_threshold_validation() -> None:
    with pytest.raises(ValueError, match="unknown stage"):
        AlertThresholds(per_stage_seconds={"bogus": 1.0})
    with pytest.raises(ValueError, match=">= 0"):
        AlertThresholds(default_seconds=-1)
    with pytest.raises(ValueError, match=">= 0"):
        AlertThresholds(per_stage_seconds={"parsed": -5})


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_threshold_validation_rejects_non_finite(bad: float) -> None:
    # Accepted, NaN would never alert (every comparison with it is false) and inf can never be
    # exceeded, so the stage would be reported as checked yet stay silent at any backlog age.
    with pytest.raises(ValueError, match="finite"):
        AlertThresholds(default_seconds=bad)
    with pytest.raises(ValueError, match="finite"):
        AlertThresholds(default_seconds=HOUR, per_stage_seconds={"parsed": bad})


def test_alert_result_dict() -> None:
    result = evaluate_alerts(report(parsed=5 * HOUR), AlertThresholds(default_seconds=HOUR))
    data = result.to_dict()
    assert data["triggered"] is True
    assert data["alerts"][0]["stage"] == "parsed"
    assert data["alerts"][0]["message"]
