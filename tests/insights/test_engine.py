from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from mi.insights import (
    ForecastCall,
    ReleaseEvent,
    evaluate_consensus,
    evaluate_revisions,
    evaluate_theses,
    parse_calendar,
    release_prenotes,
)

NOW = datetime(2026, 10, 31, tzinfo=UTC)


def call(
    id: str,
    direction: int,
    *,
    forecaster: str = "f1",
    target: str = "US.CPI.YOY",
    skill: float | None = 0.0,
    made_at: datetime = NOW,
    **kwargs,
) -> ForecastCall:
    return ForecastCall(id, target, forecaster, direction, made_at, skill=skill, **kwargs)


def test_consensus_calculates_unweighted_skill_weighted_and_top_decile_divergence():
    values = [
        call("owner", -1, forecaster="owner", skill=-1),
        call("a", -1, forecaster="a", skill=0.1),
        call("b", -1, forecaster="b", skill=0.2),
        call("c", 1, forecaster="c", skill=3.0),
    ]
    insight = evaluate_consensus(values)[0]
    assert insight.target_id == "US.CPI.YOY"
    assert insight.n_forecasts == 4
    assert insight.unweighted == pytest.approx(-0.5)
    assert insight.skill_weighted > -0.5
    assert insight.top_decile == 1
    assert insight.diverges
    assert insight.directions == {"down": 3, "flat": 0, "up": 1}


def test_consensus_ignores_inactive_and_non_directional_forecasts():
    values = [
        call("active", 1),
        call("superseded", -1, active=False),
        ForecastCall("level", "US.CPI.YOY", "f2", None, NOW, value_level=3.0),
    ]
    rows = evaluate_consensus(values)
    assert len(rows) == 1 and rows[0].unweighted == 1 and rows[0].n_forecasts == 1


def test_unranked_forecasters_do_not_fabricate_a_top_decile_signal():
    insight = evaluate_consensus([call("a", 1, skill=None), call("b", -1, skill=None)])[0]
    assert insight.top_decile is None
    assert not insight.diverges


def test_revision_alert_uses_revision_link_baseline_bias_and_capitulation():
    history = [call(f"old-{i}", -1, made_at=NOW - timedelta(days=20 - i)) for i in range(8)]
    prior = call("prior", -1, made_at=NOW - timedelta(days=2), conviction=0.9)
    revised = call("revised", 1, made_at=NOW, revision_of_id="prior")
    results = evaluate_revisions([*history, prior, revised])
    assert len(results) == 1
    result = results[0]
    assert result.alert.kind == "capitulation"
    assert result.alert.forecast_ids == ("prior", "revised")
    assert result.baseline_n == 9
    assert result.baseline_up_rate == pytest.approx(1 / 11)
    assert result.surprise_z is not None and result.surprise_z > 0
    assert result.capitulation


def test_revision_requires_linked_same_forecaster_and_target():
    prior = call("prior", -1)
    wrong_forecaster = call("a", 1, forecaster="else", revision_of_id="prior")
    wrong_target = call("b", 1, target="SPX", revision_of_id="prior")
    assert evaluate_revisions([prior, wrong_forecaster, wrong_target]) == []


def test_active_owner_forecast_is_invalidated_by_top_ranked_contrary_call():
    owner = call("thesis-call", 1, forecaster="owner", skill=None)
    another_owner = call("other-owner", -1, forecaster="owner", skill=100)
    leaders = [call(f"leader-{i}", -1, forecaster=f"top-{i}", skill=4 - i) for i in range(10)]
    theses = [{"id": "t1", "title": "Inflation stays high", "forecast_id": "thesis-call"}]
    result = evaluate_theses(theses, [owner, another_owner, *leaders])
    assert len(result) == 1
    assert result[0].thesis_id == "t1"
    assert result[0].contrary_forecasters == ("top-0",)
    assert (
        evaluate_theses([{**theses[0], "status": "closed"}], [owner, another_owner, *leaders]) == []
    )


def test_release_prenote_uses_config_calendar_consensus_and_top_forecasters():
    events = parse_calendar(
        [
            {
                "name": "US CPI",
                "kind": "cpi",
                "target_id": "US.CPI.YOY",
                "release_at": (NOW + timedelta(days=2)).isoformat(),
                "consensus": 2.8,
            }
        ]
    )
    calls = [
        call("best", 1, forecaster="Top forecaster", skill=3, value_level=3.1),
        call("other", -1, forecaster="Other forecaster", skill=1, value_level=2.7),
    ]
    notes = release_prenotes(events, calls, now=NOW)
    assert len(notes) == 1
    assert notes[0].consensus == 2.8
    assert notes[0].top_forecasters[0] == ("Top forecaster", 1, 3.1)
    assert "consensus 2.8" in notes[0].message
    assert "Top forecaster: up, 3.1" in notes[0].message
    assert release_prenotes(events, calls, now=NOW + timedelta(days=8)) == []


@pytest.mark.parametrize("kind", ["cpi", "nfp", "central_bank"])
def test_release_calendar_accepts_each_required_release_kind(kind: str):
    event = ReleaseEvent("release", kind, "TARGET", NOW)
    assert event.kind == kind


def test_release_calendar_rejects_unknown_types_and_timezone_free_times():
    with pytest.raises(ValueError, match="release kind"):
        ReleaseEvent("jobs", "payrolls", "US.NFP", NOW)
    with pytest.raises(ValueError, match="timezone"):
        parse_calendar(
            [{"name": "CPI", "kind": "cpi", "target_id": "x", "release_at": "2026-11-01T08:30"}]
        )
