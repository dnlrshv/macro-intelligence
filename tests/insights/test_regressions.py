from __future__ import annotations

from datetime import datetime, timedelta
from math import exp

import pytest

from mi.insights import (
    ReleaseEvent,
    ThesisInsight,
    evaluate_consensus,
    evaluate_theses,
    release_prenotes,
)
from mi.insights.repository import InsightsReport
from tests.insights.test_engine import NOW, call


@pytest.mark.parametrize("n_forecasters", [10, 20])
def test_prolific_runner_up_cannot_expand_or_dominate_top_decile(n_forecasters):
    owner = call("owner", 1, forecaster="owner", skill=None)
    leaders = [
        call(
            f"rank-{rank}-call-{i}",
            1 if rank == 1 else -1,
            forecaster=f"rank-{rank}",
            skill=1 / rank,
        )
        for rank in range(1, n_forecasters + 1)
        for i in range(100 if rank == 2 else 1)
    ]
    calls = [owner, *leaders]
    consensus = evaluate_consensus(calls)[0]
    assert consensus.n_forecasts == n_forecasters + 100
    assert consensus.unweighted == pytest.approx((3 - n_forecasters) / (n_forecasters + 1))
    assert consensus.top_decile == (1 if n_forecasters == 10 else 0)
    assert consensus.diverges == (n_forecasters == 10)
    invalidations = evaluate_theses([{"id": "thesis", "forecast_id": "owner"}], calls)
    if n_forecasters == 10:
        assert invalidations == []
    else:
        assert invalidations[0].contrary_forecasters == ("rank-2",)
        assert invalidations[0].contrary_directions == (-1,)


@pytest.mark.parametrize("repetitions", [1, 100])
def test_consensus_averages_current_calls_per_identity_before_weighting(repetitions):
    calls = [
        call(f"mixed-up-{i}", 1, forecaster="mixed", skill=2) for i in range(3 * repetitions)
    ] + [call(f"mixed-down-{i}", -1, forecaster="mixed", skill=2) for i in range(repetitions)]
    calls += [
        call("other", -1, forecaster="other", skill=1),
        call("unranked", 1, forecaster="unranked", skill=None),
        call("inactive", -1, forecaster="mixed", skill=2, active=False),
        call("other-target", -1, forecaster="mixed", target="OTHER", skill=2),
    ]
    result = next(row for row in evaluate_consensus(calls) if row.target_id == "US.CPI.YOY")
    assert result.unweighted == pytest.approx(1 / 6)
    assert result.skill_weighted == pytest.approx(
        (0.5 * exp(2) - exp(1) + 1) / (exp(2) + exp(1) + 1)
    )
    assert result.top_decile == 0.5
    assert evaluate_consensus(reversed(calls)) == evaluate_consensus(calls)


@pytest.mark.parametrize("owner_direction", [-1, 0, 1])
def test_conflicting_calls_neutralize_forecaster_stance(owner_direction):
    owner = call("owner", owner_direction, forecaster="owner", skill=None)
    calls = [call("up", 1, skill=2), call("down", -1, skill=2)]
    consensus = evaluate_consensus(calls)[0]
    assert consensus.unweighted == consensus.skill_weighted == consensus.top_decile == 0
    assert not consensus.diverges
    results = evaluate_theses([{"forecast_id": "owner"}], [owner, *calls])
    assert bool(results) == (owner_direction != 0)
    if results:
        assert results[0].contrary_directions == (0,)


def test_partially_conflicting_up_calls_still_agree_with_up_thesis():
    owner = call("owner", 1, forecaster="owner", skill=None)
    calls = [call("up-1", 1), call("up-2", 1), call("down", -1)]
    assert evaluate_theses([{"forecast_id": "owner"}], [owner, *calls]) == []


def test_contrary_attribution_is_unique_by_identity_and_keeps_same_named_people():
    owner = call("owner", 1, forecaster="owner", skill=None)
    leaders = [
        call(
            f"rank-{rank}-call-{i}",
            -1,
            forecaster=f"rank-{rank}",
            forecaster_name="Same name" if rank <= 2 else f"Other {rank}",
            skill=1 / rank,
        )
        for rank in range(1, 21)
        for i in range(100 if rank == 1 else 1)
    ]
    results = evaluate_theses([{"id": "thesis", "forecast_id": "owner"}], [owner, *leaders])
    assert results[0].contrary_forecasters == ("Same name", "Same name")
    assert results[0].contrary_directions == (-1, -1)
    report = InsightsReport((), (), tuple(results), (), {})
    assert report.messages() == [
        "Owner thesis 'Owner thesis' is contradicted by top-ranked forecasters: Same name, Same name."
    ]


def test_tied_skill_selection_is_deterministic_by_identity():
    owner = call("owner", 1, forecaster="owner", skill=None)
    calls = [call("b", -1, forecaster="b"), call("a", 1, forecaster="a")]
    for ordered in (calls, list(reversed(calls))):
        assert evaluate_consensus(ordered)[0].top_decile == 1
        assert evaluate_theses([{"forecast_id": "owner"}], [owner, *ordered]) == []


@pytest.mark.parametrize("thesis_direction", [-1, 0, 1])
@pytest.mark.parametrize("leader_direction", [-1, 0, 1])
def test_thesis_contradiction_direction_matrix(thesis_direction, leader_direction):
    """Up, flat and down are mutually exclusive stances; only agreement is safe."""
    owner = call("owner", thesis_direction, forecaster="owner", skill=None)
    leader = call("leader", leader_direction, forecaster="Leader", skill=2)
    results = evaluate_theses([{"id": "thesis", "forecast_id": "owner"}], [owner, leader])
    assert bool(results) == (leader_direction != thesis_direction)
    if results:
        assert results[0].contrary_directions == (leader_direction,)


def test_thesis_alert_messages_follow_target_exposure_priority():
    low = ThesisInsight("low", "Low exposure", "LOW", ("Analyst A",), (-1,))
    high = ThesisInsight("high", "High exposure", "HIGH", ("Analyst B",), (-1,))
    report = InsightsReport((), (), (low, high), (), {"LOW": 1, "HIGH": 9})
    assert report.messages() == [
        "Owner thesis 'High exposure' is contradicted by top-ranked forecasters: Analyst B.",
        "Owner thesis 'Low exposure' is contradicted by top-ranked forecasters: Analyst A.",
    ]
    assert report.to_dict()["alerts"] == report.messages()


def test_release_prenotes_reject_expired_horizons():
    event = ReleaseEvent("CPI", "cpi", "US.CPI.YOY", NOW + timedelta(days=2))
    expired = call(
        "expired",
        1,
        value_level=1,
        made_at=NOW - timedelta(days=30),
        horizon_end=NOW - timedelta(days=1),
    )
    current = call("current", 1, value_level=3, horizon_end=event.release_at)
    note = release_prenotes([event], [expired, current], now=NOW)[0]
    assert note.consensus == 3
    assert note.top_forecasters == (("f1", 1, 3),)


@pytest.mark.parametrize(
    "period,alias,horizon",
    [
        ("2026-10", "2026M10", "2026-10-31"),
        ("2026-10", "2026-10-01", "2026-10-31"),
        ("2026Q3", "2026-Q3", "2026-09-30"),
        ("2026", "2026", "2026-12-31"),
        ("2026-11-02", "2026-11-02", "2026-11-02"),
    ],
)
def test_release_reference_period_matching_uses_exact_period_bounds(period, alias, horizon):
    event = ReleaseEvent(
        "CPI", "cpi", "US.CPI.YOY", NOW + timedelta(days=3), reference_period=period
    )
    explicit = call("explicit", 1, reference_period=alias, value_level=3)
    inferred = call(
        "inferred",
        1,
        horizon_end=datetime.fromisoformat(horizon + "T00:00:00+00:00"),
        made_at=NOW - timedelta(days=60),
        value_level=3,
    )
    unknown = call("unknown", -1, value_level=99)
    unrelated = call("unrelated", -1, reference_period="2027", value_level=99)
    note = release_prenotes([event], [explicit, inferred, unknown, unrelated], now=NOW)[0]
    assert note.consensus == 3
    assert len(note.top_forecasters) == 2
