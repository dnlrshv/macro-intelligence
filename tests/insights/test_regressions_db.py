"""Database regressions for forecast and leaderboard selection in owner insights."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.core.ids import sha256_text
from mi.db.models import Forecast, ForecastType, LeaderboardCell, Thesis
from mi.insights import ReleaseEvent, parse_calendar
from mi.insights.repository import collect_insights, insights_for_topic
from mi.scoring.policy import DEFAULT_POLICY_VERSION
from tests.retrieval.factory import make_institution, make_person, make_target

NOW = datetime(2026, 10, 31, tzinfo=UTC)
pytestmark = pytest.mark.db


def forecast(session, target, direction, **kwargs):
    row = Forecast(
        forecast_key=f"fk1:{sha256_text(uuid.uuid4().hex)}",
        target_id=target.id,
        forecast_type=ForecastType.DIRECTION,
        direction=direction,
        made_at=kwargs.pop("made_at", NOW - timedelta(days=1)),
        **kwargs,
    )
    session.add(row)
    session.flush()
    return row


def score(
    session,
    identity,
    value,
    *,
    dimension="person",
    policy=DEFAULT_POLICY_VERSION,
    as_of=NOW,
    eligible=True,
    rank=1,
):
    row = LeaderboardCell(
        policy_version=policy,
        metric="direction",
        dimension=dimension,
        cell_key=json.dumps([str(identity)]),
        stratum="all",
        as_of=as_of,
        data={
            "shrunk_score": value,
            "eligible": eligible,
            "rank": rank,
            "n": 10 if eligible else 1,
        },
    )
    session.add(row)
    session.flush()
    return row


@pytest.mark.parametrize("dimension", ["person", "institution"])
@pytest.mark.parametrize("n_forecasters", [10, 20])
def test_independent_calls_do_not_multiply_eligible_forecaster_votes(
    briefs_conn, dimension, n_forecasters
):
    with Session(briefs_conn, expire_on_commit=False) as session, session.begin():
        target = make_target(session)
        owner = forecast(session, target, 1, forecaster_text="owner")
        session.add(Thesis(owner_id="alice", title="Up thesis", body="Up", forecast_id=owner.id))
        for rank in range(1, n_forecasters + 1):
            entity = (make_person if dimension == "person" else make_institution)(
                session, f"Rank {rank}"
            )
            identity = {f"{dimension}_id": entity.id}
            forecast(session, target, 1 if rank == 1 else -1, **identity)
            score(session, entity.id, 1 / rank, dimension=dimension, rank=rank)
            if rank == 2:
                runner_up_identity = identity
    before = collect_insights(briefs_conn, owner_id="alice", now=NOW)
    with Session(briefs_conn, expire_on_commit=False) as session, session.begin():
        for _ in range(99):
            forecast(session, target, -1, **runner_up_identity)
        calls = session.scalars(select(Forecast).where(Forecast.target_id == target.id)).all()
        assert len({call.forecast_key for call in calls}) == n_forecasters + 100
        assert all(call.revision_of_id is None and call.superseded_at is None for call in calls)
    after = collect_insights(briefs_conn, owner_id="alice", now=NOW)
    assert after.revisions == ()
    consensus = after.consensus[0]
    assert consensus.n_forecasts == n_forecasters + 100
    assert consensus.unweighted == before.consensus[0].unweighted
    assert consensus.skill_weighted == before.consensus[0].skill_weighted
    assert consensus.top_decile == before.consensus[0].top_decile
    assert consensus.top_decile == (1 if n_forecasters == 10 else 0)
    assert consensus.diverges == (n_forecasters == 10)
    assert after.thesis_invalidations == before.thesis_invalidations
    if n_forecasters == 10:
        assert after.thesis_invalidations == ()
        assert any("top decile +1.00" in message for message in after.messages())
        assert not any("contradicted" in message for message in after.messages())
    else:
        assert after.thesis_invalidations[0].contrary_forecasters == ("Rank 2",)


def test_independent_contrary_calls_are_attributed_once_per_id_not_name(briefs_conn):
    with Session(briefs_conn, expire_on_commit=False) as session, session.begin():
        target = make_target(session)
        owner = forecast(session, target, 1, forecaster_text="owner")
        session.add(Thesis(owner_id="alice", title="Up thesis", body="Up", forecast_id=owner.id))
        for rank in range(1, 21):
            person = make_person(session, "Same name" if rank <= 2 else f"Other {rank}")
            score(session, person.id, 1 / rank, rank=rank)
            for _ in range(100 if rank == 1 else 1):
                forecast(session, target, -1, person_id=person.id)
    report = collect_insights(briefs_conn, owner_id="alice", now=NOW)
    assert report.thesis_invalidations[0].contrary_forecasters == ("Same name", "Same name")
    assert report.thesis_invalidations[0].contrary_directions == (-1, -1)
    assert report.messages() == [
        "Owner thesis 'Up thesis' is contradicted by top-ranked forecasters: Same name, Same name."
    ]


def test_revision_leaves_vote_once_and_preserve_baseline_history(briefs_conn):
    with Session(briefs_conn, expire_on_commit=False) as session, session.begin():
        target = make_target(session)
        prior = forecast(
            session,
            target,
            -1,
            forecaster_text="Analyst",
            made_at=NOW - timedelta(days=3),
            conviction=0.9,
        )
        middle = forecast(
            session,
            target,
            0,
            forecaster_text="Analyst",
            made_at=NOW - timedelta(days=2),
            revision_of_id=prior.id,
        )
        current = forecast(session, target, 1, forecaster_text="Analyst", revision_of_id=middle.id)
        forecast(
            session,
            target,
            -1,
            forecaster_text="Analyst",
            made_at=NOW + timedelta(days=1),
            revision_of_id=current.id,
        )
    report = collect_insights(briefs_conn, owner_id="alice", now=NOW)
    consensus = report.consensus[0]
    assert consensus.n_forecasts == 1
    assert consensus.unweighted == consensus.skill_weighted == 1
    assert len(report.revisions) == 1
    assert report.revisions[0].alert.forecast_ids == (str(middle.id), str(current.id))
    assert report.revisions[0].baseline_n == 2
    assert report.revisions[0].baseline_up_rate == pytest.approx(0.25)
    earlier = collect_insights(briefs_conn, owner_id="alice", now=NOW - timedelta(days=2, hours=12))
    assert earlier.consensus[0].unweighted == -1


def test_future_supersession_does_not_hide_present_call(briefs_conn):
    with Session(briefs_conn, expire_on_commit=False) as session, session.begin():
        target = make_target(session)
        forecast(
            session, target, 1, forecaster_text="Analyst", superseded_at=NOW + timedelta(days=1)
        )
    assert collect_insights(briefs_conn, owner_id="alice", now=NOW).consensus[0].unweighted == 1


@pytest.mark.parametrize("period_key", ["period", "reference_period"])
def test_release_prenotes_exclude_expired_and_unrelated_period_forecasts(briefs_conn, period_key):
    with Session(briefs_conn, expire_on_commit=False) as session, session.begin():
        target = make_target(session)
        person = make_person(session, "Release analyst")
        score(session, person.id, 2)
        forecast(
            session,
            target,
            1,
            person_id=person.id,
            value_level=1,
            made_at=NOW - timedelta(days=40),
            horizon_end=NOW - timedelta(days=10),
        )
        forecast(
            session,
            target,
            1,
            person_id=person.id,
            value_level=99,
            horizon_end=NOW + timedelta(days=400),
            meta={period_key: "2027"},
        )
        forecast(
            session,
            target,
            1,
            person_id=person.id,
            value_level=3,
            horizon_end=NOW + timedelta(days=2),
            meta={period_key: "2026-10"},
        )
        target_id = target.id
    events = [ReleaseEvent("US CPI", "cpi", target_id, NOW + timedelta(days=3))]
    # With no reference period configured, dated calls must cover the release instant.
    undated = collect_insights(briefs_conn, owner_id="alice", now=NOW, calendar=events)
    assert undated.release_prenotes[0].consensus is None
    configured = [
        {
            "name": "US CPI",
            "kind": "cpi",
            "target_id": target_id,
            "release_at": NOW + timedelta(days=3),
            "reference_period": "2026-10",
        }
    ]
    report = collect_insights(
        briefs_conn, owner_id="alice", now=NOW, calendar=parse_calendar(configured)
    )
    note = report.release_prenotes[0]
    assert note.consensus == 3
    assert note.top_forecasters == (("Release analyst", 1, 3),)


@pytest.mark.parametrize("eligible,rank", [(False, None), (False, 1), (True, None)])
def test_unranked_cells_cannot_invalidate_theses(briefs_conn, eligible, rank):
    with Session(briefs_conn, expire_on_commit=False) as session, session.begin():
        target = make_target(session)
        person = make_person(session, "One observation")
        owner = forecast(session, target, 1, forecaster_text="owner")
        forecast(session, target, -1, person_id=person.id)
        session.add(Thesis(owner_id="alice", title="Up thesis", body="Up", forecast_id=owner.id))
        score(session, person.id, 10, eligible=eligible, rank=rank)
    report = collect_insights(briefs_conn, owner_id="alice", now=NOW)
    assert report.thesis_invalidations == ()
    assert report.consensus[0].top_decile is None
    assert report.consensus[0].skill_weighted == report.consensus[0].unweighted


@pytest.mark.parametrize("contaminant", ["other-policy", "future"])
def test_leaderboard_policy_and_evaluation_cutoff_are_isolated(briefs_conn, contaminant):
    with Session(briefs_conn, expire_on_commit=False) as session, session.begin():
        target = make_target(session)
        leader = make_person(session, "Leader")
        other = make_person(session, "Other")
        forecast(session, target, 1, person_id=leader.id)
        forecast(session, target, -1, person_id=other.id)
        forecast(session, target, -1, forecaster_text="Unranked")
        leader_cell = score(session, leader.id, 1.2)
        score(session, other.id, 0.5)
    before = collect_insights(briefs_conn, owner_id="alice", now=NOW).consensus
    with Session(briefs_conn, expire_on_commit=False) as session, session.begin():
        if contaminant == "other-policy":
            score(session, leader.id, -5, policy="old-policy")
        else:
            cell = session.get(LeaderboardCell, leader_cell.id)
            cell.as_of = NOW + timedelta(days=1)
            cell.data = {"shrunk_score": -5, "eligible": True, "rank": 1}
    after = collect_insights(briefs_conn, owner_id="alice", now=NOW).consensus
    if contaminant == "other-policy":
        assert after == before
        selected = collect_insights(
            briefs_conn, owner_id="alice", now=NOW, policy_version="old-policy"
        ).consensus[0]
        assert selected.skill_weighted < -0.9
        assert selected.top_decile == 1
    else:
        assert after[0].skill_weighted == pytest.approx((1 - 1 - 1.6487212707) / (2 + 1.6487212707))
        assert after[0].top_decile == -1
    assert before[0].diverges


@pytest.mark.parametrize("dimension", ["person", "institution"])
def test_forecaster_names_reach_alerts_prenotes_and_brief_insights(
    briefs_conn, monkeypatch, dimension
):
    with Session(briefs_conn, expire_on_commit=False) as session, session.begin():
        target = make_target(session)
        entity = (make_person if dimension == "person" else make_institution)(
            session, "Named forecaster"
        )
        identity = {f"{dimension}_id": entity.id}
        prior = forecast(session, target, 1, **identity, made_at=NOW - timedelta(days=3))
        forecast(session, target, -1, **identity, revision_of_id=prior.id, value_level=3)
        owner = forecast(session, target, 1, forecaster_text="owner")
        session.add(Thesis(owner_id="alice", title="Up thesis", body="Up", forecast_id=owner.id))
        score(session, entity.id, 2, dimension=dimension)
        target_id, entity_id = target.id, str(entity.id)
    events = [ReleaseEvent("CPI", "cpi", target_id, NOW + timedelta(days=2))]
    report = collect_insights(briefs_conn, owner_id="alice", now=NOW, calendar=events)
    assert "Named forecaster revised" in report.revisions[0].alert.message
    assert report.revisions[0].alert.forecaster_id == entity_id
    assert report.thesis_invalidations[0].contrary_forecasters == ("Named forecaster",)
    assert report.release_prenotes[0].top_forecasters[0][0] == "Named forecaster"
    assert all(entity_id not in message for message in report.messages())
    monkeypatch.setattr("mi.insights.repository.collect_insights", lambda *a, **kw: report)
    lines = insights_for_topic(briefs_conn, owner_id="alice", topic=target_id)
    assert any("Named forecaster revised" in line for line in lines)
    assert any("challenged by Named forecaster" in line for line in lines)
    assert any("Named forecaster: down" in line for line in lines)
    assert all(entity_id not in line for line in lines)


def test_same_named_forecasters_keep_distinct_identities_and_skill(briefs_conn):
    with Session(briefs_conn, expire_on_commit=False) as session, session.begin():
        target = make_target(session)
        first = make_person(session, "Same name")
        second = make_person(session, "Same name")
        old = forecast(session, target, 1, person_id=first.id, made_at=NOW - timedelta(days=3))
        forecast(session, target, 1, person_id=second.id, made_at=NOW - timedelta(days=2))
        forecast(session, target, -1, person_id=first.id, revision_of_id=old.id)
        score(session, first.id, 2)
        score(session, second.id, 1)
    report = collect_insights(briefs_conn, owner_id="alice", now=NOW)
    assert report.consensus[0].n_forecasts == 2
    assert report.consensus[0].skill_weighted == pytest.approx(-0.46211715726)
    assert report.revisions[0].baseline_n == 1
    assert report.revisions[0].alert.forecaster_id == str(first.id)
    assert "Same name revised" in report.revisions[0].alert.message


@pytest.mark.parametrize("fallback", ["Unmapped name", None])
def test_missing_registry_name_falls_back_to_text_then_identity(briefs_conn, fallback):
    with Session(briefs_conn, expire_on_commit=False) as session, session.begin():
        target = make_target(session)
        person = make_person(session, "")
        prior = forecast(
            session,
            target,
            1,
            person_id=person.id,
            forecaster_text=fallback,
            made_at=NOW - timedelta(days=3),
        )
        forecast(
            session,
            target,
            -1,
            person_id=person.id,
            forecaster_text=fallback,
            revision_of_id=prior.id,
        )
    report = collect_insights(briefs_conn, owner_id="alice", now=NOW)
    assert report.revisions[0].alert.message.startswith(f"{fallback or person.id} revised")
