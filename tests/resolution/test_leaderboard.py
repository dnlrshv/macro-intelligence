from __future__ import annotations

import json
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from mi.db.models import (
    Affiliation,
    Document,
    ForecastSighting,
    Institution,
    LeaderboardCell,
    Person,
    SightingTier,
    Source,
)
from mi.resolution import resolve
from mi.resolution.leaderboard import build_leaderboard, trials
from mi.resolution.pages import forecaster_page
from mi.scoring import DEFAULT_POLICY, leaderboard
from tests.resolution.conftest import forecast, prices, quote, target

pytestmark = pytest.mark.db


def sighting(db, f, tier, *, retrospective=False, publisher_id=None):
    with Session(db) as s, s.begin():
        src = Source(
            slug=f"fixture-{f.id}-{tier}",
            name="Reporting publisher",
            source_type="web",
            institution_id=publisher_id,
        )
        s.add(src)
        s.flush()
        doc = Document(source_id=src.id, clean_text="will rise", text_sha256="a" * 64)
        s.add(doc)
        s.flush()
        s.add(
            ForecastSighting(
                forecast_id=f.id,
                document_id=doc.id,
                sighting_tier=tier,
                char_start=0,
                char_end=9,
                quote="will rise",
                text_sha256="a" * 64,
                retrospective=retrospective,
            )
        )


def identity(db, name):
    with Session(db) as s, s.begin():
        p, i = Person(name=name), Institution(name=f"{name} research")
        s.add_all([p, i])
        s.flush()
        ids = p.id, i.id
    return ids


def test_materialized_dimensions_shrinkage_min_n_and_intervals_match_library(db):
    t = target(db)
    prices(db, t)
    people = [identity(db, name) for name in ("Currie", "Control", "Small sample")]
    for pidx, (person, institution) in enumerate(people):
        for j in range(1 if pidx == 2 else 6):
            made = pd.Timestamp("2020-01-01") + pd.Timedelta(days=j * 40)
            f = forecast(
                db,
                t,
                made=made.isoformat(),
                end=(made + pd.Timedelta(days=10)).isoformat(),
                person_id=person,
                institution_id=institution,
                direction=1 if (j + pidx) % 2 else -1,
            )
            sighting(
                db, f, SightingTier.PRIMARY_AUTHOR_DOC if j % 2 else SightingTier.THIRD_PARTY_QUOTE
            )
    resolve(db, as_of="2021-01-01")
    result = build_leaderboard(db, as_of="2021-01-01")
    assert result.cells > 0
    with Session(db) as s:
        frame = trials(s, as_of="2021-01-01")
        cells = s.scalars(select(LeaderboardCell)).all()
    assert {c.dimension for c in cells} == {
        "person",
        "institution",
        "topic",
        "region",
        "person_topic_region",
        "institution_topic_region",
    }
    assert {c.stratum for c in cells} >= {"all", "primary_author_doc", "third_party_quote"}
    actual = {
        c.data["person"]: c.data
        for c in cells
        if c.dimension == "person" and c.metric == "direction" and c.stratum == "all"
    }
    expected = leaderboard(frame[frame.metric == "direction"], by="person")
    for row in expected[expected.stratum == "all"].to_dict("records"):
        got = actual[row["person"]]
        for col in ("n", "ess", "raw_score", "shrunk_score", "eligible"):
            assert got[col] == row[col]
    small = actual[str(people[2][0])]
    assert small["n"] == 1 and small["eligible"] is False and small["rank"] is None
    large = actual[str(people[0][0])]
    assert large["n"] == large["ess"] == 6
    assert large["rank_lo"] <= large["rank"] <= large["rank_hi"]
    assert any(row["shrunk_score"] != row["raw_score"] for row in actual.values())
    assert large["min_n"] == DEFAULT_POLICY.min_n
    assert all(c.policy_version == DEFAULT_POLICY.policy_version for c in cells)
    assert all(c.as_of == pd.Timestamp("2021-01-01", tz="UTC") for c in cells)
    json.dumps([c.data for c in cells], allow_nan=False)
    assert build_leaderboard(db, as_of="2021-01-01") == result
    with Session(db) as s:
        assert s.scalar(select(func.count()).select_from(LeaderboardCell)) == result.cells


def test_soft_horizons_and_multiple_sightings_are_one_low_weight_trial(db):
    t = target(db)
    prices(db, t)
    f = forecast(db, t, end=None)
    sighting(db, f, SightingTier.PRIMARY_AUTHOR_DOC)
    sighting(db, f, SightingTier.THIRD_PARTY_QUOTE)
    resolve(db, as_of="2021-01-02")
    with Session(db) as s:
        frame = trials(s, as_of="2021-01-02")
    primary = frame[frame.metric == "direction"]
    assert len(primary) == 1
    row = primary.iloc[0]
    assert len(row.resolution_ids) == 3 and set(row.soft_scores) == {"3", "6", "12"}
    assert row.rank_score == pytest.approx(sum(row.soft_scores.values()) / 3)
    assert row.sighting_tier == "primary_author_doc"
    build_leaderboard(db, as_of="2021-01-02")
    with Session(db) as s:
        cell = s.scalar(
            select(LeaderboardCell).where(
                LeaderboardCell.dimension == "person",
                LeaderboardCell.metric == "direction",
                LeaderboardCell.stratum == "all",
            )
        )
    assert cell.data["n"] == cell.data["n_horizonless"] == 1
    assert cell.data["n_horizon"] == 0 and cell.data["sum_weight"] == 0.25


def test_partial_soft_trial_keeps_longest_policy_window_for_correlation(db):
    t = target(db)
    prices(db, t)
    forecast(db, t, end=None)
    resolve(db, as_of="2020-04-02")
    with Session(db) as s:
        frame = trials(s, as_of="2020-04-02")
    row = frame[frame.metric == "direction"].iloc[0]
    assert len(row.resolution_ids) == 1
    assert pd.Timestamp(row.resolve_at) == pd.Timestamp("2021-01-01", tz="UTC")


def test_explicit_price_trial_uses_scorers_observed_weekend_endpoint(db):
    t = target(db)
    f = forecast(db, t, end="2020-04-04")  # Saturday; terminal bar is Friday
    prices(
        db,
        t,
        anchors={"2020-01-01": 100, "2020-04-03": 120},
        missing_dates=("2020-04-04", "2020-04-05"),
    )
    resolve(db, as_of="2020-04-06")
    with Session(db) as s:
        frame = trials(s, as_of="2020-04-06")
    direction = frame[(frame.forecast_key == f.forecast_key) & (frame.metric == "direction")].iloc[
        0
    ]
    assert pd.Timestamp(direction.resolve_at) == pd.Timestamp("2020-04-03", tz="UTC")


def test_house_correlations_and_syndicated_sightings_reduce_effective_n(db):
    t = target(db)
    prices(db, t)
    p1, house = identity(db, "House")
    p2, _ = identity(db, "Other analyst")
    for person in (p1, p2):
        f = forecast(db, t, person_id=person, institution_id=house)
        sighting(db, f, SightingTier.PRIMARY_AUTHOR_DOC)
        sighting(db, f, SightingTier.THIRD_PARTY_QUOTE)
    resolve(db, as_of="2020-04-02")
    build_leaderboard(db, as_of="2020-04-02")
    with Session(db) as s:
        cell = s.scalar(
            select(LeaderboardCell).where(
                LeaderboardCell.dimension == "institution",
                LeaderboardCell.metric == "direction",
                LeaderboardCell.stratum == "all",
            )
        )
    assert cell.data["n"] == 2 and cell.data["ess"] == 1
    assert cell.data["rank_lo"] is None


def test_market_rows_are_deduplicated_across_humans_and_exposed_in_cells(db):
    t = target(db)
    prices(db, t)
    quote(db, t)
    for _ in range(3):
        forecast(db, t)
    resolve(db, as_of="2020-04-02")
    with Session(db) as s:
        frame = trials(s, as_of="2020-04-02")
    market = frame[frame.forecaster == "market:forward"]
    assert len(market) == 1
    assert market.iloc[0].sighting_tier == "market"
    build_leaderboard(db, as_of="2020-04-02")
    with Session(db) as s:
        cells = s.scalars(select(LeaderboardCell).where(LeaderboardCell.stratum == "market")).all()
    assert cells and all(c.data["n"] == 1 for c in cells)
    assert any(c.data.get("institution") == "market:forward" for c in cells)


def test_forecaster_page_record_calibration_open_calls_and_early_label(db):
    t = target(db)
    prices(db, t, anchors={"2020-01-01": 100, "2020-04-01": 80, "2020-07-01": 120})
    person, inst = identity(db, "Jeff Currie")
    f = forecast(db, t, person_id=person, institution_id=inst, probability=0.8)
    sighting(db, f, SightingTier.THIRD_PARTY_QUOTE)
    future = forecast(
        db,
        t,
        person_id=person,
        institution_id=inst,
        made="2020-08-01",
        end="2021-02-01",
        revision_of_id=f.id,
    )
    resolve(db, as_of="2020-08-02")
    page = forecaster_page(db, str(person), as_of="2020-08-02")
    assert [call["id"] for call in page["open_calls"]] == [str(future.id)]
    assert page["open_calls"][0]["revision_of_id"] == str(f.id)
    past = next(c for c in page["calls"] if c["id"] == str(f.id))
    assert past["label"] == "early" and past["status"] == "wrong"
    assert past["sightings"][0]["quote"] == "will rise"
    assert past["sightings"][0]["tier"] == "third_party_quote"
    assert past["probability"] == 0.8
    assert page["calibration"]["n"] == 1
    assert page["calibration"]["brier"] == pytest.approx(0.64)
    populated = [b for b in page["calibration"]["reliability"] if b["n"]]
    assert len(populated) == 1 and populated[0]["observed_freq"] == 0
    assert page["record"] and all(r["n"] == 1 for r in page["record"])
    json.dumps(page, allow_nan=False)


def test_person_affiliation_is_dated_and_reporting_publisher_is_not_forecaster(db):
    t = target(db)
    prices(db, t)
    person, old = identity(db, "Moving analyst")
    _, new = identity(db, "New house")
    with Session(db) as s, s.begin():
        s.add_all(
            [
                Affiliation(person_id=person, institution_id=old, valid_to=date(2020, 1, 1)),
                Affiliation(person_id=person, institution_id=new, valid_from=date(2020, 1, 2)),
            ]
        )
    f = forecast(db, t, person_id=person)
    sighting(db, f, SightingTier.THIRD_PARTY_QUOTE, publisher_id=new)
    resolve(db, as_of="2020-04-02")
    with Session(db) as s:
        frame = trials(s, as_of="2020-04-02")
    assert set(frame.institution) == {str(old)}
    assert forecaster_page(db, str(old), kind="institution", as_of="2020-04-02")["calls"]
    assert forecaster_page(db, str(new), kind="institution", as_of="2020-04-02")["calls"] == []


def test_page_counts_delisted_unresolvable_calls_and_historical_cutoff(db):
    t = target(db)
    f = forecast(db, t)
    resolve(db, as_of="2020-04-02")
    page = forecaster_page(db, str(f.person_id), as_of="2020-04-02")
    assert page["counts"] == {"unresolvable": 1}
    assert len(page["open_calls"]) == 1 and page["record"] == []
    prices(db, t)
    resolve(db, as_of="2020-04-03")
    assert forecaster_page(db, str(f.person_id), as_of="2020-04-02")["counts"] == {
        "unresolvable": 1
    }
    assert forecaster_page(db, str(f.person_id), as_of="2020-04-03")["open_calls"] == []


def test_policy_materializations_are_isolated_and_empty_build_removes_stale_cells(db):
    t = target(db)
    f = forecast(db, t)
    prices(db, t)
    resolve(db, as_of="2020-04-02")
    first = build_leaderboard(db, as_of="2020-04-02")
    other = replace(DEFAULT_POLICY, policy_version="resolution/other")
    resolve(db, as_of="2020-04-02", policy=other)
    second = build_leaderboard(db, as_of="2020-04-02", policy=other)
    assert first.cells == second.cells > 0
    with Session(db) as s:
        assert {c.policy_version for c in s.scalars(select(LeaderboardCell))} == {
            DEFAULT_POLICY.policy_version,
            other.policy_version,
        }
    empty = build_leaderboard(db, as_of="2019-01-01")
    assert empty.cells == empty.trials == 0
    with Session(db) as s:
        assert {c.policy_version for c in s.scalars(select(LeaderboardCell))} == {
            other.policy_version
        }
    assert forecaster_page(db, str(f.person_id), as_of="2019-01-01")["calls"] == []


def test_failed_materialization_preserves_previous_cells(db, monkeypatch):
    t = target(db)
    forecast(db, t)
    prices(db, t)
    resolve(db, as_of="2020-04-02")
    result = build_leaderboard(db, as_of="2020-04-02")

    def fail(*args, **kw):
        raise RuntimeError("statistical computation failed")

    monkeypatch.setattr("mi.resolution.leaderboard.leaderboard", fail)
    with pytest.raises(RuntimeError, match="statistical computation"):
        build_leaderboard(db, as_of="2020-04-03")
    with Session(db) as s:
        cells = s.scalars(select(LeaderboardCell)).all()
    assert len(cells) == result.cells
    assert all(c.as_of == pd.Timestamp("2020-04-02", tz="UTC") for c in cells)


def test_superseded_open_calls_are_retained_in_record_but_not_current_open_calls(db):
    from mi.db.models import Forecast

    t = target(db)
    f = forecast(db, t, end="2021-01-01")
    revised = forecast(
        db, t, made="2020-02-01", end="2021-02-01", person_id=f.person_id, revision_of_id=f.id
    )
    with Session(db) as s, s.begin():
        original = s.get(Forecast, f.id)
        original.superseded_by_id = revised.id
        original.superseded_at = pd.Timestamp("2020-02-01", tz="UTC")
    before = forecaster_page(db, str(f.person_id), as_of="2020-01-15")
    assert [r["id"] for r in before["open_calls"]] == [str(f.id)]
    after = forecaster_page(db, str(f.person_id), as_of="2020-03-01")
    assert [r["id"] for r in after["open_calls"]] == [str(revised.id)]
    assert len(after["calls"]) == 2
