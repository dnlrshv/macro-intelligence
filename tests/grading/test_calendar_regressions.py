"""Calendar identity is part of the estimand, aggregation and dependence clock."""

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from mi.grading.engine import aggregate, grade
from mi.grading.report import markdown
from mi.labels.calendars import MOEX_2026, US_2025_2026
from tests.grading.test_engine import calendar, plan, rows


def test_unused_exchange_holidays_cannot_change_context_inference():
    us, moex = US_2025_2026, MOEX_2026
    cfg = plan(
        calendar_versions=(us.version, moex.version),
        horizons=(5,),
        test_sessions=180,
        min_dates=20,
    )
    rng = np.random.default_rng(57)
    data = [
        rows(1)[0]
        | {
            "document_id": str(i),
            "story": str(i),
            "calendar": us.version,
            "anchor": at,
            "horizon": 5,
            "asset": "SPX",
            "context": True,
            "surprise": float(rng.normal()),
            "outcome": float(rng.normal()),
        }
        for i, at in enumerate(us.opens)
        if date(2026, 1, 1) <= at.date() < date(2026, 9, 1)
    ]
    calendars = {us.version: list(us.opens), moex.version: list(moex.opens)}
    report = grade(data, calendars, cfg)
    # Same declared family, different unused holiday schedule: every metric, including
    # non-null CIs/p-values, must be identical. This isolates dependence from multiplicity.
    alternate = {**calendars, moex.version: list(us.opens)}
    assert grade(data, alternate, cfg)["metrics"] == report["metrics"]
    metric = next(
        m
        for m in report["metrics"]
        if m["calendar"] == us.version
        and m["stratum"] == "prospective"
        and m["field"] == "surprise"
        and m["asset"] == "SPX"
    )
    assert metric["n_blocks"] >= 20
    assert 0 < metric["ess"] < metric["n"]
    assert metric["ci_low"] is not None and metric["p_value"] is not None
    single = grade(
        data,
        {us.version: list(us.opens)},
        plan(
            calendar_versions=(us.version,),
            horizons=(5,),
            test_sessions=180,
            min_dates=20,
        ),
    )
    single_metric = next(
        m
        for m in single["metrics"]
        if m["stratum"] == "prospective" and m["field"] == "surprise" and m["asset"] == "SPX"
    )
    for key in ("n_blocks", "ess", "score", "p_value"):
        assert metric[key] == single_metric[key]
    assert report["family_size"] == 2 * single["family_size"]


@pytest.mark.parametrize("n_assets", [2, 4])
def test_cross_sections_and_minimum_counts_are_per_calendar(n_assets):
    opens = calendar()
    other = [at.astimezone(ZoneInfo("America/New_York")) + timedelta(hours=15) for at in opens]
    # The same asset/story IDs on two calendars must survive both stages of aggregation.
    first = [r for r in rows() if int(r["asset"][1:]) < n_assets]
    second = [
        r
        | {
            "calendar": "other",
            "anchor": other[i // n_assets],
            "outcome": -r["outcome"],
            # Two disjoint underpowered markets cannot reach the threshold by pooling.
            # In the supported case, reuse IDs to expose aggregation collisions too.
            "asset": "B" + r["asset"][1:] if n_assets == 2 else r["asset"],
        }
        for i, r in enumerate(first)
    ]
    cells = aggregate([*first, *second])
    assert len(cells) == len(first) + len(second)
    report = grade(
        [*first, *second],
        {"test": opens, "other": other},
        plan(calendar_versions=("test", "other")),
    )
    if n_assets < 3:
        assert report["daily_ic"] == []
        assert all(m["score"] is None for m in report["metrics"])
    else:
        assert {d["calendar"] for d in report["daily_ic"]} == {"test", "other"}
        assert all(d["n_assets"] == n_assets for d in report["daily_ic"])
        assert all(
            d["ic"] == pytest.approx(1 if d["calendar"] == "test" else -1)
            for d in report["daily_ic"]
        )
        assert {
            m["calendar"]: m["score"]
            for m in report["metrics"]
            if m["stratum"] == "prospective"
            and m["field"] == "surprise"
            and m["kind"] == "cross_section"
        } == {"test": 1.0, "other": -1.0}
    assert report["family_size"] == 24
    rendered = markdown(report)
    assert "| Calendar |" in rendered and "other" in rendered


@pytest.mark.parametrize("zone,accepted", [("Europe/Moscow", True), ("America/New_York", False)])
def test_equivalent_evaluation_instants_use_calendar_local_end(zone, accepted):
    clocks = [datetime.fromisoformat(s) for s in ("2027-01-01T01:00+03:00", "2026-12-31T22:00Z")]
    configs = [plan(end=date(2027, 1, 1), evaluated_at=clock) for clock in clocks]
    assert configs[0] == configs[1]
    opens = [at.astimezone(ZoneInfo(zone)) for at in calendar()]
    for cfg in configs:
        if accepted:
            assert grade([], {"test": opens}, cfg)["holdout"] == "sealed"
        else:
            with pytest.raises(ValueError, match="local end"):
                grade([], {"test": opens}, cfg)


def test_engine_normalizes_utc_anchors_before_local_holdout_filter():
    zone = ZoneInfo("Pacific/Kiritimati")
    opens = [datetime(2026, 9, 1, 0, 30, tzinfo=zone) + timedelta(days=i) for i in range(40)]
    sealed = rows(1)[0] | {"anchor": opens[30].astimezone(UTC), "outcome": float("nan")}
    cfg = plan(min_train_sessions=1, test_sessions=40, horizons=(1,))
    assert grade([sealed | {"horizon": 1}], {"test": opens}, cfg) == grade([], {"test": opens}, cfg)
