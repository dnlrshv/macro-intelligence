from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from mi.grading.engine import aggregate, grade, split_membership
from mi.grading.schema import Cohort, GradingPlan


def plan(**updates):
    values = {
        "start": date(2026, 1, 1),
        "end": date(2026, 12, 31),
        "evaluated_at": datetime(2027, 1, 1, tzinfo=UTC),
        "vintage_id": "00000000-0000-0000-0000-000000000001",
        "policy_version": "test",
        "calendar_versions": ("test",),
        "horizons": (3,),
        "cohorts": (
            Cohort(name="seat", seat_revision="rev", template_sha="a" * 64, schema_version="v1"),
        ),
        "min_train_sessions": 10,
        "test_sessions": 20,
        "min_cross_section": 3,
        "min_dates": 3,
        "min_coverage": 0.5,
        "bootstrap_reps": 199,
        "context_assets": ("SPX",),
    }
    return GradingPlan(**(values | updates))


def calendar():
    # Deliberate multi-day session gaps: embargo must count sessions, not days.
    return [datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=3 * i) for i in range(130)]


def rows(n=75):
    opens = calendar()
    return [
        {
            "document_id": f"{i:03}-{a}",
            "story": f"{i}-{a}",
            "cohort": "seat",
            "stratum": "prospective",
            "calendar": "test",
            "anchor": opens[i],
            "horizon": 3,
            "asset": f"A{a}",
            "context": False,
            "direction_magnitude": float(a),
            "sentiment": float(a) / 3,
            "surprise": float(a),
            "outcome": float(a) ** 2,
            "unit": "fraction",
        }
        for i in range(n)
        for a in range(4)
    ]


def test_story_reposts_collapse_before_date_asset_seat_mean():
    data = rows(1)[:1]
    other = data[0] | {"document_id": "other", "story": "other", "direction_magnitude": -1.0}
    repost = data[0] | {
        "document_id": "repost",
        "anchor": calendar()[1],
        "direction_magnitude": 3.0,
    }
    cells = aggregate([*data, other, repost])
    assert len(cells) == 1
    assert cells[0]["direction_magnitude"] == -0.5
    assert cells[0]["stories"] == 2
    assert cells[0]["anchor"] == calendar()[0]


def test_purged_walk_forward_embargo_uses_sessions_and_seals_final_quarter():
    cfg, opens = plan(), calendar()
    # split 0: train positions <10; purge endpoints >=10; embargo positions 10..12;
    # validation 13..29, with endpoints >=30 purged.
    assert split_membership(opens[6], 3, opens, cfg) == (0, "train")
    assert split_membership(opens[7], 3, opens, cfg) is None
    assert split_membership(opens[10], 3, opens, cfg) is None
    assert split_membership(opens[12], 3, opens, cfg) is None
    assert split_membership(opens[13], 3, opens, cfg) == (0, "test")
    assert split_membership(opens[26], 3, opens, cfg) == (0, "test")
    assert split_membership(opens[27], 3, opens, cfg) is None
    assert split_membership(datetime(2026, 10, 1, tzinfo=UTC), 3, opens, cfg) is None
    result = grade(rows(100), {"test": opens}, cfg)
    assert result["holdout_start"] == "2026-10-01"
    assert all(d["trade_date"] < "2026-10-01" for d in result["daily_ic"])
    assert result["splits"][0]["train_sessions"] == 10
    # Arbitrarily changed sealed outcomes cannot change any report content.
    altered = [
        r | {"outcome": float("nan")} if r["anchor"].date() >= date(2026, 10, 1) else r
        for r in rows(100)
    ]
    assert grade(altered, {"test": opens}, cfg) == result


def test_per_date_rank_ic_fields_horizons_and_context_pooled_raw_correlation():
    cfg, opens = plan(horizons=(1, 3)), calendar()
    data = rows()
    data += [r | {"horizon": 1, "sentiment": -r["sentiment"]} for r in rows()]
    # Context raw reactions, separated from equity excess returns.
    data += [
        dict(r, asset="SPX", context=True, outcome=r["surprise"] ** 2)
        for r in rows()
        if r["asset"] == "A0"
    ]
    # Give context a time-varying, nonlinear outcome.
    for i, r in enumerate(data):
        if r["context"]:
            r.update(surprise=float(i % 9), outcome=float(i % 9) ** 2)
    report = grade(data, {"test": opens}, cfg)
    daily = report["daily_ic"]
    assert daily and all(d["n_assets"] == 4 for d in daily)
    assert all(
        d["ic"] == pytest.approx(-1 if d["field"] == "sentiment" and d["horizon"] == 1 else 1)
        for d in daily
    )
    metrics = report["metrics"]
    assert {m["field"] for m in metrics} == {"direction_magnitude", "sentiment", "surprise"}
    assert {m["horizon"] for m in metrics} == {1, 3}
    pooled = next(
        m
        for m in metrics
        if m["kind"] == "context"
        and m["stratum"] == "prospective"
        and m["field"] == "surprise"
        and m["horizon"] == 3
    )
    assert pooled["asset"] == "SPX"
    eligible_positions = [*range(13, 27), *range(33, 47), *range(53, 67), 73, 74]
    context_signal = np.array([(600 + i) % 9 for i in eligible_positions], dtype=float)
    expected = np.corrcoef(context_signal, context_signal**2)[0, 1]
    assert pooled["score"] == pytest.approx(expected)
    assert 0.9 < pooled["score"] < 0.99
    assert pooled["outcome"] == "raw"
    assert pooled["candidate_dates"] == pooled["n_dates"] == len(eligible_positions)
    assert pooled["dates_below_min_cross_section"] == pooled["dates_degenerate"] == 0


def test_predeclared_coverage_missing_seat_minimum_cross_section_and_strata():
    cfg, opens = plan(), calendar()
    data = rows()
    # An absent/failed annotation is an abstention, not zero sentiment.
    for r in data:
        if r["asset"] in {"A0", "A1", "A2"}:
            r["sentiment"] = None
    data += [
        r | {"stratum": "retrospective", "direction_magnitude": -r["direction_magnitude"]}
        for r in rows()
    ]
    cfg = cfg.model_copy(
        update={
            "cohorts": (
                *cfg.cohorts,
                Cohort(
                    name="absent",
                    seat_revision="missing",
                    template_sha="b" * 64,
                    schema_version="v1",
                ),
            )
        }
    )
    report = grade(data, {"test": opens}, cfg)
    metric = next(
        m
        for m in report["metrics"]
        if m["cohort"] == "seat"
        and m["field"] == "sentiment"
        and m["kind"] == "cross_section"
        and m["stratum"] == "prospective"
    )
    assert metric["coverage"] == 0.25
    assert metric["eligible"] is False and metric["score"] is None
    assert metric["abstentions"] * 4 == metric["opportunities"] * 3
    assert not any(
        d["field"] == "sentiment" and d["stratum"] == "prospective" for d in report["daily_ic"]
    )
    absent = [m for m in report["metrics"] if m["cohort"] == "absent"]
    assert absent and all(m["score"] is None and not m["eligible"] for m in absent)
    signs = {
        m["stratum"]: m["score"]
        for m in report["metrics"]
        if m["cohort"] == "seat"
        and m["field"] == "direction_magnitude"
        and m["kind"] == "cross_section"
    }
    assert signs == {"prospective": 1.0, "retrospective": -1.0}


def test_ess_block_bootstrap_and_multiple_comparison_control(monkeypatch):
    from importlib import import_module

    lb = import_module("mi.scoring.leaderboard")

    calls = {"ess": 0, "bootstrap": 0}
    original_ess, original_bootstrap = lb.effective_sample_size, lb.block_bootstrap_indices
    original_quantile = np.quantile
    quantiles = []

    def quantile(values, q):
        quantiles.append(q)
        return original_quantile(values, q)

    monkeypatch.setattr(np, "quantile", quantile)

    def ess(*args, **kwargs):
        calls["ess"] += 1
        return original_ess(*args, **kwargs)

    def bootstrap(*args, **kwargs):
        calls["bootstrap"] += 1
        return original_bootstrap(*args, **kwargs)

    monkeypatch.setattr(lb, "effective_sample_size", ess)
    monkeypatch.setattr(lb, "block_bootstrap_indices", bootstrap)
    data = rows()
    for i, r in enumerate(data):
        r["outcome"] = np.random.default_rng(i).normal() + r["outcome"] / 3
    cfg = plan()
    result = grade(data, {"test": calendar()}, cfg)
    m = next(
        m
        for m in result["metrics"]
        if m["kind"] == "cross_section"
        and m["stratum"] == "prospective"
        and m["field"] == "sentiment"
    )
    assert calls["ess"] > 0 and calls["bootstrap"] > 0
    assert 0 < m["ess"] < m["n"]
    assert m["n_blocks"] >= 3
    assert m["ci_low"] < m["score"] < m["ci_high"]
    assert m["p_adjusted"] == min(1, m["p_value"] * result["family_size"])
    assert result["family_size"] == 12  # 1 seat x 2 strata x 3 fields x 1 h x (XS + SPX)
    assert result["multiple_comparison"] == "bonferroni"
    assert quantiles and all(q == [cfg.alpha / 24, 1 - cfg.alpha / 24] for q in quantiles)
    assert grade(data, {"test": calendar()}, cfg) == result
    assert "wilson" not in str(result).lower()


def test_constant_rank_inputs_and_insufficient_blocks_do_not_claim_inference():
    data = rows()
    for r in data:
        r["sentiment"] = 0.0
    result = grade(data, {"test": calendar()}, plan())
    assert not any(d["field"] == "sentiment" for d in result["daily_ic"])
    m = next(
        m
        for m in result["metrics"]
        if m["kind"] == "cross_section"
        and m["field"] == "direction_magnitude"
        and m["stratum"] == "prospective"
    )
    assert m["score"] == 1.0
    assert m["ci_low"] is None and m["p_adjusted"] is None


@pytest.mark.parametrize(
    "updates",
    [
        {"min_cross_section": 2},
        {"cohorts": ()},
        {"min_coverage": 1.1},
        {"horizons": (2,)},
        {"calendar_versions": ()},
        {"start": date(2026, 10, 2)},
        {"evaluated_at": datetime(2027, 1, 1)},
    ],
)
def test_manifest_rejects_undeclared_or_invalid_protocol(updates):
    with pytest.raises(ValueError):
        plan(**updates)


def test_missing_story_annotations_remain_in_coverage_after_asset_aggregation():
    data = rows()
    data += [
        r
        | {
            "story": r["story"] + "-abstain",
            "document_id": r["document_id"] + "-abstain",
            "sentiment": None,
        }
        for r in rows()
    ]
    result = grade(data, {"test": calendar()}, plan())
    metric = next(
        m
        for m in result["metrics"]
        if m["kind"] == "cross_section"
        and m["field"] == "sentiment"
        and m["stratum"] == "prospective"
    )
    assert metric["coverage"] == 0.5
    assert metric["opportunities"] == 2 * metric["predictions"]
    assert metric["score"] == 1.0


def test_bootstrap_keeps_overlapping_windows_together():
    from importlib import import_module

    import pandas as pd

    lb = import_module("mi.scoring.leaderboard")
    opens = pd.date_range("2026-01-01", periods=12, tz="UTC")
    cell = pd.DataFrame(
        {
            "made_at": opens[[0, 0, 4, 4, 8, 8]],
            "resolve_at": opens[[3, 3, 7, 7, 11, 11]],
            "target": "asset",
        }
    )
    assert lb.correlation_blocks(cell).tolist() == [0, 0, 1, 1, 2, 2]
    draws = list(lb.block_bootstrap_indices(cell, n_bootstrap=199, seed=0))
    assert any(len(set(draw)) < len(cell) for draw in draws)
    for draw in draws:
        counts = np.bincount(draw, minlength=6)
        assert counts[0] == counts[1] and counts[2] == counts[3] and counts[4] == counts[5]
    assert lb.effective_sample_size(cell) == 3.0


def test_too_few_bootstrap_blocks_suppresses_intervals():
    data = rows(16)
    for i, row in enumerate(data):
        row["outcome"] += np.random.default_rng(i).normal() * 3
    result = grade(data, {"test": calendar()}, plan(min_bootstrap_blocks=10))
    metric = next(
        m
        for m in result["metrics"]
        if m["kind"] == "cross_section"
        and m["field"] == "sentiment"
        and m["stratum"] == "prospective"
    )
    assert metric["n_blocks"] < 10
    assert metric["ci_low"] is None and metric["p_adjusted"] is None


def test_repost_cannot_replace_purged_or_pre_start_original():
    cfg = plan(start=date(2026, 2, 1))
    original = rows(1)[0]
    repost = original | {"anchor": calendar()[30], "document_id": "repost"}
    # One already-known story cannot become a new test trial just by being reposted.
    result = grade([original, repost], {"test": calendar()}, cfg)
    assert not any(m["opportunities"] for m in result["metrics"])
    # Same rule when the original is purged at the split boundary.
    cfg = plan()
    original = original | {"anchor": calendar()[27]}
    repost = original | {"anchor": calendar()[34], "document_id": "repost"}
    result = grade([original, repost], {"test": calendar()}, cfg)
    assert not any(m["opportunities"] for m in result["metrics"])


@pytest.mark.parametrize("horizon", [1, 3, 5, 10, 20, 60])
def test_embargo_and_endpoint_purge_scale_with_every_declared_horizon(horizon):
    opens = [datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=i) for i in range(730)]
    cfg = plan(start=date(2025, 1, 1), min_train_sessions=100, test_sessions=200)
    assert split_membership(opens[100 + horizon - 1], horizon, opens, cfg) is None
    assert split_membership(opens[100 + horizon], horizon, opens, cfg) == (0, "test")
    assert split_membership(opens[300 - horizon], horizon, opens, cfg) is None
    assert split_membership(opens[300 - horizon - 1], horizon, opens, cfg) == (0, "test")


def test_partial_final_quarter_is_entirely_sealed():
    cfg = plan(end=date(2026, 8, 15))
    result = grade(rows(100), {"test": calendar()}, cfg)
    assert result["holdout_start"] == "2026-07-01"
    assert all(d["trade_date"] < "2026-07-01" for d in result["daily_ic"])


def test_predeclared_coverage_date_and_cross_section_thresholds_gate_scores():
    cfg = plan(min_cross_section=5)
    report = grade(rows(), {"test": calendar()}, cfg)
    assert not report["daily_ic"]
    data = rows()
    data += [
        r
        | {
            "document_id": r["document_id"] + "missing",
            "story": r["story"] + "missing",
            "sentiment": None,
        }
        for r in rows()
    ]
    report = grade(data, {"test": calendar()}, plan(min_coverage=0.75))
    metric = next(
        m
        for m in report["metrics"]
        if m["field"] == "sentiment"
        and m["kind"] == "cross_section"
        and m["stratum"] == "prospective"
    )
    assert metric["coverage"] == 0.5 and metric["n_dates"] > 3
    assert metric["score"] is None and not metric["eligible"]
    report = grade(rows(), {"test": calendar()}, plan(min_dates=1000))
    assert all(m["score"] is None and not m["eligible"] for m in report["metrics"])


def test_ic_date_diagnostics_disclose_neutral_dates_at_full_annotation_coverage():
    from mi.grading.report import markdown
    from mi.grading.schema import FIELDS

    data = rows(23)  # Ten admitted dates: positions 13..22.
    for row in data:
        if row["anchor"] < calendar()[20]:
            row.update(dict.fromkeys(FIELDS, 0.0))
    report = grade(data, {"test": calendar()}, plan())
    for metric in report["metrics"]:
        if metric["stratum"] == "prospective" and metric["kind"] == "cross_section":
            assert metric["coverage"] == 1.0
            assert metric["predictions"] == metric["opportunities"] == 40
            assert metric["candidate_dates"] == 10
            assert metric["dates_below_min_cross_section"] == 0
            assert metric["dates_degenerate"] == 7
            assert metric["n_dates"] == 3
            assert metric["score"] == 1.0 and metric["eligible"]
        else:
            assert metric["candidate_dates"] == 0
            assert metric["dates_below_min_cross_section"] == metric["dates_degenerate"] == 0
    rendered = markdown(report)
    assert "Candidate dates" in rendered
    assert "Dates below min cross section" in rendered
    assert "Dates degenerate" in rendered
    assert "Dates used" in rendered
    # Check the values in the same table row, not just the presence of a heading.
    for field in FIELDS:
        line = next(
            line for line in rendered.splitlines() if f"| {field} | 3 | cross section |" in line
        )
        assert "| 10 | 0 | 7 | 3 |" in line


def test_ic_date_diagnostics_count_small_unpaired_and_constant_outcome_dates():
    data = [
        row
        for row in rows(30)
        if not (row["anchor"] == calendar()[22] and row["asset"] in {"A2", "A3"})
    ]
    for row in data:
        pos = calendar().index(row["anchor"])
        if pos < 20:
            row["sentiment"] = 0.0
        if pos == 20:
            row["outcome"] = 0.0
        if pos == 21:
            row["outcome"] = None
        if pos == 23:
            row["sentiment"] = None
    report = grade(data, {"test": calendar()}, plan())
    metric = next(
        m
        for m in report["metrics"]
        if m["stratum"] == "prospective"
        and m["kind"] == "cross_section"
        and m["field"] == "sentiment"
    )
    # Count all admitted opportunity dates, including dates with no paired rows.
    # Below-minimum and degenerate are exclusive, and training/purged dates do not count.
    assert metric["candidate_dates"] == 14
    assert metric["dates_below_min_cross_section"] == 3
    assert metric["dates_degenerate"] == 8
    assert metric["n_dates"] == 3
    assert metric["candidate_dates"] == (
        metric["dates_below_min_cross_section"] + metric["dates_degenerate"] + metric["n_dates"]
    )
    assert metric["opportunities"] == 54
    assert metric["predictions"] == 50
    assert metric["missing_outcomes"] == 4
    assert metric["coverage"] == pytest.approx(50 / 54)
    assert metric["score"] == 1.0 and metric["eligible"]
