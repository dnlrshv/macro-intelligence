"""Purged expanding-window evaluation. No fitting, holdout scoring or automatic action."""

from __future__ import annotations

from collections import defaultdict
from importlib import import_module
from itertools import product

import numpy as np
import pandas as pd

from mi.grading.schema import FIELDS, STRATA, GradingPlan

lb = import_module("mi.scoring.leaderboard")


def validate_calendar_clock(opens, plan: GradingPlan):
    if not opens or plan.end > plan.evaluated_at.astimezone(opens[0].tzinfo).date():
        raise ValueError("need a nonempty pinned calendar and an as-of clock on/after local end")


def folds(opens, plan: GradingPlan):
    development = [i for i, at in enumerate(opens) if plan.start <= at.date() < plan.holdout_start]
    for number, offset in enumerate(
        range(plan.min_train_sessions, len(development), plan.test_sessions)
    ):
        start = development[offset]
        stop_offset = min(offset + plan.test_sessions, len(development))
        stop = development[stop_offset] if stop_offset < len(development) else development[-1] + 1
        yield number, development[0], start, stop


def split_membership(anchor, horizon, opens, plan: GradingPlan):
    """Assign a row once: initial training or one out-of-sample fold; reject boundary leaks.

    Training outcomes must end strictly before test start. First h test sessions are
    embargoed; test outcomes must end strictly before the next boundary/holdout.
    """
    if not plan.start <= anchor.date() < plan.holdout_start:
        return None
    try:
        pos = opens.index(anchor)
    except ValueError as exc:
        raise ValueError("label anchor is absent from its pinned calendar") from exc
    end = pos + horizon
    if end >= len(opens) or opens[end].date() >= plan.holdout_start:
        return None
    for number, first, start, stop in folds(opens, plan):
        if number == 0 and first <= pos < start:
            return (number, "train") if end < start else None
        if start <= pos < stop:
            return (number, "test") if pos >= start + horizon and end < stop else None
    return None


def aggregate(rows: list[dict]) -> list[dict]:
    """Collapse reposts within each calendar, then equally average stories per date/asset/seat.

    Earliest anchor/document wins even when that row abstains; a later repost cannot
    replace it with a more favourable prediction or a different reaction window.
    """
    stories = {}
    for row in sorted(rows, key=lambda r: (r["anchor"], str(r["document_id"]))):
        key = tuple(row[k] for k in ("story", "cohort", "stratum", "calendar", "asset", "horizon"))
        stories.setdefault(key, row)
    cells = defaultdict(list)
    for row in stories.values():
        key = tuple(row[k] for k in ("cohort", "stratum", "calendar", "asset", "horizon"))
        cells[(*key, row["anchor"].date())].append(row)
    result = []
    for group in cells.values():
        if any(
            len({r[dimension] for r in group}) != 1 for dimension in ("calendar", "context", "unit")
        ):
            raise ValueError("same asset/date must have one pinned calendar, context role and unit")
        cell = dict(group[0], stories=len(group))
        for field in (*FIELDS, "outcome"):
            values = [float(r[field]) for r in group if r.get(field) is not None]
            if not all(np.isfinite(values)):
                raise ValueError(f"nonfinite {field}")
            if field == "outcome" and len(set(values)) > 1:
                raise ValueError("same asset/session has inconsistent pinned outcomes")
            cell[field] = float(np.mean(values)) if values else None
            cell[f"{field}_count"] = len(values)
        result.append(cell)
    return result


def _corr(x, y, rank=False):
    if len(x) < 3:
        return None
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if rank:
        x, y = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.clip(np.corrcoef(x, y)[0, 1], -1, 1))


def _uncertainty(samples, score, statistic, plan, family_size, session_dates):
    if not samples:
        return {
            "ess": 0.0,
            "n_blocks": 0,
            "ci_low": None,
            "ci_high": None,
            "p_value": None,
            "p_adjusted": None,
        }
    # Synthetic daily timestamps encode exchange-session positions, never calendar-day gaps.
    origin = pd.Timestamp("2000-01-01", tz="UTC")
    positions = {day: i for i, day in enumerate(session_dates)}
    trials = pd.DataFrame(
        {
            "made_at": [origin + pd.Timedelta(days=positions[s["anchor"].date()]) for s in samples],
            "resolve_at": [
                origin + pd.Timedelta(days=positions[s["endpoint"].date()]) for s in samples
            ],
            "target": "grading-time-block",  # synchronize all assets in a time block
        }
    )
    ess = lb.effective_sample_size(trials)
    blocks = lb.correlation_blocks(trials)
    result = {
        "ess": ess,
        "n_blocks": int(blocks.max()) + 1,
        "ci_low": None,
        "ci_high": None,
        "p_value": None,
        "p_adjusted": None,
    }
    if (
        score is None
        or len(samples) < plan.min_dates
        or result["n_blocks"] < plan.min_bootstrap_blocks
    ):
        return result
    draws = [
        statistic(indices)
        for indices in lb.block_bootstrap_indices(
            trials, n_bootstrap=plan.bootstrap_reps, seed=plan.seed
        )
    ]
    draws = np.array([d for d in draws if d is not None], dtype=float)
    # Constant data or too many degenerate replicates provide no uncertainty estimate.
    if len(draws) < plan.bootstrap_reps * 0.9 or np.ptp(draws) < 1e-12:
        return result
    tail = plan.alpha / (2 * family_size)
    lo, hi = np.quantile(draws, [tail, 1 - tail])
    p = float((1 + np.count_nonzero(np.abs(draws - score) >= abs(score))) / (len(draws) + 1))
    result.update(
        ci_low=float(lo), ci_high=float(hi), p_value=p, p_adjusted=min(1.0, p * family_size)
    )
    return result


def grade(rows: list[dict], calendars: dict, plan: GradingPlan) -> dict:
    """Grade only admitted walk-forward test rows; report the complete predeclared family."""
    if set(calendars) != set(plan.calendar_versions):
        raise ValueError("calendar versions must match the predeclared protocol")
    session_dates = {}
    for version, opens in calendars.items():
        validate_calendar_clock(opens, plan)
        session_dates[version] = [at.date() for at in opens]
    candidates = []
    for row in rows:
        if (
            row["cohort"] not in {c.name for c in plan.cohorts}
            or row["horizon"] not in plan.horizons
        ):
            continue
        if row["stratum"] not in STRATA:
            raise ValueError("unknown annotation stratum")
        row = row | {"anchor": row["anchor"].astimezone(calendars[row["calendar"]][0].tzinfo)}
        # Sealed rows are discarded before outcomes are inspected or aggregation occurs.
        if row["anchor"].date() >= plan.holdout_start:
            continue
        candidates.append(row)
    # Reposts must collapse before a split filter: otherwise a purged original could
    # reappear in an adjacent fold as an apparently independent story.
    cells = aggregate(candidates)
    tests = []
    for cell in cells:
        opens = calendars[cell["calendar"]]
        member = split_membership(cell["anchor"], cell["horizon"], opens, plan)
        if member and member[1] == "test":
            tests.append(
                cell
                | {
                    "fold": member[0],
                    "endpoint": opens[opens.index(cell["anchor"]) + cell["horizon"]],
                }
            )
    splits = []
    for version, opens in sorted(calendars.items()):
        for number, first, start, stop in folds(opens, plan):
            for h in plan.horizons:
                splits.append(
                    {
                        "calendar": version,
                        "horizon": h,
                        "fold": number,
                        "train_start": opens[first].isoformat(),
                        "test_start": opens[start].isoformat(),
                        "test_stop": opens[stop].isoformat()
                        if stop < len(opens)
                        else plan.holdout_start.isoformat(),
                        "train_sessions": start - first,
                        "purged_train_sessions": min(h, start - first),
                        "retained_train_sessions": max(0, start - first - h),
                        "embargo_sessions": h,
                        "test_observations": sum(
                            t["calendar"] == version and t["fold"] == number and t["horizon"] == h
                            for t in tests
                        ),
                    }
                )
    metrics, daily = [], []
    family_size = (
        len(plan.cohorts)
        * len(STRATA)
        * len(FIELDS)
        * len(plan.horizons)
        * (1 + len(plan.context_assets))
        * len(plan.calendar_versions)
    )
    for cohort, stratum, field, h, version, asset in product(
        plan.cohorts,
        STRATA,
        FIELDS,
        plan.horizons,
        plan.calendar_versions,
        (None, *plan.context_assets),
    ):
        opportunities = [
            r
            for r in tests
            if r["cohort"] == cohort.name
            and r["stratum"] == stratum
            and r["horizon"] == h
            and r["calendar"] == version
            and (r["asset"] == asset and r["context"] if asset else not r["context"])
        ]
        predicted = [r for r in opportunities if r[field] is not None]
        paired = [r for r in predicted if r["outcome"] is not None]
        n_opportunities = sum(r["stories"] for r in opportunities)
        n_predictions = sum(r[f"{field}_count"] for r in opportunities)
        coverage = n_predictions / n_opportunities if n_opportunities else 0.0
        observations = []
        candidate_dates = {r["anchor"].date() for r in opportunities}
        dates_below_min_cross_section = dates_degenerate = 0
        if asset is None:
            by_date = defaultdict(list)
            for row in paired:
                by_date[row["anchor"].date()].append(row)
            for day in sorted(candidate_dates):
                group = by_date[day]
                if len({r["asset"] for r in group}) < plan.min_cross_section:
                    dates_below_min_cross_section += 1
                    continue
                ic = _corr([r[field] for r in group], [r["outcome"] for r in group], rank=True)
                if ic is None:
                    dates_degenerate += 1
                    continue
                record = {
                    "cohort": cohort.name,
                    "stratum": stratum,
                    "field": field,
                    "horizon": h,
                    "calendar": version,
                    "trade_date": day.isoformat(),
                    "ic": ic,
                    "n_assets": len(group),
                    "folds": sorted({r["fold"] for r in group}),
                }
                daily.append(record)
                observations.append(
                    {
                        "anchor": min(r["anchor"] for r in group),
                        "endpoint": max(r["endpoint"] for r in group),
                        "ic": ic,
                    }
                )
            scores = np.array([r["ic"] for r in observations])
            score = float(scores.mean()) if len(scores) else None

            def statistic(indices, scores=scores):
                return float(scores[indices].mean())
        else:
            observations = paired
            x, y = np.array([r[field] for r in paired]), np.array([r["outcome"] for r in paired])
            score = _corr(x, y)

            def statistic(indices, x=x, y=y):
                return _corr(x[indices], y[indices])

        n_dates = len({r["anchor"].date() for r in observations})
        eligible = coverage >= plan.min_coverage and n_dates >= plan.min_dates and score is not None
        if not eligible:
            score = None
        metrics.append(
            dict(
                cohort=cohort.name,
                stratum=stratum,
                field=field,
                horizon=h,
                calendar=version,
                kind="context" if asset else "cross_section",
                asset=asset,
                outcome="raw" if asset else "excess",
                n=len(observations),
                n_dates=n_dates,
                candidate_dates=len(candidate_dates),
                dates_below_min_cross_section=dates_below_min_cross_section,
                dates_degenerate=dates_degenerate,
                opportunities=n_opportunities,
                predictions=n_predictions,
                abstentions=n_opportunities - n_predictions,
                missing_outcomes=len(predicted) - len(paired),
                coverage=coverage,
                eligible=eligible,
                score=score,
                **_uncertainty(
                    observations, score, statistic, plan, family_size, session_dates[version]
                ),
            )
        )
    return {
        "protocol": plan.model_dump(mode="json"),
        "holdout_start": plan.holdout_start.isoformat(),
        "holdout": "sealed",
        "multiple_comparison": "bonferroni",
        "family_size": family_size,
        "splits": splits,
        "daily_ic": daily,
        "metrics": metrics,
    }
