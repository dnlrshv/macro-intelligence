"""Materialize the existing scoring library's cells without multiplying trials."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sqlalchemy import Engine, delete, select, text
from sqlalchemy.orm import Session

from mi.db.models import (
    Affiliation,
    Forecast,
    ForecastSighting,
    LeaderboardCell,
    Resolution,
    Score,
    Target,
)
from mi.resolution.data import json_value
from mi.scoring import DEFAULT_POLICY, ScoringPolicy, calibration_table, leaderboard
from mi.scoring.forecasts import trial_schema
from mi.scoring.timestamps import utc_instant

DIMENSIONS = {
    "person": ["person"],
    "institution": ["institution"],
    "topic": ["topic"],
    "region": ["region"],
    "person_topic_region": ["person", "topic", "region"],
    "institution_topic_region": ["institution", "topic", "region"],
}


def institution_at(session: Session, f: Forecast) -> str | None:
    if f.institution_id:
        return str(f.institution_id)
    day = f.made_at.date()
    affiliations = (
        session.scalars(select(Affiliation).where(Affiliation.person_id == f.person_id)).all()
        if f.person_id
        else []
    )
    ids = {
        str(a.institution_id)
        for a in affiliations
        if (a.valid_from is None or a.valid_from <= day)
        and (a.valid_to is None or a.valid_to >= day)
    }
    return next(iter(ids)) if len(ids) == 1 else None


def _identity(session: Session, f: Forecast, target: Target, policy: ScoringPolicy):
    sightings = session.scalars(
        select(ForecastSighting).where(ForecastSighting.forecast_id == f.id)
    ).all()
    tiers = {s.sighting_tier.value for s in sightings if not s.retrospective}
    # Source publishers never become the forecaster's institution.
    tier = next((t for t in policy.tier_priority if t in tiers), "unsighted")
    return {
        "forecast_key": f.forecast_key,
        "forecaster": str(f.person_id or f.institution_id or f.forecaster_text),
        "person": str(f.person_id) if f.person_id else None,
        "institution": institution_at(session, f),
        "target": target.id,
        "topic": target.meta.get("topic") or target.asset_class or target.id,
        "region": target.region or "unknown",
        "sighting_tier": tier,
        "made_at": f.made_at,
        "is_horizonless": not f.horizon_explicit,
        "status": "scored",
        "policy_version": policy.policy_version,
    }


def trials(
    session: Session, *, as_of: object, policy: ScoringPolicy = DEFAULT_POLICY
) -> pd.DataFrame:
    """One row per call and metric, averaging available soft horizons exactly once.

    Diagnostics and retry attempts cannot add trials. Markets with the same target,
    call time and horizon share a key even when many people made the same call.
    Macro errors keep a per-target metric so unlike units are never pooled.
    """
    cutoff = utc_instant(as_of, "as_of")
    entries = session.execute(
        select(Score, Resolution, Forecast, Target)
        .join(Resolution, Score.resolution_id == Resolution.id)
        .join(Forecast, Score.forecast_id == Forecast.id)
        .join(Target, Forecast.target_id == Target.id)
        .where(
            Score.policy_version == policy.policy_version,
            Resolution.evaluated_at <= cutoff,
            Forecast.made_at <= cutoff,
            Forecast.retrospective.is_(False),
            (Resolution.horizon_mult == 1) | Resolution.soft_horizon_months.is_not(None),
        )
        .order_by(Resolution.evaluated_at, Resolution.id, Score.id)
    ).all()
    grouped = defaultdict(dict)
    identities = {}
    for score, resolution, f, target in entries:
        if resolution.input_snapshot.get("policy") != json_value(policy.as_dict()):
            raise ValueError("policy parameters changed without a new policy_version")
        if score.value is None:
            continue
        if f.id not in identities:
            identities[f.id] = _identity(session, f, target, policy)
        identity = identities[f.id].copy()
        details = score.details
        if score.metric == "rank":
            metric = details["rank_metric"]
        elif score.metric == "value":
            metric = "value"
        elif score.metric.startswith("market:"):
            kind = score.metric.split(":", 1)[1]
            metric = details["rank_metric"]
            end_key = (
                "soft"
                if not f.horizon_explicit
                else utc_instant(f.horizon_end, "horizon_end").isoformat()
            )
            made_key = utc_instant(f.made_at, "made_at").isoformat()
            identity.update(
                forecast_key=f"market:{kind}:{f.target_id}:{made_key}:{end_key}",
                forecaster=f"market:{kind}",
                person=f"market:{kind}",
                institution=f"market:{kind}",
                sighting_tier="market",
            )
        else:
            continue
        horizon = resolution.soft_horizon_months or 0
        key = metric, identity["forecast_key"]
        # A market path shared by multiple human calls contributes once per maturity.
        grouped[key].setdefault(
            horizon,
            {
                **identity,
                "metric": metric,
                "rank_score": score.value,
                "resolve_at": details.get("resolved_at", resolution.input_snapshot["horizon_end"]),
                "weight": details.get("weight", 1.0),
                "probability": details.get("probability"),
                "outcome": details.get("outcome"),
                "hit": details.get("hit"),
                "resolution_id": str(resolution.id),
            },
        )
    rows = []
    for horizons in grouped.values():
        parts = list(horizons.values())
        row = parts[0].copy()
        row["rank_score"] = float(np.mean([p["rank_score"] for p in parts]))
        row["resolve_at"] = max(p["resolve_at"] for p in parts)
        row["resolution_ids"] = [p["resolution_id"] for p in parts]
        row["soft_scores"] = {str(k): p["rank_score"] for k, p in horizons.items() if k}
        if row["is_horizonless"]:
            # Match score_direction_forecasts: the policy's longest window defines
            # correlation even while only the first soft horizon has resolved.
            row["resolve_at"] = utc_instant(row["made_at"], "made_at") + pd.DateOffset(
                months=max(policy.soft_horizons_months)
            )
            # A probability without a stated deadline is not a single binary event.
            row["probability"] = row["outcome"] = None
        rows.append(row)
    columns = list(
        dict.fromkeys(
            [
                *trial_schema(policy),
                "metric",
                "person",
                "topic",
                "region",
                "resolution_ids",
                "soft_scores",
            ]
        )
    )
    return pd.DataFrame(rows, columns=columns)


@dataclass(frozen=True)
class BuildResult:
    trials: int
    cells: int
    policy_version: str


def build_leaderboard(
    engine: Engine, *, as_of: object, policy: ScoringPolicy = DEFAULT_POLICY
) -> BuildResult:
    cutoff = utc_instant(as_of, "as_of")
    with Session(engine, join_transaction_mode="create_savepoint") as session, session.begin():
        session.execute(
            text("SELECT pg_advisory_xact_lock(hashtext(:key))"),
            {"key": f"mi.leaderboard:{policy.policy_version}"},
        )
        frame = trials(session, as_of=cutoff, policy=policy)
        cells = []
        for metric, metric_rows in frame.groupby("metric", sort=True):
            for dimension, by in DIMENSIONS.items():
                eligible = metric_rows.dropna(subset=by)
                if eligible.empty:
                    continue
                table = leaderboard(eligible, by=by, policy=policy)
                for row in table.to_dict("records"):
                    key = json.dumps([row[c] for c in by], separators=(",", ":"))
                    data = json_value(
                        {
                            **row,
                            "min_n": policy.min_n,
                            "interval": list(policy.rank_interval),
                            "policy": policy.as_dict(),
                        }
                    )
                    cells.append(
                        LeaderboardCell(
                            policy_version=policy.policy_version,
                            metric=metric,
                            dimension=dimension,
                            cell_key=key,
                            stratum=row["stratum"],
                            as_of=cutoff,
                            data=data,
                        )
                    )
        session.execute(
            delete(LeaderboardCell).where(LeaderboardCell.policy_version == policy.policy_version)
        )
        session.add_all(cells)
    return BuildResult(len(frame), len(cells), policy.policy_version)


def forecaster_calibration(frame: pd.DataFrame, policy: ScoringPolicy):
    # Each call's probability appears only on its rank metric, never on value rows.
    primary = frame[frame["metric"] != "value"].copy()
    if primary.empty:
        return []
    return json_value(calibration_table(primary, by="forecaster", policy=policy).to_dict("records"))
