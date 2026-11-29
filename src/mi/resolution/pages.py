"""Read model for a forecaster's record, calibration and current open calls."""

from __future__ import annotations

from collections import Counter

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.db.models import Forecast, ForecastSighting, Resolution
from mi.resolution.data import json_value
from mi.resolution.engine import FINAL_OUTCOMES, horizons
from mi.resolution.leaderboard import forecaster_calibration, institution_at, trials
from mi.scoring import DEFAULT_POLICY, ScoringPolicy, brier_score, leaderboard
from mi.scoring.timestamps import utc_instant


def forecaster_page(
    engine: Engine,
    forecaster_id: str,
    *,
    kind: str = "person",
    as_of: object,
    policy: ScoringPolicy = DEFAULT_POLICY,
) -> dict:
    if kind not in {"person", "institution"}:
        raise ValueError("kind must be person or institution")
    cutoff = utc_instant(as_of, "as_of")
    with Session(engine) as session:
        candidates = session.scalars(
            select(Forecast)
            .where(Forecast.made_at <= cutoff)
            .order_by(Forecast.made_at, Forecast.id)
        ).all()
        calls = [
            f
            for f in candidates
            if (str(f.person_id) if kind == "person" else institution_at(session, f))
            == forecaster_id
        ]
        frame = trials(session, as_of=cutoff, policy=policy)
        selected = frame[frame[kind] == forecaster_id]
        record = []
        for metric, sub in selected.groupby("metric", sort=True):
            record.extend(
                {"metric": metric, **row}
                for row in leaderboard(sub, by=kind, policy=policy).to_dict("records")
            )
        statuses = Counter()
        history, open_calls = [], []
        for f in calls:
            resolutions = session.scalars(
                select(Resolution)
                .where(
                    Resolution.forecast_id == f.id,
                    Resolution.policy_version == policy.policy_version,
                    Resolution.evaluated_at <= cutoff,
                )
                .order_by(Resolution.evaluated_at, Resolution.id)
            ).all()
            latest = {}
            for r in resolutions:
                latest[r.horizon_mult, r.soft_horizon_months] = r
            due = list(horizons(f, policy))
            main = [r for (mult, _), r in latest.items() if mult in (None, 1)]
            if f.retrospective:
                status = "excluded_retrospective"
            elif any(r.outcome == "void_condition_unmet" for r in main):
                status = "void_condition_unmet"
            elif f.horizon_explicit and (primary := latest.get((1, None))) is not None:
                status = primary.outcome
            elif (
                not f.horizon_explicit
                and len(main) == len(policy.soft_horizons_months)
                and all(r.outcome in FINAL_OUTCOMES for r in main)
            ):
                status = "resolved"
            elif main:
                status = "soft_open" if not f.horizon_explicit else main[-1].outcome
            else:
                status = "open"
            if (
                status in {"open", "soft_open", "unresolvable", "pending_condition"}
                and f.superseded_by_id
                and f.superseded_at
                and utc_instant(f.superseded_at, "superseded_at") <= cutoff
            ):
                status = "superseded"
            statuses[status] += 1
            primary = latest.get((1, None))
            label = None
            if primary and primary.outcome in {"right", "wrong"}:
                label = (
                    "right"
                    if primary.outcome == "right"
                    else (
                        "early"
                        if any(
                            r.horizon_mult not in (None, 1) and r.outcome == "right"
                            for r in latest.values()
                        )
                        else "wrong"
                    )
                )
            sightings = session.scalars(
                select(ForecastSighting).where(ForecastSighting.forecast_id == f.id)
            ).all()
            item = json_value(
                {
                    "id": str(f.id),
                    "forecast_key": f.forecast_key,
                    "target_id": f.target_id,
                    "made_at": f.made_at,
                    "horizon_end": f.horizon_end,
                    "horizon_explicit": f.horizon_explicit,
                    "direction": f.direction,
                    "forecast_type": f.forecast_type,
                    "value_level": f.value_level,
                    "value_low": f.value_low,
                    "value_high": f.value_high,
                    "probability": f.probability,
                    "conviction": f.conviction,
                    "condition_text": f.condition_text,
                    "condition_deadline": f.condition_deadline,
                    "revision_of_id": str(f.revision_of_id) if f.revision_of_id else None,
                    "superseded_by_id": str(f.superseded_by_id) if f.superseded_by_id else None,
                    "status": status,
                    "label": label,
                    "horizons": [
                        {
                            "multiple": mult,
                            "months": months,
                            "end": end,
                            "outcome": latest[mult, months].outcome
                            if (mult, months) in latest
                            else "pending_horizon",
                        }
                        for mult, months, end in due
                    ],
                    "sightings": [
                        {
                            "document_id": str(s.document_id),
                            "tier": s.sighting_tier,
                            "quote": s.quote,
                            "char_start": s.char_start,
                            "char_end": s.char_end,
                            "text_sha256": s.text_sha256,
                            "retrospective": s.retrospective,
                        }
                        for s in sightings
                    ],
                }
            )
            history.append(item)
            if status in {"open", "soft_open", "unresolvable", "pending_condition"}:
                open_calls.append(item)
        probabilities = selected[
            (selected["metric"] != "value")
            & selected["probability"].notna()
            & selected["outcome"].notna()
        ]
        return json_value(
            {
                "forecaster_id": forecaster_id,
                "kind": kind,
                "as_of": cutoff,
                "policy_version": policy.policy_version,
                "counts": dict(statuses),
                "record": record,
                "calls": history,
                "open_calls": open_calls,
                "calibration": {
                    "n": len(probabilities),
                    "brier": brier_score(probabilities["probability"], probabilities["outcome"])
                    if len(probabilities)
                    else None,
                    "reliability": forecaster_calibration(selected, policy),
                },
            }
        )
