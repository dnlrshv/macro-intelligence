"""Database-backed insight reads and owner-facing rendering."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.core.settings import get_settings
from mi.db.engine import Bind
from mi.db.models import (
    Forecast,
    Institution,
    LeaderboardCell,
    Person,
    Target,
    Thesis,
    WatchlistItem,
)
from mi.insights.engine import (
    ConsensusInsight,
    ForecastCall,
    ReleaseEvent,
    ReleasePreNote,
    RevisionInsight,
    ThesisInsight,
    evaluate_consensus,
    evaluate_revisions,
    evaluate_theses,
    parse_calendar,
    release_prenotes,
)
from mi.scoring.policy import DEFAULT_POLICY_VERSION


@dataclass(frozen=True, slots=True)
class InsightsReport:
    consensus: tuple[ConsensusInsight, ...]
    revisions: tuple[RevisionInsight, ...]
    thesis_invalidations: tuple[ThesisInsight, ...]
    release_prenotes: tuple[ReleasePreNote, ...]
    watchlist_weights: dict[str, float]

    @property
    def has_alerts(self) -> bool:
        return any(row.diverges for row in self.consensus) or bool(
            self.revisions or self.thesis_invalidations or self.release_prenotes
        )

    def messages(self) -> list[str]:
        rows: list[tuple[float, str]] = []
        for item in self.consensus:
            if item.diverges:
                weight = self.watchlist_weights.get(item.target_id, 1.0)
                rows.append(
                    (
                        weight,
                        f"Consensus divergence for {item.target_id}: corpus {item.unweighted:+.2f}, skill-weighted {item.skill_weighted:+.2f}, top decile {item.top_decile:+.2f}.",
                    )
                )
        for item in self.revisions:
            rows.append((self.watchlist_weights.get(item.alert.target_id, 1.0), item.alert.message))
        for item in self.thesis_invalidations:
            rows.append(
                (
                    self.watchlist_weights.get(item.target_id, 1.0),
                    f"Owner thesis {item.title!r} is contradicted by top-ranked forecasters: {', '.join(item.contrary_forecasters)}.",
                )
            )
        for item in self.release_prenotes:
            rows.append((self.watchlist_weights.get(item.event.target_id, 1.0), item.message))
        return [message for _, message in sorted(rows, key=lambda row: -row[0])]

    def to_dict(self) -> dict[str, Any]:
        return {
            "alerts": self.messages(),
            "consensus": [asdict(item) for item in self.consensus],
            "revisions": [asdict(item) for item in self.revisions],
            "thesis_invalidations": [asdict(item) for item in self.thesis_invalidations],
            "release_prenotes": [asdict(item) for item in self.release_prenotes],
            "watchlist_weights": self.watchlist_weights,
        }


def configured_calendar(path: Path) -> list[ReleaseEvent]:
    """Read the operator-maintained YAML calendar; no network access or writes occur."""
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    if not isinstance(raw, list):
        raise ValueError("release calendar must be a YAML list")
    return parse_calendar(raw)


def _calls(
    session: Session, *, as_of: datetime, policy_version: str = DEFAULT_POLICY_VERSION
) -> list[ForecastCall]:
    skill: dict[tuple[str, str], float] = {}
    cells = session.scalars(
        select(LeaderboardCell).where(
            LeaderboardCell.metric == "direction",
            LeaderboardCell.dimension.in_(["person", "institution"]),
            LeaderboardCell.stratum == "all",
            LeaderboardCell.policy_version == policy_version,
            LeaderboardCell.as_of <= as_of,
        )
    ).all()
    for cell in cells:
        try:
            identity = json.loads(cell.cell_key)[0]
            score = cell.data.get("shrunk_score")
            if (
                score is not None
                and cell.data.get("eligible") is True
                and cell.data.get("rank") is not None
            ):
                skill[(cell.dimension, str(identity))] = float(score)
        except (ValueError, TypeError, KeyError, IndexError):
            continue
    forecasts = session.execute(
        select(Forecast, Person.name, Institution.name)
        .outerjoin(Person, Forecast.person_id == Person.id)
        .outerjoin(Institution, Forecast.institution_id == Institution.id)
        .where(
            Forecast.target_id.is_not(None),
            Forecast.retrospective.is_(False),
            Forecast.made_at <= as_of,
        )
    ).all()
    # Extraction links revisions without stamping superseded_at. Retire every
    # observed ancestor, but keep it in the inputs for revision baselines. Future
    # revisions and future supersession timestamps must not alter past reports.
    revised_ids = {row.revision_of_id for row, _, _ in forecasts if row.revision_of_id}
    result = []
    for forecast, person_name, institution_name in forecasts:
        forecaster_id = str(
            forecast.person_id or forecast.institution_id or forecast.forecaster_text or "unknown"
        )
        dimension = (
            "person" if forecast.person_id else "institution" if forecast.institution_id else "text"
        )
        name = (
            person_name
            if forecast.person_id
            else institution_name
            if forecast.institution_id
            else None
        )
        result.append(
            ForecastCall(
                id=str(forecast.id),
                target_id=forecast.target_id,
                forecaster_id=forecaster_id,
                direction=forecast.direction,
                made_at=forecast.made_at,
                skill=skill.get((dimension, forecaster_id)),
                value_level=forecast.value_level,
                conviction=forecast.conviction,
                revision_of_id=str(forecast.revision_of_id) if forecast.revision_of_id else None,
                active=forecast.id not in revised_ids
                and (forecast.superseded_at is None or forecast.superseded_at > as_of),
                title=forecast.forecaster_text,
                forecaster_name=name or forecast.forecaster_text or forecaster_id,
                horizon_end=forecast.horizon_end,
                reference_period=forecast.meta.get("reference_period")
                or forecast.meta.get("period"),
            )
        )
    return result


def collect_insights(
    bind: Bind,
    *,
    owner_id: str,
    now: datetime | None = None,
    calendar: list[ReleaseEvent] | None = None,
    calendar_path: Path | None = None,
    policy_version: str = DEFAULT_POLICY_VERSION,
) -> InsightsReport:
    """Load the forecast/score/thesis inputs and evaluate all P4 insight types."""
    instant = now or datetime.now(UTC)
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    with Session(bind) as session:
        calls = _calls(session, as_of=instant, policy_version=policy_version)
        theses = [
            {
                "id": str(row.id),
                "title": row.title,
                "forecast_id": str(row.forecast_id),
                "status": row.status,
            }
            for row in session.scalars(
                select(Thesis).where(Thesis.owner_id == owner_id, Thesis.status == "active")
            ).all()
            if row.forecast_id
        ]
        watchlist = session.scalars(
            select(WatchlistItem).where(WatchlistItem.owner_id == owner_id)
        ).all()
        targets = session.scalars(select(Target)).all()
        weights: dict[str, float] = {}
        for item in watchlist:
            if item.target_id:
                weights[item.target_id] = max(weights.get(item.target_id, 0), item.weight)
                continue
            value = item.value.casefold()
            matches = [
                target.id
                for target in targets
                if value == target.id.casefold()
                or value in target.name.casefold()
                or target.name.casefold() in value
            ]
            if len(matches) == 1:
                weights[matches[0]] = max(weights.get(matches[0], 0), item.weight)
    calendar_events = (
        calendar
        if calendar is not None
        else configured_calendar(calendar_path)
        if calendar_path
        else []
    )
    notes = release_prenotes(calendar_events, calls, now=instant)
    consensus = evaluate_consensus(calls)
    revisions = evaluate_revisions(calls)
    invalidations = evaluate_theses(theses, calls)
    return InsightsReport(
        tuple(consensus), tuple(revisions), tuple(invalidations), tuple(notes), weights
    )


def insights_for_topic(bind: Bind, *, owner_id: str, topic: str) -> list[str]:
    """Return alert lines relevant to a brief topic, including the owner's watchlist."""
    settings = get_settings()
    report = collect_insights(
        bind,
        owner_id=owner_id,
        calendar_path=settings.data_root / "config" / "release-calendar.yaml",
    )
    folded = topic.casefold()
    with Session(bind) as session:
        targets = session.scalars(select(Target)).all()
    target_ids = {
        target.id
        for target in targets
        if folded in target.id.casefold()
        or folded in target.name.casefold()
        or target.name.casefold() in folded
    }
    target_ids.update(
        row.target_id for row in report.consensus if row.target_id.casefold() == folded
    )
    lines = []
    for row in report.consensus:
        if row.target_id in target_ids and row.diverges:
            lines.append(
                f"Consensus divergence: unweighted {row.unweighted:+.2f}, skill-weighted {row.skill_weighted:+.2f}."
            )
    for row in report.revisions:
        if row.alert.target_id in target_ids:
            lines.append(row.alert.message)
    for row in report.thesis_invalidations:
        if row.target_id in target_ids:
            lines.append(
                f"Owner thesis {row.title!r} challenged by {', '.join(row.contrary_forecasters)}."
            )
    for row in report.release_prenotes:
        if row.event.target_id in target_ids:
            lines.append(row.message)
    return lines


def next_calendar_events(
    calendar_path: Path, *, now: datetime, days: int = 7
) -> list[ReleaseEvent]:
    return [
        event
        for event in configured_calendar(calendar_path)
        if now <= event.release_at <= now + timedelta(days=days)
    ]
