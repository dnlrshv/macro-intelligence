"""Read-only joins of pinned Q2a annotations and Q3c labels; never builds labels."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.db.models import (
    Annotation,
    AnnotationEntity,
    Document,
    PriceVintage,
    ReactionContract,
    ReactionEvaluation,
    ReactionLabel,
    ReactionReturn,
)
from mi.grading.engine import grade, split_membership, validate_calendar_clock
from mi.grading.schema import GradingPlan


def load_observations(
    session: Session, plan: GradingPlan, *, diagnostics: dict | None = None
) -> tuple[list[dict], dict]:
    """Keep missing annotations/outcomes in the denominator, and pin every join dimension.

    Only admitted development test return IDs are queried for evaluations. In particular,
    sealed-quarter outcomes and windows crossing a split boundary are never fetched.
    """
    vintage = session.get(PriceVintage, plan.vintage_id)
    if vintage is None or vintage.cutoff > plan.evaluated_at:
        raise ValueError("price vintage must exist at/before the evaluation clock")
    calendars = {}
    for version in plan.calendar_versions:
        contract = session.get(ReactionContract, (plan.policy_version, version))
        if contract is None:
            raise ValueError(f"missing pinned policy/calendar contract: {version}")
        calendar = contract.manifest["calendar"]
        if str(plan.start) < calendar["start"] or str(plan.end) > calendar["end"]:
            raise ValueError("grading interval exceeds pinned calendar coverage")
        zone = ZoneInfo(calendar["timezone"])
        opens = [datetime.fromisoformat(at).astimezone(zone) for at in calendar["opens"]]
        if (
            not opens
            or opens != sorted(set(opens))
            or len({at.date() for at in opens}) != len(opens)
        ):
            raise ValueError("invalid pinned calendar opens")
        calendars[version] = opens
        validate_calendar_clock(opens, plan)
    labels = session.execute(
        select(ReactionLabel, Document, ReactionReturn)
        .join(Document, Document.id == ReactionLabel.document_id)
        .outerjoin(ReactionReturn, ReactionReturn.id == ReactionLabel.return_id)
        .where(
            ReactionLabel.policy_version == plan.policy_version,
            ReactionLabel.vintage_id == plan.vintage_id,
            ReactionLabel.calendar_version.in_(plan.calendar_versions),
            ReactionLabel.horizon.in_(plan.horizons),
        )
        .order_by(
            ReactionLabel.document_id,
            ReactionLabel.document_revision,
            ReactionLabel.calendar_version,
            ReactionLabel.asset,
            ReactionLabel.horizon,
            ReactionLabel.prospective,
        )
    ).all()
    # Resolve label variants before date/split filtering. A historical variant outside
    # development must never be replaced with an ingestion-anchored variant inside it.
    variants = defaultdict(dict)
    for label, doc, window in labels:
        key = (doc.id, label.document_revision, label.calendar_version, label.asset, label.horizon)
        variants[key][label.prospective] = (label, doc, window)
    tracks = []
    missing_historical = 0
    missing_prospective_anchor = 0
    for group in variants.values():
        live = not next(iter(group.values()))[1].backfill
        if True in group and live:
            tracks.append(("prospective", *group[True]))
        if False in group:
            retrospective = group[False]
        elif live:
            retrospective = group[True]
        else:
            missing_historical += 1
            continue
        if live and (True not in group or group[True][0].anchor is None):
            # A historical window cannot stand in for the live timing boundary.
            missing_prospective_anchor += 1
            continue
        tracks.append(("retrospective", *retrospective))
    if diagnostics is not None:
        diagnostics["backfill_without_retrospective_labels"] = missing_historical
        diagnostics["live_without_prospective_anchors"] = missing_prospective_anchor
    tracks = [
        (stratum, label, doc, window)
        for stratum, label, doc, window in tracks
        if label.anchor is not None
        and label.anchor.astimezone(calendars[label.calendar_version][0].tzinfo).date()
        < plan.holdout_start
    ]
    documents = {doc.id for _, _, doc, _ in tracks}
    annotations = defaultdict(list)
    for annotation in session.scalars(
        select(Annotation)
        .where(
            Annotation.document_id.in_(documents),
            Annotation.ok,
            Annotation.created_at <= plan.evaluated_at,
            Annotation.seat_revision.in_([c.seat_revision for c in plan.cohorts]),
        )
        .order_by(Annotation.created_at, Annotation.id)
    ):
        for cohort in plan.cohorts:
            if (annotation.seat_revision, annotation.template_sha, annotation.schema_version) == (
                cohort.seat_revision,
                cohort.template_sha,
                cohort.schema_version,
            ):
                annotations[
                    (annotation.document_id, annotation.content_version, cohort.name)
                ].append(annotation)
    entity_values = defaultdict(list)
    annotation_ids = [a.id for group in annotations.values() for a in group]
    for entity in session.scalars(
        select(AnnotationEntity).where(AnnotationEntity.annotation_id.in_(annotation_ids))
    ):
        if entity.target_id:
            entity_values[(entity.annotation_id, entity.target_id)].append(entity)
    admitted_ids = set()
    for _, label, _, _ in tracks:
        opens = calendars[label.calendar_version]
        local_anchor = label.anchor.astimezone(opens[0].tzinfo)
        membership = split_membership(local_anchor, label.horizon, opens, plan)
        if membership and membership[1] == "test" and label.return_id:
            admitted_ids.add(label.return_id)
    evaluations = {}
    for evaluation in session.scalars(
        select(ReactionEvaluation)
        .where(
            ReactionEvaluation.return_id.in_(admitted_ids),
            ReactionEvaluation.evaluated_at <= plan.evaluated_at,
        )
        .order_by(ReactionEvaluation.evaluated_at.desc())
    ):
        evaluations.setdefault(evaluation.return_id, evaluation)
    rows = []
    for stratum, label, doc, window in tracks:
        opens = calendars[label.calendar_version]
        anchor = label.anchor.astimezone(opens[0].tzinfo)
        # Kind is pinned with the return, independent of language/selection provenance
        # and of whether a mature outcome is available. Only equities have excess returns.
        kind = window.inputs.get("data", {}).get("asset", {}).get("kind")
        if kind not in {"equity", "price", "yield", "reference_fx"}:
            raise ValueError(f"missing/unsupported pinned asset kind for {label.asset}: {kind}")
        context = kind != "equity"
        target = label.inputs.get("target_id") or label.asset
        evaluation = evaluations.get(label.return_id)
        outcome = None
        unit = "bp" if kind == "yield" else "fraction"
        if evaluation is not None:
            unit = evaluation.unit
            if evaluation.matured:
                outcome = evaluation.raw if context else evaluation.excess
        for cohort in plan.cohorts:
            matches = annotations[(doc.id, label.document_revision, cohort.name)]
            if stratum == "prospective":
                matches = [a for a in matches if a.created_at < anchor]
            elif not doc.backfill:
                key = (
                    doc.id,
                    label.document_revision,
                    label.calendar_version,
                    label.asset,
                    label.horizon,
                )
                prospective_anchor = variants[key][True][0].anchor
                late = [a for a in matches if a.created_at >= prospective_anchor]
                if matches and not late:
                    # A pre-anchor-only cell is not a retrospective opportunity:
                    # neither its clean signal nor a synthetic abstention belongs here.
                    continue
                matches = late
            selected = matches[0] if matches else None
            entities = entity_values[(selected.id, target)] if selected else []
            rows.append(
                {
                    "document_id": str(doc.id),
                    "story": doc.story_cluster_id or f"document:{doc.id}",
                    "cohort": cohort.name,
                    "stratum": stratum,
                    "calendar": label.calendar_version,
                    "anchor": anchor,
                    "horizon": label.horizon,
                    "asset": label.asset,
                    "context": context,
                    "unit": unit,
                    "outcome": outcome,
                    "direction_magnitude": sum(e.direction * e.magnitude for e in entities)
                    / len(entities)
                    if entities
                    else None,
                    "sentiment": sum(e.sentiment for e in entities) / len(entities)
                    if entities
                    else None,
                    "surprise": selected.surprise if selected else None,
                }
            )
    return rows, calendars


def build_report(session: Session, plan: GradingPlan) -> dict:
    diagnostics = {}
    rows, calendars = load_observations(session, plan, diagnostics=diagnostics)
    return grade(rows, calendars, plan) | {"label_support": diagnostics}
