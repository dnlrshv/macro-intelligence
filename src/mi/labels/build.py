"""Incremental Q3c materialization. The caller owns the transaction and evaluation clock."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime

from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from mi.core.doc_time import effective_availability
from mi.core.guard import check_data_root
from mi.core.settings import Settings
from mi.db.models import (
    Document,
    ReactionContract,
    ReactionEvaluation,
    ReactionLabel,
    ReactionReturn,
    Source,
)
from mi.labels.assets import CONTEXT, select_assets
from mi.labels.calendars import MOEX_2026, US_2025_2026, SessionCalendar, anchor, aware
from mi.labels.inputs import VintageInputs
from mi.labels.policy import DEFAULT_POLICY, HORIZONS, LabelPolicy, PriceVintage, ReturnKey, measure
from mi.ops.window import heavy

CALENDARS = {"MOEX": MOEX_2026, "US": US_2025_2026}


def _json(value):
    return json.loads(json.dumps(value, default=str, sort_keys=True))


@dataclass
class BuildReport:
    documents: int = 0
    labels_added: int = 0
    returns_added: int = 0
    evaluations_added: int = 0


def _contract(session: Session, policy: LabelPolicy, calendar: SessionCalendar) -> None:
    manifest = _json({"policy": asdict(policy), "calendar": asdict(calendar)})
    session.execute(
        insert(ReactionContract)
        .values(policy_version=policy.version, calendar_version=calendar.version, manifest=manifest)
        .on_conflict_do_nothing()
    )
    stored = session.get(ReactionContract, (policy.version, calendar.version))
    if stored.manifest != manifest:
        raise ValueError("policy/calendar version already has different immutable contents")


def _window(
    session: Session, dimensions: dict, inputs: dict, report: BuildReport
) -> ReactionReturn:
    statement = select(ReactionReturn).filter_by(**dimensions)
    row = session.scalar(statement)
    if row is None:
        row = ReactionReturn(**dimensions, inputs=inputs)
        session.add(row)
        session.flush()
        report.returns_added += 1
    elif row.inputs != inputs:
        raise ValueError("return identity already has different immutable price/registry inputs")
    return row


@heavy
def build_labels(
    session: Session,
    *,
    vintage_id: uuid.UUID,
    evaluated_at: datetime,
    prospective: bool = True,
    document_ids: list[uuid.UUID] | None = None,
    policy: LabelPolicy = DEFAULT_POLICY,
    calendars: dict[str, SessionCalendar] | None = None,
    settings: Settings | None = None,
) -> BuildReport:
    """Add missing joins and evaluate only new/due windows of the selected immutable vintage.

    Older document revisions are still matured. Earlier evaluations are retained and can
    be queried explicitly, including when evaluations arrive out of chronological order.
    No filesystem caches or network calls are used. Guard before any database mutation.
    """
    aware(evaluated_at)
    check_data_root(settings)
    # Serialize builders until commit. Unique constraints also defend identity joins.
    session.execute(text("SELECT pg_advisory_xact_lock(716303016)"))
    calendars = CALENDARS if calendars is None else calendars
    for market, calendar in calendars.items():
        if market != calendar.name:
            raise ValueError("calendar mapping must use its market name")
        _contract(session, policy, calendar)
    inputs = VintageInputs(session, vintage_id)
    vintage = PriceVintage(str(inputs.vintage.id), inputs.vintage.cutoff)
    report = BuildReport()
    stmt = (
        select(Document, Source).join(Source, Document.source_id == Source.id).order_by(Document.id)
    )
    if document_ids is not None:
        stmt = stmt.where(Document.id.in_(document_ids))
    resolution_cache = {}
    descriptions = {}
    for doc, source in session.execute(stmt):
        availability = effective_availability(doc)
        if prospective and availability.prospective_available_at > evaluated_at:
            continue
        report.documents += 1
        for plan, selection in select_assets(
            session, doc, source, evaluated_at=evaluated_at, resolution_cache=resolution_cache
        ):
            calendar = calendars[plan.market]
            selected_anchor = anchor(calendar, availability, prospective=prospective)
            label_inputs = _json(
                {
                    "availability": asdict(availability),
                    "text_sha256": doc.text_sha256,
                    "selection": selection,
                    "target_id": plan.target_id,
                }
            )
            for horizon in HORIZONS:
                label_key = (
                    doc.id,
                    doc.content_version,
                    prospective,
                    plan.id,
                    horizon,
                    policy.version,
                    calendar.version,
                    vintage_id,
                )
                if session.get(ReactionLabel, label_key) is not None:
                    continue
                dimensions = {
                    "asset": plan.id,
                    "anchor": selected_anchor.at,
                    "horizon": horizon,
                    "policy_version": policy.version,
                    "calendar_version": calendar.version,
                    "vintage_id": vintage_id,
                }
                window = None
                if selected_anchor.at is not None:
                    description_key = (plan, selected_anchor.at.date())
                    if description_key not in descriptions:
                        description = inputs.describe(plan, selected_anchor.at.date())
                        benchmark = None
                        if plan.kind == "equity":
                            benchmark = inputs.describe(
                                CONTEXT["IMOEX" if plan.market == "MOEX" else "SPX"],
                                selected_anchor.at.date(),
                            )
                        descriptions[description_key] = {
                            "data": description,
                            "benchmark": benchmark,
                        }
                    window = _window(session, dimensions, descriptions[description_key], report)
                session.add(
                    ReactionLabel(
                        document_id=doc.id,
                        document_revision=doc.content_version,
                        prospective=prospective,
                        **dimensions,
                        return_id=window.id if window else None,
                        anchor_reason=selected_anchor.reason,
                        inputs=label_inputs,
                    )
                )
                report.labels_added += 1
    session.flush()
    # Mature all retained windows, including joins to superseded document revisions.
    windows = session.scalars(
        select(ReactionReturn).where(
            ReactionReturn.vintage_id == vintage_id,
            ReactionReturn.policy_version == policy.version,
            ReactionReturn.calendar_version.in_([c.version for c in calendars.values()]),
        )
    ).all()
    series_cache = {}
    by_version = {c.version: c for c in calendars.values()}
    for window in windows:
        calendar = by_version[window.calendar_version]
        previous = session.scalar(
            select(ReactionEvaluation)
            .where(
                ReactionEvaluation.return_id == window.id,
                ReactionEvaluation.evaluated_at <= evaluated_at,
            )
            .order_by(ReactionEvaluation.evaluated_at.desc())
            .limit(1)
        )
        end_pos = calendar.opens.index(window.anchor) + window.horizon
        endpoint = calendar.opens[end_pos] if end_pos < len(calendar.opens) else None
        if previous:
            if previous.evaluated_at == evaluated_at or previous.final:
                continue
            if (
                endpoint is not None
                and previous.evaluated_at < endpoint
                and evaluated_at < endpoint
            ):
                continue
        description = window.inputs
        key = json.dumps(description, sort_keys=True)
        if key not in series_cache:
            data = inputs.series(description["data"])
            benchmark = (
                inputs.series(description["benchmark"]) if description["benchmark"] else None
            )
            series_cache[key] = data, benchmark
        data, benchmark = series_cache[key]
        reaction = measure(
            ReturnKey(
                window.asset,
                window.anchor,
                window.horizon,
                policy.version,
                calendar.version,
                vintage,
            ),
            calendar,
            data,
            evaluated_at=evaluated_at,
            benchmark=benchmark,
            policy=policy,
        )
        values = asdict(reaction)
        values.pop("key")
        session.add(
            ReactionEvaluation(
                return_id=window.id,
                evaluated_at=evaluated_at,
                **values,
                final=endpoint is None
                or (endpoint <= evaluated_at and vintage.cutoff <= evaluated_at),
            )
        )
        report.evaluations_added += 1
    session.flush()
    return report


def label_results(session: Session, *, evaluated_at: datetime, **filters) -> list[dict]:
    """Join labels to their latest stored evaluation at/before an explicit clock.

    None means no evaluation has been built at/before the requested instant; it is not
    evidence of an immature endpoint. Anchor failures retain independent reasons.
    """
    aware(evaluated_at)
    result = []
    for label in session.scalars(select(ReactionLabel).filter_by(**filters)):
        evaluation = (
            session.scalar(
                select(ReactionEvaluation)
                .where(
                    ReactionEvaluation.return_id == label.return_id,
                    ReactionEvaluation.evaluated_at <= evaluated_at,
                )
                .order_by(ReactionEvaluation.evaluated_at.desc())
                .limit(1)
            )
            if label.return_id
            else None
        )
        result.append(
            {
                "label": label,
                "evaluation": evaluation,
                "raw_reason": evaluation.raw_reason if evaluation else label.anchor_reason,
                "excess_reason": evaluation.excess_reason if evaluation else label.anchor_reason,
                "scaled_reason": evaluation.scaled_reason if evaluation else label.anchor_reason,
                "matured": evaluation.matured if evaluation else None,
            }
        )
    return result
