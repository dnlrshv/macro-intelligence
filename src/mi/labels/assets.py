"""Document asset joins through Q2b; no annotation is required for coverage."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.annotation.validation import excludes_annotation_vote
from mi.db.models import Annotation, AnnotationEntity, Document, ExtractionRun, Source, Target
from mi.registry.matching import extract_target_names, resolve_target_name


@dataclass(frozen=True)
class AssetPlan:
    id: str
    market: str
    kind: str
    symbol: str
    target_id: str | None = None


CONTEXT = {
    "IMOEX": AssetPlan("IMOEX", "MOEX", "price", "IMOEX", "INDEX.IMOEX"),
    "USD/RUB": AssetPlan("USD/RUB", "MOEX", "reference_fx", "USD/RUB", "FX.USDRUB"),
    "OFZ10y": AssetPlan("OFZ10y", "MOEX", "yield", "OFZ10y", "RU.GOVT_YIELD.10Y"),
    "SPX": AssetPlan("SPX", "US", "price", "SPX", "INDEX.SPX"),
    "UST10y": AssetPlan("UST10y", "US", "yield", "UST10y", "US.GOVT_YIELD.10Y"),
    "DXY": AssetPlan("DXY", "US", "price", "DXY"),
    "Brent": AssetPlan("Brent", "US", "price", "Brent", "CMDTY.BRENT"),
}
CONTEXT_TARGETS = {plan.target_id: plan for plan in CONTEXT.values() if plan.target_id}


def russian_document(document: Document, source: Source) -> bool:
    language = (document.lang or "").lower().replace("_", "-").split("-")[0]
    regions = {tag.lower() for tag in source.region_tags}
    source_language = str(source.config.get("language", source.config.get("lang", ""))).lower()
    return (
        language == "ru"
        or bool(regions & {"ru", "russia", "rus", "россия"})
        or source_language.replace("_", "-").split("-")[0] == "ru"
    )


def target_plan(target: Target) -> AssetPlan | None:
    if target.id in CONTEXT_TARGETS:
        return CONTEXT_TARGETS[target.id]
    if (target.meta or {}).get("issuer_vs_security") == "issuer":
        return None
    market = (target.meta or {}).get("reaction_market")
    if market is None:
        market = "MOEX" if target.region == "RU" or target.id.startswith("EQ.MOEX.") else "US"
    if target.kind not in {"stock", "index", "fx", "yield", "rate", "commodity"}:
        return None
    # Unsupported market calendars must never silently become US sessions.
    if market not in {"MOEX", "US"} or (
        market == "US" and target.region != "US" and not (target.meta or {}).get("reaction_market")
    ):
        return None
    kind = {"stock": "equity", "rate": "yield", "yield": "yield"}.get(target.kind, "price")
    return AssetPlan(target.id, market, kind, target.id, target.id)


def consensus_entities(
    session: Session, doc: Document, evaluated_at: datetime
) -> tuple[set[str], list[str]]:
    """Equal-weight strict majority; newest successful cell per stable seat, current revision.

    Multiple prompts/config revisions never give one seat extra votes. Failed attempts,
    stale document revisions and annotations from after evaluation do not vote.
    """
    cells = session.execute(
        select(Annotation, ExtractionRun)
        .join(ExtractionRun, ExtractionRun.id == Annotation.extraction_run_id)
        .where(
            Annotation.document_id == doc.id,
            Annotation.content_version == doc.content_version,
            Annotation.ok,
            Annotation.created_at <= evaluated_at,
        )
        .order_by(Annotation.created_at.desc(), Annotation.id.desc())
    ).all()
    latest = {}
    for annotation, run in cells:
        if excludes_annotation_vote(annotation.data):
            continue
        seat = run.provenance.get("seat") or annotation.seat_revision
        latest.setdefault(seat, annotation)
    if not latest:
        return set(), []
    ids = [cell.id for cell in latest.values()]
    votes: dict = {identifier: set() for identifier in ids}
    for annotation_id, target_id in session.execute(
        select(AnnotationEntity.annotation_id, AnnotationEntity.target_id).where(
            AnnotationEntity.annotation_id.in_(ids), AnnotationEntity.target_id.is_not(None)
        )
    ):
        votes[annotation_id].add(target_id)
    counts = Counter(target for targets in votes.values() for target in targets)
    return {target for target, count in counts.items() if count * 2 > len(ids)}, sorted(
        map(str, ids)
    )


def select_assets(
    session: Session,
    doc: Document,
    source: Source,
    *,
    evaluated_at: datetime,
    resolution_cache: dict | None = None,
) -> list[tuple[AssetPlan, dict]]:
    """Market context + conservative registry matches + current annotation consensus."""
    names = (
        ("IMOEX", "USD/RUB", "OFZ10y")
        if russian_document(doc, source)
        else ("SPX", "UST10y", "DXY", "Brent")
    )
    selected = {name: (CONTEXT[name], {"selection": "market_context"}) for name in names}
    text = "\n".join(filter(None, (doc.title, doc.clean_text)))
    candidates = extract_target_names(session, text)
    as_of = (doc.published_at or doc.first_seen_at).astimezone(ZoneInfo("Europe/Moscow")).date()
    cache = resolution_cache if resolution_cache is not None else {}
    for name in sorted(candidates):
        key = (name, as_of)
        if key not in cache:
            cache[key] = resolve_target_name(session, name, as_of=as_of)
        target = cache[key]
        plan = target_plan(target) if target is not None else None
        if plan:
            selected.setdefault(
                plan.id, (plan, {"selection": "deterministic_registry", "matched_text": name})
            )
    entities, annotation_ids = consensus_entities(session, doc, evaluated_at)
    for target_id in sorted(entities):
        target = session.get(Target, target_id)
        # Consensus IDs are revalidated by the same dated registry resolver.
        target = resolve_target_name(session, target.id, as_of=as_of) if target else None
        plan = target_plan(target) if target else None
        if plan:
            selected.setdefault(
                plan.id,
                (plan, {"selection": "annotation_consensus", "annotation_ids": annotation_ids}),
            )
    return [selected[key] for key in sorted(selected)]
