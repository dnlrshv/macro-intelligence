"""Point-in-time target resolution for stored annotation entities."""

from __future__ import annotations

from types import SimpleNamespace

from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.annotation.store import (
    ResolutionCache,
    _coerce_as_of_date,
    resolve_annotation_entity_target,
)
from mi.db.events import record_event
from mi.db.models import Annotation, AnnotationEntity, Document
from mi.extraction.contracts import AnnotationEntityPayloadV4
from mi.registry.loader import registry_health, registry_health_message


def re_resolve(
    session: Session, *, apply: bool = False, include_resolved: bool = False
) -> tuple[int, int]:
    health, count = registry_health(session)
    if health != "current":
        raise ValueError(registry_health_message(health, count))
    entities = Annotation.data["annotation"]["entities"]
    statement = (
        select(
            AnnotationEntity,
            entities[AnnotationEntity.ordinal],
            Document.published_at,
            Document.available_at,
            Annotation.content_version,
            Document.content_version,
            Document.meta["revisions"],
            Document.clean_text,
        )
        .join(Annotation, Annotation.id == AnnotationEntity.annotation_id)
        .join(Document, Document.id == AnnotationEntity.document_id)
        .order_by(AnnotationEntity.id)
        .execution_options(yield_per=500)
    )
    if not include_resolved:
        statement = statement.where(AnnotationEntity.target_id.is_(None))
    if apply:
        statement = statement.with_for_update(of=AnnotationEntity)
    examined = matched = 0
    cache: ResolutionCache = {}
    for (
        row,
        parsed,
        published_at,
        available_at,
        version,
        current,
        revisions,
        clean_text,
    ) in session.execute(statement):
        as_of = published_at or available_at
        if version != current and isinstance(revisions, list):
            previous = next((entry for entry in revisions if entry.get("version") == version), None)
            if previous is not None:
                as_of = previous.get("published_at") or previous.get("ingested_at") or as_of
        examined += 1
        parsed = parsed or {}
        # The normalized entity JSON carries the original sector code even on legacy rows.
        candidate = AnnotationEntityPayloadV4.model_construct(
            kind=row.kind,
            canonical_id=row.canonical_id or parsed.get("canonical_id"),
            unresolved_text=row.unresolved_text,
            sector_code=parsed.get("sector_code"),
            measure=parsed.get("measure"),
            label_en=parsed.get("label_en"),
            evidence_quote=row.evidence_quote,
        )
        notes = []
        target, _ = resolve_annotation_entity_target(
            session,
            candidate,
            as_of=_coerce_as_of_date(as_of),
            notes=notes,
            doc=SimpleNamespace(clean_text=clean_text if version == current else ""),
            retry_incompatible=True,
            _cache=cache,
        )
        previous_target_id = row.target_id
        # A single currency and a quoted pair use different direction conventions. Clear
        # transitions rather than silently carrying the old sign into another convention.
        if target and any(
            source
            and (source.startswith("FX.") != target.startswith("FX."))
            and (source.startswith("FX.") or target.startswith("FX."))
            for source in (previous_target_id, candidate.canonical_id)
        ):
            target = None
            notes.append({"reason": "fx_sign_convention_changed"})
        if target and target.startswith("FX."):
            pair = target[3:]
            if len(pair) == 6 and any(
                source == f"FX.{pair[3:]}{pair[:3]}"
                for source in (previous_target_id, candidate.canonical_id)
            ):
                target = None
                notes.append({"reason": "fx_sign_convention_changed"})
        if apply:
            reasons = list(dict.fromkeys(note.get("reason", "") for note in notes))
            if target == previous_target_id:
                reasons.insert(0, "unchanged")
            reason = ", ".join(reasons) or "resolved"
            print(
                f"{row.id}: {previous_target_id or 'null'} -> {target or 'null'}; reason: {reason}"
            )
        if target == previous_target_id:
            continue
        matched += 1
        if apply:
            record_event(
                session,
                "annotation.re_resolved",
                entity_type="annotation_entity",
                entity_id=row.id,
                actor="mi annotate re-resolve",
                payload={
                    "target_id": target,
                    "previous_target_id": previous_target_id,
                    "notes": notes,
                    "annotation_id": str(row.annotation_id),
                    "document_id": str(row.document_id),
                },
            )
            if target is None and row.canonical_id is None and row.unresolved_text is None:
                # Pre-v3 rows could store all identity in target_id and the parsed payload.
                row.canonical_id = candidate.canonical_id or previous_target_id
            row.target_id = target
    return examined, matched
