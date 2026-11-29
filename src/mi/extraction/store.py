"""Append extraction evidence, preserving canonical calls and every later interpretation."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import and_, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from mi.core.forecast_key import forecast_key, normalise_text
from mi.core.ids import sha256_text
from mi.db.models import ExtractionResult, ExtractionRun, Forecast, ForecastSighting, Target, View
from mi.extraction.contracts import ForecastPayload, TriagePayload, ViewPayload, validate_forecast
from mi.llm import BatchItem, Document
from mi.llm.prompt import canonical_json
from mi.registry.entities import record_unmapped
from mi.registry.matching import match_entity, resolve_target


def input_signature(document: Document) -> str:
    return sha256_text(canonical_json([document.text, dict(document.meta)]))


def _target(session: Session, target_text: str) -> str | None:
    """Only a canonical ID or an unambiguous exact registry name can resolve a target."""
    direct = resolve_target(session, target_text)
    if direct:
        return direct.id
    matches = [
        t.id
        for t in session.scalars(select(Target))
        if normalise_text(t.name) == normalise_text(target_text)
    ]
    return matches[0] if len(matches) == 1 else None


def _store_forecast(
    session: Session,
    document: Document,
    run: ExtractionRun,
    payload: ForecastPayload,
    window_days: int,
) -> dict[str, Any]:
    meta = document.meta
    published_at = datetime.fromisoformat(meta["published_at"]) if meta["published_at"] else None
    validate_forecast(
        payload, document.text, published_at, meta["backfill"], window_days=window_days
    )
    author = payload.forecaster
    person = match_entity(session, author.person, "person", threshold=1) if author.person else None
    institution = (
        match_entity(session, author.institution, "institution", threshold=1)
        if author.institution
        else None
    )
    unresolved_author = normalise_text(author.person or author.institution or "")
    forecaster_text = None if person or (not author.person and institution) else unresolved_author
    target_id = _target(session, payload.target_text)
    unresolved_target = None if target_id else payload.target_text
    relative_id = (
        _target(session, payload.relative_target_text) if payload.relative_target_text else None
    )
    key = forecast_key(
        person_id=person.id if person else None,
        # An unknown named person must not collapse into the institution's house view.
        institution_id=institution.id if institution and not author.person else None,
        forecaster_text=forecaster_text,
        target_id=target_id,
        unresolved_target_text=unresolved_target,
        made_at=payload.made_at,
        forecast_type=payload.forecast_type,
    )
    if person:
        identity = Forecast.person_id == person.id
    elif forecaster_text:
        identity = and_(Forecast.person_id.is_(None), Forecast.forecaster_text == forecaster_text)
    else:
        identity = and_(
            Forecast.person_id.is_(None),
            Forecast.forecaster_text.is_(None),
            Forecast.institution_id == institution.id,
        )
    target_identity = Forecast.target_id == target_id if target_id else Forecast.target_id.is_(None)
    # Serialize same-forecaster/target inserts: key conflicts, revisions, and sightings must
    # agree even when workers process different documents simultaneously.
    lock_key = canonical_json(
        [
            str(person.id) if person else forecaster_text or str(institution.id),
            target_id or normalise_text(unresolved_target or ""),
        ]
    )
    session.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"), {"key": lock_key}
    )
    existing = session.scalar(select(Forecast).where(Forecast.forecast_key == key))
    if payload.retrospective and existing is None:
        raise ValueError("retrospective_without_prospective: cannot create a first instance")
    prior = None
    if payload.is_revision:
        candidates = session.scalars(
            select(Forecast)
            .where(
                identity,
                target_identity,
                Forecast.made_at < payload.made_at,
                Forecast.retrospective.is_(False),
            )
            .order_by(Forecast.made_at.desc(), Forecast.id.desc())
        )
        prior = next(
            (
                candidate
                for candidate in candidates
                if target_id
                or normalise_text(candidate.unresolved_target_text or "")
                == normalise_text(unresolved_target or "")
            ),
            None,
        )
    rank_reasons = []
    if target_id is None or (payload.relative_target_text and relative_id is None):
        rank_reasons.append("unresolved_target")
    if forecaster_text:
        rank_reasons.append("unresolved_forecaster")
    if not payload.horizon_explicit:
        rank_reasons.append("horizon_not_explicit")
    if payload.retrospective:
        rank_reasons.append("retrospective")
    if meta["published_at_confidence"] not in {"high", "medium"}:
        rank_reasons.append("publication_date_uncertain")
    if payload.condition_text:
        rank_reasons.append("condition_unverified")
    if payload.is_revision and prior is None:
        rank_reasons.append("revision_unresolved")
    normalized = {
        "person_id": person.id if person else None,
        # An unresolved named analyst is the forecaster; a known employer is context.
        # Keep the stored columns consistent with mi.core.forecast_key's precedence.
        "institution_id": institution.id if institution and (person or not author.person) else None,
        "forecaster_text": forecaster_text,
        "forecaster_role": author.role,
        "target_id": target_id,
        "unresolved_target_text": unresolved_target,
        "forecast_type": payload.forecast_type,
        "direction": payload.direction,
        "value_level": payload.value_level,
        "value_low": payload.value_low,
        "value_high": payload.value_high,
        "probability": payload.probability,
        "value_unit": payload.value_unit,
        "relative_target_id": relative_id,
        "relative_unresolved_text": payload.relative_target_text if not relative_id else None,
        "made_at": payload.made_at,
        "horizon_end": payload.horizon_end,
        "horizon_explicit": payload.horizon_explicit,
        "condition_text": payload.condition_text,
        "condition_deadline": payload.condition_deadline,
        "conviction": payload.conviction,
        "retrospective": False,
        "revision_of_id": prior.id if prior else None,
    }
    # Snapshots keep the new interpretation, even if this key already has a canonical call.
    snapshot = {
        k: v.isoformat() if isinstance(v, datetime) else str(v) if isinstance(v, uuid.UUID) else v
        for k, v in normalized.items()
    }
    snapshot.update(
        retrospective=payload.retrospective,
        forecast_key=key,
        ranking_eligible=not rank_reasons,
        ranking_exclusions=rank_reasons,
    )
    if existing is None:
        existing = Forecast(
            forecast_key=key,
            extraction_run_id=run.id,
            **normalized,
            meta={
                "target_text": payload.target_text,
                "forecaster": author.model_dump(),
                "reported_institution_id": str(institution.id) if institution else None,
                "ranking_eligible": not rank_reasons,
                "ranking_exclusions": rank_reasons,
            },
        )
        session.add(existing)
        session.flush()
        for kind, name in (
            ("person", author.person if person is None else None),
            ("institution", author.institution if institution is None else None),
        ):
            if name:
                record_unmapped(session, kind, name)
    sighting_id = session.scalar(
        insert(ForecastSighting)
        .values(
            forecast_id=existing.id,
            document_id=uuid.UUID(document.id),
            extraction_run_id=run.id,
            sighting_tier=payload.sighting_tier,
            quote=payload.quote,
            char_start=payload.char_start,
            char_end=payload.char_end,
            text_sha256=sha256_text(document.text),
            retrospective=payload.retrospective,
        )
        .on_conflict_do_nothing(constraint="uq_forecast_sightings_location")
        .returning(ForecastSighting.id)
    )
    if sighting_id is None:
        sighting_id = session.scalar(
            select(ForecastSighting.id).where(
                ForecastSighting.forecast_id == existing.id,
                ForecastSighting.document_id == uuid.UUID(document.id),
                ForecastSighting.char_start == payload.char_start,
                ForecastSighting.char_end == payload.char_end,
            )
        )
    return {
        "status": "stored",
        "forecast_id": str(existing.id),
        "sighting_id": str(sighting_id),
        "normalized": snapshot,
    }


def store_result(
    session: Session,
    stage: str,
    document: Document,
    item: BatchItem,
    *,
    window_days: int = 7,
    discarded: str | None = None,
) -> ExtractionResult:
    """Insert raw and normalized snapshots. The caller commits atomically with queue completion."""
    provenance = item.provenance
    run = ExtractionRun(
        task="triage" if stage == "triage" else "extraction",
        provider=provenance.provider,
        mode=provenance.mode,
        model=provenance.model,
        prompt_sha=provenance.prompt_sha,
        schema_version=provenance.schema_version,
        document_id=uuid.UUID(document.id),
        document_ids=[uuid.UUID(document.id)],
        raw_json=item.data,
        provenance={
            **provenance.as_dict(),
            "input_meta": dict(document.meta),
            "text_sha256": sha256_text(document.text),
            "hindsight_window_days": window_days,
        },
    )
    session.add(run)
    session.flush()
    if discarded:
        data = {"status": "discarded", "reason": discarded}
    elif stage == "triage":
        try:
            data = TriagePayload.model_validate(item.data).model_dump(mode="json")
        except ValueError as exc:
            data = {"status": "rejected", "reason": str(exc), "has_forecasts": False}
    elif stage == "forecasts":
        data = {"views": [], "forecasts": []}
        for view in item.data["views"]:
            try:
                parsed = ViewPayload.model_validate(view)
                stored = View(
                    document_id=uuid.UUID(document.id),
                    extraction_run_id=run.id,
                    **parsed.model_dump(),
                )
                session.add(stored)
                session.flush()
                data["views"].append({"id": str(stored.id), **parsed.model_dump()})
            except ValueError as exc:
                data["views"].append({"status": "rejected", "reason": str(exc)})
        for raw in item.data["forecasts"]:
            try:
                payload = ForecastPayload.model_validate(raw)
                with session.begin_nested():
                    decision = _store_forecast(session, document, run, payload, window_days)
            except ValueError as exc:
                decision = {"status": "rejected", "reason": str(exc)}
            data["forecasts"].append(decision)
    else:
        raise ValueError(f"unknown extraction stage {stage!r}")
    result = ExtractionResult(
        extraction_run_id=run.id,
        document_id=uuid.UUID(document.id),
        stage=stage,
        input_signature=input_signature(document),
        data=data,
    )
    session.add(result)
    session.flush()
    return result


_ANNOTATION_STORE_EXPORTS = frozenset(
    {
        "AnnotationIdentity",
        "SeatConfig",
        "annotation_input_signature",
        "build_annotation_identity",
        "get_successful_annotation",
        "ingest_annotation_attempt",
        "list_annotation_entities",
        "list_failed_annotations",
        "record_failed_annotation",
        "resolve_annotation_entity_target",
        "store_annotation",
        "store_batch_annotations",
    }
)


def __getattr__(name: str) -> Any:
    if name in _ANNOTATION_STORE_EXPORTS:
        from mi.annotation import store as _ann_store

        return getattr(_ann_store, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
