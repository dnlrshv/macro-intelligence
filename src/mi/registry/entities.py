"""Record unresolved forecaster entities and surface recurring clusters."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from mi.db.models import UnmappedEntity
from mi.registry.matching import normalize_name

UNMAPPED_ENTITY_KINDS = frozenset(
    {
        "person",
        "institution",
        "ticker",
        "index",
        "fx",
        "rate",
        "commodity",
        "sector",
        "country",
        "issuer",
        "security",
    }
)


def record_unmapped(session: Session, entity_kind: str, display_name: str) -> UnmappedEntity:
    """Increment a normalized entity's sighting count; unresolved strings remain unlinked."""
    normalized = normalize_name(display_name)
    if entity_kind not in UNMAPPED_ENTITY_KINDS or not normalized:
        raise ValueError("entity_kind must be a supported entity kind and name must be non-empty")
    statement = insert(UnmappedEntity).values(
        entity_kind=entity_kind,
        normalized_name=normalized,
        display_name=display_name.strip(),
        sightings=1,
        examples=[display_name.strip()],
    )
    statement = statement.on_conflict_do_update(
        constraint="uq_unmapped_entities_entity_kind_normalized_name",
        set_={
            "sightings": UnmappedEntity.sightings + 1,
            "updated_at": func.now(),
            "examples": func.array_append(UnmappedEntity.examples, display_name.strip()),
        },
    )
    session.execute(statement)
    return session.scalar(
        select(UnmappedEntity).where(
            UnmappedEntity.entity_kind == entity_kind,
            UnmappedEntity.normalized_name == normalized,
        )
    )


def review_clusters(session: Session, *, minimum_sightings: int = 5) -> list[UnmappedEntity]:
    """Return recurring clusters only; suitable for a weekly digest command."""
    return list(
        session.scalars(
            select(UnmappedEntity)
            .where(UnmappedEntity.sightings >= minimum_sightings)
            .order_by(UnmappedEntity.sightings.desc(), UnmappedEntity.normalized_name)
        ).all()
    )
