"""Idempotent persistence of institutional forecast vintages."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.db.models import Forecast, ForecastType, Institution, Target
from mi.institutional.loaders import PROVIDERS, ForecastRow

_INSTITUTION_NAMES = {
    "imf": "International Monetary Fund",
    "oecd": "Organisation for Economic Co-operation and Development",
    "federal-reserve": "Federal Reserve",
    "ecb": "European Central Bank",
    "snb": "Swiss National Bank",
    "philadelphia-fed": "Federal Reserve Bank of Philadelphia",
}


def _key(row: ForecastRow, institution_slug: str) -> str:
    """Stable key includes forecast period, unlike narrative-call keys."""
    payload = json.dumps(
        [
            "fk2",
            "institutional",
            row.provider,
            institution_slug,
            row.target_id or row.unresolved_target_text,
            row.country,
            row.source_series,
            row.publication_date.isoformat(),
            row.period,
            "level",
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return "fk2:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def persist_forecasts(session: Session, rows: Iterable[ForecastRow]) -> int:
    """Insert unseen rows, preserving publication time and exact forecast period.

    Existing rows with the same provider, vintage, target, and period are left unchanged.
    Unknown targets remain unresolved even if the parser recognized the source metric.
    """
    inserted = 0
    for row in rows:
        provider = PROVIDERS[row.provider]
        institution = session.scalar(
            select(Institution).where(Institution.slug == provider.institution_slug)
        )
        if institution is None:
            institution = Institution(
                slug=provider.institution_slug,
                name=_INSTITUTION_NAMES[provider.institution_slug],
                aliases=[],
                external_ids={},
            )
            session.add(institution)
            session.flush()
        target_id = row.target_id
        if target_id is not None and session.get(Target, target_id) is None:
            target_id = None
        # Key from parser identity, not today's registry state: a later target seed
        # must not change the identity of an already ingested vintage.
        key = _key(row, provider.institution_slug)
        if session.scalar(select(Forecast.id).where(Forecast.forecast_key == key)) is not None:
            continue
        session.add(
            Forecast(
                forecast_key=key,
                institution_id=institution.id,
                target_id=target_id,
                unresolved_target_text=row.unresolved_target_text
                or (row.source_series if target_id is None else None),
                forecast_type=ForecastType.LEVEL,
                value_level=row.value,
                value_unit=row.unit,
                made_at=row.publication_date,
                horizon_end=row.horizon_end,
                horizon_explicit=True,
                condition_text=row.condition_text,
                meta={
                    "institutional": True,
                    "provider": row.provider,
                    "period": row.period,
                    "vintage": row.publication_date.isoformat(),
                    "country": row.country,
                    "source_series": row.source_series,
                },
            )
        )
        inserted += 1
    session.flush()
    return inserted
