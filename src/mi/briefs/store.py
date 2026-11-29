"""Postgres storage for brief history, watchlists, and owner theses."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from mi.briefs.engine import BriefResult
from mi.core.forecast_key import forecast_key
from mi.db.engine import Bind, connection_for
from mi.db.models import Forecast, ForecastType, Thesis


@dataclass(frozen=True, slots=True)
class BriefLogEntry:
    cited_ids: list[str]


class BriefLogStore:
    def __init__(self, bind: Bind) -> None:
        self.bind = bind

    def latest(self, owner_id: str | None, topic: str) -> Any:
        with connection_for(self.bind) as conn:
            row = conn.execute(
                text(
                    "SELECT cited_ids FROM brief_log WHERE owner_id = :owner_id "
                    "AND lower(topic) = lower(:topic) ORDER BY created_at DESC LIMIT 1"
                ),
                {"owner_id": owner_id or "default", "topic": topic},
            ).first()
        return BriefLogEntry(row.cited_ids) if row else None

    def prior_cited_ids(self, owner_id: str | None, topic: str) -> set[str]:
        with connection_for(self.bind) as conn:
            rows = conn.execute(
                text(
                    "SELECT cited_ids FROM brief_log WHERE owner_id = :owner_id "
                    "AND lower(topic) = lower(:topic)"
                ),
                {"owner_id": owner_id or "default", "topic": topic},
            ).scalars()
            all_ids: set[str] = set()
            for cited in rows:
                if isinstance(cited, list):
                    all_ids.update(cited)
            return all_ids

    cumulative_cited_ids = prior_cited_ids

    def append(self, result: BriefResult) -> None:
        with connection_for(self.bind) as conn:
            conn.execute(
                text(
                    "INSERT INTO brief_log (owner_id, topic, mode, query, cited_ids, provenance, output) "
                    "VALUES (:owner_id, :topic, :mode, :query, :cited_ids, :provenance, :output)"
                ).bindparams(
                    bindparam("query", type_=JSONB),
                    bindparam("cited_ids", type_=JSONB),
                    bindparam("provenance", type_=JSONB),
                ),
                {
                    "owner_id": result.owner_id or "default",
                    "topic": result.topic,
                    "mode": "delta" if result.delta else "on_demand",
                    "query": {"topic": result.topic, "delta": result.delta},
                    "cited_ids": result.cited_ids,
                    "provenance": {},
                    "output": result.markdown,
                },
            )


def watchlist_add(bind: Bind, owner_id: str, topic: str, *, kind: str = "theme") -> None:
    if not owner_id.strip() or not topic.strip() or not kind.strip():
        raise ValueError("owner_id, topic, and kind must not be empty")
    with connection_for(bind) as conn:
        conn.execute(
            text(
                "INSERT INTO watchlist (owner_id, kind, value) VALUES (:owner_id, :kind, :value) "
                "ON CONFLICT (owner_id, kind, value) DO NOTHING"
            ),
            {"owner_id": owner_id, "kind": kind, "value": topic.strip()},
        )


def watchlist_list(bind: Bind, owner_id: str) -> list[str]:
    with connection_for(bind) as conn:
        rows = conn.execute(
            text("SELECT value FROM watchlist WHERE owner_id = :owner_id ORDER BY kind, value"),
            {"owner_id": owner_id},
        ).scalars()
        return list(rows)


def watchlist_remove(bind: Bind, owner_id: str, topic: str) -> bool:
    with connection_for(bind) as conn:
        result = conn.execute(
            text(
                "DELETE FROM watchlist WHERE owner_id = :owner_id AND lower(value) = lower(:topic)"
            ),
            {"owner_id": owner_id, "topic": topic.strip()},
        )
        return bool(result.rowcount)


def thesis_add(
    bind: Bind,
    owner_id: str,
    title: str,
    statement: str,
    *,
    target_id: str | None = None,
    direction: int | None = None,
) -> Any:
    if not owner_id.strip() or not title.strip() or not statement.strip():
        raise ValueError("owner_id, title, and statement must not be empty")
    if (target_id is None) != (direction is None):
        raise ValueError("target_id and direction must be provided together")
    if direction is not None and direction not in (-1, 0, 1):
        raise ValueError("direction must be -1, 0, or 1")
    from sqlalchemy.orm import Session

    with Session(bind) as session, session.begin():
        forecast = None
        if target_id is not None:
            made_at = datetime.now(UTC)
            key = forecast_key(
                forecaster_text="owner",
                target_id=target_id,
                made_at=made_at,
                forecast_type=ForecastType.DIRECTION.value,
            )
            forecast = Forecast(
                forecast_key=key,
                forecaster_text="owner",
                target_id=target_id,
                forecast_type=ForecastType.DIRECTION,
                direction=direction,
                made_at=made_at,
                meta={"owner_thesis_title": title.strip(), "owner_id": owner_id},
            )
            session.add(forecast)
            session.flush()
        thesis = Thesis(
            owner_id=owner_id,
            title=title.strip(),
            body=statement.strip(),
            forecast_id=forecast.id if forecast else None,
        )
        session.add(thesis)
        session.flush()
        return thesis.id


def thesis_list(bind: Bind, owner_id: str, *, active_only: bool = True) -> list[dict[str, Any]]:
    clause = "AND closed_at IS NULL" if active_only else ""
    with connection_for(bind) as conn:
        rows = conn.execute(
            text(
                f"SELECT id, title, body AS statement, created_at, closed_at FROM theses "
                f"WHERE owner_id = :owner_id {clause} ORDER BY created_at, id"
            ),
            {"owner_id": owner_id},
        )
        return [dict(row._mapping) for row in rows]


def thesis_close(bind: Bind, owner_id: str, thesis_id: uuid.UUID | str) -> bool:
    with connection_for(bind) as conn:
        result = conn.execute(
            text(
                "UPDATE theses SET status = 'closed', closed_at = now() WHERE owner_id = :owner_id "
                "AND id = CAST(:thesis_id AS uuid) AND closed_at IS NULL"
            ),
            {"owner_id": owner_id, "thesis_id": thesis_id},
        )
        return bool(result.rowcount)


def watchlist_topics(bind: Bind, owner_id: str) -> list[str]:
    return watchlist_list(bind, owner_id)


def forecasts_for_hits(bind: Bind, hits: list[Any]) -> list[dict[str, Any]]:
    """Return retrieved scorable forecasts and their available track records."""
    if not hits:
        return []
    chunk_ids = [hit.chunk_id for hit in hits if getattr(hit, "chunk_id", None) is not None]
    if not chunk_ids:
        pairs = [
            (hit.document_id, hit.ord)
            for hit in hits
            if getattr(hit, "document_id", None) is not None
            and getattr(hit, "ord", None) is not None
        ]
        if pairs:
            with connection_for(bind) as conn:
                doc_ids = [p[0] for p in pairs]
                ords = [p[1] for p in pairs]
                rows = conn.execute(
                    text("""
                        SELECT c.id FROM chunks c
                        JOIN unnest(:doc_ids::uuid[], :ords::int[]) AS t(doc_id, ord)
                          ON c.document_id = t.doc_id AND c.ord = t.ord
                    """),
                    {"doc_ids": doc_ids, "ords": ords},
                ).scalars()
                chunk_ids = list(rows)
    if not chunk_ids:
        return []

    with connection_for(bind) as conn:
        rows = conn.execute(
            text("""
                SELECT fs.document_id, f.id, coalesce(p.name, i.name, f.forecaster_text) AS forecaster,
                       i.name AS institution, f.forecast_type::text AS forecast_type,
                       f.direction, f.value_level, f.value_low, f.value_high, f.probability,
                       f.value_unit, f.horizon_end, f.made_at,
                       array_agg(DISTINCT c.ord ORDER BY c.ord) AS chunk_ords,
                       tr.sample_size, tr.score
                FROM forecast_sightings fs
                JOIN forecasts f ON f.id = fs.forecast_id
                JOIN documents d ON d.id = fs.document_id
                JOIN chunks c ON c.document_id = fs.document_id
                             AND c.char_start <= fs.char_start
                             AND fs.char_end <= c.char_end
                LEFT JOIN people p ON p.id = f.person_id
                LEFT JOIN institutions i ON i.id = f.institution_id
                LEFT JOIN LATERAL (
                    SELECT count(s.value) AS sample_size,
                           avg(s.value) AS score
                    FROM forecasts f_prev
                    JOIN scores s ON s.forecast_id = f_prev.id
                    WHERE s.value IS NOT NULL
                      AND f_prev.id != f.id
                      AND (
                          (f.person_id IS NOT NULL AND f_prev.person_id = f.person_id)
                          OR (f.person_id IS NULL AND f.institution_id IS NOT NULL AND f_prev.institution_id = f.institution_id)
                          OR (f.person_id IS NULL AND f.institution_id IS NULL AND f.forecaster_text IS NOT NULL AND f_prev.forecaster_text = f.forecaster_text)
                      )
                ) tr ON true
                WHERE c.id = ANY(:chunk_ids)
                  AND NOT fs.retrospective
                  AND NOT f.retrospective
                  AND f.superseded_at IS NULL
                  AND fs.char_start >= 0
                  AND fs.char_end > fs.char_start
                  AND fs.char_end <= length(d.clean_text)
                  AND fs.text_sha256 IS NOT NULL
                  AND d.text_sha256 IS NOT NULL
                  AND fs.text_sha256 = d.text_sha256
                  AND btrim(fs.quote) <> ''
                  AND fs.quote = substring(c.text FROM (fs.char_start - c.char_start + 1) FOR (fs.char_end - fs.char_start))
                  AND fs.quote = substring(d.clean_text FROM (fs.char_start + 1) FOR (fs.char_end - fs.char_start))
                GROUP BY fs.document_id, f.id, p.name, i.name, f.made_at, tr.sample_size, tr.score
                ORDER BY fs.document_id, f.made_at DESC
            """),
            {"chunk_ids": chunk_ids},
        )
        forecasts = []
        for row in rows:
            call = row.forecast_type
            if row.direction is not None:
                call += " " + {1: "up", 0: "flat", -1: "down"}[row.direction]
            elif row.value_level is not None:
                call += f" {row.value_level:g} {row.value_unit or ''}".strip()
            elif row.value_low is not None:
                call += f" {row.value_low:g}–{row.value_high:g} {row.value_unit or ''}".strip()
            elif row.probability is not None:
                call += f" {row.probability:.0%} probability"
            citations = [f"{row.document_id}:{ord_}" for ord_ in row.chunk_ords]
            forecast: dict[str, Any] = {
                "forecaster": row.forecaster or "Unknown",
                "institution": row.institution or "—",
                "call": call,
                "horizon": row.horizon_end.isoformat() if row.horizon_end else None,
                "citations": citations[:1],
            }
            if row.sample_size:
                forecast["track_record"] = {
                    "score": round(row.score, 4),
                    "sample_size": row.sample_size,
                }
            forecasts.append(forecast)
        return forecasts
