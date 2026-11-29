"""Transport-independent operations over existing retrieval and brief storage."""

from dataclasses import dataclass
from datetime import UTC, datetime

from pydantic import BaseModel
from sqlalchemy import Engine, text

from mi.api import models as m
from mi.briefs.engine import BriefEngine
from mi.briefs.store import BriefLogStore, forecasts_for_hits, watchlist_list
from mi.core.guard import check_data_root
from mi.core.redistribution import WITHHELD, redistributable_body_sql
from mi.core.settings import Settings
from mi.retrieval.config import RetrievalConfig
from mi.retrieval.filters import SearchFilters
from mi.retrieval.search import search


@dataclass(frozen=True)
class Operation:
    name: str
    request: type[BaseModel]
    response: type[BaseModel]
    method: str = "GET"
    path: str = ""


READ_OPERATIONS = (
    Operation("search", m.SearchRequest, m.SearchResponse),
    Operation("documents", m.DocumentsRequest, m.DocumentsResponse),
    Operation("forecasts", m.ForecastsRequest, m.ForecastsResponse),
    Operation("forecasters", m.ForecastersRequest, m.ForecastersResponse),
    Operation("leaderboard", m.LeaderboardRequest, m.LeaderboardResponse),
    Operation("consensus", m.ConsensusRequest, m.ConsensusResponse),
    Operation("watchlist", m.WatchlistRequest, m.WatchlistResponse),
    Operation("briefs", m.BriefsRequest, m.BriefsResponse),
)
RUN_BRIEF = Operation("run_brief", m.RunBriefRequest, m.RunBriefResponse, "POST", "/v1/briefs")
OPERATIONS = (*READ_OPERATIONS, RUN_BRIEF)


def untrusted(value: str | None) -> m.UntrustedText | None:
    return m.UntrustedText(text=value) if value is not None else None


# Stable identities keep two people with the same name separate and include unmapped names.
IDENTITY = """CASE WHEN f.person_id IS NOT NULL THEN 'person:' || f.person_id::text
    WHEN f.institution_id IS NOT NULL THEN 'institution:' || f.institution_id::text
    ELSE 'text:' || f.forecaster_text END"""
NAME = "coalesce(p.name, i.name, f.forecaster_text)"
JOINS = "LEFT JOIN people p ON p.id=f.person_id LEFT JOIN institutions i ON i.id=f.institution_id"
# Preserve historical visibility and revisions. Future-created rows cannot leak into as_of reads.
VISIBLE = """f.made_at <= coalesce(:as_of, now()) AND f.created_at <= coalesce(:as_of, now())
    AND (f.superseded_at IS NULL OR f.superseded_at > coalesce(:as_of, now()))
    AND NOT f.retrospective"""


class Service:
    def __init__(self, engine: Engine, settings: Settings, *, brief_factory=BriefEngine):
        self.engine = engine
        self.settings = settings
        self.brief_factory = brief_factory

    def execute(self, operation: Operation, request: BaseModel) -> BaseModel:
        check_data_root(self.settings)
        with self.engine.begin() as conn:
            if operation in READ_OPERATIONS:
                conn.execute(text("SET TRANSACTION READ ONLY"))
            elif operation != RUN_BRIEF:
                raise ValueError("Unknown operation")
            result = getattr(self, operation.name)(conn, request)
            return operation.response.model_validate(result)

    def search(self, conn, request: m.SearchRequest):
        hits = search(
            conn,
            request.query,
            filters=SearchFilters(
                as_of=request.as_of or datetime.now(UTC),
                region=request.region,
                asset_class=request.asset_class,
                sector=request.sector,
                max_tier=request.max_tier,
            ),
            k=request.limit + request.offset,
            config=RetrievalConfig(max_k=max(500, request.limit + request.offset)),
        )
        return {
            "items": [
                m.SearchHit(
                    chunk_id=h.chunk_id,
                    document_id=h.document_id,
                    ord=h.ord,
                    content=untrusted(h.text),
                    title=untrusted(h.document.title),
                    url=h.document.url,
                    score=h.score,
                    char_start=h.char_start,
                    char_end=h.char_end,
                )
                for h in hits[request.offset :]
            ]
        }

    def documents(self, conn, request: m.DocumentsRequest):
        rows = conn.execute(
            text(
                """
            SELECT id, source_id, title, url, published_at, available_at, text_sha256,
                CASE WHEN {shareable} THEN clean_text END AS clean_text,
                NOT ({shareable}) AS withheld
            FROM documents d WHERE (CAST(:document_id AS uuid) IS NULL OR id = :document_id)
              AND available_at <= coalesce(:as_of, now())
            ORDER BY available_at DESC, id LIMIT :limit OFFSET :offset
        """.format(shareable=redistributable_body_sql("d"))
            ),
            request.model_dump(),
        ).mappings()
        return {
            "items": [
                m.Document(
                    **{
                        k: v for k, v in row.items() if k not in {"title", "clean_text", "withheld"}
                    },
                    title=untrusted(row["title"]),
                    content=None if row["withheld"] else untrusted(row["clean_text"]),
                    content_withheld=WITHHELD if row["withheld"] else None,
                )
                for row in rows
            ]
        }

    def forecasts(self, conn, request: m.ForecastsRequest):
        rows = conn.execute(
            text(f"""
            SELECT f.id, {NAME} AS forecaster, f.target_id, f.unresolved_target_text,
                f.forecast_type::text, f.direction, f.value_level, f.value_low, f.value_high,
                f.probability, f.value_unit, f.made_at, f.horizon_end
            FROM forecasts f {JOINS}
            WHERE (CAST(:forecast_id AS uuid) IS NULL OR f.id = :forecast_id)
              AND (CAST(:target_id AS text) IS NULL OR f.target_id = :target_id) AND {VISIBLE}
            ORDER BY f.made_at DESC, f.id LIMIT :limit OFFSET :offset
        """),
            request.model_dump(),
        ).mappings()
        return {
            "items": [
                m.Forecast(
                    **{k: v for k, v in row.items() if k != "unresolved_target_text"},
                    unresolved_target=untrusted(row["unresolved_target_text"]),
                )
                for row in rows
            ]
        }

    def forecasters(self, conn, request: m.ForecastersRequest):
        rows = conn.execute(
            text(f"""
            SELECT DISTINCT {IDENTITY} AS id, {NAME} AS name,
                CASE WHEN f.person_id IS NOT NULL THEN 'person'
                     WHEN f.institution_id IS NOT NULL THEN 'institution' ELSE 'text' END AS kind
            FROM forecasts f {JOINS}
            ORDER BY name, id LIMIT :limit OFFSET :offset
        """),
            request.model_dump(),
        ).mappings()
        return {"items": list(rows)}

    def leaderboard(self, conn, request: m.LeaderboardRequest):
        # One call = one trial. A forecast-level score already summarizes the call;
        # otherwise use its latest 1x score. Never rank 2x/3x diagnostics.
        rows = conn.execute(
            text(f"""
            WITH trials AS (
                SELECT DISTINCT ON (s.forecast_id) s.forecast_id, s.value
                FROM scores s LEFT JOIN resolutions r ON r.id=s.resolution_id
                WHERE s.metric=:metric AND s.policy_version=:policy_version
                    AND s.value IS NOT NULL
                    AND (s.resolution_id IS NULL
                        OR (r.forecast_id=s.forecast_id AND r.horizon_mult=1))
                ORDER BY s.forecast_id, (s.resolution_id IS NULL) DESC,
                    s.created_at DESC, s.id DESC
            )
            SELECT {IDENTITY} AS forecaster_id, {NAME} AS forecaster,
                avg(t.value) AS score, count(*) AS sample_size
            FROM trials t JOIN forecasts f ON f.id=t.forecast_id {JOINS}
            WHERE NOT f.retrospective
            GROUP BY forecaster_id, {NAME}
            ORDER BY score DESC, forecaster_id LIMIT :limit OFFSET :offset
        """),
            request.model_dump(),
        ).mappings()
        return {
            "metric": request.metric,
            "policy_version": request.policy_version,
            "items": list(rows),
        }

    def consensus(self, conn, request: m.ConsensusRequest):
        row = (
            conn.execute(
                text(f"""
            SELECT count(*) FILTER (WHERE direction=-1) AS down,
                count(*) FILTER (WHERE direction=0) AS flat,
                count(*) FILTER (WHERE direction=1) AS up, count(*) AS sample_size
            FROM forecasts f WHERE target_id=:target_id AND forecast_type='direction' AND {VISIBLE}
        """),
                request.model_dump(),
            )
            .mappings()
            .one()
        )
        return {"target_id": request.target_id, **row}

    def watchlist(self, conn, request: m.WatchlistRequest):
        return {"owner_id": request.owner_id, "topics": watchlist_list(conn, request.owner_id)}

    def briefs(self, conn, request: m.BriefsRequest):
        rows = conn.execute(
            text("""
            SELECT id, owner_id, topic, mode, cited_ids, output, created_at FROM brief_log
            WHERE owner_id=:owner_id AND (CAST(:topic AS text) IS NULL OR lower(topic)=lower(:topic))
                AND (CAST(:brief_id AS uuid) IS NULL OR id=:brief_id)
            ORDER BY created_at DESC, id DESC LIMIT :limit OFFSET :offset
        """),
            request.model_dump(),
        ).mappings()
        return {
            "items": [
                m.CachedBrief(
                    **{k: v for k, v in row.items() if k != "output"},
                    content=untrusted(row["output"]),
                )
                for row in rows
            ]
        }

    def run_brief(self, conn, request: m.RunBriefRequest):
        engine = self.brief_factory(
            bind=conn,
            log_store=BriefLogStore(conn),
            forecast_lookup=lambda hits: forecasts_for_hits(conn, list(hits)),
        )
        result = engine.brief(
            request.topic,
            owner_id=request.owner_id,
            since_last=request.since_last,
        )
        return m.RunBriefResponse(
            topic=result.topic,
            owner_id=result.owner_id,
            content=untrusted(result.markdown),
            cited_ids=result.cited_ids,
            created_at=result.created_at,
            delta=result.delta,
        )
