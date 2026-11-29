"""Hybrid search: Postgres full-text first, optional pgvector ANN, dissent-protected mode.

Full-text search runs on ``documents.tsv`` (language-aware, title-weighted) to find candidate
documents, then ranks the chunks of those documents with the document's own text-search
configuration (english, russian, ... with ``simple`` as the fallback). Queries go through
``websearch_to_tsquery``. Scores are relevance times a recency boost times a source-tier boost
(``RetrievalConfig``). Dissent-protected retrieval fetches opposing-stance evidence by relevance
alone: it never reads forecaster scores and applies no source-tier boost. A document whose
body was read through a premium session is a candidate when the owner allows redistribution
(:mod:`mi.core.redistribution`).
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Integer, Row, Text, bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY, UUID

from mi.core.redistribution import redistributable_body_sql
from mi.db.engine import Bind, connection_for
from mi.retrieval.config import RetrievalConfig, embeddings_enabled
from mi.retrieval.embeddings import EmbeddingProvider, get_default_provider
from mi.retrieval.filters import PICKED_SQL, SearchFilters, utc
from mi.retrieval.stance import labels_for, opposing_signs, stance_sign
from mi.retrieval.types import DissentEvidence, DocumentInfo, Hit

# Document language (primary subtag of documents.lang) -> text-search configuration. This must
# agree with the generated documents.tsv column (mi.db.models); a test checks the parity.
LANG_CONFIGS: dict[str, str] = {
    "en": "english",
    "ru": "russian",
    "de": "german",
    "fr": "french",
    "es": "spanish",
    "it": "italian",
    "pt": "portuguese",
    "nl": "dutch",
    "sv": "swedish",
}
FALLBACK_CONFIG = "simple"
_ALL_CONFIGS = (*dict.fromkeys(LANG_CONFIGS.values()), FALLBACK_CONFIG)

CFG_SQL = (
    "CASE lower(split_part(coalesce(d.lang, ''), '-', 1)) "
    + " ".join(f"WHEN '{lang}' THEN '{cfg}'::regconfig" for lang, cfg in LANG_CONFIGS.items())
    + f" ELSE '{FALLBACK_CONFIG}'::regconfig END"
)
# d.tsv was built with the document's configuration, so the query is parsed with the same one.
_TSV_MATCH_SQL = " OR ".join(
    f"(({CFG_SQL}) = '{cfg}'::regconfig AND d.tsv @@ websearch_to_tsquery('{cfg}', :q))"
    for cfg in _ALL_CONFIGS
)

_DOC_COLUMNS = f"""
    d.id AS document_id, d.title, d.url, d.lang, d.doc_type, d.authors, d.published_at,
    d.available_at, d.text_sha256, d.source_id, d.tsv, d.meta,
    s.slug AS source_slug, s.name AS source_name, s.tier AS source_tier,
    s.license_class::text AS license_class, s.region_tags AS s_region_tags,
    s.asset_tags AS s_asset_tags,
    ({PICKED_SQL}) AS my_pick,
    CASE WHEN d.published_at IS NULL THEN 0.0 ELSE
        exp(-ln(2.0) * greatest(extract(epoch FROM (CAST(:now AS timestamptz) - d.published_at)), 0)
            / 86400.0 / :half_life) END AS recency,
    (5 - s.tier) / 4.0 AS tier_score
"""

_BOOST_SQL = "(1 + :w_recency * docs.recency) * (1 + :w_tier * docs.tier_score)"

_OUT_COLUMNS = """
    c.id AS chunk_id, c.document_id, c.ord, c.text, c.char_start, c.char_end,
    docs.title, docs.url, docs.lang, docs.doc_type, docs.authors, docs.published_at,
    docs.available_at, docs.text_sha256, docs.source_id, docs.meta, docs.source_slug,
    docs.source_name, docs.source_tier, docs.license_class, docs.s_region_tags,
    docs.s_asset_tags, docs.my_pick, docs.recency, docs.tier_score,
    {boost} AS boost
"""


@dataclass(frozen=True, slots=True)
class DissentSpec:
    """Ask for evidence opposing ``stance`` (a sign, or a word such as ``"bullish"``).

    ``target_id`` restricts opposing views/forecasts to one target. ``min_slots`` result slots
    are reserved for opposing evidence when ``search`` is called with this spec.
    """

    stance: int | str
    target_id: str | None = None
    min_slots: int = 2

    def __post_init__(self) -> None:
        opposing_signs(self.stance)  # validates
        if self.min_slots < 0:
            raise ValueError("min_slots must be >= 0")


def _opposing_evidence_sql(spec: DissentSpec) -> tuple[str, list[Any]]:
    """Located evidence shared by candidate selection and snippet annotation.

    Offsets are half-open and must identify a nonempty span in the current parsed text.
    Offsetless views can use a unique verbatim quote; partial/invalid offsets are not guessed.
    A chunk must contain the entire span, so touching boundaries or partial quotes do not
    turn a consensus snippet into opposing evidence.
    """
    signs = opposing_signs(spec.stance)
    params = [
        bindparam("dis_labels", labels_for(signs), type_=ARRAY(Text)),
        bindparam("dis_signs", list(signs), type_=ARRAY(Integer)),
        bindparam("dis_target", spec.target_id, type_=Text),
    ]
    sql = """
        SELECT e.document_id, e.kind, e.id, e.stance, e.forecaster, e.char_start, e.char_end
        FROM (
            SELECT v.document_id, 'view' AS kind, v.id, lower(btrim(v.stance)) AS stance,
                   coalesce(p.name, i.name) AS forecaster, d.clean_text, v.quote,
                   coalesce(v.char_start, loc.quote_start) AS char_start,
                   coalesce(v.char_end, loc.quote_start + length(v.quote)) AS char_end
            FROM views v JOIN documents d ON d.id = v.document_id
            LEFT JOIN people p ON p.id = v.person_id
            LEFT JOIN institutions i ON i.id = v.institution_id
            CROSS JOIN LATERAL (
                SELECT CASE WHEN v.char_start IS NULL AND v.char_end IS NULL
                    AND btrim(v.quote) <> '' AND strpos(d.clean_text, v.quote) > 0
                    AND strpos(substring(d.clean_text FROM strpos(d.clean_text, v.quote) + 1),
                               v.quote) = 0
                    THEN strpos(d.clean_text, v.quote) - 1 END AS quote_start
            ) loc
            WHERE lower(btrim(v.stance)) = ANY(:dis_labels)
              AND (CAST(:dis_target AS text) IS NULL OR v.target_id = :dis_target)
            UNION ALL
            SELECT fs.document_id, 'forecast', f.id, f.direction::text,
                   coalesce(p.name, i.name, f.forecaster_text), d.clean_text, fs.quote,
                   fs.char_start, fs.char_end
            FROM forecast_sightings fs JOIN forecasts f ON f.id = fs.forecast_id
            JOIN documents d ON d.id = fs.document_id
            LEFT JOIN people p ON p.id = f.person_id
            LEFT JOIN institutions i ON i.id = f.institution_id
            WHERE NOT fs.retrospective AND NOT f.retrospective AND f.superseded_at IS NULL
              AND f.direction = ANY(:dis_signs)
              AND (CAST(:dis_target AS text) IS NULL OR f.target_id = :dis_target)
              AND (fs.text_sha256 IS NULL OR fs.text_sha256 = d.text_sha256)
        ) e
        WHERE e.char_start >= 0 AND e.char_end > e.char_start
          AND e.char_end <= length(e.clean_text)
          AND (e.quote IS NULL OR (btrim(e.quote) <> '' AND e.quote =
              substring(e.clean_text FROM e.char_start + 1 FOR e.char_end - e.char_start)))
    """
    return sql, params


# Used before ranking/capping on both paths and again when attaching annotations.
_CONTAINS_EVIDENCE_SQL = """
    e.document_id = c.document_id
    AND c.char_start <= e.char_start AND e.char_end <= c.char_end
"""
_CHUNK_DISSENT_SQL = f"EXISTS (SELECT 1 FROM opposing e WHERE {_CONTAINS_EVIDENCE_SQL})"


def reference_time(now: datetime | None, filters: SearchFilters) -> datetime:
    """The recency reference as aware UTC; naive values are UTC, as everywhere in the filters."""
    return utc(now or filters.as_of or datetime.now(UTC)).astimezone(UTC)


def _common_params(cfg: RetrievalConfig, now: datetime) -> list[Any]:
    return [
        bindparam("now", now),
        bindparam("half_life", cfg.recency_half_life_days),
        bindparam("w_recency", cfg.recency_weight),
        bindparam("w_tier", cfg.tier_weight),
        bindparam("max_per_doc", cfg.max_chunks_per_doc),
    ]


def _docs_cte(
    filters: SearchFilters, dissent: DissentSpec | None, extra: str | None
) -> tuple[str, list[Any]]:
    where, params = filters.predicates()
    params.append(bindparam("pick_owner", filters.owner_id, type_=Text))
    prefix = "WITH "
    if dissent is not None:
        sql, dparams = _opposing_evidence_sql(dissent)
        prefix += f"opposing AS ({sql}), "
        params.extend(dparams)
    if extra:
        where.append(extra)
    # Search serves both readers and brief prompts, so it applies the owner policy.
    where.append(redistributable_body_sql("d"))
    clause = " AND ".join(f"({w})" for w in where)
    return (
        f"{prefix}docs AS (SELECT {_DOC_COLUMNS} FROM documents d JOIN sources s"
        f" ON s.id = d.source_id WHERE {clause})",
        params,
    )


def _fts_query(
    filters: SearchFilters, dissent: DissentSpec | None, limit: int, *, by_relevance: bool = False
) -> Any:
    """Chunks matching ``q``, best first. Ordered by ``score`` (relevance times boost), or by
    relevance alone when ``by_relevance``: the candidate list for rank fusion, which applies
    the boost once, after fusing, like the vector list.
    """
    order = "rel" if by_relevance else "score"
    cte, params = _docs_cte(filters, dissent, f"({_TSV_MATCH_SQL})")
    # cfg/qry are per document: the document's own configuration parses the query.
    sql = f"""
    {cte},
    ranked AS (
        SELECT {_OUT_COLUMNS.format(boost=_BOOST_SQL)},
            (1 - :title_share) * ts_rank_cd(to_tsvector(cfg.v, c.text), qry.v, 32)
              + :title_share * ts_rank_cd(docs.tsv, qry.v, 32) AS rel
        FROM docs
        JOIN chunks c ON c.document_id = docs.document_id
        CROSS JOIN LATERAL (SELECT {CFG_SQL.replace("d.lang", "docs.lang")} AS v) cfg
        CROSS JOIN LATERAL (SELECT websearch_to_tsquery(cfg.v, :q) AS v) qry
        WHERE (setweight(to_tsvector(cfg.v, coalesce(docs.title, '')), 'A')
               || setweight(to_tsvector(cfg.v, c.text), 'B')) @@ qry.v
          {"AND " + _CHUNK_DISSENT_SQL if dissent is not None else ""}
    ), numbered AS (
        SELECT *, rel * boost AS score,
            row_number() OVER (PARTITION BY document_id ORDER BY rel * boost DESC, chunk_id)
              AS n
        FROM ranked
    )
    SELECT * FROM numbered WHERE n <= :max_per_doc ORDER BY {order} DESC, chunk_id LIMIT :lim
    """
    return text(sql).bindparams(*params, bindparam("lim", limit))


def _vector_query(filters: SearchFilters, dissent: DissentSpec | None, dim: int, limit: int) -> Any:
    cte, params = _docs_cte(filters, dissent, None)
    # The cast to halfvec(dim) matches a per-model expression index on chunks.embedding.
    sql = f"""
    {cte},
    ranked AS (
        SELECT {_OUT_COLUMNS.format(boost=_BOOST_SQL)},
            1 - (c.embedding::halfvec({dim}) <=> CAST(:qv AS halfvec({dim}))) AS rel
        FROM chunks c JOIN docs ON docs.document_id = c.document_id
        WHERE c.embedding_model_id = :model AND c.embedding IS NOT NULL
          AND vector_dims(c.embedding) = {dim}
          {"AND " + _CHUNK_DISSENT_SQL if dissent is not None else ""}
        ORDER BY c.embedding::halfvec({dim}) <=> CAST(:qv AS halfvec({dim}))
        LIMIT :lim
    ), numbered AS (
        SELECT *, rel * boost AS score,
            row_number() OVER (PARTITION BY document_id ORDER BY rel DESC, chunk_id) AS n
        FROM ranked
    )
    SELECT * FROM numbered WHERE n <= :max_per_doc ORDER BY rel DESC, chunk_id
    """
    return text(sql).bindparams(*params, bindparam("lim", limit))


def _document(row: Row[Any]) -> DocumentInfo:
    meta = row.meta if isinstance(row.meta, dict) else {}

    def tags(key: str, source: Sequence[str] = ()) -> tuple[str, ...]:
        doc = meta.get(key)
        doc_tags = [t for t in doc if isinstance(t, str)] if isinstance(doc, list) else []
        return tuple(dict.fromkeys([*doc_tags, *source]))

    return DocumentInfo(
        id=row.document_id,
        title=row.title,
        url=row.url,
        lang=row.lang,
        doc_type=row.doc_type,
        authors=tuple(row.authors or ()),
        published_at=row.published_at,
        available_at=row.available_at,
        text_sha256=row.text_sha256,
        source_id=row.source_id,
        source_slug=row.source_slug,
        source_name=row.source_name,
        source_tier=row.source_tier,
        my_pick=bool(row.my_pick),
        license_class=row.license_class,
        region_tags=tags("region_tags", row.s_region_tags or ()),
        asset_tags=tags("asset_tags", row.s_asset_tags or ()),
        sector_tags=tags("sector_tags"),
    )


def _hit(row: Row[Any], score: float, fts: float | None, vec: float | None, via: str) -> Hit:
    return Hit(
        chunk_id=row.chunk_id,
        document_id=row.document_id,
        ord=row.ord,
        text=row.text,
        char_start=row.char_start,
        char_end=row.char_end,
        score=score,
        fts_score=fts,
        vector_score=vec,
        recency=float(row.recency),
        tier_score=float(row.tier_score),
        document=_document(row),
        via=via,
    )


def _vector_literal(vec: Sequence[float]) -> str:
    if not vec or not all(math.isfinite(x) for x in vec):
        raise ValueError("query embedding must be a non-empty vector of finite numbers")
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


def _embedder(embedder: EmbeddingProvider | None) -> EmbeddingProvider | None:
    """The provider to use, or None: the flag must be on and a provider configured."""
    if not embeddings_enabled():
        return None
    return embedder or get_default_provider()


def _run(
    bind: Bind,
    query: str,
    filters: SearchFilters,
    k: int,
    cfg: RetrievalConfig,
    now: datetime,
    dissent: DissentSpec | None,
    embedder: EmbeddingProvider | None,
    via: str,
) -> list[Hit]:
    fts_limit = k if embedder is None else max(k * 4, cfg.vector_candidates)
    common = _common_params(cfg, now)
    fts_stmt = _fts_query(
        filters, dissent, fts_limit, by_relevance=embedder is not None
    ).bindparams(*common, bindparam("q", query), bindparam("title_share", cfg.title_rank_share))
    if embedder is None:
        with connection_for(bind) as conn:
            rows = conn.execute(fts_stmt).all()
        return [_hit(r, float(r.score), float(r.rel), None, via) for r in rows]

    # Embed before taking a connection: provider inference (often a network call) must not hold
    # a pooled database connection.
    qvec = embedder.embed([query])[0]
    vec_stmt = _vector_query(filters, dissent, len(qvec), fts_limit).bindparams(
        *common, bindparam("qv", _vector_literal(qvec)), bindparam("model", embedder.model_id)
    )
    with connection_for(bind) as conn:
        fts_rows = conn.execute(fts_stmt).all()
        vec_rows = conn.execute(vec_stmt).all()

    # Reciprocal-rank fusion of the two candidate lists, scaled so a chunk ranked first on
    # both paths scores 1.0, then boosted by recency and tier.
    scale = 2.0 / (cfg.rrf_k + 1)
    fused: dict[uuid.UUID, dict[str, Any]] = {}
    for path, rows in (("fts", fts_rows), ("vec", vec_rows)):
        for rank, row in enumerate(rows, start=1):
            entry = fused.setdefault(row.chunk_id, {"row": row, "rrf": 0.0})
            entry["rrf"] += 1.0 / (cfg.rrf_k + rank)
            entry[path] = float(row.rel)
    hits = [
        _hit(
            e["row"],
            e["rrf"] / scale * float(e["row"].boost),
            e.get("fts"),
            e.get("vec"),
            via,
        )
        for e in fused.values()
    ]
    hits.sort(key=lambda h: (-h.score, h.chunk_id))
    # Each path caps its own winners; their union can still contain different chunks from
    # one document. Enforce the output cap after sorting and scan past duplicates to fill k.
    counts: dict[uuid.UUID, int] = {}
    selected = []
    for hit in hits:
        count = counts.get(hit.document_id, 0)
        if count < cfg.max_chunks_per_doc:
            selected.append(hit)
            counts[hit.document_id] = count + 1
            if len(selected) == k:
                break
    return selected


def _check(query: str, k: int, cfg: RetrievalConfig) -> str:
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    if not 1 <= k <= cfg.max_k:
        raise ValueError(f"k must be within 1..{cfg.max_k}, got {k}")
    return query.strip()


def _annotate(bind: Bind, hits: list[Hit], dissent: DissentSpec) -> list[Hit]:
    """Attach only opposing evidence contained in the hit, forecasts before views, by id."""
    if not hits:
        return hits
    evidence_sql, params = _opposing_evidence_sql(dissent)
    stmt = text(
        f"""
        WITH opposing AS ({evidence_sql})
        SELECT c.id AS chunk_id, e.kind, e.id, e.stance, e.forecaster
        FROM opposing e JOIN chunks c ON {_CONTAINS_EVIDENCE_SQL}
        WHERE c.id = ANY(:chunks)
        ORDER BY c.id, e.kind, e.id
        """
    ).bindparams(
        *params,
        bindparam("chunks", [h.chunk_id for h in hits], type_=ARRAY(UUID(as_uuid=True))),
    )
    # Several sightings of a forecast can fall in one chunk: annotate that forecast once.
    by_chunk: dict[uuid.UUID, dict[tuple[str, uuid.UUID], DissentEvidence]] = {}
    with connection_for(bind) as conn:
        for r in conn.execute(stmt):
            sign = stance_sign(r.stance)
            by_chunk.setdefault(r.chunk_id, {}).setdefault(
                (r.kind, r.id),
                DissentEvidence(r.kind, r.id, 0 if sign is None else sign, r.forecaster),
            )
    return [replace(h, dissent=tuple(by_chunk.get(h.chunk_id, {}).values())) for h in hits]


def search(
    bind: Bind,
    query: str,
    filters: SearchFilters | Mapping[str, Any] | None = None,
    k: int = 10,
    *,
    config: RetrievalConfig | None = None,
    embedder: EmbeddingProvider | None = None,
    dissent: DissentSpec | None = None,
    now: datetime | None = None,
) -> list[Hit]:
    """Top ``k`` chunks for ``query`` (``websearch_to_tsquery`` syntax) under ``filters``.

    The embeddings path joins in (reciprocal-rank fusion with the full-text path) only when
    ``MI_RETRIEVAL_EMBEDDINGS`` is on and a provider is passed or registered. With ``dissent``,
    the ``min_slots`` best opposing-stance chunks (found by relevance alone, independently of
    forecaster score and source tier) are guaranteed a place: if the ordinary top ``k`` holds
    fewer, they replace the lowest-ranked ordinary hits and are appended last.
    """
    cfg = config or RetrievalConfig()
    q = _check(query, k, cfg)
    flt = SearchFilters.coerce(filters)
    when = reference_time(now, flt)
    provider = _embedder(embedder)
    hits = _run(bind, q, flt, k, cfg, when, None, provider, "main")
    if dissent is None:
        return hits

    hits = _annotate(bind, hits, dissent)
    need = min(dissent.min_slots, k) - sum(1 for h in hits if h.dissent)
    if need <= 0:
        return hits
    present = {h.chunk_id for h in hits}
    extras: list[Hit] = []
    for extra in dissent_search(bind, q, dissent, flt, k, config=cfg, embedder=embedder, now=when):
        if extra.chunk_id in present:
            continue
        doc_full = (
            sum(h.document_id == extra.document_id for h in [*hits, *extras])
            >= cfg.max_chunks_per_doc
        )
        if doc_full or len(hits) + len(extras) >= k:
            # Replacing consensus from the same capped document preserves other documents'
            # slots; otherwise replace the lowest ordinary hit as before.
            drop = next(
                (
                    h
                    for h in reversed(hits)
                    if not h.dissent and (not doc_full or h.document_id == extra.document_id)
                ),
                None,
            )
            if drop is None:
                continue
            hits.remove(drop)
            present.remove(drop.chunk_id)
        extras.append(extra)
        present.add(extra.chunk_id)
        if len(extras) == need:
            break
    return [*hits, *extras]


def dissent_search(
    bind: Bind,
    query: str,
    dissent: DissentSpec,
    filters: SearchFilters | Mapping[str, Any] | None = None,
    k: int = 10,
    *,
    config: RetrievalConfig | None = None,
    embedder: EmbeddingProvider | None = None,
    now: datetime | None = None,
) -> list[Hit]:
    """Hook for briefs: top ``k`` chunks containing a located view or a (current,
    non-retrospective) forecast that opposes ``dissent.stance``, ranked by relevance and recency
    only. Forecaster scores are never read and the source-tier boost is switched off, so a
    credible dissenter with a poor or unscored track record is retrieved like anyone else.
    ``filters`` (e.g. ``max_tier``) are how callers require credibility.
    """
    cfg = (config or RetrievalConfig()).neutral_to_source()
    q = _check(query, k, cfg)
    flt = SearchFilters.coerce(filters)
    when = reference_time(now, flt)
    hits = _run(bind, q, flt, k, cfg, when, dissent, _embedder(embedder), "dissent")
    return _annotate(bind, hits, dissent)
