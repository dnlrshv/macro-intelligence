"""Optional pgvector path: off by default, hybrid only when flagged *and* configured."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import Connection, Engine, bindparam, event

from mi.retrieval import (
    EMBEDDINGS_ENV,
    DissentSpec,
    EmbeddingProvider,
    RetrievalConfig,
    SearchFilters,
    dissent_search,
    search,
    set_default_provider,
)
from mi.retrieval.search import _common_params, _fts_query
from tests.retrieval.factory import add_view, make_doc, make_source, make_target, session, word

pytestmark = pytest.mark.db

NOW = datetime(2026, 10, 28, tzinfo=UTC)
MODEL = "fake-3d"


class FakeProvider:
    model_id = MODEL

    def __init__(self, vector: Sequence[float]) -> None:
        self.vector = list(vector)
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self.vector for _ in texts]


@pytest.fixture(autouse=True)
def _reset_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(EMBEDDINGS_ENV, raising=False)
    set_default_provider(None)
    yield
    set_default_provider(None)


def seed(conn: Connection, tok: str):
    """One chunk FTS finds, one only the vector index finds (an FTS miss)."""
    with session(conn) as s:
        src = make_source(s, region_tags=["EU"])
        fts_doc, _ = make_doc(
            s,
            src,
            [f"{tok} keyword match"],
            title="fts",
            published_at=NOW,
            embeddings={MODEL: [[0.0, 1.0, 0.0]]},
        )
        vec_doc, _ = make_doc(
            s,
            src,
            ["entirely different wording"],
            title="vec",
            published_at=NOW,
            embeddings={MODEL: [[1.0, 0.0, 0.0]]},
        )
        other, _ = make_doc(
            s,
            make_source(s, region_tags=["US"]),
            ["more different wording"],
            title="vec-us",
            published_at=NOW,
            embeddings={MODEL: [[1.0, 0.1, 0.0]]},
        )
    return fts_doc, vec_doc, other


def test_provider_satisfies_the_interface():
    assert isinstance(FakeProvider([1.0]), EmbeddingProvider)


def test_default_is_full_text_only_and_provider_is_not_called(conn: Connection):
    tok = word()
    seed(conn, tok)
    provider = FakeProvider([1.0, 0.0, 0.0])
    hits = search(conn, tok, embedder=provider, now=NOW)  # flag is off
    assert [h.document.title for h in hits] == ["fts"]
    assert provider.calls == []
    assert all(h.vector_score is None for h in hits)


def test_flag_without_a_provider_stays_full_text_only(conn: Connection, monkeypatch):
    tok = word()
    seed(conn, tok)
    monkeypatch.setenv(EMBEDDINGS_ENV, "1")
    assert [h.document.title for h in search(conn, tok, now=NOW)] == ["fts"]


def test_flag_and_provider_find_chunks_full_text_misses(conn: Connection, monkeypatch):
    tok = word()
    seed(conn, tok)
    monkeypatch.setenv(EMBEDDINGS_ENV, "1")
    provider = FakeProvider([1.0, 0.0, 0.0])
    hits = search(conn, tok, k=5, embedder=provider, now=NOW)
    assert provider.calls == [[tok]]
    by_title = {h.document.title: h for h in hits}
    assert set(by_title) == {"fts", "vec", "vec-us"}
    assert by_title["vec"].fts_score is None
    assert by_title["vec"].vector_score == pytest.approx(1.0, abs=1e-3)
    assert by_title["fts"].fts_score is not None and by_title["fts"].vector_score is not None
    # offsets and metadata are present on vector-only hits too
    v = by_title["vec"]
    assert (v.char_start, v.char_end) == (0, len(v.text))


def test_registered_default_provider_is_used(conn: Connection, monkeypatch):
    tok = word()
    seed(conn, tok)
    monkeypatch.setenv(EMBEDDINGS_ENV, "true")
    provider = FakeProvider([1.0, 0.0, 0.0])
    set_default_provider(provider)
    titles = {h.document.title for h in search(conn, tok, k=5, now=NOW)}
    assert "vec" in titles and provider.calls


def test_filters_apply_to_the_vector_path(conn: Connection, monkeypatch):
    tok = word()
    seed(conn, tok)
    monkeypatch.setenv(EMBEDDINGS_ENV, "1")
    provider = FakeProvider([1.0, 0.0, 0.0])
    hits = search(conn, tok, {"region": "EU"}, k=5, embedder=provider, now=NOW)
    assert {h.document.title for h in hits} == {"fts", "vec"}


def test_vector_hits_rank_by_similarity(conn: Connection, monkeypatch):
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        for title, vec in (
            ("far", [0.0, 1.0, 0.0]),
            ("near", [1.0, 0.05, 0.0]),
            ("mid", [1.0, 1.0, 0.0]),
        ):
            make_doc(
                s,
                src,
                [f"unrelated {title} text"],
                title=title,
                published_at=NOW,
                embeddings={MODEL: [vec]},
            )
    monkeypatch.setenv(EMBEDDINGS_ENV, "1")
    hits = search(conn, tok, k=3, embedder=FakeProvider([1.0, 0.0, 0.0]), now=NOW)
    assert [h.document.title for h in hits] == ["near", "mid", "far"]


def test_fusion_caps_disjoint_winners_per_document_and_fills_k(conn: Connection, monkeypatch):
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        doc, chunks = make_doc(
            s,
            src,
            [f"{tok} keyword winner", "semantic winner"],
            embeddings={MODEL: [None, [1.0, 0.0, 0.0]]},
        )
        for i in range(3):
            make_doc(
                s,
                src,
                [f"alternative wording {i}"],
                embeddings={MODEL: [[1.0, 0.2 + i * 0.2, 0.0]]},
            )
    monkeypatch.setenv(EMBEDDINGS_ENV, "1")
    hits = search(
        conn,
        tok,
        k=4,
        config=RetrievalConfig(max_chunks_per_doc=1),
        embedder=FakeProvider([1.0, 0.0, 0.0]),
        now=NOW,
    )
    assert len(hits) == 4
    assert len({h.document_id for h in hits}) == 4
    assert sum(h.document_id == doc.id for h in hits) == 1
    assert hits[0].chunk_id == min(c.id for c in chunks)  # tied RRF scores use chunk id
    assert hits == sorted(hits, key=lambda h: (-h.score, h.chunk_id))


def test_only_chunks_of_the_providers_model_are_searched(conn: Connection, monkeypatch):
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        make_doc(
            s, src, ["mine"], title="mine", published_at=NOW, embeddings={MODEL: [[1.0, 0.0, 0.0]]}
        )
        make_doc(
            s,
            src,
            ["theirs"],
            title="theirs",
            published_at=NOW,
            embeddings={"other-model-5d": [[1.0, 0.0, 0.0, 0.0, 0.0]]},
        )
        make_doc(s, src, ["unembedded"], title="none", published_at=NOW)
    monkeypatch.setenv(EMBEDDINGS_ENV, "1")
    hits = search(conn, tok, k=5, embedder=FakeProvider([1.0, 0.0, 0.0]), now=NOW)
    assert [h.document.title for h in hits] == ["mine"]


def test_bad_query_embedding_is_rejected(conn: Connection, monkeypatch):
    monkeypatch.setenv(EMBEDDINGS_ENV, "1")
    with pytest.raises(ValueError, match="finite"):
        search(conn, "x", embedder=FakeProvider([float("nan"), 0.0, 0.0]), now=NOW)


def test_query_is_embedded_before_a_pooled_connection_is_checked_out(
    retrieval_engine: Engine, monkeypatch
):
    """Provider inference (often a network call) must not hold a pooled database connection:
    with an Engine bind, the connection is checked out only once the query embedding is ready."""
    timeline: list[str] = []

    class Recording(FakeProvider):
        def embed(self, texts: Sequence[str]) -> list[list[float]]:
            timeline.append("embed")
            return super().embed(texts)

    def checkout(*_: object) -> None:
        timeline.append("checkout")

    def checkin(*_: object) -> None:
        timeline.append("checkin")

    monkeypatch.setenv(EMBEDDINGS_ENV, "1")
    provider = Recording([1.0, 0.0, 0.0])
    event.listen(retrieval_engine, "checkout", checkout)
    event.listen(retrieval_engine, "checkin", checkin)
    try:
        search(retrieval_engine, word(), embedder=provider, now=NOW)
        dissent_search(retrieval_engine, word(), DissentSpec(stance=1), embedder=provider, now=NOW)
    finally:
        event.remove(retrieval_engine, "checkout", checkout)
        event.remove(retrieval_engine, "checkin", checkin)
    assert len(provider.calls) == 2
    assert timeline == ["embed", "checkout", "checkin"] * 2


def test_fts_candidates_for_fusion_are_ranked_by_relevance_alone(conn: Connection):
    tok = word()
    with session(conn) as s:
        make_doc(
            s,
            make_source(s, tier=5),
            [f"{tok} {tok} {tok}"],
            title="relevant",
            published_at=NOW - timedelta(days=900),
        )
        make_doc(
            s,
            make_source(s, tier=1),
            [f"{tok} " + "filler " * 3],
            title="boosted",
            published_at=NOW,
        )
    cfg = RetrievalConfig(recency_weight=2.0, tier_weight=5.0)  # the boost swamps relevance

    def titles_of(**kw):
        stmt = _fts_query(SearchFilters(), None, 10, **kw).bindparams(
            *_common_params(cfg, NOW),
            bindparam("q", tok),
            bindparam("title_share", cfg.title_rank_share),
        )
        return [r.title for r in conn.execute(stmt)]

    assert titles_of() == ["boosted", "relevant"]  # full-text-only mode: boosted score
    assert titles_of(by_relevance=True) == ["relevant", "boosted"]  # fusion input: relevance


def test_boost_is_applied_once_in_hybrid_mode(conn: Connection, monkeypatch):
    """Both candidate lists are ranked by relevance alone; the boost multiplies the fused score.

    "better" is more relevant on both paths, but from an old tier-5 source; "boosted" is a bit
    less relevant, from a tier-1 source. With rrf_k=0 relevance wins the fusion by 2x, more than
    the 1.9x tier boost. Were the full-text list already ordered by boosted score, "boosted"
    would tie on rank sums and win on its boost, counted twice.
    """
    tok = word()
    with session(conn) as s:
        make_doc(
            s,
            make_source(s, tier=5),
            [f"{tok} {tok}"],
            title="better",
            embeddings={MODEL: [[1.0, 0.0, 0.0]]},
        )
        make_doc(
            s,
            make_source(s, tier=1),
            [f"{tok} filler filler filler"],
            title="boosted",
            embeddings={MODEL: [[1.0, 0.3, 0.0]]},
        )
    monkeypatch.setenv(EMBEDDINGS_ENV, "1")
    cfg = RetrievalConfig(rrf_k=0, tier_weight=0.9, recency_weight=0.0, title_rank_share=0.0)
    provider = FakeProvider([1.0, 0.0, 0.0])
    hybrid = search(conn, tok, k=5, config=cfg, embedder=provider, now=NOW)
    by_title = {h.document.title: h for h in hybrid}
    # the premise: full-text relevance and boosted full-text score disagree
    assert by_title["better"].fts_score > by_title["boosted"].fts_score
    assert by_title["boosted"].fts_score * 1.9 > by_title["better"].fts_score
    assert [h.document.title for h in hybrid] == ["better", "boosted"]
    # full-text-only mode still orders by boosted score
    monkeypatch.delenv(EMBEDDINGS_ENV)
    plain = search(conn, tok, k=5, config=cfg, now=NOW)
    assert [h.document.title for h in plain] == ["boosted", "better"]


def test_fts_misses_with_opposing_evidence_are_kept_by_hybrid_dissent_search(
    conn: Connection, monkeypatch
):
    """A dissenting chunk the keyword search misses is surfaced by the vector path, and its
    reserved slot survives consensus documents that fill the ordinary top k."""
    tok = word()
    with session(conn) as s:
        target = make_target(s)
        strong = make_source(s, tier=1)
        for i in range(5):
            doc, _ = make_doc(
                s,
                strong,
                [f"{tok} consensus {i}"],
                title=f"cons{i}",
                published_at=NOW,
                embeddings={MODEL: [[1.0, 0.0, 0.0]]},
            )
            add_view(s, doc, "bullish", target=target)
        dis, _ = make_doc(
            s,
            make_source(s, tier=5),
            ["a skeptical outlook with no shared keywords"],
            title="dissenter",
            published_at=NOW - timedelta(days=700),
            embeddings={MODEL: [[0.6, 0.8, 0.0]]},
        )
        add_view(s, dis, "bearish", target=target)
    spec = DissentSpec(stance="bullish", target_id=target.id, min_slots=1)
    provider = FakeProvider([1.0, 0.0, 0.0])

    # keyword search alone cannot find the dissenter
    assert "dissenter" not in [h.document.title for h in search(conn, tok, k=3, dissent=spec)]

    monkeypatch.setenv(EMBEDDINGS_ENV, "1")
    plain = search(conn, tok, k=3, embedder=provider, now=NOW)
    assert "dissenter" not in [h.document.title for h in plain]  # buried in ordinary results
    hits = search(conn, tok, k=3, dissent=spec, embedder=provider, now=NOW)
    assert len(hits) == 3
    last = hits[-1]
    assert last.document.title == "dissenter" and last.via == "dissent"
    assert last.fts_score is None and last.vector_score is not None
    assert [e.stance for e in last.dissent] == [-1]
    assert [h.chunk_id for h in hits[:2]] == [h.chunk_id for h in plain[:2]]
    assert all(h.via == "main" and not h.dissent for h in hits[:2])
