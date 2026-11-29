"""Recency and source-tier boosts, per-document chunk cap."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import Connection

from mi.retrieval import DissentSpec, RetrievalConfig, SearchFilters, dissent_search, search
from mi.retrieval.search import reference_time
from tests.retrieval.factory import add_view, make_doc, make_source, session, word

pytestmark = pytest.mark.db

NOW = datetime(2026, 10, 28, tzinfo=UTC)


def test_newer_documents_rank_above_older_with_identical_text(conn: Connection):
    tok = word()
    text = f"identical {tok} sentence"
    with session(conn) as s:
        src = make_source(s, tier=3)
        for title, age in (("old", 800), ("mid", 90), ("new", 2)):
            make_doc(s, src, [text], title=title, published_at=NOW - timedelta(days=age))
    hits = search(conn, tok, now=NOW)
    assert [h.document.title for h in hits] == ["new", "mid", "old"]
    assert hits[0].recency > hits[1].recency > hits[2].recency
    assert hits[0].recency == pytest.approx(0.5 ** (2 / 180))


def test_recency_boost_can_be_switched_off(conn: Connection):
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        make_doc(s, src, [f"{tok} a"], title="old", published_at=NOW - timedelta(days=900))
        make_doc(s, src, [f"{tok} a"], title="new", published_at=NOW - timedelta(days=1))
    hits = search(conn, tok, config=RetrievalConfig(recency_weight=0), now=NOW)
    assert hits[0].score == pytest.approx(hits[1].score)


def test_undated_documents_get_no_recency(conn: Connection):
    tok = word()
    with session(conn) as s:
        make_doc(s, make_source(s), [f"{tok} a"], title="undated")
    (hit,) = search(conn, tok, now=NOW)
    assert hit.recency == 0.0


def test_higher_tier_sources_rank_above_lower_tier(conn: Connection):
    tok = word()
    with session(conn) as s:
        for tier in (5, 1, 3):
            make_doc(
                s,
                make_source(s, tier=tier),
                [f"same {tok} text"],
                title=f"tier{tier}",
                published_at=NOW - timedelta(days=5),
            )
    hits = search(conn, tok, now=NOW)
    assert [h.document.title for h in hits] == ["tier1", "tier3", "tier5"]
    assert [h.tier_score for h in hits] == [1.0, 0.5, 0.0]


def test_tier_boost_can_be_switched_off(conn: Connection):
    tok = word()
    with session(conn) as s:
        for tier in (1, 5):
            make_doc(s, make_source(s, tier=tier), [f"{tok} t"], published_at=NOW)
    a, b = search(conn, tok, config=RetrievalConfig(tier_weight=0), now=NOW)
    assert a.score == pytest.approx(b.score)


def test_relevance_still_dominates_a_modest_boost(conn: Connection):
    tok = word()
    with session(conn) as s:
        make_doc(
            s,
            make_source(s, tier=5),
            [" ".join([tok] * 6) + " words"],
            title="relevant",
            published_at=NOW - timedelta(days=400),
        )
        make_doc(
            s, make_source(s, tier=1), [f"{tok} " + "filler " * 40], title="weak", published_at=NOW
        )
    assert search(conn, tok, now=NOW)[0].document.title == "relevant"


def test_recency_is_measured_at_as_of(conn: Connection):
    tok = word()
    pub = datetime(2026, 1, 1, tzinfo=UTC)
    with session(conn) as s:
        make_doc(s, make_source(s), [f"{tok} a"], published_at=pub, available_at=pub)
    (hit,) = search(conn, tok, {"as_of": pub + timedelta(days=180)})
    assert hit.recency == pytest.approx(0.5)


def test_at_most_max_chunks_per_doc_per_document(conn: Connection):
    tok = word()
    with session(conn) as s:
        make_doc(s, make_source(s), [f"{tok} {i}" for i in range(6)], title="long")
        make_doc(s, make_source(s), [f"{tok} solo"], title="short")
    assert sorted(h.document.title for h in search(conn, tok, k=20)) == [
        "long",
        "long",
        "long",
        "short",
    ]
    capped = search(conn, tok, k=20, config=RetrievalConfig(max_chunks_per_doc=1))
    assert sorted(h.document.title for h in capped) == ["long", "short"]


def test_ordering_is_deterministic(conn: Connection):
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        for _ in range(5):
            make_doc(s, src, [f"{tok} same"], published_at=NOW)
    first = [h.chunk_id for h in search(conn, tok, now=NOW)]
    assert first == [h.chunk_id for h in search(conn, tok, now=NOW)]


@pytest.fixture
def far_east_local_time(monkeypatch: pytest.MonkeyPatch):
    """A system time zone far from UTC, so local-time and UTC readings of a naive value differ
    (where the platform lets the process change zone; otherwise the host zone applies)."""
    monkeypatch.setenv("TZ", "Pacific/Auckland")
    retime = getattr(time, "tzset", lambda: None)
    retime()
    yield
    monkeypatch.undo()
    retime()


def test_reference_time_reads_naive_values_as_utc(far_east_local_time):
    naive = datetime(2026, 10, 28, 12, 0)
    assert reference_time(naive, SearchFilters()) == datetime(2026, 10, 28, 12, 0, tzinfo=UTC)
    assert reference_time(None, SearchFilters(as_of=naive)) == datetime(
        2026, 10, 28, 12, 0, tzinfo=UTC
    )
    aware = datetime(2026, 10, 28, 12, 0, tzinfo=UTC)
    assert reference_time(aware, SearchFilters()) == aware


def test_naive_now_is_utc_like_the_filters(conn: Connection, far_east_local_time):
    tok = word()
    pub = datetime(2026, 1, 1, tzinfo=UTC)
    with session(conn) as s:
        doc, _ = make_doc(s, make_source(s), [f"{tok} a"], published_at=pub, available_at=pub)
        add_view(s, doc, "bearish")
    aware_now = pub + timedelta(days=180)
    naive_now = aware_now.replace(tzinfo=None)
    (aware,) = search(conn, tok, now=aware_now)
    (naive,) = search(conn, tok, now=naive_now)
    assert aware.recency == pytest.approx(0.5)
    assert naive.recency == pytest.approx(aware.recency)
    spec = DissentSpec(stance="bullish")
    (dis,) = dissent_search(conn, tok, spec, now=naive_now)
    assert dis.recency == pytest.approx(aware.recency)
    (via_as_of,) = search(conn, tok, {"as_of": naive_now})
    assert via_as_of.recency == pytest.approx(aware.recency)
