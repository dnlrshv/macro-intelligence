"""Full-text search on Postgres: languages, query syntax, result shape."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

import pytest
from sqlalchemy import Connection, text

from mi.retrieval import search
from mi.retrieval.search import FALLBACK_CONFIG, LANG_CONFIGS
from tests.retrieval.factory import make_doc, make_source, session, vowelless_word, word

pytestmark = pytest.mark.db

PUB = datetime(2026, 9, 1, tzinfo=UTC)


def test_hits_carry_document_metadata_and_char_offsets(conn: Connection):
    tok = word()
    with session(conn) as s:
        src = make_source(s, tier=2, region_tags=["EU"], asset_tags=["rates"])
        doc, chunks = make_doc(
            s,
            src,
            ["Opening paragraph about nothing.", f"The {tok} outlook is firm.", "Closing remarks."],
            title="Weekly note",
            published_at=PUB,
            doc_type="note",
            authors=["Jane Doe"],
            url="https://example.com/n",
            meta={"sector_tags": ["banks"], "region_tags": ["DE"]},
        )
    hits = search(conn, tok, k=5)
    assert len(hits) == 1
    h = hits[0]
    assert (h.chunk_id, h.document_id, h.ord) == (chunks[1].id, doc.id, 1)
    assert doc.clean_text[h.char_start : h.char_end] == h.text == chunks[1].text
    d = h.document
    assert (d.title, d.url, d.doc_type, d.authors, d.published_at) == (
        "Weekly note",
        "https://example.com/n",
        "note",
        ("Jane Doe",),
        PUB,
    )
    assert d.text_sha256 == doc.text_sha256
    assert (d.source_slug, d.source_tier, d.my_pick, d.license_class) == (
        src.slug,
        2,
        False,
        "unknown",
    )
    assert set(d.region_tags) == {"DE", "EU"}
    assert d.asset_tags == ("rates",)
    assert d.sector_tags == ("banks",)
    assert h.score > 0 and h.fts_score is not None and h.vector_score is None
    assert h.via == "main" and h.dissent == ()


@pytest.mark.parametrize("token", [word, vowelless_word], ids=["random", "no-vowel"])
def test_english_stemming(conn: Connection, token: Callable[[], str]):
    """Stemming is checked on real English words; the unique token is matched as is, so its
    random letters cannot decide the outcome."""
    tok = token()
    sentence = f"Central banks keep raising rates {tok}"
    with session(conn) as s:
        make_doc(s, make_source(s), [sentence], lang="en")
        make_doc(s, make_source(s), [sentence], lang=None)  # "simple": no stemming
    hits = search(conn, f"{tok} rate raise", k=5)
    assert [h.document.lang for h in hits] == ["en"]


def test_inflected_vowelless_token_is_not_stemmed(conn: Connection):
    """Why the test above does not inflect its token: this former version of it failed whenever
    word() drew no vowel (~7.5% of runs), as Snowball then keeps the plural "s"."""
    tok = vowelless_word()
    with session(conn) as s:
        make_doc(s, make_source(s), [f"Central banks keep raising {tok}s"], lang="en")
    assert search(conn, f"{tok} raise", k=5) == []


def test_russian_stemming(conn: Connection):
    tok = word()
    with session(conn) as s:
        make_doc(s, make_source(s), [f"Инфляция в России ускорилась, {tok}"], lang="ru")
    assert len(search(conn, f"инфляции {tok}", k=5)) == 1


def test_russian_stemming_is_not_applied_to_unknown_language(conn: Connection):
    tok = word()
    with session(conn) as s:
        make_doc(s, make_source(s), [f"Инфляция ускорилась {tok}"], lang=None)
        make_doc(s, make_source(s), [f"Инфляция ускорилась {tok}"], lang="ru")
    hits = search(conn, f"инфляции {tok}", k=5)
    # only the Russian document stems "инфляции" to "инфляция"
    assert len(hits) == 1
    assert hits[0].document.lang == "ru"


def test_simple_fallback_matches_exact_tokens_in_unlisted_languages(conn: Connection):
    tok = word()
    with session(conn) as s:
        make_doc(s, make_source(s), [f"東京 {tok} markets are rallying"], lang="ja")
        make_doc(s, make_source(s), ["unrelated"], lang=None)
    hits = search(conn, f"{tok} rallying", k=5)
    assert len(hits) == 1 and hits[0].document.lang == "ja"
    # no stemming under the simple configuration
    assert search(conn, f"{tok} rally", k=5) == []


def test_each_language_search_is_independent(conn: Connection):
    tok = word()
    with session(conn) as s:
        make_doc(s, make_source(s), [f"Die Häuser steigen running {tok}"], lang="de")
        make_doc(s, make_source(s), [f"Die Häuser steigen running {tok}"], lang="en-GB")
    # each document is matched under its own configuration: the German stemmer maps
    # "häuser" to "haus" and leaves "running" alone; the English one does the reverse
    assert {h.document.lang for h in search(conn, f"run {tok}", k=5)} == {"en-GB"}
    assert {h.document.lang for h in search(conn, f"haus {tok}", k=5)} == {"de"}


def test_lang_config_map_matches_the_generated_tsv_column(conn: Connection):
    tok = word()
    with session(conn) as s:
        docs = [
            make_doc(s, make_source(s), [f"running {tok}"], title="Rates", lang=lang)[0]
            for lang in [*LANG_CONFIGS, "xx", None, "EN-us"]
        ]
    for doc in docs:
        primary = (doc.lang or "").split("-")[0].lower()
        cfg = LANG_CONFIGS.get(primary, FALLBACK_CONFIG)
        ok = conn.execute(
            text(
                "SELECT tsv = setweight(to_tsvector(CAST(:c AS regconfig), coalesce(title, '')), 'A')"
                " || setweight(to_tsvector(CAST(:c AS regconfig), coalesce(clean_text, '')), 'B')"
                " FROM documents WHERE id = :id"
            ),
            {"c": cfg, "id": doc.id},
        ).scalar_one()
        assert ok, doc.lang


def test_websearch_query_syntax(conn: Connection):
    a, b, c = word(), word(), word()
    with session(conn) as s:
        src = make_source(s)
        make_doc(s, src, [f"{a} {b} together"])
        make_doc(s, src, [f"{a} alone"])
        make_doc(s, src, [f"{c} only"])
        make_doc(s, src, [f"{a} then {c}"])
    texts = lambda q: sorted(h.text for h in search(conn, q, k=10))  # noqa: E731
    assert texts(f"{a} {b}") == [f"{a} {b} together"]
    assert texts(f'"{a} {b}"') == [f"{a} {b} together"]
    assert texts(f'"{b} {a}"') == []
    assert texts(f"{a} -{b}") == [f"{a} alone", f"{a} then {c}"]
    assert len(search(conn, f"{b} or {c}", k=10)) == 3


def test_title_matches_outrank_body_matches(conn: Connection):
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        make_doc(
            s, src, [f"general commentary mentioning {tok} once"], title="Weekly", published_at=PUB
        )
        make_doc(s, src, [f"general commentary mentioning {tok} once"], title=tok, published_at=PUB)
    hits = search(conn, tok, k=5)
    assert [h.document.title for h in hits] == [tok, "Weekly"]


@pytest.mark.parametrize("query", ["stagflation", "stagflation liquidity"])
def test_title_terms_need_not_appear_in_any_chunk_body(conn: Connection, query: str):
    with session(conn) as s:
        doc, chunks = make_doc(
            s,
            make_source(s),
            ["Liquidity conditions tighten.", "Credit spreads widen."],
            title="Stagflation outlook",
        )
    hits = search(conn, query, k=5)
    assert hits
    assert all(h.document_id == doc.id and "stagflation" not in h.text.lower() for h in hits)
    if "liquidity" in query:
        assert [h.chunk_id for h in hits] == [chunks[0].id]
    else:
        assert {h.chunk_id for h in hits} == {c.id for c in chunks}
    assert all(h.score > 0 for h in hits)


def test_no_match_returns_empty(conn: Connection):
    assert search(conn, word(), k=5) == []


def test_k_limits_and_orders_by_descending_score(conn: Connection):
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        for n in range(6):
            make_doc(s, src, [" ".join([tok] * (n + 1)) + " filler words here"], published_at=PUB)
    hits = search(conn, tok, k=4)
    assert len(hits) == 4
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_rejected(conn: Connection, query: str):
    with pytest.raises(ValueError, match="query"):
        search(conn, query)


@pytest.mark.parametrize("k", [0, -1, 100000])
def test_k_bounds_rejected(conn: Connection, k: int):
    with pytest.raises(ValueError, match="k must be"):
        search(conn, "x", k=k)


def test_punctuation_only_query_does_not_error(conn: Connection):
    assert search(conn, "!!! ???", k=3) == []


def test_search_accepts_engine_as_bind(retrieval_engine, conn: Connection):
    tok = word()
    with session(conn) as s:
        make_doc(s, make_source(s), [f"{tok} committed"])
    assert search(conn, tok, k=3)
    assert search(retrieval_engine, tok, k=3) == []  # uncommitted data is invisible
