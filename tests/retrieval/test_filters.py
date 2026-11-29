"""Each filter narrows results to exactly the matching documents."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest
from sqlalchemy import Connection

from mi.retrieval import SearchFilters, search
from tests.retrieval.factory import (
    add_forecast,
    add_pick,
    make_doc,
    make_institution,
    make_person,
    make_source,
    make_target,
    session,
    word,
)

pytestmark = pytest.mark.db

D1 = datetime(2026, 3, 1, 12, tzinfo=UTC)
D2 = datetime(2026, 6, 15, 12, tzinfo=UTC)
D3 = datetime(2026, 9, 30, 23, 30, tzinfo=UTC)


def titles(hits):
    return sorted(h.document.title for h in hits)


def corpus(conn: Connection, tok: str) -> None:
    with session(conn) as s:
        eu = make_source(s, tier=1, region_tags=["EU"], asset_tags=["rates"], my_pick=True)
        us = make_source(s, tier=4, region_tags=["US"], asset_tags=["equity"])
        make_doc(
            s,
            eu,
            [f"{tok} one"],
            title="eu-note",
            published_at=D1,
            doc_type="note",
            authors=["Jim Reid"],
        )
        make_doc(
            s,
            eu,
            [f"{tok} two"],
            title="eu-outlook",
            published_at=D2,
            doc_type="outlook",
            meta={"sector_tags": ["Banks"]},
        )
        make_doc(
            s,
            us,
            [f"{tok} three"],
            title="us-news",
            published_at=D3,
            doc_type="news",
            meta={"region_tags": ["LatAm"], "asset_tags": ["fx"]},
        )
        make_doc(s, us, [f"{tok} four"], title="undated", doc_type="news")


def test_no_filters_returns_everything(conn: Connection):
    tok = word()
    corpus(conn, tok)
    assert len(search(conn, tok, k=10)) == 4


def test_region_filter_uses_source_and_document_tags_case_insensitively(conn: Connection):
    tok = word()
    corpus(conn, tok)
    assert titles(search(conn, tok, {"region": "eu"})) == ["eu-note", "eu-outlook"]
    assert titles(search(conn, tok, {"region": ["latam"]})) == ["us-news"]
    assert titles(search(conn, tok, {"region": ["EU", "US"]})) == [
        "eu-note",
        "eu-outlook",
        "undated",
        "us-news",
    ]


def test_asset_class_filter(conn: Connection):
    tok = word()
    corpus(conn, tok)
    assert titles(search(conn, tok, {"asset_class": "rates"})) == ["eu-note", "eu-outlook"]
    assert titles(search(conn, tok, {"asset_class": "FX"})) == ["us-news"]


def test_sector_filter_reads_document_meta(conn: Connection):
    tok = word()
    corpus(conn, tok)
    assert titles(search(conn, tok, {"sector": "banks"})) == ["eu-outlook"]
    assert search(conn, tok, {"sector": "utilities"}) == []


def test_date_range_filter(conn: Connection):
    tok = word()
    corpus(conn, tok)
    got = lambda **kw: titles(search(conn, tok, SearchFilters(**kw)))  # noqa: E731
    assert got(date_from=D2) == ["eu-outlook", "us-news"]
    assert got(date_to=D2) == ["eu-note", "eu-outlook"]
    assert got(date_from=D1, date_to=D2) == ["eu-note", "eu-outlook"]
    # undated documents never satisfy a date bound
    assert "undated" not in got(date_from=datetime(1999, 1, 1, tzinfo=UTC))


def test_date_bounds_given_as_dates_are_inclusive_of_the_whole_day(conn: Connection):
    tok = word()
    corpus(conn, tok)
    assert titles(search(conn, tok, {"date_from": date(2026, 9, 30)})) == ["us-news"]
    assert titles(
        search(conn, tok, {"date_to": date(2026, 9, 30), "date_from": date(2026, 9, 30)})
    ) == ["us-news"]
    assert titles(search(conn, tok, {"date_to": date(2026, 3, 1)})) == ["eu-note"]


def test_source_tier_filters(conn: Connection):
    tok = word()
    corpus(conn, tok)
    assert titles(search(conn, tok, {"source_tier": 1})) == ["eu-note", "eu-outlook"]
    assert titles(search(conn, tok, {"source_tier": [4, 5]})) == ["undated", "us-news"]
    assert titles(search(conn, tok, {"max_tier": 3})) == ["eu-note", "eu-outlook"]
    assert search(conn, tok, {"source_tier": 2}) == []


def test_doc_type_filter(conn: Connection):
    tok = word()
    corpus(conn, tok)
    assert titles(search(conn, tok, {"doc_type": "news"})) == ["undated", "us-news"]
    assert titles(search(conn, tok, {"doc_type": ["note", "OUTLOOK"]})) == ["eu-note", "eu-outlook"]


def test_forecaster_filter_matches_authors(conn: Connection):
    tok = word()
    corpus(conn, tok)
    assert titles(search(conn, tok, {"forecaster": "jim reid"})) == ["eu-note"]


def test_forecaster_filter_matches_the_forecaster_of_a_sighted_forecast(conn: Connection):
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        target = make_target(s)
        person = make_person(s, "Ada Lovelace")
        inst = make_institution(s, "Analytical Bank")
        d_person, _ = make_doc(s, src, [f"{tok} p"], title="by-person", published_at=D1)
        d_inst, _ = make_doc(s, src, [f"{tok} i"], title="by-inst", published_at=D1)
        d_text, _ = make_doc(s, src, [f"{tok} t"], title="by-text", published_at=D1)
        make_doc(s, src, [f"{tok} x"], title="other", published_at=D1)
        add_forecast(s, d_person, 1, target=target, made_at=D1, person=person)
        add_forecast(s, d_inst, 1, target=target, made_at=D1, institution=inst)
        add_forecast(s, d_text, 1, target=target, made_at=D1, forecaster_text="Some Guru")
    assert titles(search(conn, tok, {"forecaster": "Ada Lovelace"})) == ["by-person"]
    assert titles(search(conn, tok, {"forecaster": "analytical bank"})) == ["by-inst"]
    assert titles(search(conn, tok, {"forecaster": "some guru"})) == ["by-text"]
    assert titles(search(conn, tok, {"forecaster": ["Ada Lovelace", "Some Guru"]})) == [
        "by-person",
        "by-text",
    ]


def test_my_pick_filter_uses_source_flag_and_my_picks_table(conn: Connection):
    tok = word()
    with session(conn) as s:
        flagged = make_source(s, my_pick=True)
        via_table = make_source(s)
        via_inst = make_source(s, institution_id=make_institution(s, "Anchor Inst").id)
        plain = make_source(s)
        add_pick(s, source_id=via_table.id)
        add_pick(s, institution_id=via_inst.institution_id)
        for name, src in (
            ("flag", flagged),
            ("table", via_table),
            ("inst", via_inst),
            ("plain", plain),
        ):
            make_doc(s, src, [f"{tok} {name}"], title=name)
    mine = {"my_pick": True, "owner_id": "owner"}
    assert titles(search(conn, tok, mine)) == ["flag", "inst", "table"]
    assert titles(search(conn, tok, {**mine, "my_pick": False})) == ["plain"]
    assert all(h.document.my_pick for h in search(conn, tok, mine))


def test_my_pick_filter_is_scoped_to_the_owner(conn: Connection):
    tok = word()
    with session(conn) as s:
        flagged = make_source(s, my_pick=True)
        picked_by_a = make_source(s)
        inst_by_a = make_source(s, institution_id=make_institution(s, "A Inst").id)
        picked_by_b = make_source(s)
        plain = make_source(s)
        add_pick(s, owner_id="a", source_id=picked_by_a.id)
        add_pick(s, owner_id="a", institution_id=inst_by_a.institution_id)
        add_pick(s, owner_id="b", source_id=picked_by_b.id)
        for name, src in (
            ("flag", flagged),
            ("by-a", picked_by_a),
            ("inst-a", inst_by_a),
            ("by-b", picked_by_b),
            ("plain", plain),
        ):
            make_doc(s, src, [f"{tok} {name}"], title=name)
    as_a = {"my_pick": True, "owner_id": "a"}
    as_b = {"my_pick": True, "owner_id": "b"}
    assert titles(search(conn, tok, as_a)) == ["by-a", "flag", "inst-a"]
    assert titles(search(conn, tok, as_b)) == ["by-b", "flag"]
    assert titles(search(conn, tok, {**as_a, "my_pick": False})) == ["by-b", "plain"]
    assert titles(search(conn, tok, {**as_b, "my_pick": False})) == ["by-a", "inst-a", "plain"]


def test_my_pick_without_an_owner_uses_only_the_global_flag(conn: Connection):
    tok = word()
    with session(conn) as s:
        flagged = make_source(s, my_pick=True)
        picked = make_source(s)
        add_pick(s, owner_id="a", source_id=picked.id)
        make_doc(s, flagged, [f"{tok} flag"], title="flag")
        make_doc(s, picked, [f"{tok} picked"], title="picked")
    assert titles(search(conn, tok, {"my_pick": True})) == ["flag"]
    assert titles(search(conn, tok, {"my_pick": False})) == ["picked"]


def test_document_my_pick_flag_is_scoped_to_the_owner(conn: Connection):
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        add_pick(s, owner_id="a", source_id=src.id)
        make_doc(s, src, [f"{tok} note"], title="note")
    flags = {
        owner: [h.document.my_pick for h in search(conn, tok, {"owner_id": owner})]
        for owner in ("a", "b", None)
    }
    assert flags == {"a": [True], "b": [False], None: [False]}


def test_as_of_hides_documents_not_yet_available(conn: Connection):
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        make_doc(s, src, [f"{tok} early"], title="early", published_at=D1, available_at=D1)
        make_doc(s, src, [f"{tok} late"], title="late", published_at=D1, available_at=D3)
    assert titles(search(conn, tok, {"as_of": D2})) == ["early"]
    assert titles(search(conn, tok, {"as_of": D3})) == ["early", "late"]


def test_filters_combine_with_and(conn: Connection):
    tok = word()
    corpus(conn, tok)
    f = {"region": "EU", "doc_type": "note", "source_tier": 1, "my_pick": True, "date_to": D1}
    assert titles(search(conn, tok, f)) == ["eu-note"]
    assert search(conn, tok, {**f, "doc_type": "news"}) == []


def test_filters_accept_a_dataclass_and_reject_unknown_keys(conn: Connection):
    tok = word()
    corpus(conn, tok)
    assert len(search(conn, tok, SearchFilters(region="EU"))) == 2
    with pytest.raises(ValueError, match="unknown search filters"):
        search(conn, tok, {"colour": "red"})
