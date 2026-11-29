"""Dissent-protected retrieval: opposing-stance evidence, independent of forecaster score."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import Connection

from mi.db.models import Score
from mi.retrieval import DissentSpec, SearchFilters, dissent_search, search
from mi.retrieval.search import _fts_query
from tests.retrieval.factory import (
    add_forecast,
    add_sighting,
    add_view,
    make_doc,
    make_person,
    make_source,
    make_target,
    session,
    word,
)

pytestmark = pytest.mark.db

NOW = datetime(2026, 10, 28, tzinfo=UTC)
MADE = NOW - timedelta(days=10)


def titles(hits):
    return [h.document.title for h in hits]


def seed_views(conn: Connection, tok: str) -> None:
    with session(conn) as s:
        src = make_source(s, tier=2)
        for title, stance in (
            ("bull", "Bullish"),
            ("bear", "bearish"),
            ("neutral", "neutral"),
            ("bear2", "short"),
        ):
            doc, _ = make_doc(s, src, [f"{tok} {title}"], title=title, published_at=NOW)
            add_view(s, doc, stance)
        make_doc(s, src, [f"{tok} no stance at all"], title="plain", published_at=NOW)


def test_dissent_search_returns_only_opposing_views(conn: Connection):
    tok = word()
    seed_views(conn, tok)
    got = dissent_search(conn, tok, DissentSpec(stance="bullish"), k=10, now=NOW)
    assert sorted(titles(got)) == ["bear", "bear2"]
    assert all(h.via == "dissent" for h in got)
    assert all(e.kind == "view" and e.stance == -1 for h in got for e in h.dissent)
    bears = dissent_search(conn, tok, DissentSpec(stance=-1), k=10, now=NOW)
    assert titles(bears) == ["bull"]


def test_neutral_stance_is_opposed_by_both_directions(conn: Connection):
    tok = word()
    seed_views(conn, tok)
    got = dissent_search(conn, tok, DissentSpec(stance="neutral"), k=10, now=NOW)
    assert sorted(titles(got)) == ["bear", "bear2", "bull"]


def test_forecasts_with_the_opposite_direction_count_as_dissent(conn: Connection):
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        target = make_target(s)
        person = make_person(s, "Contrarian Kim")
        up, _ = make_doc(s, src, [f"{tok} up"], title="up", published_at=NOW)
        down, _ = make_doc(s, src, [f"{tok} down"], title="down", published_at=NOW)
        flat, _ = make_doc(s, src, [f"{tok} flat"], title="flat", published_at=NOW)
        add_forecast(s, up, 1, target=target, made_at=MADE)
        add_forecast(s, down, -1, target=target, made_at=MADE, person=person)
        add_forecast(s, flat, 0, target=target, made_at=MADE)
    got = dissent_search(conn, tok, DissentSpec(stance=1), k=10, now=NOW)
    assert titles(got) == ["down"]
    (ev,) = got[0].dissent
    assert (ev.kind, ev.stance, ev.forecaster) == ("forecast", -1, "Contrarian Kim")


def test_superseded_and_retrospective_forecasts_are_not_current_dissent(conn: Connection):
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        target = make_target(s)
        for title, kw in (
            ("superseded", {"superseded_at": NOW}),
            ("retro", {"retrospective": True}),
            ("current", {}),
        ):
            doc, _ = make_doc(s, src, [f"{tok} {title}"], title=title, published_at=NOW)
            add_forecast(s, doc, -1, target=target, made_at=MADE, **kw)
    assert titles(dissent_search(conn, tok, DissentSpec(stance=1), now=NOW)) == ["current"]


def test_forecast_level_retrospective_is_not_current_dissent(conn: Connection):
    """``forecasts.retrospective`` is independent of ``forecast_sightings.retrospective``."""
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        target = make_target(s)
        for title, kw in (
            ("forecast-retro", {"forecast_retrospective": True}),
            ("current", {}),
        ):
            doc, _ = make_doc(s, src, [f"{tok} {title}"], title=title, published_at=NOW)
            add_forecast(s, doc, -1, target=target, made_at=MADE, **kw)
        # a document holding a current dissenting view *and* a retrospective forecast: the
        # forecast must not be listed as evidence in the annotation
        mixed, _ = make_doc(s, src, [f"{tok} mixed"], title="mixed", published_at=NOW)
        add_view(s, mixed, "bearish")
        add_forecast(s, mixed, -1, target=target, made_at=MADE, forecast_retrospective=True)
    spec = DissentSpec(stance=1)
    got = dissent_search(conn, tok, spec, k=10, now=NOW)
    assert sorted(titles(got)) == ["current", "mixed"]
    (mixed_hit,) = (h for h in got if h.document.title == "mixed")
    assert [e.kind for e in mixed_hit.dissent] == ["view"]
    protected = search(conn, tok, k=10, dissent=spec, now=NOW)
    assert "forecast-retro" not in titles([h for h in protected if h.dissent])


def test_a_forecast_sighted_repeatedly_in_one_document_is_one_piece_of_evidence(
    conn: Connection,
):
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        target = make_target(s)
        doc, _ = make_doc(
            s,
            src,
            [f"{tok} bearish outlook. The outlook remains bearish."],
            title="repeated",
            published_at=NOW,
        )
        f1 = add_forecast(s, doc, -1, target=target, made_at=MADE, forecaster_text="One")
        for start in (doc.clean_text.index("bearish"), doc.clean_text.rindex("bearish")):
            add_sighting(s, f1, doc, char_start=start, char_end=start + len("bearish"))
        # a distinct forecast and a distinct view in the same document are kept
        f2 = add_forecast(s, doc, -1, target=target, made_at=MADE, forecaster_text="Two")
        view = add_view(s, doc, "bearish")
    spec = DissentSpec(stance=1)
    for hits in (
        dissent_search(conn, tok, spec, now=NOW),
        search(conn, tok, dissent=spec, now=NOW),
    ):
        (hit,) = hits
        assert [(e.kind, e.id) for e in hit.dissent] == sorted(
            [("forecast", f1.id), ("forecast", f2.id), ("view", view.id)]
        )


def test_dissent_evidence_is_in_a_stable_order(conn: Connection):
    """Forecasts before views, each by id, whatever order the rows were stored (and scanned) in."""
    tok = word()
    view_lo, view_hi = sorted([uuid.uuid4(), uuid.uuid4()])
    fc_lo, fc_hi = sorted([uuid.uuid4(), uuid.uuid4()])
    with session(conn) as s:
        src = make_source(s)
        target = make_target(s)
        doc, _ = make_doc(s, src, [f"{tok} evidence"], title="doc", published_at=NOW)
        # stored views first and each kind in descending id order: the reverse of the result
        add_view(s, doc, "bearish", id=view_hi)
        add_view(s, doc, "short", id=view_lo)
        add_forecast(s, doc, -1, target=target, made_at=MADE, id=fc_hi)
        add_forecast(s, doc, -1, target=target, made_at=MADE, id=fc_lo)
    expected = [("forecast", fc_lo), ("forecast", fc_hi), ("view", view_lo), ("view", view_hi)]
    spec = DissentSpec(stance=1)
    for hits in (
        dissent_search(conn, tok, spec, now=NOW),
        search(conn, tok, dissent=spec, now=NOW),
    ):
        (hit,) = hits
        assert [(e.kind, e.id) for e in hit.dissent] == expected


def test_target_restricts_what_counts_as_opposing(conn: Connection):
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        t1, t2 = make_target(s), make_target(s)
        a, _ = make_doc(s, src, [f"{tok} a"], title="view-t1", published_at=NOW)
        b, _ = make_doc(s, src, [f"{tok} b"], title="view-t2", published_at=NOW)
        c, _ = make_doc(s, src, [f"{tok} c"], title="fc-t2", published_at=NOW)
        add_view(s, a, "bearish", target=t1)
        add_view(s, b, "bearish", target=t2)
        add_forecast(s, c, -1, target=t2, made_at=MADE)
    spec = DissentSpec(stance="bullish", target_id=t2.id)
    assert sorted(titles(dissent_search(conn, tok, spec, now=NOW))) == ["fc-t2", "view-t2"]


def test_forecaster_scores_never_influence_dissent_retrieval(conn: Connection):
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        target = make_target(s)
        d_bad, _ = make_doc(
            s,
            src,
            [f"{tok} dissent from a poor track record"],
            title="bad-record",
            published_at=NOW,
        )
        d_good, _ = make_doc(
            s,
            src,
            [f"{tok} dissent from a stellar track record"],
            title="good-record",
            published_at=NOW,
        )
        d_none, _ = make_doc(
            s, src, [f"{tok} dissent from an unscored newcomer"], title="unscored", published_at=NOW
        )
        f_bad = add_forecast(s, d_bad, -1, target=target, made_at=MADE, forecaster_text="Bad")
        f_good = add_forecast(s, d_good, -1, target=target, made_at=MADE, forecaster_text="Good")
        add_forecast(s, d_none, -1, target=target, made_at=MADE, forecaster_text="New")
    spec = DissentSpec(stance="bullish")
    before = dissent_search(conn, tok, spec, k=10, now=NOW)
    assert sorted(titles(before)) == ["bad-record", "good-record", "unscored"]

    with session(conn) as s:
        s.add_all(
            [
                Score(forecast_id=f_bad.id, metric="brier", value=0.99, policy_version="v1"),
                Score(forecast_id=f_good.id, metric="brier", value=0.01, policy_version="v1"),
            ]
        )
    after = dissent_search(conn, tok, spec, k=10, now=NOW)
    assert [(h.chunk_id, h.score) for h in after] == [(h.chunk_id, h.score) for h in before]


def test_dissent_queries_do_not_read_scores():
    from mi.retrieval.config import RetrievalConfig  # noqa: F401

    stmt = _fts_query(SearchFilters(), DissentSpec(stance=1), 5)
    assert "scores" not in str(stmt).lower()


def test_source_tier_does_not_boost_dissent(conn: Connection):
    tok = word()
    with session(conn) as s:
        target = make_target(s)
        for tier in (1, 5):
            doc, _ = make_doc(
                s,
                make_source(s, tier=tier),
                [f"{tok} same words"],
                title=f"tier{tier}",
                published_at=NOW,
            )
            add_forecast(s, doc, -1, target=target, made_at=MADE)
    spec = DissentSpec(stance=1)
    dis = dissent_search(conn, tok, spec, now=NOW)
    assert dis[0].score == pytest.approx(dis[1].score)
    # ...whereas ordinary retrieval does prefer the better tier
    ordinary = search(conn, tok, now=NOW)
    assert ordinary[0].document.title == "tier1" and ordinary[0].score > ordinary[1].score


def test_credibility_can_be_required_through_filters_not_scores(conn: Connection):
    tok = word()
    with session(conn) as s:
        for tier in (1, 5):
            doc, _ = make_doc(
                s, make_source(s, tier=tier), [f"{tok} x"], title=f"tier{tier}", published_at=NOW
            )
            add_view(s, doc, "bearish")
    got = dissent_search(conn, tok, DissentSpec(stance=1), {"max_tier": 2}, now=NOW)
    assert titles(got) == ["tier1"]


def consensus_with_one_dissenter(conn: Connection, tok: str, n: int = 6):
    with session(conn) as s:
        target = make_target(s)
        strong = make_source(s, tier=1)
        weak = make_source(s, tier=5)
        for i in range(n):
            doc, _ = make_doc(
                s,
                strong,
                [" ".join([tok] * 5) + f" consensus {i}"],
                title=f"cons{i}",
                published_at=NOW,
            )
            add_view(s, doc, "bullish", target=target)
        dis, _ = make_doc(
            s,
            weak,
            [f"{tok} " + "lengthy filler " * 30],
            title="dissenter",
            published_at=NOW - timedelta(days=700),
        )
        add_view(s, dis, "bearish", target=target)
    return target


def test_ordinary_search_buries_the_dissenter(conn: Connection):
    tok = word()
    consensus_with_one_dissenter(conn, tok)
    assert "dissenter" not in titles(search(conn, tok, k=4, now=NOW))


def test_protected_search_guarantees_opposing_slots(conn: Connection):
    tok = word()
    target = consensus_with_one_dissenter(conn, tok)
    spec = DissentSpec(stance="bullish", target_id=target.id, min_slots=1)
    hits = search(conn, tok, k=4, dissent=spec, now=NOW)
    assert len(hits) == 4
    assert titles(hits)[-1] == "dissenter"
    last = hits[-1]
    assert last.via == "dissent" and len(last.dissent) == 1 and last.dissent[0].stance == -1
    # the other slots are the ordinary top results, untouched
    assert titles(hits[:3]) == titles(search(conn, tok, k=4, now=NOW))[:3]
    assert all(h.via == "main" and not h.dissent for h in hits[:3])


def test_protected_search_changes_nothing_when_dissent_already_ranks(conn: Connection):
    tok = word()
    with session(conn) as s:
        src = make_source(s)
        for i, stance in enumerate(("bullish", "bearish", "bullish")):
            doc, _ = make_doc(s, src, [f"{tok} item {i}"], title=f"d{i}", published_at=NOW)
            add_view(s, doc, stance)
    plain = search(conn, tok, k=3, now=NOW)
    protected = search(conn, tok, k=3, dissent=DissentSpec(stance="bullish", min_slots=1), now=NOW)
    assert [h.chunk_id for h in protected] == [h.chunk_id for h in plain]
    assert [titles(protected)[i] for i, h in enumerate(protected) if h.dissent] == ["d1"]
    assert all(h.via == "main" for h in protected)


def test_protected_search_uses_fewer_slots_when_little_dissent_exists(conn: Connection):
    tok = word()
    consensus_with_one_dissenter(conn, tok)
    spec = DissentSpec(stance="bullish", min_slots=3)
    hits = search(conn, tok, k=4, dissent=spec, now=NOW)
    assert len(hits) == 4
    assert [h.via for h in hits].count("dissent") == 1


def test_protected_search_applies_filters_to_dissent_slots(conn: Connection):
    tok = word()
    consensus_with_one_dissenter(conn, tok)
    spec = DissentSpec(stance="bullish", min_slots=1)
    hits = search(conn, tok, {"max_tier": 3}, k=4, dissent=spec, now=NOW)  # dissenter is tier 5
    assert "dissenter" not in titles(hits)


def test_zero_reserved_slots_is_plain_search_with_annotations(conn: Connection):
    tok = word()
    consensus_with_one_dissenter(conn, tok)
    hits = search(conn, tok, k=4, dissent=DissentSpec(stance="bullish", min_slots=0), now=NOW)
    assert titles(hits) == titles(search(conn, tok, k=4, now=NOW))


def test_dissent_search_validates_input(conn: Connection):
    with pytest.raises(ValueError):
        dissent_search(conn, "", DissentSpec(stance=1))
    with pytest.raises(ValueError):
        dissent_search(conn, "x", DissentSpec(stance=1), k=0)


@pytest.mark.parametrize("kind", ["view", "forecast"])
@pytest.mark.parametrize("hybrid", [False, True], ids=["fts", "hybrid"])
def test_later_opposing_chunk_is_selected_and_only_it_is_annotated(
    conn: Connection, monkeypatch: pytest.MonkeyPatch, kind: str, hybrid: bool
):
    from mi.retrieval import EMBEDDINGS_ENV, RetrievalConfig
    from tests.retrieval.test_embeddings import MODEL, FakeProvider

    tok = word()
    with session(conn) as s:
        target = make_target(s)
        doc, chunks = make_doc(
            s,
            make_source(s),
            [f"{tok} " * 8 + "bullish consensus", f"{tok} bearish outlook"],
            embeddings={MODEL: [[1.0, 0.0, 0.0], [0.6, 0.8, 0.0]]},
        )
        add_view(
            s,
            doc,
            "bullish",
            target=target,
            quote=chunks[0].text,
            char_start=chunks[0].char_start,
            char_end=chunks[0].char_end,
        )
        if kind == "view":
            opposing = add_view(
                s,
                doc,
                "bearish",
                target=target,
                quote=chunks[1].text,
                char_start=chunks[1].char_start,
                char_end=chunks[1].char_end,
            )
        else:
            opposing = add_forecast(
                s,
                doc,
                -1,
                target=target,
                made_at=MADE,
                sighting_start=chunks[1].char_start,
                sighting_end=chunks[1].char_end,
            )
    monkeypatch.setenv(EMBEDDINGS_ENV, "1" if hybrid else "0")
    options = {"now": NOW, "embedder": FakeProvider([1.0, 0.0, 0.0])}
    spec = DissentSpec(stance=1, target_id=target.id, min_slots=1)
    assert search(conn, tok, k=1, **options)[0].chunk_id == chunks[0].id
    # A per-document limit must be applied after restricting to anchored dissent chunks.
    for hits in (
        dissent_search(
            conn, tok, spec, k=1, config=RetrievalConfig(max_chunks_per_doc=1), **options
        ),
        search(
            conn, tok, dissent=spec, k=1, config=RetrievalConfig(max_chunks_per_doc=1), **options
        ),
    ):
        assert [h.chunk_id for h in hits] == [chunks[1].id]
        assert [(e.kind, e.id) for e in hits[0].dissent] == [(kind, opposing.id)]
    annotated = search(conn, tok, dissent=spec, k=2, **options)
    by_chunk = {h.chunk_id: h for h in annotated}
    assert by_chunk[chunks[0].id].dissent == ()
    assert [(e.kind, e.id) for e in by_chunk[chunks[1].id].dissent] == [(kind, opposing.id)]


@pytest.mark.parametrize("kind", ["view", "forecast"])
@pytest.mark.parametrize(
    "location,expected_ord",
    [
        ("whole", 1),
        ("first_character", 1),
        ("last_character", 1),
        ("touches_end", None),
        ("touches_start", None),
        ("empty", None),
        ("out_of_bounds", None),
        ("spans_chunks", None),
        ("wrong_quote", None),
    ],
)
def test_dissent_locations_use_nonempty_contained_spans(
    conn: Connection, kind: str, location: str, expected_ord: int | None
):
    tok = word()
    with session(conn) as s:
        doc, chunks = make_doc(s, make_source(s), [f"{tok} bullish", f"{tok} bearish"])
        start, end = chunks[1].char_start, chunks[1].char_end
        start, end = {
            "first_character": (start, start + 1),
            "last_character": (end - 1, end),
            "touches_end": (chunks[0].char_end, start),
            "touches_start": (start - 1, start),
            "empty": (start, start),
            "out_of_bounds": (end, end + 20),
            "spans_chunks": (chunks[0].char_end - 1, start + 1),
        }.get(location, (start, end))
        quote = doc.clean_text[start:end] if location != "wrong_quote" else "missing quote"
        if kind == "view":
            add_view(s, doc, "bearish", char_start=start, char_end=end, quote=quote)
        else:
            forecast = add_forecast(
                s,
                doc,
                -1,
                target=make_target(s),
                made_at=MADE,
                sighting_start=start,
                sighting_end=end,
            )
            if location == "wrong_quote":
                from mi.db.models import ForecastSighting

                sighting = s.query(ForecastSighting).filter_by(forecast_id=forecast.id).one()
                sighting.quote = quote
    spec = DissentSpec(stance=1)
    expected = [] if expected_ord is None else [chunks[expected_ord].id]
    assert [h.chunk_id for h in dissent_search(conn, tok, spec, now=NOW)] == expected
    annotated = search(conn, tok, dissent=spec, k=2, now=NOW)
    assert [h.chunk_id for h in annotated if h.dissent] == expected


@pytest.mark.parametrize(
    "location,anchored",
    [
        ("unique_quote", True),
        ("missing", False),
        ("absent_quote", False),
        ("ambiguous_quote", False),
        ("partial_offsets", False),
    ],
)
def test_views_without_offsets_require_a_unique_verbatim_quote(
    conn: Connection, location: str, anchored: bool
):
    tok = word()
    with session(conn) as s:
        doc, chunks = make_doc(
            s, make_source(s), [f"{tok} consensus outlook", f"{tok} opposing outlook"]
        )
        quote = {
            "unique_quote": chunks[1].text,
            "missing": None,
            "absent_quote": "a quote absent from the document",
            "ambiguous_quote": tok,
            "partial_offsets": chunks[1].text,
        }[location]
        add_view(
            s,
            doc,
            "bearish",
            quote=quote,
            char_start=None,
            char_end=chunks[1].char_end if location == "partial_offsets" else None,
        )
    spec = DissentSpec(stance=1)
    expected = [chunks[1].id] if anchored else []
    assert [h.chunk_id for h in dissent_search(conn, tok, spec, k=1, now=NOW)] == expected
    annotated = search(conn, tok, dissent=spec, k=2, now=NOW)
    assert [h.chunk_id for h in annotated if h.dissent] == expected


def test_forecast_sighting_with_stale_text_hash_is_not_snippet_evidence(conn: Connection):
    from mi.db.models import ForecastSighting

    tok = word()
    with session(conn) as s:
        doc, _ = make_doc(s, make_source(s), [f"{tok} bearish outlook"])
        forecast = add_forecast(s, doc, -1, target=make_target(s), made_at=MADE)
        sighting = s.query(ForecastSighting).filter_by(forecast_id=forecast.id).one()
        sighting.text_sha256 = "0" * 64
    spec = DissentSpec(stance=1)
    assert dissent_search(conn, tok, spec, now=NOW) == []
    assert all(not h.dissent for h in search(conn, tok, dissent=spec, now=NOW))


def test_reserved_chunk_replaces_consensus_from_same_capped_document(conn: Connection):
    from mi.retrieval import RetrievalConfig

    tok = word()
    with session(conn) as s:
        src = make_source(s)
        doc, chunks = make_doc(
            s, src, [f"{tok} " * 8 + "bullish consensus", f"{tok} bearish outlook"]
        )
        add_view(
            s,
            doc,
            "bearish",
            quote=chunks[1].text,
            char_start=chunks[1].char_start,
            char_end=chunks[1].char_end,
        )
        for i in range(2):
            make_doc(s, src, [f"{tok} alternative consensus {i}"])
    cfg = RetrievalConfig(max_chunks_per_doc=1)
    plain = search(conn, tok, k=3, config=cfg, now=NOW)
    assert plain[0].chunk_id == chunks[0].id
    hits = search(conn, tok, k=3, config=cfg, dissent=DissentSpec(stance=1, min_slots=1), now=NOW)
    assert len(hits) == 3
    assert len({h.document_id for h in hits}) == 3
    assert hits[-1].chunk_id == chunks[1].id and hits[-1].dissent
    assert [h.chunk_id for h in hits[:-1]] == [h.chunk_id for h in plain[1:]]
