from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from mi.briefs.engine import BriefResult, ValidatedClaim
from mi.briefs.store import (
    BriefLogStore,
    forecasts_for_hits,
    thesis_add,
    thesis_close,
    thesis_list,
    watchlist_add,
    watchlist_list,
    watchlist_remove,
)
from mi.db.models import Score
from tests.retrieval.factory import (
    add_forecast,
    make_doc,
    make_person,
    make_source,
    make_target,
    session,
)


@pytest.mark.db
def test_watchlist_crud_is_scoped_to_owner(briefs_conn):
    watchlist_add(briefs_conn, "alice", "Switzerland", kind="country")
    watchlist_add(briefs_conn, "bob", "US housing", kind="theme")
    assert watchlist_list(briefs_conn, "alice") == ["Switzerland"]
    assert watchlist_remove(briefs_conn, "alice", "switzerland")
    assert watchlist_list(briefs_conn, "alice") == []
    assert watchlist_list(briefs_conn, "bob") == ["US housing"]


@pytest.mark.db
def test_thesis_crud_is_scoped_to_owner(briefs_conn):
    thesis_id = thesis_add(briefs_conn, "alice", "Swiss rates", "Rates decline over 12 months")
    assert thesis_list(briefs_conn, "alice")[0]["statement"] == "Rates decline over 12 months"
    assert thesis_list(briefs_conn, "bob") == []
    assert thesis_close(briefs_conn, "alice", thesis_id)
    assert thesis_list(briefs_conn, "alice") == []


@pytest.mark.db
def test_brief_log_persists_cited_ids_output_and_reads_latest_topic(briefs_conn):
    cited = f"{uuid.uuid4()}:4"
    result = BriefResult(
        topic="Swiss inflation",
        owner_id="alice",
        claims=[ValidatedClaim("Inflation eased.", (cited,))],
        forecasts=[],
        cited_ids=[cited],
        markdown=f"Inflation eased. [{cited}]",
    )
    logs = BriefLogStore(briefs_conn)
    logs.append(result)

    previous = logs.latest("alice", "swiss INFLATION")
    assert previous.cited_ids == [cited]
    row = briefs_conn.exec_driver_sql(
        "SELECT output FROM brief_log WHERE owner_id = 'alice' AND topic = 'Swiss inflation'"
    ).one()
    assert cited in row.output


@pytest.mark.db
def test_brief_log_cumulative_delta_baseline(briefs_conn):
    logs = BriefLogStore(briefs_conn)
    cited_1 = f"{uuid.uuid4()}:0"
    cited_2 = f"{uuid.uuid4()}:1"

    # Initial brief cites cited_1
    logs.append(
        BriefResult(
            topic="Swiss inflation",
            owner_id="alice",
            claims=[ValidatedClaim("Claim 1", (cited_1,))],
            forecasts=[],
            cited_ids=[cited_1],
            markdown="Output 1",
            delta=False,
        )
    )

    # First delta brief cites cited_2
    logs.append(
        BriefResult(
            topic="Swiss inflation",
            owner_id="alice",
            claims=[ValidatedClaim("Claim 2", (cited_2,))],
            forecasts=[],
            cited_ids=[cited_2],
            markdown="Output 2",
            delta=True,
        )
    )

    # Second delta brief produces no new claims
    logs.append(
        BriefResult(
            topic="Swiss inflation",
            owner_id="alice",
            claims=[],
            forecasts=[],
            cited_ids=[],
            markdown="Output 3",
            delta=True,
        )
    )

    # Cumulative baseline must include both cited_1 and cited_2
    prior = logs.prior_cited_ids("alice", "swiss inflation")
    assert prior == {cited_1, cited_2}


@pytest.mark.db
def test_forecasts_for_hits_chunk_matching_and_historical_track_record(briefs_conn):
    now = datetime(2026, 10, 30, tzinfo=UTC)
    with session(briefs_conn) as s:
        src = make_source(s)
        target = make_target(s)
        person = make_person(s, "Alice Analyst")

        # Prior resolved forecast with historical score
        doc_prior, _ = make_doc(
            s, src, ["Historical analysis doc"], published_at=now - timedelta(days=60)
        )
        f_prior = add_forecast(
            s,
            doc_prior,
            direction=1,
            target=target,
            made_at=now - timedelta(days=60),
            person=person,
        )
        s.add(Score(forecast_id=f_prior.id, metric="direction", value=0.85, policy_version="v1"))

        # Current document with 2 chunks. Forecast sighting is strictly in chunk 1
        doc_current, chunks = make_doc(
            s,
            src,
            ["General background in chunk 0.", "Specific forecast in chunk 1."],
            published_at=now,
        )
        # New call is un-resolved and has no score
        f_new = add_forecast(
            s,
            doc_current,
            direction=-1,
            target=target,
            made_at=now,
            person=person,
            sighting_start=chunks[1].char_start,
            sighting_end=chunks[1].char_end,
        )
        s.flush()

        chunk_0_hit = SimpleNamespace(chunk_id=chunks[0].id, document_id=doc_current.id, ord=0)
        chunk_1_hit = SimpleNamespace(chunk_id=chunks[1].id, document_id=doc_current.id, ord=1)

    # When only chunk 0 is retrieved, the forecast in chunk 1 must NOT be returned (Finding 8)
    forecasts_chunk_0 = forecasts_for_hits(briefs_conn, [chunk_0_hit])
    assert forecasts_chunk_0 == []

    # When chunk 1 is retrieved, the forecast is returned citing chunk 1 (Finding 8)
    # and has track record calculated from prior resolved forecast f_prior (Finding 5)
    forecasts_chunk_1 = forecasts_for_hits(briefs_conn, [chunk_1_hit])
    assert len(forecasts_chunk_1) == 1
    fc = forecasts_chunk_1[0]
    assert f_new.id is not None
    assert fc["forecaster"] == "Alice Analyst"
    assert "down" in fc["call"]
    assert fc["citations"] == [f"{doc_current.id}:1"]
    assert fc.get("track_record") == {"score": 0.85, "sample_size": 1}


@pytest.mark.db
def test_forecasts_for_hits_rejects_partial_overlap_without_complete_evidence(briefs_conn):
    """Chunks that only partially overlap a sighting (e.g. citing only 'The SNB will,')

    must not certify the forecast.
    """
    now = datetime(2026, 10, 30, tzinfo=UTC)
    with session(briefs_conn) as s:
        src = make_source(s)
        target = make_target(s)
        person = make_person(s, "SNB Watcher")

        # Two chunks: Chunk 0 = "The SNB will,", Chunk 1 = " cut interest rates by 25bp."
        # Sighting covers the full sentence across both chunks (chars 0..38).
        clean = "The SNB will, cut interest rates by 25bp."
        from mi.core import sha256_text
        from mi.db.models import Chunk, Document

        doc = Document(
            source_id=src.id,
            title="SNB Preview",
            clean_text=clean,
            text_sha256=sha256_text(clean),
            available_at=now,
            published_at=now,
            meta={},
        )
        s.add(doc)
        s.flush()
        c0 = Chunk(document_id=doc.id, ord=0, text="The SNB will,", char_start=0, char_end=13)
        c1 = Chunk(
            document_id=doc.id,
            ord=1,
            text=" cut interest rates by 25bp.",
            char_start=13,
            char_end=len(clean),
        )
        s.add_all([c0, c1])
        s.flush()

        add_forecast(
            s,
            doc,
            direction=-1,
            target=target,
            made_at=now,
            person=person,
            sighting_start=0,
            sighting_end=len(clean),
        )
        s.flush()

        hit_0 = SimpleNamespace(chunk_id=c0.id, document_id=doc.id, ord=0)
        hit_1 = SimpleNamespace(chunk_id=c1.id, document_id=doc.id, ord=1)

    # Chunk 0 only contains "The SNB will," and must not certify direction down
    assert forecasts_for_hits(briefs_conn, [hit_0]) == []
    # Chunk 1 only contains " cut interest rates by 25bp." without the start and must not certify
    assert forecasts_for_hits(briefs_conn, [hit_1]) == []


@pytest.mark.db
def test_forecasts_for_hits_rejects_stale_text_hash_and_changed_quote(briefs_conn):
    """Forecast citations must validate text hash and quote against complete, current evidence."""
    now = datetime(2026, 10, 30, tzinfo=UTC)
    with session(briefs_conn) as s:
        src = make_source(s)
        target = make_target(s)
        person = make_person(s, "SNB Watcher")

        # Original document: "The SNB will raise interest rates."
        original_text = "The SNB will raise interest rates."
        doc, chunks = make_doc(s, src, [original_text], published_at=now)
        fc = add_forecast(
            s,
            doc,
            direction=1,
            target=target,
            made_at=now,
            person=person,
            sighting_start=chunks[0].char_start,
            sighting_end=chunks[0].char_end,
        )
        s.flush()

        hit = SimpleNamespace(chunk_id=chunks[0].id, document_id=doc.id, ord=0)

    # Before text change: valid current evidence returns the forecast
    fcs_before = forecasts_for_hits(briefs_conn, [hit])
    assert len(fcs_before) == 1
    assert "up" in fcs_before[0]["call"]

    # Text changes to "The SNB will hold interest rates."
    from mi.core import sha256_text
    from mi.db.models import Chunk, Document, ForecastSighting

    new_text = "The SNB will hold interest rates."
    with session(briefs_conn) as s:
        d = s.get(Document, doc.id)
        d.clean_text = new_text
        d.text_sha256 = sha256_text(new_text)
        c = s.get(Chunk, chunks[0].id)
        c.text = new_text
        c.char_end = len(new_text)
        s.flush()

    # After cited text changed: must NOT certify "direction up" with stale evidence
    fcs_after_change = forecasts_for_hits(briefs_conn, [hit])
    assert fcs_after_change == []

    # Also test mismatched text_sha256 alone: restore text and quote but with stale sighting hash
    with session(briefs_conn) as s:
        d = s.get(Document, doc.id)
        d.clean_text = original_text
        d.text_sha256 = sha256_text(original_text)
        c = s.get(Chunk, chunks[0].id)
        c.text = original_text
        c.char_end = len(original_text)
        sighting = s.query(ForecastSighting).filter_by(forecast_id=fc.id).one()
        sighting.text_sha256 = "0" * 64
        s.flush()

    assert forecasts_for_hits(briefs_conn, [hit]) == []

    # Also test mismatched quote alone: restore text hash but quote is mismatch
    with session(briefs_conn) as s:
        sighting = s.query(ForecastSighting).filter_by(forecast_id=fc.id).one()
        sighting.text_sha256 = d.text_sha256
        sighting.quote = "something completely different"
        s.flush()

    assert forecasts_for_hits(briefs_conn, [hit]) == []
