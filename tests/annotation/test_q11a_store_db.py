"""Q11a: storing schema v2 annotations with per-entity validation (database)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.annotation import SeatConfig, ingest_annotation_attempt, list_annotation_entities
from mi.annotation.prompts import (
    ANNOTATION_PROMPT_V2,
    ANNOTATION_PROMPT_V2_SHA,
    ANNOTATION_SCHEMA_VERSION_V2,
)
from mi.annotation.store import store_batch_annotations
from mi.core.ids import sha256_text
from mi.db.models import Annotation, Document, PublishedAtConfidence, Source, Target

pytestmark = pytest.mark.db

BODY = (
    "Bank of Russia weekly report.\n"
    "Платежи в добыче угля (5) снизились на 32,1% — рекордное значение.\n"
    "Payments of exporters fell 13.7% below normal."
)
GOOD_QUOTE = "Payments of exporters fell 13.7% below normal."
# A model quote with a plain space for the NBSP and a hyphen for the em dash.
NORMALIZED_QUOTE = "Платежи в добыче угля (5) снизились на 32,1% - рекордное значение."
BAD_QUOTE = "Coal payments collapsed to a record low."


def seat() -> SeatConfig:
    return SeatConfig(
        seat=f"q11a-{uuid.uuid4().hex[:6]}",
        provider="anthropic",
        mode="api",
        requested_model="claude-sonnet-5-5",
        effort="high",
        cli_version="api",
    )


def make_doc(session: Session, body: str = BODY) -> Document:
    src = Source(slug=f"q11a-{uuid.uuid4().hex[:8]}", name="Q11a", source_type="web")
    session.add(src)
    session.flush()
    doc = Document(
        source_id=src.id,
        title="Мониторинг отраслевых финансовых потоков",
        clean_text=body,
        text_sha256=sha256_text(body),
        lang="ru",
        doc_type="pdf",
        published_at=datetime(2026, 11, 20, tzinfo=UTC),
        published_at_confidence=PublishedAtConfidence.HIGH,
        content_version=1,
    )
    session.add(doc)
    session.flush()
    return doc


def entity(quote: str, **extra: Any) -> dict[str, Any]:
    return {
        "kind": "sector",
        "unresolved_text": "добыче угля",
        "label_en": "coal mining",
        "sector_code": "OKVED2:05",
        "direction": -1,
        "magnitude": 1,
        "sentiment": -0.6,
        "expected_horizon": "weeks",
        "confidence": 0.6,
        "evidence_quote": quote,
        **extra,
    }


def output(*entities: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "event_type": "macro_release",
        "is_new_information": True,
        "surprise": 0,
        "summary_en": "Coal-mining payments fell 32.1%, a record shortfall.",
        "entities": list(entities),
        **extra,
    }


V2 = {"prompt": ANNOTATION_PROMPT_V2, "schema_version": ANNOTATION_SCHEMA_VERSION_V2}


def test_v2_keeps_the_annotation_when_one_quote_fails_and_records_the_drop(engine: Engine) -> None:
    raw = output(
        entity(GOOD_QUOTE, kind="country", unresolved_text="exporters", sector_code=None),
        entity(BAD_QUOTE),
        entity(NORMALIZED_QUOTE, char_start=0, char_end=5),
    )
    with Session(engine) as session, session.begin():
        doc = make_doc(session)
        stored = ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), raw_payload=raw, **V2
        )

        assert stored.ok and stored.status == "ok"
        assert (stored.template_sha, stored.schema_version) == (ANNOTATION_PROMPT_V2_SHA, "v2")
        validation = stored.data["validation"]
        assert validation["dropped_entities"] == 1
        assert validation["dropped"][0]["reason"] == "quote_not_found"
        assert validation["dropped"][0]["entity"]["evidence_quote"] == BAD_QUOTE
        assert validation["reanchored"][0]["original_quote"] == NORMALIZED_QUOTE
        assert (
            validation["reanchored"][0]["original_char_start"],
            validation["reanchored"][0]["original_char_end"],
        ) == (0, 5)
        assert stored.data["raw_output"] == raw  # the per-document model output, verbatim
        rows = list_annotation_entities(session, annotation_id=stored.id)
        assert len(rows) == 2
        for row in rows:  # the stored quote is the document's own substring at its offsets
            assert BODY[row.char_start : row.char_end] == row.evidence_quote
        coal = rows[1]
        assert coal.unresolved_text == "добыче угля"
        assert " " in coal.evidence_quote
        stored_entity = stored.data["annotation"]["entities"][1]
        assert (stored_entity["label_en"], stored_entity["sector_code"]) == (
            "coal mining",
            "OKVED2:05",
        )


def test_the_same_output_is_discarded_whole_under_v1(engine: Engine) -> None:
    raw = output(
        entity(GOOD_QUOTE, sector_code=None, label_en=None),
        entity(BAD_QUOTE, sector_code=None, label_en=None),
    )
    for item in raw["entities"]:
        item.pop("sector_code")
        item.pop("label_en")
    with Session(engine) as session, session.begin():
        doc = make_doc(session)
        stored = ingest_annotation_attempt(session, doc=doc, seat_config=seat(), raw_payload=raw)
        assert not stored.ok and stored.status == "discarded"
        assert "exact substring" in (stored.error or "")


def test_v2_whole_annotation_discard_keeps_the_raw_output_and_validation(engine: Engine) -> None:
    raw = output(entity(GOOD_QUOTE), summary_en="The release is dated after its publication date.")
    with Session(engine) as session, session.begin():
        doc = make_doc(session)
        stored = ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), raw_payload=raw, **V2
        )
        assert not stored.ok and stored.status == "discarded"
        assert "metadata" in (stored.error or "")
        assert stored.data["raw_output"] == raw
        assert stored.data["validation"]["status"] == "discarded"


def test_a_malformed_entity_list_is_stored_ok_with_no_entity_rows_and_its_marker(
    engine: Engine,
) -> None:
    """Round 3 review probe: ``entities: "none"`` next to a valid summary and event discarded the
    whole annotation. It is stored ``ok`` with zero entity rows, its raw output and the
    ``invalid_entity_list`` marker in the validation record (advisor ruling)."""
    raw = output(entities="none")
    marker = {
        "index": None,
        "reason": "invalid_entity_list",
        "detail": "entities must be a list, got str",
        "entity": "none",
    }
    with Session(engine) as session, session.begin():
        doc = make_doc(session)
        stored = ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), raw_payload=raw, **V2
        )
        assert stored.ok and stored.status == "ok" and stored.error is None
        assert (stored.event_type, stored.summary_en) == ("macro_release", raw["summary_en"])
        assert list_annotation_entities(session, annotation_id=stored.id) == []
        validation = stored.data["validation"]
        assert validation["status"] == "ok" and validation["dropped"] == [marker]
        assert (
            validation["entities_in"],
            validation["entities_kept"],
            validation["dropped_entities"],
        ) == (0, 0, 1)
        assert stored.data["annotation"]["entities"] == []
        assert stored.data["raw_output"] == raw  # stored as before
        # The live batch path (the provider tolerates the per-result error) stores it the same.
        other = make_doc(session)
        (row,) = store_batch_annotations(
            session, docs=[other], seat_config=seat(), items_by_doc_id={str(other.id): raw}, **V2
        )
        assert row.ok and row.data["validation"]["dropped"] == [marker]
        assert list_annotation_entities(session, annotation_id=row.id) == []


def test_a_sector_code_resolves_when_the_registry_has_it_and_keeps_the_surface_text(
    engine: Engine,
) -> None:
    with Session(engine) as session, session.begin():
        code = f"OKVED2:{uuid.uuid4().int % 90 + 10:02d}"
        session.add(
            Target(
                id=code, kind="sector", name="Coal mining", region="RU", asset_class="equity_sector"
            )
        )
        doc = make_doc(session)
        stored = ingest_annotation_attempt(
            session,
            doc=doc,
            seat_config=seat(),
            raw_payload=output(entity(NORMALIZED_QUOTE, sector_code=code)),
            **V2,
        )
        [row] = list_annotation_entities(session, annotation_id=stored.id)
        assert (row.target_id, row.unresolved_text) == (code, "добыче угля")


def test_batch_storage_records_selection_flags_and_reask_outcomes(engine: Engine) -> None:
    with Session(engine) as session, session.begin():
        docs = [make_doc(session) for _ in range(2)]
        ids = [str(d.id) for d in docs]
        rows = store_batch_annotations(
            session,
            docs=docs,
            seat_config=seat(),
            items_by_doc_id={
                ids[0]: output(entity(GOOD_QUOTE)),
                ids[1]: output(summary_en="The release is dated after its publication date."),
            },
            extra_data_by_doc_id={i: {"selection": {"audit": True, "overlap": False}} for i in ids},
            reask_by_doc_id={ids[0]: {"status": "ok", "fixed": [0]}},
            **V2,
        )
        assert [r.ok for r in rows] == [True, False]
        assert rows[0].data["selection"] == {"audit": True, "overlap": False}
        assert rows[1].data["selection"] == {"audit": True, "overlap": False}
        assert rows[0].data["validation"]["reask"] == {"status": "ok", "fixed": [0]}
        stored = session.scalars(
            select(Annotation).where(Annotation.document_id.in_([d.id for d in docs]))
        ).all()
        assert len(stored) == 2


def test_translated_or_model_made_identities_never_become_stored_unresolved_text(
    engine: Engine,
) -> None:
    """Addendum: unresolved_text is the document's own surface text. A translation absent from
    the Russian source is not stored, and an unknown canonical_id is never stored as unresolved
    text through the resolver fallback. Preserve the original canonical identifier for backfill."""
    raw = output(
        entity(GOOD_QUOTE, unresolved_text="Coal mining", sector_code=None),  # translated
        entity(GOOD_QUOTE, unresolved_text=None, canonical_id="MODEL:MADE-UP", sector_code=None),
        # Translated text next to an unknown id: the text is cleared, then the id fails too.
        entity(GOOD_QUOTE, unresolved_text="Coal mining", canonical_id="MODEL:MADE-UP-2"),
        entity(NORMALIZED_QUOTE, canonical_id="MODEL:MADE-UP-3"),  # grounded surface text kept
    )
    with Session(engine) as session, session.begin():
        doc = make_doc(session)
        stored = ingest_annotation_attempt(
            session, doc=doc, seat_config=seat(), raw_payload=raw, **V2
        )
        assert stored.ok
        rows = list_annotation_entities(session, annotation_id=stored.id)
        assert [(r.target_id, r.unresolved_text) for r in rows] == [
            (None, None),
            (None, None),
            (None, "добыче угля"),
        ]
        validation = stored.data["validation"]
        assert sorted((d["index"], d["reason"]) for d in validation["dropped"]) == [
            (0, "unresolved_text_not_in_document"),
        ]
        assert validation["dropped_entities"] == 1 and validation["entities_kept"] == 3
        assert validation["unresolved_text_cleared"] == [
            {"index": 2, "unresolved_text": "Coal mining"}
        ]
        kept = stored.data["annotation"]["entities"][-1]
        assert kept["resolved_unresolved_text"] == "добыче угля"
        assert all(
            e["unresolved_text"] in (None, "добыче угля")
            for e in stored.data["annotation"]["entities"]
        )
        assert stored.data["raw_output"] == raw  # the model's own output is kept for audit
