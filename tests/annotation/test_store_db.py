"""Database integration tests for Q2a Layer 2 annotation store, identity, and batching."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy import Engine, func, select, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import Session

from mi.annotation import (
    ANNOTATION_PROMPT_SHA,
    AnnotationEntityKind,
    AnnotationEntityPayload,
    AnnotationEventType,
    AnnotationPayload,
    ExpectedHorizon,
    SeatConfig,
    build_annotation_identity,
    get_successful_annotation,
    ingest_annotation_attempt,
    list_annotation_entities,
    list_failed_annotations,
    record_failed_annotation,
    store_annotation,
    store_batch_annotations,
    to_llm_document,
)
from mi.core.ids import sha256_text
from mi.db.models import (
    APPEND_ONLY_TABLES,
    Annotation,
    AnnotationEntity,
    Document,
    ExtractionRun,
    PublishedAtConfidence,
    SeriesBinding,
    Source,
    Target,
)
from mi.llm.batching import BatchItem
from mi.llm.types import Provenance

pytestmark = pytest.mark.db


def _uid() -> str:
    return uuid.uuid4().hex[:10]


def _seed_source_and_targets(session: Session) -> tuple[Source, str, str]:
    tag = _uid()
    src = Source(slug=f"ann-src-{tag}", name=f"Annotation Source {tag}", source_type="telegram")
    t_sber = Target(
        id=f"EQ.MOEX.SBER.{tag}",
        kind="equity",
        name=f"Sberbank Common {tag}",
        region="RU",
        asset_class="equity",
    )
    t_rosn = Target(
        id=f"EQ.MOEX.ROSN.{tag}",
        kind="equity",
        name=f"Rosneft Oil {tag}",
        region="RU",
        asset_class="equity",
    )
    session.add_all([src, t_sber, t_rosn])
    session.flush()
    session.add(
        SeriesBinding(
            target_id=t_rosn.id,
            vendor="moex",
            symbol=f"ROSN_{tag}",
            calc="close",
            priority=1,
        )
    )
    session.flush()
    return src, t_sber.id, f"ROSN_{tag}"


def test_store_annotation_persists_run_entities_and_resolves_targets(engine: Engine) -> None:
    body = (
        "Sberbank reported record Q3 net profit of 411 bln RUB, while Rosneft output "
        "remained stable and PrivateCo announced a bond issue."
    )
    seat = SeatConfig(
        seat="claude-sonnet-4-6",
        provider="claude",
        mode="cli",
        requested_model="claude-sonnet-4-6",
        effort="high",
        cli_version="2.1.12",
    )

    with Session(engine) as session, session.begin():
        src, sber_target_id, rosn_symbol = _seed_source_and_targets(session)
        doc = Document(
            source_id=src.id,
            title="Russian corporate roundup",
            clean_text=body,
            text_sha256=sha256_text(body),
            lang="en",
            doc_type="news",
            published_at=datetime(2026, 10, 25, 9, 30, tzinfo=UTC),
            published_at_confidence=PublishedAtConfidence.HIGH,
            content_version=1,
        )
        session.add(doc)
        session.flush()

        payload = AnnotationPayload(
            event_type=AnnotationEventType.EARNINGS,
            is_new_information=True,
            surprise=1.25,
            summary_en="Sberbank posted record Q3 net profit of 411 bln RUB. Rosneft output held steady.",
            entities=[
                AnnotationEntityPayload(
                    kind=AnnotationEntityKind.TICKER,
                    canonical_id=sber_target_id,
                    direction=1,
                    magnitude=2.0,
                    sentiment=0.8,
                    expected_horizon=ExpectedHorizon.DAYS,
                    confidence=0.95,
                    evidence_quote="Sberbank reported record Q3 net profit of 411 bln RUB",
                ),
                AnnotationEntityPayload(
                    kind=AnnotationEntityKind.TICKER,
                    unresolved_text=rosn_symbol,
                    direction=0,
                    magnitude=0.5,
                    sentiment=0.1,
                    expected_horizon=ExpectedHorizon.WEEKS,
                    confidence=0.85,
                    evidence_quote="Rosneft output remained stable",
                ),
                AnnotationEntityPayload(
                    kind=AnnotationEntityKind.TICKER,
                    unresolved_text="PrivateCo",
                    direction=0,
                    magnitude=0.2,
                    sentiment=0.0,
                    expected_horizon=ExpectedHorizon.MONTHS,
                    confidence=0.7,
                    evidence_quote="PrivateCo announced a bond issue.",
                ),
            ],
        )

        ann = store_annotation(
            session,
            doc=doc,
            seat_config=seat,
            payload=payload,
            resolved_model="claude-sonnet-4-6-20260401",
        )
        run = session.get_one(ExtractionRun, ann.extraction_run_id)
        entities = list_annotation_entities(session, annotation_id=ann.id)

        assert run.task == "annotation"
        assert run.provider == "claude"
        assert run.mode == "cli"
        assert run.model == "claude-sonnet-4-6-20260401"
        assert run.document_id == doc.id
        assert run.document_ids == [doc.id]

        assert ann.ok is True
        assert ann.status == "ok"
        assert ann.event_type == "earnings"
        assert ann.is_new_information is True
        assert ann.surprise == pytest.approx(1.25)
        assert ann.effort == "high"
        assert ann.requested_model == "claude-sonnet-4-6"
        assert ann.resolved_model == "claude-sonnet-4-6-20260401"
        assert ann.cli_version == "2.1.12"
        assert ann.seat_revision == seat.seat_revision

        assert len(entities) == 3
        assert entities[0].target_id == sber_target_id
        assert entities[0].unresolved_text is None
        assert body[entities[0].char_start : entities[0].char_end] == entities[0].evidence_quote

        # Resolved via SeriesBinding symbol using mi.registry.matching.resolve_target
        assert entities[1].target_id is not None and entities[1].target_id.startswith(
            "EQ.MOEX.ROSN."
        )
        assert entities[1].unresolved_text == rosn_symbol
        assert body[entities[1].char_start : entities[1].char_end] == entities[1].evidence_quote

        # Unmapped entity keeps unresolved_text and target_id=None
        assert entities[2].target_id is None
        assert entities[2].unresolved_text == "PrivateCo"
        assert body[entities[2].char_start : entities[2].char_end] == entities[2].evidence_quote


def test_store_annotation_rejects_bad_evidence_quote_and_ingest_records_discarded(
    engine: Engine,
) -> None:
    body = "Novatek LNG exports increased 6% in October."
    seat = SeatConfig(
        seat="codex-gpt-5.4",
        provider="codex",
        mode="cli",
        requested_model="gpt-5.4",
        effort="high",
        cli_version="0.114.0",
    )
    bad_raw = {
        "event_type": "commodity",
        "is_new_information": True,
        "surprise": 0.5,
        "summary_en": "Novatek LNG exports increased 6% in October.",
        "entities": [
            {
                "kind": "ticker",
                "unresolved_text": "NVTK",
                "direction": 1,
                "magnitude": 1.0,
                "sentiment": 0.5,
                "expected_horizon": "days",
                "confidence": 0.8,
                "evidence_quote": "Novatek LNG exports surged 10%",  # not in body
            }
        ],
    }

    with Session(engine) as session, session.begin():
        src, _, _ = _seed_source_and_targets(session)
        doc = Document(
            source_id=src.id,
            title="Novatek update",
            clean_text=body,
            text_sha256=sha256_text(body),
            content_version=1,
        )
        session.add(doc)
        session.flush()

        with pytest.raises(ValueError, match="exact substring"):
            store_annotation(session, doc=doc, seat_config=seat, payload=bad_raw)

        discarded = ingest_annotation_attempt(
            session,
            doc=doc,
            seat_config=seat,
            raw_payload=bad_raw,
        )
        assert discarded.ok is False
        assert discarded.status == "discarded"
        assert "exact substring" in (discarded.error or "")
        assert list_annotation_entities(session, annotation_id=discarded.id) == []
        assert get_successful_annotation(session, doc=doc, seat_config=seat) is None


def test_failed_attempts_stored_separately_and_successful_cell_uniqueness(
    engine: Engine,
) -> None:
    body = "MOEX index rose 1.8% at the open on Monday."
    seat_a = SeatConfig(
        seat="claude-sonnet-4-6",
        provider="claude",
        mode="cli",
        requested_model="claude-sonnet-4-6",
        effort="high",
        cli_version="2.1.12",
    )
    seat_b = SeatConfig(
        seat="gemini-2.5-pro",
        provider="gemini",
        mode="cli",
        requested_model="gemini-2.5-pro",
        effort="high",
        cli_version="0.34.0",
    )
    valid_payload = {
        "event_type": "other",
        "is_new_information": True,
        "surprise": 0.4,
        "summary_en": "MOEX index rose 1.8% at the open on Monday.",
        "entities": [
            {
                "kind": "index",
                "unresolved_text": "IMOEX",
                "direction": 1,
                "magnitude": 1.2,
                "sentiment": 0.6,
                "expected_horizon": "intraday",
                "confidence": 0.85,
                "evidence_quote": "MOEX index rose 1.8% at the open",
            }
        ],
    }

    with Session(engine) as session, session.begin():
        src, _, _ = _seed_source_and_targets(session)
        doc = Document(
            source_id=src.id,
            title="Market open",
            clean_text=body,
            text_sha256=sha256_text(body),
            content_version=1,
        )
        session.add(doc)
        session.flush()
        doc_id = doc.id

        # Record two failed attempts for the same cell
        f1 = record_failed_annotation(
            session,
            doc=doc,
            seat_config=seat_a,
            error="CLI subprocess timeout after 120s",
            status="failed",
        )
        f2 = record_failed_annotation(
            session,
            doc=doc,
            seat_config=seat_a,
            error="Invalid JSON output after repair",
            status="discarded",
        )
        assert f1.ok is False and f2.ok is False
        assert get_successful_annotation(session, doc=doc, seat_config=seat_a) is None

        # Now store a successful annotation for the same cell
        ok_a = store_annotation(
            session,
            doc=doc,
            seat_config=seat_a,
            payload=valid_payload,
        )
        assert ok_a.ok is True
        assert get_successful_annotation(session, doc=doc, seat_config=seat_a) == ok_a
        failed_list = list_failed_annotations(
            session, document_id=doc.id, seat_revision=seat_a.seat_revision
        )
        assert [row.id for row in failed_list] == [f1.id, f2.id]

        # deduplicate=True returns the existing successful annotation idempotently
        dedup = store_annotation(
            session,
            doc=doc,
            seat_config=seat_a,
            payload=valid_payload,
            deduplicate=True,
        )
        assert dedup.id == ok_a.id

        # Different seat_revision on the same document revision succeeds as a distinct cell
        ok_b = store_annotation(
            session,
            doc=doc,
            seat_config=seat_b,
            payload=valid_payload,
        )
        ok_a_id = ok_a.id
        assert ok_b.id != ok_a_id

    # Duplicate successful cell without deduplicate=True is rejected by DB partial unique index
    with pytest.raises(IntegrityError), Session(engine) as session, session.begin():
        doc_ref = session.get_one(Document, doc_id)
        store_annotation(
            session,
            doc=doc_ref,
            seat_config=seat_a,
            payload=valid_payload,
            deduplicate=False,
        )

    # New document revision (content_version=2) gets a fresh successful cell for seat_a
    with Session(engine) as session, session.begin():
        doc_ref = session.get_one(Document, doc_id)
        doc_ref.clean_text = "MOEX index rose 1.8% at the open on Monday (updated)."
        doc_ref.content_version = 2
        session.flush()
        ok_a_v2 = store_annotation(
            session,
            doc=doc_ref,
            seat_config=seat_a,
            payload=valid_payload,
        )
        assert ok_a_v2.id != ok_a_id
        assert ok_a_v2.content_version == 2


def test_store_batch_annotations_shares_run_and_separates_ok_and_failed(
    engine: Engine,
) -> None:
    seat = SeatConfig(
        seat="claude-sonnet-4-6",
        provider="claude",
        mode="cli",
        requested_model="claude-sonnet-4-6",
        effort="high",
        cli_version="2.1.12",
    )
    with Session(engine) as session, session.begin():
        src, _, _ = _seed_source_and_targets(session)
        d1 = Document(
            source_id=src.id,
            title="Doc 1",
            clean_text="Brent crude rose 2% to $82 per barrel.",
            content_version=1,
        )
        d2 = Document(
            source_id=src.id,
            title="Doc 2",
            clean_text="Gold remained unchanged at $2,650.",
            content_version=1,
        )
        d3 = Document(
            source_id=src.id,
            title="Doc 3",
            clean_text="Aluminum inventories declined in LME warehouses.",
            content_version=1,
        )
        session.add_all([d1, d2, d3])
        session.flush()

        rows = store_batch_annotations(
            session,
            docs=[d1, d2, d3],
            seat_config=seat,
            items_by_doc_id={
                str(d1.id): {
                    "event_type": "commodity",
                    "is_new_information": True,
                    "surprise": 0.6,
                    "summary_en": "Brent crude rose 2% to $82 per barrel.",
                    "entities": [
                        {
                            "kind": "commodity",
                            "unresolved_text": "Brent",
                            "direction": 1,
                            "magnitude": 1.5,
                            "sentiment": 0.7,
                            "expected_horizon": "days",
                            "confidence": 0.9,
                            "evidence_quote": "Brent crude rose 2% to $82 per barrel.",
                        }
                    ],
                },
                str(d2.id): {
                    "event_type": "commodity",
                    "is_new_information": False,
                    "surprise": 0.0,
                    "summary_en": "Gold remained unchanged.",
                    "entities": [
                        {
                            "kind": "commodity",
                            "unresolved_text": "Gold",
                            "direction": 0,
                            "magnitude": 0.1,
                            "sentiment": 0.0,
                            "expected_horizon": "intraday",
                            "confidence": 0.8,
                            "evidence_quote": "fabricated quote not in d2",
                        }
                    ],
                },
            },
            errors_by_doc_id={str(d3.id): "batch item missing from provider output"},
        )
        assert len(rows) == 3
        assert rows[0].ok is True and rows[0].status == "ok"
        assert rows[1].ok is False and rows[1].status == "discarded"
        assert rows[2].ok is False and rows[2].status == "failed"
        assert rows[0].extraction_run_id == rows[1].extraction_run_id == rows[2].extraction_run_id

        batch_run = session.get_one(ExtractionRun, rows[0].extraction_run_id)
        assert batch_run.task == "annotation"
        assert batch_run.document_ids == [d1.id, d2.id, d3.id]
        assert len(list_annotation_entities(session, annotation_id=rows[0].id)) == 1
        assert list_annotation_entities(session, annotation_id=rows[1].id) == []
        assert list_annotation_entities(session, annotation_id=rows[2].id) == []


def test_annotations_and_annotation_entities_are_append_only(engine: Engine) -> None:
    assert "annotations" in APPEND_ONLY_TABLES
    assert "annotation_entities" in APPEND_ONLY_TABLES
    seat = SeatConfig(
        seat="claude-sonnet-4-6",
        provider="claude",
        mode="cli",
        requested_model="claude-sonnet-4-6",
        effort="high",
        cli_version="2.1.12",
    )
    body = "OFZ yields fell 15 bps after the auction."
    with Session(engine) as session, session.begin():
        src, _, _ = _seed_source_and_targets(session)
        doc = Document(source_id=src.id, clean_text=body, content_version=1)
        session.add(doc)
        session.flush()
        ann = store_annotation(
            session,
            doc=doc,
            seat_config=seat,
            payload={
                "event_type": "macro_release",
                "is_new_information": True,
                "surprise": -0.3,
                "summary_en": "OFZ yields fell 15 bps after the auction.",
                "entities": [
                    {
                        "kind": "rate",
                        "unresolved_text": "OFZ 10Y",
                        "direction": -1,
                        "magnitude": 1.0,
                        "sentiment": 0.4,
                        "expected_horizon": "days",
                        "confidence": 0.8,
                        "evidence_quote": "OFZ yields fell 15 bps after the auction.",
                    }
                ],
            },
        )
        ann_id = ann.id
        ent_id = session.scalar(
            select(AnnotationEntity.id).where(AnnotationEntity.annotation_id == ann.id)
        )
        assert ent_id is not None

    for stmt, params in (
        ("UPDATE annotations SET summary_en = 'edited' WHERE id = :id", {"id": ann_id}),
        ("DELETE FROM annotations WHERE id = :id", {"id": ann_id}),
        ("TRUNCATE annotations CASCADE", {}),
        ("UPDATE annotation_entities SET direction = 1 WHERE id = :id", {"id": ent_id}),
        ("DELETE FROM annotation_entities WHERE id = :id", {"id": ent_id}),
        ("TRUNCATE annotation_entities CASCADE", {}),
    ):
        with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
            conn.execute(text(stmt), params)


def test_successful_cell_uniqueness_ignores_input_signature_drift(engine: Engine) -> None:
    body = "Gazprom export volumes to China rose 12% in Q3."
    seat = SeatConfig(
        seat="claude-sonnet-4-6",
        provider="claude",
        mode="cli",
        requested_model="claude-sonnet-4-6",
        effort="high",
        cli_version="2.1.12",
    )
    valid_payload = {
        "event_type": "commodity",
        "is_new_information": True,
        "surprise": 0.5,
        "summary_en": "Gazprom export volumes to China rose 12% in Q3.",
        "entities": [],
    }

    with Session(engine) as session, session.begin():
        src, _, _ = _seed_source_and_targets(session)
        doc = Document(
            source_id=src.id,
            title="Gazprom exports",
            clean_text=body,
            text_sha256=sha256_text(body),
            available_at=datetime(2026, 10, 10, 8, 0, tzinfo=UTC),
            content_version=1,
        )
        session.add(doc)
        session.flush()
        doc_id = doc.id

        # Store using LLMDocument with reporting_source populated
        llm_doc = to_llm_document(doc, reporting_source=src.name)
        first = store_annotation(
            session,
            doc=llm_doc,
            seat_config=seat,
            payload=valid_payload,
            deduplicate=True,
        )

        # Querying with StoredDocument (reporting_source=None -> different input_signature)
        # must still locate the unique successful cell
        found = get_successful_annotation(session, doc=doc, seat_config=seat)
        assert found is not None and found.id == first.id

        # Repairing available_at in-place without a content_version bump changes input_signature,
        # but deduplicate=True must still return the single successful cell
        doc.available_at = doc.available_at + timedelta(hours=3)
        session.flush()
        assert (
            build_annotation_identity(doc, seat_config=seat).input_signature
            != first.input_signature
        )
        deduped = store_annotation(
            session,
            doc=doc,
            seat_config=seat,
            payload=valid_payload,
            deduplicate=True,
        )
        assert deduped.id == first.id

        ok_count = session.scalar(
            select(func.count())
            .select_from(Annotation)
            .where(Annotation.document_id == doc_id, Annotation.ok.is_(True))
        )
        assert ok_count == 1

    # Without deduplicate=True, inserting a second ok=True row for the same cell
    # with a different input_signature must be rejected by ix_annotations_successful_cell
    with pytest.raises(IntegrityError), Session(engine) as session, session.begin():
        doc_ref = session.get_one(Document, doc_id)
        store_annotation(
            session,
            doc=doc_ref,
            seat_config=seat,
            payload=valid_payload,
            deduplicate=False,
        )


def test_entity_target_resolution_respects_series_binding_validity_dates_and_preserves_verbatim_canonical_id(
    engine: Engine,
) -> None:
    seat = SeatConfig(
        seat="claude-sonnet-4-6",
        provider="claude",
        mode="cli",
        requested_model="claude-sonnet-4-6",
        effort="high",
        cli_version="2.1.12",
    )
    tag = _uid()
    yndx_sym = f"YNDX_{tag}"
    tcsg_sym = f"TCSG_{tag}"
    t_sym = f"T_{tag}"
    unmapped_canonical = f"EQ.MOEX.UnmappedMixed_{tag}"

    with Session(engine) as session, session.begin():
        src, _, _ = _seed_source_and_targets(session)
        t_yndx = Target(
            id=f"EQ.MOEX.YNDX.{tag}",
            kind="equity",
            name=f"Yandex NV {tag}",
            region="RU",
            asset_class="equity",
        )
        t_tbank = Target(
            id=f"EQ.MOEX.T.{tag}",
            kind="equity",
            name=f"T-Technologies {tag}",
            region="RU",
            asset_class="equity",
        )
        session.add_all([t_yndx, t_tbank])
        session.flush()
        session.add_all(
            [
                SeriesBinding(
                    target_id=t_yndx.id,
                    vendor="moex",
                    symbol=yndx_sym,
                    calc="close",
                    valid_from=date(2014, 6, 1),
                    valid_to=date(2024, 7, 15),
                    priority=1,
                ),
                SeriesBinding(
                    target_id=t_tbank.id,
                    vendor="moex",
                    symbol=tcsg_sym,
                    calc="close",
                    valid_from=date(2019, 10, 28),
                    valid_to=date(2024, 6, 9),
                    priority=1,
                ),
                SeriesBinding(
                    target_id=t_tbank.id,
                    vendor="moex",
                    symbol=t_sym,
                    calc="close",
                    valid_from=date(2024, 6, 10),
                    valid_to=None,
                    priority=2,
                ),
            ]
        )
        session.flush()

        body_2023 = (
            f"In May 2023 {yndx_sym} and {tcsg_sym} rallied while {t_sym} and "
            f"{unmapped_canonical} were discussed."
        )
        doc_2023 = Document(
            source_id=src.id,
            title="2023 Russian tech review",
            clean_text=body_2023,
            text_sha256=sha256_text(body_2023),
            published_at=datetime(2023, 5, 1, 10, 0, tzinfo=UTC),
            published_at_confidence=PublishedAtConfidence.HIGH,
            available_at=datetime(2023, 5, 1, 10, 5, tzinfo=UTC),
            content_version=1,
        )
        session.add(doc_2023)
        session.flush()

        ann_2023 = store_annotation(
            session,
            doc=doc_2023,
            seat_config=seat,
            payload={
                "event_type": "earnings",
                "is_new_information": True,
                "surprise": 0.8,
                "summary_en": "Tech shares rallied in May 2023.",
                "entities": [
                    {
                        "kind": "ticker",
                        "unresolved_text": yndx_sym,
                        "direction": 1,
                        "magnitude": 1.5,
                        "sentiment": 0.7,
                        "expected_horizon": "days",
                        "confidence": 0.9,
                        "evidence_quote": yndx_sym,
                    },
                    {
                        "kind": "ticker",
                        "unresolved_text": tcsg_sym,
                        "direction": 1,
                        "magnitude": 1.2,
                        "sentiment": 0.6,
                        "expected_horizon": "days",
                        "confidence": 0.85,
                        "evidence_quote": tcsg_sym,
                    },
                    {
                        "kind": "ticker",
                        "unresolved_text": t_sym,
                        "direction": 0,
                        "magnitude": 0.5,
                        "sentiment": 0.0,
                        "expected_horizon": "days",
                        "confidence": 0.7,
                        "evidence_quote": t_sym,
                    },
                    {
                        "kind": "ticker",
                        "canonical_id": unmapped_canonical,
                        "direction": -1,
                        "magnitude": 0.4,
                        "sentiment": -0.2,
                        "expected_horizon": "weeks",
                        "confidence": 0.6,
                        "evidence_quote": unmapped_canonical,
                    },
                ],
            },
        )
        ents_2023 = list_annotation_entities(session, annotation_id=ann_2023.id)
        # Historical YNDX and TCSG resolve on 2023-05-01 despite closed valid_to
        assert ents_2023[0].target_id == t_yndx.id
        assert ents_2023[1].target_id == t_tbank.id
        # Future ticker T (valid_from=2024-06-10) must NOT anachronistically resolve on 2023-05-01
        assert ents_2023[2].target_id is None
        assert ents_2023[2].unresolved_text == t_sym
        # Unmapped canonical_id preserves verbatim case/punctuation instead of normalise_text()
        assert ents_2023[3].target_id is None
        assert ents_2023[3].unresolved_text == unmapped_canonical

        # On a 2025 document, YNDX (closed 2024-07-15) no longer resolves, while T resolves
        body_2025 = f"In February 2025 {yndx_sym} is delisted while {t_sym} trades actively."
        doc_2025 = Document(
            source_id=src.id,
            title="2025 Russian tech update",
            clean_text=body_2025,
            text_sha256=sha256_text(body_2025),
            published_at=datetime(2025, 2, 1, 10, 0, tzinfo=UTC),
            published_at_confidence=PublishedAtConfidence.HIGH,
            available_at=datetime(2025, 2, 1, 10, 5, tzinfo=UTC),
            content_version=1,
        )
        session.add(doc_2025)
        session.flush()

        ann_2025 = store_annotation(
            session,
            doc=doc_2025,
            seat_config=seat,
            payload={
                "event_type": "other",
                "is_new_information": False,
                "surprise": 0.0,
                "summary_en": "2025 trading update.",
                "entities": [
                    {
                        "kind": "ticker",
                        "unresolved_text": yndx_sym,
                        "direction": 0,
                        "magnitude": 0.1,
                        "sentiment": 0.0,
                        "expected_horizon": "days",
                        "confidence": 0.8,
                        "evidence_quote": yndx_sym,
                    },
                    {
                        "kind": "ticker",
                        "unresolved_text": t_sym,
                        "direction": 1,
                        "magnitude": 1.0,
                        "sentiment": 0.5,
                        "expected_horizon": "days",
                        "confidence": 0.9,
                        "evidence_quote": t_sym,
                    },
                ],
            },
        )
        ents_2025 = list_annotation_entities(session, annotation_id=ann_2025.id)
        assert ents_2025[0].target_id is None
        assert ents_2025[0].unresolved_text == yndx_sym
        assert ents_2025[1].target_id == t_tbank.id


def test_batch_provenance_prompt_sha_raw_json_preservation_and_nonfinite_discarded_jsonb_safety(
    engine: Engine,
) -> None:
    seat = SeatConfig(
        seat="claude-sonnet-4-6",
        provider="claude",
        mode="cli",
        requested_model="claude-sonnet-4-6",
        effort="high",
        cli_version="2.1.12",
    )
    rendered_batch_sha = "b" * 64
    assert rendered_batch_sha != ANNOTATION_PROMPT_SHA
    batch_item_prov = Provenance(
        task="annotation",
        provider="claude",
        mode="cli",
        model="claude-sonnet-4-6-20260514",
        prompt_sha=rendered_batch_sha,
        schema_version="1:abcd1234",
        latency_ms=1840,
        request_id="req-batch-001",
        created_at="2026-10-25T12:00:00Z",
        attempts=2,
        input_tokens=950,
        output_tokens=310,
    )

    with Session(engine) as session, session.begin():
        src, sber_target_id, _ = _seed_source_and_targets(session)
        d1 = Document(
            source_id=src.id,
            title="Batch Doc 1",
            clean_text="Sberbank net interest income rose 8%.",
            content_version=1,
        )
        d2 = Document(
            source_id=src.id,
            title="Batch Doc 2",
            clean_text="VTB capital ratio remained above regulatory minimum.",
            content_version=2,
        )
        d3 = Document(
            source_id=src.id,
            title="Batch Doc 3",
            clean_text="Severstal steel shipments held steady.",
            content_version=1,
        )
        session.add_all([d1, d2, d3])
        session.flush()

        raw_d1 = {
            "event_type": "earnings",
            "is_new_information": True,
            "surprise": 0.7,
            "summary_en": "Sberbank net interest income rose 8%.",
            "entities": [
                {
                    "kind": "ticker",
                    "target_id": sber_target_id,
                    "text": "Sberbank",
                    "direction": 1,
                    "magnitude": 1.4,
                    "sentiment": 0.6,
                    "expected_horizon": "days",
                    "confidence": 0.9,
                    "evidence_quote": "Sberbank net interest income rose 8%.",
                }
            ],
        }
        # d2 has non-finite NaN in surprise -> discarded without crashing PostgreSQL JSONB
        raw_d2_nan = {
            "event_type": "earnings",
            "is_new_information": True,
            "surprise": float("nan"),
            "summary_en": "VTB capital ratio remained above minimum.",
            "entities": [],
        }

        rows = store_batch_annotations(
            session,
            docs=[d1, d2, d3],
            seat_config=seat,
            items_by_doc_id={
                str(d1.id): BatchItem(
                    doc_id=str(d1.id),
                    data=raw_d1,
                    provenance=batch_item_prov,
                ),
                str(d2.id): BatchItem(
                    doc_id=str(d2.id),
                    data=raw_d2_nan,
                    provenance=batch_item_prov,
                ),
            },
            errors_by_doc_id={str(d3.id): "provider item error"},
        )
        assert len(rows) == 3
        assert rows[0].ok is True and rows[0].status == "ok"
        assert rows[1].ok is False and rows[1].status == "discarded"
        assert rows[2].ok is False and rows[2].status == "failed"

        # All rows in the batch inherit the provider's resolved_model from BatchItem.provenance
        for row in rows:
            assert row.resolved_model == "claude-sonnet-4-6-20260514"
            assert row.template_sha == ANNOTATION_PROMPT_SHA
            assert row.data["provenance"]["request_id"] == "req-batch-001"
            assert row.data["provenance"]["latency_ms"] == 1840

        batch_run = session.get_one(ExtractionRun, rows[0].extraction_run_id)
        assert batch_run.model == "claude-sonnet-4-6-20260514"
        assert batch_run.prompt_sha == rendered_batch_sha
        assert batch_run.provenance["prompt_sha"] == rendered_batch_sha
        assert batch_run.provenance["template_sha"] == ANNOTATION_PROMPT_SHA
        assert batch_run.provenance["request_id"] == "req-batch-001"
        assert batch_run.provenance["latency_ms"] == 1840
        assert batch_run.provenance["input_tokens"] == 950
        assert batch_run.provenance["output_tokens"] == 310
        assert batch_run.provenance["attempts"] == 2
        # Multi-document batch_run must not stamp docs[0]'s single-doc input_signature at top level
        assert "input_signature" not in batch_run.provenance
        assert "content_version" not in batch_run.provenance
        assert len(batch_run.provenance["document_inputs"]) == 3

        # Raw model JSON (with alias "target_id" / "text") is preserved in batch_run.raw_json
        assert batch_run.raw_json[str(d1.id)]["entities"][0]["target_id"] == sber_target_id
        assert batch_run.raw_json[str(d1.id)]["entities"][0]["text"] == "Sberbank"
        assert batch_run.raw_json[str(d2.id)]["surprise"] == "nan"
        assert rows[1].data["raw_output"]["surprise"] == "nan"

        # Single-doc ingest_annotation_attempt also preserves raw_json and rendered prompt_sha,
        # and safely records non-finite / non-JSON discarded payloads
        d4 = Document(
            source_id=src.id,
            title="Single Doc 4",
            clean_text="Sberbank net interest income rose 8%.",
            content_version=1,
        )
        session.add(d4)
        session.flush()

        discarded_inf = ingest_annotation_attempt(
            session,
            doc=d4,
            seat_config=seat,
            raw_payload={
                "event_type": "earnings",
                "is_new_information": True,
                "surprise": float("inf"),
                "summary_en": "Bad inf.",
                "non_json_obj": object(),
                "entities": [],
            },
            provenance=batch_item_prov,
        )
        assert discarded_inf.ok is False and discarded_inf.status == "discarded"
        assert discarded_inf.data["raw_output"]["surprise"] == "inf"

        ok_single = ingest_annotation_attempt(
            session,
            doc=d4,
            seat_config=seat,
            raw_payload=raw_d1,
            provenance=batch_item_prov,
        )
        assert ok_single.ok is True
        single_run = session.get_one(ExtractionRun, ok_single.extraction_run_id)
        assert single_run.prompt_sha == rendered_batch_sha
        assert single_run.raw_json["entities"][0]["target_id"] == sber_target_id
        assert single_run.raw_json["entities"][0]["text"] == "Sberbank"
