"""Teacher export uses final labels, including their document revision."""

import pytest
from sqlalchemy.orm import Session

from mi.annotation.selection import SelectionPolicy
from mi.annotation.store import ingest_annotation_attempt
from mi.annotation.triage import store_triage_results
from mi.db.models import Document
from tests.annotation.test_q11a_store_db import entity, make_doc, output, seat
from tests.dataset.test_export_db import export, read, seed
from tests.dataset.test_q11a_r1_export_db import doc_record

pytestmark = pytest.mark.db


def test_export_masks_unresolved_and_excludes_all_entities_dropped(engine):
    doc_id = seed(engine)[0]
    with Session(engine) as session, session.begin():
        doc = session.get(Document, doc_id)
        doc.clean_text = "Benchmark rates rose on Tuesday. " * 10
        dropped = ingest_annotation_attempt(
            session,
            doc=doc,
            seat_config=seat(),
            schema_version="v3",
            raw_payload=output(entity("Missing quote", unresolved_text="rates")),
        )
        unresolved = ingest_annotation_attempt(
            session,
            doc=doc,
            seat_config=seat(),
            schema_version="v4",
            raw_payload=output(
                entity(
                    "Benchmark rates rose on Tuesday.",
                    kind="rate",
                    unresolved_text="rates",
                    sector_code=None,
                    signal_type="actual",
                    measure="benchmark rates",
                    direction=1,
                )
            ),
        )
        dropped_id, kept_id = str(dropped.id), str(unresolved.id)
        assert dropped.data["validation"]["all_entities_dropped"] is True
    records, card = read(export(engine))
    by_id = {a["id"]: a for a in doc_record(records, doc_id)["annotations"]}
    assert dropped_id not in by_id
    (kept,) = by_id[kept_id]["entities"]
    assert kept["target_masked"] is True
    assert kept["signal_type"] == "actual"
    assert kept["measure"] == "benchmark rates"
    assert card["distillation"]["annotations_excluded_all_entities_dropped"] == 1


def test_export_triage_roles_and_exact_revision_keys(engine):
    doc_id = seed(engine)[0]
    with Session(engine) as session, session.begin():
        doc = session.get(Document, doc_id)
        for revision, role in ((1, "gate"), (2, "audit")):
            doc.content_version = revision
            session.flush()
            store_triage_results(
                session,
                docs=[doc],
                llm_docs={},
                seat=SelectionPolicy().triage_gate if role == "gate" else "fake-audit",
                seat_revision=f"fake-{role}:r1",
                provider="test",
                mode="api",
                model="fake",
                policy=SelectionPolicy(),
                items={
                    str(doc_id): {
                        "worth_annotating": True,
                        "doc_class": "data_release",
                        "reason": "Rates rose.",
                        "confidence": 0.8,
                    }
                },
            )
    records, _ = read(export(engine))
    decisions = doc_record(records, doc_id)["triage"]
    assert {
        (row["role"], row["join_keys"]["content_version"], row["current_revision"])
        for row in decisions
    } == {("gate", 1, False), ("audit", 2, True)}
    assert all(row["join_keys"]["document_id"] == str(doc_id) for row in decisions)


def test_export_excludes_whole_attempt_discard_without_entities(engine):
    doc_id = seed(engine)[0]
    with Session(engine) as session, session.begin():
        doc = session.get(Document, doc_id)
        discarded = ingest_annotation_attempt(
            session,
            doc=doc,
            seat_config=seat(),
            schema_version="v4",
            raw_payload=output(summary_en="Invented year 1999."),
        )
        assert discarded.data["validation"]["status"] == "discarded"
        assert discarded.data["validation"]["entities_in"] == 0
        discarded_id = str(discarded.id)
    records, card = read(export(engine))
    assert discarded_id not in {a["id"] for a in doc_record(records, doc_id)["annotations"]}
    assert card["distillation"]["annotations_excluded_all_entities_dropped"] == 1
    assert "whole-attempt discards" in card["distillation"]["annotation_exclusions"]
    assert "conflicting_calls" in card["distillation"]["confidence"]


def test_asset_consensus_excludes_all_dropped_but_keeps_genuine_empty(engine):
    from datetime import UTC, datetime

    from mi.labels.assets import consensus_entities

    with Session(engine) as session, session.begin():
        doc = make_doc(session, "Benchmark rates rose on Tuesday.")
        dropped = ingest_annotation_attempt(
            session,
            doc=doc,
            seat_config=seat(),
            schema_version="v3",
            raw_payload=output(entity("Fabricated quote.", unresolved_text="rates")),
        )
        empty = ingest_annotation_attempt(
            session,
            doc=doc,
            seat_config=seat(),
            schema_version="v3",
            raw_payload=output(),
        )
        assert dropped.ok and dropped.data["validation"]["all_entities_dropped"]
        assert consensus_entities(session, doc, datetime.now(UTC)) == (set(), [str(empty.id)])
