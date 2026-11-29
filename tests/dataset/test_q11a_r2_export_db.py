"""Q11a Round 2 fixes to the Q5 training export (database): textless records keep their
publisher's original holdout membership."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy.orm import Session

from mi.db.models import Document
from tests.dataset.test_export_db import export, read, seed
from tests.dataset.test_q11a_r1_export_db import doc_record

pytestmark = pytest.mark.db


def test_textless_triage_never_puts_a_held_out_publisher_in_train(engine: Any) -> None:
    """Round 2 review probe: a held-out publisher's text sighting joined a training story, the
    story was excluded, and the textless path read that exclusion as "publisher z trains": z's
    textless record before the cutoff went to train while its text records were in test."""
    from mi.annotation.selection import SelectionPolicy
    from mi.annotation.triage import record_prefilter_skip

    ids = seed(engine)
    with Session(engine) as session, session.begin():
        late = session.get(Document, ids[1])  # publisher z
        late.story_cluster_id = session.get(Document, ids[2]).story_cluster_id  # a train story
        late_at = datetime(2026, 1, 5, 8, tzinfo=UTC)
        for field in (
            "published_at",
            "first_seen_at",
            "ingested_at",
            "available_at",
            "created_at",
            "updated_at",
        ):
            setattr(late, field, late_at)
        early = datetime(2026, 1, 2, 8, tzinfo=UTC)
        blank = Document(
            source_id=late.source_id,
            title="Held-out publisher headline canary",
            clean_text=None,
            published_at=early,
            first_seen_at=early,
            ingested_at=early,
            available_at=early,
            created_at=early,
            updated_at=early,
            published_at_confidence="high",
            published_at_tz="UTC",
            story_cluster_id="textless-heldout",
        )
        session.add(blank)
        session.flush()
        blank_id = blank.id
        record_prefilter_skip(session, blank, reason="empty_text", policy=SelectionPolicy())
    records, card = read(export(engine))
    holdout = doc_record(records, ids[5])
    crossed = doc_record(records, ids[1])
    assert holdout["split"] == "test" and crossed["split"] == "excluded"
    textless = doc_record(records, blank_id)
    assert holdout["source"]["slug"] == textless["source"]["slug"] == "z"
    # z is a held-out publisher and the textless record precedes the cutoff: excluded, never
    # train (and never test: it is before the cutoff).
    assert textless["split"] == "excluded"
    assert card["textless_documents_with_triage"] == 1


# --- Round 2 P1 #1: no held-out text through accepted parsed model text -------------------------


def test_a_valid_summary_copying_a_gold_batchmate_never_reaches_the_export(engine: Any) -> None:
    """Round 2 review probe: an otherwise valid result for the train item copied a sentence
    found only in its gold batchmate into ``summary_en``; the raw payload was fingerprinted, but
    the accepted summary (and the consensus built from it) reached dataset.jsonl."""
    from mi.annotation.store import store_batch_annotations
    from mi.core.ids import sha256_text
    from mi.db import export as db_export
    from tests.dataset.test_q11a_r1_export_db import V2, gold_of, output, seat

    canary = "Unpublished cobalt throughput is materially lower."
    ids = seed(engine)
    with Session(engine) as session, session.begin():
        train, gold = session.get(Document, ids[0]), session.get(Document, ids[2])
        gold.clean_text = canary
        gold.text_sha256 = sha256_text(canary)
        store_batch_annotations(
            session,
            docs=[train, gold],
            seat_config=seat("aaa-teacher", "gpt-6.2-sol"),
            items_by_doc_id={
                str(train.id): output(summary_en=canary),
                str(gold.id): output(summary_en=canary),
            },
            **V2,
        )
    path = db_export.export_dataset(engine, frozen_gold_sets=[gold_of(ids[2])], test_fraction=0.5)
    assert canary not in (path / "dataset.jsonl").read_text()
    records, card = read(path)
    doc = doc_record(records, ids[0])
    (teacher,) = [a for a in doc["annotations"] if a["seat"] == "aaa-teacher"]
    assert teacher["ok"] and "raw_output" not in teacher["data"]
    assert "summary_en" not in teacher and teacher["summary_en_sha256"]
    assert teacher["data"]["annotation"]["summary_en_sha256"]
    assert teacher["model_text_withheld"] == "producing_run_crosses_export_boundary"
    # Labels stay: the categories and numbers are checked against nothing a batchmate said.
    assert (teacher["event_type"], teacher["surprise"]) == ("other", 0)
    # The consensus takes the first summary the export kept ("aaa-teacher" sorts first).
    record = next(r for r in records if r["id"] == str(ids[0]))
    assert record["consensus"]["summary_en"] == "A summary."
    withheld = card["distillation"]["model_text_withheld"]
    assert withheld["annotations"] == 1 and withheld["summaries"] == 1


def test_a_valid_summary_with_a_held_out_sentence_appended_to_gold_text(engine: Any) -> None:
    """The second Round 2 review probe: the gold document's text carries the sentence."""
    from mi.annotation.store import store_batch_annotations
    from mi.db import export as db_export
    from tests.dataset.test_q11a_r1_export_db import V2, gold_of, output, seat

    canary = "Held-out report says the Sapphire Falcon experiment succeeded."
    ids = seed(engine)
    with Session(engine) as session, session.begin():
        train, gold = (session.get(Document, i) for i in (ids[0], ids[2]))
        gold.clean_text += " " + canary
        store_batch_annotations(
            session,
            docs=[train, gold],
            seat_config=seat("review-teacher", "m"),
            items_by_doc_id={
                str(train.id): output(summary_en=canary),
                str(gold.id): output(summary_en=canary),
            },
            **V2,
        )
    path = db_export.export_dataset(engine, frozen_gold_sets=[gold_of(ids[2])], test_fraction=0.5)
    assert canary not in (path / "dataset.jsonl").read_text()


V1_SURFACE_CANARY = "GOLD_V1_SURFACE_CANARY"
MODEL_ID_CANARY = "GOLD_MODEL_ID_CANARY"
LABEL_CANARY = "GOLD_LABEL_CANARY"


def _entity(**fields: Any) -> dict[str, Any]:
    return {
        "kind": "ticker",
        "direction": 1,
        "magnitude": 1,
        "sentiment": 0.5,
        "expected_horizon": "days",
        "confidence": 0.6,
        "evidence_quote": "quoted",
        **fields,
    }


def test_every_parsed_string_of_a_mixed_call_is_kept_only_as_the_documents_own_text(
    engine: Any,
) -> None:
    """The same rule for every model string, v1 and v2: a v1 entity's ungrounded surface text and
    a v2 entity's model-written id and English label become fingerprints; the evidence and
    surface text that are the document's own text stay (also in the consensus)."""
    from mi.annotation.store import store_batch_annotations
    from mi.db import export as db_export
    from tests.dataset.test_q11a_r1_export_db import V2, gold_of, output, seat

    ids = seed(engine)
    with Session(engine) as session, session.begin():
        train, gold = session.get(Document, ids[0]), session.get(Document, ids[2])
        store_batch_annotations(  # schema v1: unresolved_text is not checked against the text
            session,
            docs=[train, gold],
            seat_config=seat("v1-teacher", "m"),
            items_by_doc_id={
                str(d.id): {
                    **output(event_type="earnings", is_new_information=True, surprise=1),
                    "entities": [_entity(unresolved_text=V1_SURFACE_CANARY)],
                }
                for d in (train, gold)
            },
        )
        store_batch_annotations(  # schema v2: an unknown id kept with grounded surface text
            session,
            docs=[train, gold],
            seat_config=seat("v2-teacher", "m"),
            items_by_doc_id={
                str(d.id): output(
                    entities=[
                        _entity(
                            canonical_id=MODEL_ID_CANARY,
                            unresolved_text="quoted",
                            label_en=LABEL_CANARY,
                        )
                    ]
                )
                for d in (train, gold)
            },
            **V2,
        )
    path = db_export.export_dataset(engine, frozen_gold_sets=[gold_of(ids[2])], test_fraction=0.5)
    data = (path / "dataset.jsonl").read_text()
    assert not [c for c in (V1_SURFACE_CANARY, MODEL_ID_CANARY, LABEL_CANARY) if c in data]
    records, card = read(path)
    doc = doc_record(records, ids[0])
    by_seat = {a["seat"]: a for a in doc["annotations"]}
    (v1_row,) = by_seat["v1-teacher"]["entities"]
    assert "unresolved_text" not in v1_row and v1_row["unresolved_text_sha256"]
    assert v1_row["evidence_quote"] == "quoted"  # the document's own text
    (v1_parsed,) = by_seat["v1-teacher"]["data"]["annotation"]["entities"]
    assert v1_parsed["unresolved_text_sha256"] and v1_parsed["evidence_quote"] == "quoted"
    (v2_row,) = by_seat["v2-teacher"]["entities"]
    assert v2_row["unresolved_text"] == "quoted" and v2_row["evidence_quote"] == "quoted"
    (v2_parsed,) = by_seat["v2-teacher"]["data"]["annotation"]["entities"]
    assert v2_parsed["canonical_id_sha256"] and v2_parsed["label_en_sha256"]
    assert v2_parsed["unresolved_text"] == "quoted" and v2_parsed["direction"] == 1
    assert v2_row["canonical_id_sha256"] == v2_parsed["canonical_id_sha256"]
    assert card["distillation"]["model_text_withheld"]["entity_strings"] == 2
    # The consensus groups the withheld surface text by its fingerprint, never as text.
    record = next(r for r in records if r["id"] == str(ids[0]))
    withheld = [e for e in record["consensus"]["entities"] if "unresolved_text_sha256" in e]
    assert len(withheld) == 1 and withheld[0]["unresolved_text"] is None


def test_a_same_split_call_keeps_its_summary_and_labels(engine: Any) -> None:
    """Teacher data of a call that saw only documents of one final split is exported as is."""
    from mi.annotation.store import store_batch_annotations
    from tests.dataset.test_q11a_r1_export_db import V2, output, seat

    ids = seed(engine)
    with Session(engine) as session, session.begin():
        store_batch_annotations(
            session,
            docs=[session.get(Document, ids[0])],
            seat_config=seat("single", "m"),
            items_by_doc_id={
                str(ids[0]): output(
                    summary_en="Kept summary.",
                    entities=[_entity(unresolved_text="story", label_en="Company plc")],
                )
            },
            **V2,
        )
    records, card = read(export(engine))
    (single,) = [a for a in doc_record(records, ids[0])["annotations"] if a["seat"] == "single"]
    assert single["summary_en"] == "Kept summary." and "model_text_withheld" not in single
    assert single["data"]["raw_output"]["summary_en"] == "Kept summary."
    assert card["distillation"]["model_text_withheld"]["annotations"] == 0


def test_export_preserves_canonical_only_v2_entities_under_batch_redaction(engine: Any) -> None:
    from mi.annotation.store import store_batch_annotations
    from mi.db import export as db_export
    from tests.dataset.test_q11a_r1_export_db import V2, gold_of, output, seat

    ids = seed(engine)
    private_id = "MODEL_ID_FROM_GOLD_CANARY"
    shared_id = "UNKNOWN:shared"
    with Session(engine) as session, session.begin():
        train, gold = session.get(Document, ids[0]), session.get(Document, ids[2])
        store_batch_annotations(
            session,
            docs=[train],
            seat_config=seat("same-split", "m"),
            items_by_doc_id={
                str(train.id): output(entities=[_entity(canonical_id=shared_id, sentiment=0.6)]),
            },
            **V2,
        )
        store_batch_annotations(
            session,
            docs=[train, gold],
            seat_config=seat("mixed", "m"),
            items_by_doc_id={
                str(train.id): output(
                    entities=[
                        _entity(canonical_id=shared_id, sentiment=0.2),
                        _entity(canonical_id=private_id, sentiment=-0.8),
                    ]
                ),
                str(gold.id): output(),
            },
            **V2,
        )

    path = db_export.export_dataset(engine, frozen_gold_sets=[gold_of(ids[2])], test_fraction=0.5)
    assert private_id not in (path / "dataset.jsonl").read_text()
    records, _ = read(path)
    doc = doc_record(records, ids[0])
    by_seat = {a["seat"]: a for a in doc["annotations"]}
    (visible,) = by_seat["same-split"]["entities"]
    assert (visible["target_id"], visible["unresolved_text"], visible.get("canonical_id")) == (
        None,
        None,
        shared_id,
    )
    mixed = by_seat["mixed"]
    parsed = mixed["data"]["annotation"]["entities"]
    fingerprints = [e["canonical_id_sha256"] for e in parsed]
    assert len(set(fingerprints)) == 2
    for row, fingerprint in zip(mixed["entities"], fingerprints, strict=True):
        assert row["target_id"] is None and row["unresolved_text"] is None
        assert "canonical_id" not in row and row["canonical_id_sha256"] == fingerprint

    record = next(r for r in records if r["id"] == str(ids[0]))
    entities = record["consensus"]["entities"]
    visible = next(e for e in entities if e["canonical_id"] == shared_id)
    assert visible["seat_count"] == 2 and visible["sentiment"] == pytest.approx(0.4)
    (withheld,) = [e for e in entities if e.get("canonical_id_sha256") == fingerprints[1]]
    assert withheld["canonical_id"] is None and withheld["unresolved_text"] is None
    assert withheld["seat_count"] == 1 and withheld["sentiment"] == pytest.approx(-0.8)
