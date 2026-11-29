"""Q11a Round 1 fixes to the Q5 training export (database): held-out content never leaks through
model text, raw eligibility uses the final split and the true call membership, and the
complete same-split teacher data is carried (textless triage records, v1 raw outputs,
truthful raw coverage, computed cross-family overlap)."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy.orm import Session

from mi.annotation.prompts import ANNOTATION_PROMPT_V2, ANNOTATION_SCHEMA_VERSION_V2
from mi.annotation.store import SeatConfig, store_batch_annotations
from mi.db.models import Document
from tests.dataset.test_export_db import export, read, seed

pytestmark = pytest.mark.db

V2 = {"prompt": ANNOTATION_PROMPT_V2, "schema_version": ANNOTATION_SCHEMA_VERSION_V2}


def seat(name: str, model: str, provider: str = "test") -> SeatConfig:
    return SeatConfig(
        seat=name,
        provider=provider,
        mode="api",
        requested_model=model,
        effort="high",
        cli_version="api",
    )


def output(**extra: Any) -> dict[str, Any]:
    return {
        "event_type": "other",
        "is_new_information": False,
        "surprise": 0,
        "summary_en": "Summary.",
        "entities": [],
        **extra,
    }


def doc_record(records: list[dict], doc_id: Any) -> dict:
    for record in records:
        for doc in (record["document"], *record["sightings"]):
            if doc["id"] == str(doc_id):
                return {**doc, "split": record["split"]}
    raise AssertionError(f"{doc_id} not exported")


def test_overlap_coverage_is_computed_from_stored_annotations(engine: Any) -> None:
    """Round 1 P1 #5: overlap=true was stored as sample membership even with no annotation from
    another family; the export now reports the families actually present."""
    ids = seed(engine)
    with Session(engine) as s, s.begin():
        doc0, doc1 = s.get(Document, ids[0]), s.get(Document, ids[1])
        sampled = {"selection": {"overlap_sample": True}}
        for member, model in (("sonnet", "claude-sonnet-5-5"), ("terra", "gpt-6.1-terra")):
            store_batch_annotations(
                s,
                docs=[doc0],
                seat_config=seat(member, model),
                items_by_doc_id={str(doc0.id): output()},
                extra_data_by_doc_id={str(doc0.id): sampled},
                **V2,
            )
        doc1.content_version = 2  # seed()'s annotations of doc1 are no longer current
        s.flush()
        store_batch_annotations(
            s,
            docs=[doc1],
            seat_config=seat("sonnet", "claude-sonnet-5-5"),
            items_by_doc_id={str(doc1.id): output()},
            extra_data_by_doc_id={str(doc1.id): sampled},
            **V2,
        )
    records, card = read(export(engine))
    paired = doc_record(records, ids[0])["overlap"]
    assert paired["cross_family"] and {"anthropic", "openai"} <= set(paired["families"])
    lonely = doc_record(records, ids[1])["overlap"]
    assert lonely == {"families": ["anthropic"], "cross_family": False, "sampled": True}
    overlap = card["distillation"]["overlap"]
    assert overlap["sampled_documents"] == 2 and overlap["sampled_without_second_family"] == 1
    assert card["distillation"]["annotation_flags"]["overlap_sample"] == 3


# --- Round 1 P1 #1: held-out content never leaks through model text -----------------------------

ANNOTATION_CANARY = "GOLD_VALIDATION_DIAGNOSTIC_CANARY"
TRIAGE_CANARY = "GOLD_PARSED_TRIAGE_REASON_CANARY"
LABEL_CANARY = "GOLD_LABEL_EN_CANARY"


def _triage(s: Session, docs: list[Document], reason: str, **kwargs: Any) -> None:
    from mi.annotation.selection import SelectionPolicy
    from mi.annotation.triage import store_triage_results

    store_triage_results(
        s,
        docs=docs,
        llm_docs={},
        seat="haiku",
        seat_revision="haiku:r1:000000000000",
        provider="test",
        mode="api",
        model="cheap",
        policy=SelectionPolicy(),
        items={
            str(docs[0].id): {
                "worth_annotating": True,
                "doc_class": "news",
                "reason": reason,
                "confidence": 0.9,
            }
        },
        **kwargs,
    )


def gold_of(doc_id: Any) -> Any:
    from mi.eval.schema import EvalDocument, EvalSet

    return EvalSet(
        frozen=True,
        gold_version="probe",
        documents=[EvalDocument(id=str(doc_id), publisher="a", published_at="2026-01-03")],
    )


def test_no_gold_canary_in_validation_records_triage_reasons_or_labels(engine: Any) -> None:
    """Review probe: a mixed gold batch leaked through data.validation.error and the parsed
    triage reason, although the raw outputs were fingerprinted."""
    from mi.db import export as db_export

    ids = seed(engine)
    with Session(engine) as s, s.begin():
        train, gold = s.get(Document, ids[0]), s.get(Document, ids[2])
        store_batch_annotations(
            s,
            docs=[train, gold],
            seat_config=seat("teacher", "m"),
            items_by_doc_id={
                str(train.id): output(event_type=ANNOTATION_CANARY),
                str(gold.id): output(
                    entities=[
                        {
                            "kind": "ticker",
                            "canonical_id": "X:1",
                            "label_en": LABEL_CANARY,
                            "direction": 1,
                            "magnitude": 1,
                            "sentiment": 0.5,
                            "expected_horizon": "days",
                            "confidence": 0.6,
                            "evidence_quote": "quoted",
                        }
                    ]
                ),
            },
            **V2,
        )
        entity = {
            "kind": "ticker",
            "canonical_id": "X:1",
            "direction": 1,
            "magnitude": 1,
            "sentiment": 0.5,
            "expected_horizon": "days",
            "confidence": 0.6,
            "evidence_quote": train.clean_text.split()[0],
        }
        store_batch_annotations(
            s,
            docs=[train, gold],
            seat_config=seat("partial", "m"),
            items_by_doc_id={
                str(train.id): output(
                    entities=[entity, {**entity, "direction": ANNOTATION_CANARY}]
                ),
                str(gold.id): output(),
            },
            **V2,
        )
        _triage(s, [train, gold], TRIAGE_CANARY)
    path = db_export.export_dataset(engine, frozen_gold_sets=[gold_of(ids[2])], test_fraction=0.5)
    data = (path / "dataset.jsonl").read_text()
    assert not [c for c in (ANNOTATION_CANARY, TRIAGE_CANARY) if c in data]
    records = [__import__("json").loads(line) for line in data.splitlines()]
    doc0 = doc_record(records, ids[0])
    (decision,) = doc0["triage"]
    assert decision["reason_sha256"] and "reason" not in decision
    assert decision["worth_annotating"] is True and decision["doc_class"] == "news"
    assert all(a["seat"] != "teacher" for a in doc0["annotations"])
    (partial,) = [a for a in doc0["annotations"] if a["seat"] == "partial"]
    validation = partial["data"]["validation"]
    assert validation["status"] == "ok"
    (drop,) = validation["dropped"]
    assert drop["index"] == 1 and drop["withheld_sha256"]
    assert "detail" not in drop and "entity" not in drop


def test_a_mixed_call_label_en_is_fingerprinted(engine: Any) -> None:
    from mi.db import export as db_export

    ids = seed(engine)
    entity = {
        "kind": "ticker",
        "canonical_id": "X:1",
        "unresolved_text": "quoted",
        "label_en": LABEL_CANARY,
        "direction": 1,
        "magnitude": 1,
        "sentiment": 0.5,
        "expected_horizon": "days",
        "confidence": 0.6,
        "evidence_quote": "quoted",
    }
    with Session(engine) as s, s.begin():
        train, gold = s.get(Document, ids[0]), s.get(Document, ids[2])
        store_batch_annotations(
            s,
            docs=[train, gold],
            seat_config=seat("teacher", "m"),
            items_by_doc_id={str(d.id): output(entities=[entity]) for d in (train, gold)},
            **V2,
        )
    path = db_export.export_dataset(engine, frozen_gold_sets=[gold_of(ids[2])], test_fraction=0.5)
    data = (path / "dataset.jsonl").read_text()
    assert LABEL_CANARY not in data


def test_raw_eligibility_uses_the_final_outcome_purged_split(engine: Any) -> None:
    """Review probe: raw eligibility used the preliminary split, so a train record carried a
    canary from a batchmate whose story the outcome purge then excluded."""
    import json

    from tests.dataset.test_export_db import label

    ids = seed(engine)
    with Session(engine) as s, s.begin():
        docs = [s.get(Document, i) for i in ids[:2]]
        label(s, ids[1], horizon=10)  # purges the second story only
        store_batch_annotations(
            s,
            docs=docs,
            seat_config=seat("teacher", "m"),
            items_by_doc_id={
                str(ids[0]): output(foreign_content="PURGED_OUTCOME_CANARY"),
            },
            **V2,
        )
    records, _ = read(export(engine))
    doc0, doc1 = doc_record(records, ids[0]), doc_record(records, ids[1])
    assert (doc0["split"], doc1["split"]) == ("train", "excluded")
    assert "PURGED_OUTCOME_CANARY" not in json.dumps(doc0)


def test_raw_eligibility_reads_the_paid_calls_whole_membership(engine: Any) -> None:
    """Review: an older recovery recorded only the recovered subset as run.document_ids; the
    call log's document references of the run's call ids still count as the call membership."""
    import uuid

    from mi.db import export as db_export
    from mi.db.models import LLMCall

    ids = seed(engine)
    call_id = uuid.uuid4()
    with Session(engine) as s, s.begin():
        s.add(
            LLMCall(
                id=call_id,
                request_id="r",
                attempt=1,
                task="annotation",
                seat="teacher",
                provider="test",
                mode="api",
                delivery="sync",
                requested_model="m",
                reasoning_settings={},
                document_refs=[{"id": str(ids[0])}, {"id": str(ids[2])}],
                status="OK",
            )
        )
        s.flush()
        store_batch_annotations(  # recovered alone: run.document_ids == [ids[0]]
            s,
            docs=[s.get(Document, ids[0])],
            seat_config=seat("teacher", "m"),
            items_by_doc_id={str(ids[0]): output(foreign_content="SUBSET_MEMBERSHIP_CANARY")},
            provenance={"call_ids": [str(call_id)]},
            **V2,
        )
    path = db_export.export_dataset(engine, frozen_gold_sets=[gold_of(ids[2])], test_fraction=0.5)
    assert "SUBSET_MEMBERSHIP_CANARY" not in (path / "dataset.jsonl").read_text()


# --- Round 1 P1 #2: the complete same-split teacher data is carried ---------------------------


def test_textless_documents_keep_their_pre_filter_triage_records(engine: Any) -> None:
    """Review: empty-text documents were removed before their triage decisions could be
    attached, so the pre-filter's labelled negatives never reached the export."""
    from datetime import UTC, datetime

    from mi.annotation.selection import SelectionPolicy
    from mi.annotation.triage import record_prefilter_skip

    ids = seed(engine)
    at = datetime(2026, 1, 1, 9, tzinfo=UTC)  # publisher "a", before the cutoff: train
    with Session(engine) as s, s.begin():
        source_id = s.get(Document, ids[0]).source_id
        empty = Document(
            source_id=source_id,
            clean_text=None,
            title="Headline only",
            published_at=at,
            published_at_confidence="high",
            published_at_tz="UTC",
            first_seen_at=at,
            ingested_at=at,
            available_at=at,
            created_at=at,
            updated_at=at,
            story_cluster_id="story-textless",
        )
        s.add(empty)
        s.flush()
        record_prefilter_skip(s, empty, reason="empty_text", policy=SelectionPolicy())
        untriaged = Document(source_id=source_id, clean_text="", content_version=1)
        s.add(untriaged)
        empty_id = empty.id
    records, card = read(export(engine))
    doc = doc_record(records, empty_id)
    (skip,) = doc["triage"]
    assert skip["stage"] == "prefilter" and skip["worth_annotating"] is False
    assert skip["reason"].startswith("empty_text")
    assert doc["split"] == "train"  # the partition its text neighbours set for it
    assert card["textless_documents_with_triage"] == 1
    assert card["missing_text_excluded"] == 1  # textless and never triaged: still left out


def test_v1_raw_outputs_of_same_split_calls_are_exported(engine: Any) -> None:
    """Review: successful v1 raw payloads stayed in extraction_runs.raw_json, fingerprinted
    even for eligible single-document calls."""
    ids = seed(engine)
    v1_output = {
        "event_type": "earnings",
        "is_new_information": True,
        "surprise": 1,
        "summary_en": "V1 teacher output.",
        "entities": [],
    }
    with Session(engine) as s, s.begin():
        store_batch_annotations(
            s,
            docs=[s.get(Document, ids[0])],
            seat_config=seat("v1-teacher", "m"),
            items_by_doc_id={str(ids[0]): v1_output},
        )
    records, card = read(export(engine))
    (ann,) = [a for a in doc_record(records, ids[0])["annotations"] if a["seat"] == "v1-teacher"]
    assert ann["ok"] and ann["data"]["raw_output"] == v1_output
    assert ann["data"]["raw_output_source"] == "run.raw_json"
    assert ann["run"]["raw_json_sha256"] and "raw_json" not in ann["run"]
    assert card["distillation"]["raw_outputs"]["included"] >= 1


def test_a_provider_failure_without_a_reply_is_unavailable_not_included(engine: Any) -> None:
    ids = seed(engine)
    with Session(engine) as s, s.begin():
        store_batch_annotations(
            s,
            docs=[s.get(Document, ids[0])],
            seat_config=seat("failed", "m"),
            errors_by_doc_id={str(ids[0]): "timeout before any reply"},
            **V2,
        )
    records, card = read(export(engine))
    (failed,) = [a for a in doc_record(records, ids[0])["annotations"] if a["seat"] == "failed"]
    assert failed["data"]["raw_output"] is None
    raw = card["distillation"]["raw_outputs"]
    assert raw["included"] == 0 and raw["unavailable_by_reason"]["no_reply"] == 1
