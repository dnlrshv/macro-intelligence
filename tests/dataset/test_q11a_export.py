"""Q11a (owner amendment B): the training export carries triage records, every seat's annotation
with its raw output and validation outcome, audit/overlap flags and join keys to reaction labels."""

from __future__ import annotations

import pytest
from sqlalchemy.orm import Session

from mi.annotation.prompts import ANNOTATION_PROMPT_V2, ANNOTATION_SCHEMA_VERSION_V2
from mi.annotation.selection import SelectionPolicy
from mi.annotation.store import SeatConfig, store_batch_annotations
from mi.annotation.triage import record_prefilter_skip, store_triage_results
from mi.db.models import Document
from tests.dataset.test_export_db import export, read, seed

pytestmark = pytest.mark.db

SEAT = SeatConfig(
    seat="teacher",
    provider="test",
    mode="api",
    requested_model="m",
    effort="high",
    cli_version="api",
)


def _triage(s: Session, docs: list[Document], worth: bool, seat: str) -> None:
    store_triage_results(
        s,
        docs=docs,
        llm_docs={},
        seat=seat,
        seat_revision=f"{seat}:r1:000000000000",
        provider="test",
        mode="api",
        model="cheap",
        policy=SelectionPolicy(),
        items={
            str(d.id): {
                "worth_annotating": worth,
                "doc_class": "news" if worth else "boilerplate",
                "reason": f"Decision for {d.id}.",
                "confidence": 0.8,
            }
            for d in docs
        },
    )


def test_export_carries_triage_flags_validation_raw_outputs_and_join_keys(engine):
    ids = seed(engine)
    with Session(engine) as s, s.begin():
        docs = [s.get(Document, i) for i in ids]
        _triage(s, [docs[0]], True, "haiku")  # single-document call: raw output exportable
        _triage(s, [docs[0], docs[5]], False, "luna")  # crosses the publisher split: withheld
        record_prefilter_skip(s, docs[1], reason="too_short", policy=SelectionPolicy())
        store_batch_annotations(
            s,
            docs=[docs[0]],
            seat_config=SEAT,
            prompt=ANNOTATION_PROMPT_V2,
            schema_version=ANNOTATION_SCHEMA_VERSION_V2,
            items_by_doc_id={
                str(ids[0]): {
                    "event_type": "earnings",
                    "is_new_information": True,
                    "surprise": 0,
                    "summary_en": "A summary.",
                    "entities": [
                        {
                            "kind": "ticker",
                            "unresolved_text": "Company",
                            "direction": 1,
                            "magnitude": 1,
                            "sentiment": 0.5,
                            "expected_horizon": "days",
                            "confidence": 0.6,
                            "evidence_quote": "not in the text at all",
                        },
                        {
                            "kind": "ticker",
                            "unresolved_text": "story",
                            "direction": 0,
                            "magnitude": 0,
                            "sentiment": 0,
                            "expected_horizon": "days",
                            "confidence": 0.6,
                            "evidence_quote": "quoted",
                        },
                    ],
                }
            },
            extra_data_by_doc_id={
                str(ids[0]): {"selection": {"audit": True, "overlap": True, "gold": False}}
            },
        )
    records, card = read(export(engine))
    doc0 = next(r["document"] for r in records if r["id"] == str(ids[0]))
    triage = doc0["triage"]
    assert len(triage) == 2
    single, shared = sorted(triage, key=lambda t: len(t.get("raw_output") or {}), reverse=True)
    assert single["raw_output"]["reason"] == f"Decision for {ids[0]}."
    assert single["join_keys"] == {"document_id": str(ids[0]), "content_version": 1}
    assert shared["raw_output_withheld"] == "producing_run_crosses_export_boundary"
    assert "raw_output" not in shared and shared["raw_output_sha256"]
    teacher = next(a for a in doc0["annotations"] if a["seat"] == "teacher")
    assert teacher["ok"] and teacher["data"]["selection"]["audit"] is True
    assert teacher["data"]["validation"]["dropped_entities"] == 1
    assert teacher["data"]["validation"]["dropped"][0]["entity"]["evidence_quote"] == (
        "not in the text at all"
    )
    assert teacher["data"]["raw_output"]["summary_en"] == "A summary."
    distillation = card["distillation"]
    assert distillation["triage_records"] >= 3
    assert distillation["triage_counts"]["prefilter:ok:worth=False"] == 1
    assert distillation["annotation_flags"]["audit"] == 1
    assert distillation["annotation_flags"]["dropped_entities"] == 1
    assert "calibrated" in distillation["confidence"]
