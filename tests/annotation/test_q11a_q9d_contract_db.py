"""Q11a x Q9d integration: a ``delivery: batch`` paid seat builds, validates and stores its
annotations under Q11a's annotation contract (database, fake HTTP only, no paid calls).

Q9d (provider Batch APIs) and Q11a (annotation quality) were developed in parallel. On the merge,
the batch path still built prompt v1 requests, rejected a whole request for one document's invalid
entity, discarded a whole annotation for one non-verbatim quote, kept no raw output of a rejected
reply, and would send a never-sent job prepared under prompt v1."""

from __future__ import annotations

import json
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

import mi.annotation.runner as runner
from mi.annotation.prompts import (
    ANNOTATION_CONTRACT_V1,
    ANNOTATION_PROMPT_V5,
    CURRENT_ANNOTATION_PROMPT_SHA,
    PER_RESULT_ERRORS,
)
from mi.annotation.runner import REASK_TASK
from mi.db.models import (
    Annotation,
    AnnotationEntity,
    Document,
    ExtractionRun,
    LLMBatchJob,
    LLMCall,
)
from mi.extraction.contracts import ANNOTATION_SCHEMA_V4
from mi.llm import batch_api
from mi.llm.prompt import document_blocks
from tests.annotation.test_api_seats import FILLER
from tests.annotation.test_batch_api import (
    Crash,
    FakeOpenAI,
    call_log_records_for,
    crash_before_send,
    guard_for,
    ids_in,
    job_row,
    ledger,
    make_docs,
    only_job,
    open_reservations,
    poll,
    requests_of,
    run_seat,
    runner_seat,
    submit,
    user_text,
)
from tests.annotation.test_batch_api import api_root as api_root  # (fixture)
from tests.annotation.test_q11a_selection_db import rows

pytestmark = pytest.mark.db

# A quote the documents lack, and one a quote repair returns (part of every runner_seat text).
MISSING_QUOTE = "A sentence the document lacks."
FIXED_QUOTE = "the company said in its quarterly filing"
LONG_SUMMARY = "Company update. More news. Third sentence."


@pytest.fixture
def engine(teacher_engine: Any) -> Any:
    return teacher_engine


def entity(quote: str, **overrides: Any) -> dict[str, Any]:
    return {
        "kind": "ticker",
        "unresolved_text": "Company",
        "signal_type": "actual",
        "measure": "company activity",
        "direction": 0,
        "magnitude": 1,
        "sentiment": 0.5,
        "expected_horizon": "days",
        "confidence": 0.7,
        "evidence_quote": quote,
        **overrides,
    }


def result(*entities: dict[str, Any]) -> dict[str, Any]:
    return {
        "event_type": "other",
        "is_new_information": True,
        "surprise": 0,
        "summary_en": "The company published an update.",
        "entities": list(entities),
    }


def reply(results: dict[str, dict[str, Any]]) -> Any:
    """A fake batch reply text: ``results`` per document id, the default result otherwise."""
    return lambda ids: json.dumps(
        {"results": [{"doc_id": i, "result": results.get(i, result())} for i in ids]}
    )


def ingest_overlong_batch_summary(
    engine: Any,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mixed: bool = False,
    **seat: Any,
) -> tuple[str, list[uuid.UUID], uuid.UUID, str]:
    _, name, ids = runner_seat(engine, data_root, monkeypatch, 5, **seat)
    fake = FakeOpenAI()
    assert run_seat(engine, name, fake).status == "submitted"
    primary = only_job(engine, name)
    (req,) = requests_of(engine, primary)
    results = {str(ids[0]): {**result(entity(FIXED_QUOTE)), "summary_en": LONG_SUMMARY}}
    if mixed:
        results[str(ids[1])] = result(entity(MISSING_QUOTE))
    fake.texts[req.custom_id] = reply(results)
    fake.status = "completed"
    sent_before = len(fake.calls)
    assert poll(engine, fake, guard_for(engine), primary).succeeded == 1
    assert all(method == "GET" for method, _ in fake.calls[sent_before:])
    return name, ids, primary, req.custom_id


def test_batch_summary_only_reask_resumes_once_alongside_quote_repair(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name, ids, primary, _ = ingest_overlong_batch_summary(
        engine, data_root, monkeypatch, mixed=True
    )
    summary_id, quote_id, *untouched = ids
    assert batch_api.pending_document_ids(engine, seat=name) == {summary_id, quote_id}
    stored = rows(engine, Annotation, Annotation.document_id.in_(ids))
    assert {a.document_id for a in stored} == set(untouched)

    fake = FakeOpenAI()

    def killed(*args: Any, **kwargs: Any) -> None:
        raise Crash("killed after reserving the repair")

    with monkeypatch.context() as patch:
        patch.setattr(batch_api, "_submit_job", killed)
        with pytest.raises(Crash):
            run_seat(engine, name, fake)
    (repair,) = set(jobs_of(engine, name)) - {primary}
    assert job_row(engine, repair).status == "prepared" and fake.calls == []
    assert run_seat(engine, name, fake).recovered == (f"{repair}:submitted",)
    assert run_seat(engine, name, fake).repairs == ()
    assert [path for method, path in fake.calls if method == "POST"] == ["/v1/files", "/v1/batches"]

    (line,) = fake.lines
    body = line["body"]
    repair_ids = list(map(str, (summary_id, quote_id)))
    assert ids_in(body) == repair_ids
    text = user_text(body)
    parsed = document_blocks(text, repair_ids, start=text.index("<<<BEGIN_DOCUMENT"))
    assert parsed is not None
    (summary_block, quote_block), _ = parsed
    summary_meta = json.loads(summary_block.splitlines()[1].removeprefix("meta: "))
    quote_meta = json.loads(quote_block.splitlines()[1].removeprefix("meta: "))
    assert summary_meta["summary"] == LONG_SUMMARY and "quote_fixes" not in summary_meta
    assert quote_meta["quote_fixes"][0]["failed_quote"] == MISSING_QUOTE
    assert "summary" not in quote_meta
    (reserve,) = open_reservations(ledger(engine, repair))
    assert reserve.delivery == "batch"
    assert [r["id"] for r in reserve.document_refs] == repair_ids

    (req,) = requests_of(engine, repair)
    repaired = "The company published an update."
    fake.texts[req.custom_id] = reply(
        {
            str(summary_id): {"summary_en": repaired},
            str(quote_id): {"quotes": [{"index": 0, "evidence_quote": FIXED_QUOTE}]},
        }
    )
    fake.status = "completed"
    assert poll(engine, fake, guard_for(engine), repair).succeeded == 1
    assert sum(r.entry == "settle" for r in ledger(engine, repair)) == 1
    assert batch_api.pending_document_ids(engine, seat=name) == set()
    poll(engine, fake, guard_for(engine), repair, all_reports=True)
    (summary,) = rows(engine, Annotation, Annotation.document_id == summary_id)
    assert summary.ok and summary.summary_en == repaired
    assert summary.data["raw_output"]["summary_en"] == LONG_SUMMARY
    validation = summary.data["validation"]
    assert validation["entities_kept"] == 1
    assert {"reason": "summary_truncated"} not in validation["notes"]
    assert validation["reask"]["summary_repair"]["call_ids"] == [str(req.call_id)]
    (quote,) = rows(engine, Annotation, Annotation.document_id == quote_id)
    assert quote.ok and quote.data["validation"]["reask"]["fixed"] == [0]


@pytest.mark.parametrize("repair_outcome", ["overlong", "malformed", "provider_error"])
def test_batch_unsuccessful_summary_reask_truncates_and_preserves_entities(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, repair_outcome: str
) -> None:
    name, ids, primary, custom_id = ingest_overlong_batch_summary(engine, data_root, monkeypatch)
    fake = FakeOpenAI()
    assert run_seat(engine, name, fake).repairs == (f"{primary}:{custom_id}:dispatched",)
    (repair,) = set(jobs_of(engine, name)) - {primary}
    (req,) = requests_of(engine, repair)
    assert req.document_ids == [ids[0]]
    if repair_outcome == "provider_error":
        fake.outcomes[req.custom_id] = "error"
    else:
        summary = LONG_SUMMARY if repair_outcome == "overlong" else 42
        fake.texts[req.custom_id] = reply({str(ids[0]): {"summary_en": summary}})
    fake.status = "completed"
    done = poll(engine, fake, guard_for(engine), repair)
    assert (done.succeeded, done.errored) == (
        (0, 1) if repair_outcome == "provider_error" else (1, 0)
    )
    assert run_seat(engine, name, fake).repairs == ()
    assert fake.calls.count(("POST", "/v1/batches")) == 1
    assert_truncated_summary(engine, ids[0])


def assert_truncated_summary(engine: Any, doc_id: uuid.UUID) -> dict[str, Any]:
    (ann,) = rows(engine, Annotation, Annotation.document_id == doc_id)
    assert ann.ok and ann.summary_en == "Company update. More news."
    assert ann.data["raw_output"]["summary_en"] == LONG_SUMMARY
    validation = ann.data["validation"]
    assert validation["entities_kept"] == 1
    assert {"reason": "summary_truncated"} in validation["notes"]
    return validation["reask"]["summary_repair"]


def test_batch_overlong_summary_preserves_entities_when_summary_repair_unavailable(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name, ids, primary, custom_id = ingest_overlong_batch_summary(
        engine, data_root, monkeypatch, weekly_cap=5
    )
    fake = FakeOpenAI()
    report = run_seat(engine, name, fake)
    assert report.repairs == (f"{primary}:{custom_id}:waiting:weekly_cap_exhausted",)
    assert batch_api.pending_document_ids(engine, seat=name) == {ids[0]}
    monkeypatch.setattr(batch_api, "REPAIR_WAIT", timedelta(0))
    batch_api.poll_batches(engine, seat=name, guard=guard_for(engine))
    assert fake.calls == [] and jobs_of(engine, name) == [primary]
    assert batch_api.pending_document_ids(engine, seat=name) == set()
    summary_repair = assert_truncated_summary(engine, ids[0])
    assert summary_repair["call_ids"] == []
    assert "weekly_cap_exhausted" in summary_repair["error"]


def jobs_of(engine: Any, seat: str) -> list[uuid.UUID]:
    with Session(engine) as session:
        return list(
            session.scalars(
                select(LLMBatchJob.id)
                .where(LLMBatchJob.seat == seat)
                .order_by(LLMBatchJob.created_at, LLMBatchJob.id)
            )
        )


def by_doc(engine: Any, docs: list[Document]) -> dict[str, Annotation]:
    found = rows(engine, Annotation, Annotation.document_id.in_([d.id for d in docs]))
    assert len(found) == len(docs), found
    return {str(a.document_id): a for a in found}


# --- the annotation contract: prompt v2, per-document validation at ingest --------------------


def test_a_batch_job_is_built_and_stored_under_the_current_annotation_contract(
    engine: Any, api_root: Path
) -> None:
    """The merge kept Q9d's prompt v1 requests: a batch seat (the bulk seat ships as one) would
    have kept annotating without the v2 entity cap, quote limit and per-entity validation."""
    fake, guard = FakeOpenAI(), guard_for(engine)
    docs = make_docs(engine, 5)
    report = submit(engine, "openai", fake, docs, guard)
    job = job_row(engine, report.job_id)
    meta = batch_api._job_meta(job)
    assert (job.prompt_sha, job.schema_version) == (CURRENT_ANNOTATION_PROMPT_SHA, "v4")
    assert (meta["template_sha"], meta["schema_version"]) == (CURRENT_ANNOTATION_PROMPT_SHA, "v4")
    assert meta["item_schema"]["$id"] == ANNOTATION_SCHEMA_V4["$id"]
    assert meta["tolerated_errors"] == PER_RESULT_ERRORS
    (line,) = fake.lines
    assert "at most 12 material entries, most material first" in json.dumps(line["body"])
    assert ANNOTATION_PROMPT_V5.strip().splitlines()[-1].strip() in json.dumps(line["body"])

    fake.status = "completed"
    assert poll(engine, fake, guard, report.job_id).succeeded == 1
    stored = by_doc(engine, docs)
    assert all(a.ok and a.template_sha == CURRENT_ANNOTATION_PROMPT_SHA for a in stored.values())
    assert all(a.schema_version == "v4" for a in stored.values())
    assert all(a.data["validation"]["status"] == "ok" for a in stored.values())


def test_one_invalid_entity_of_a_batch_reply_drops_that_entity_not_the_request(
    engine: Any, api_root: Path
) -> None:
    """Q11a moved validation per document at the provider boundary (one invalid entity, say
    ``confidence: 1.5``, never costs the batch); batch ingest still rejected the whole request
    of up to fifteen paid documents."""
    fake, guard = FakeOpenAI(), guard_for(engine)
    docs = make_docs(engine, 5)
    report = submit(engine, "openai", fake, docs, guard)
    (req,) = requests_of(engine, report.job_id)
    first = str(docs[0].id)
    good = entity("Company update 0.")
    fake.texts[req.custom_id] = reply(
        {first: result(good, entity("Company update 0.", confidence=1.5))}
    )
    fake.status = "completed"
    done = poll(engine, fake, guard, report.job_id)
    assert (done.succeeded, done.invalid) == (1, 0)
    stored = by_doc(engine, docs)
    assert all(a.ok for a in stored.values()), {k: a.error for k, a in stored.items()}
    validation = stored[first].data["validation"]
    assert (validation["entities_kept"], validation["dropped_entities"]) == (1, 1)
    assert validation["dropped"][0]["reason"] == "invalid_entity"
    assert stored[first].data["raw_output"]["entities"][1]["confidence"] == 1.5
    (record,) = call_log_records_for(report.job_id)
    assert record["status"] == "OK" and record["tolerated_validation_errors"] is True
    assert record["validation_errors"] and all(
        e.startswith("results/") for e in record["validation_errors"]
    )


def test_failing_quote_and_target_name_are_repaired_by_one_same_seat_batch_request(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Binding spec (second review addendum): on an exact-quote failure, first re-ask the same
    seat once for the failing entity (bounded, counted in the ledger) before dropping it. Batch
    ingest dropped the entity at once and recorded the re-ask as not made. Polling now only
    records the repair and holds the document (light work, nothing bought); the next runner
    pass sends one linked request of the same seat as its own batch job, exactly once; its
    reply stores the document with the repaired quote, the raw output staying the model's own,
    and the primary call's membership and both calls' provenance stay with the attempt."""
    _account, name, ids = runner_seat(engine, data_root, monkeypatch, 5)
    fake = FakeOpenAI()
    assert run_seat(engine, name, fake).status == "submitted"
    primary = only_job(engine, name)
    (req,) = requests_of(engine, primary)
    first = str(ids[0])
    fake.texts[req.custom_id] = reply(
        {i: result(entity(FILLER)) for i in map(str, ids)}
        | {
            first: result(
                entity(FILLER),
                entity(
                    MISSING_QUOTE, measure="disclosure", unresolved_text="Company update announced"
                ),
            )
        }
    )
    fake.status = "completed"
    sent_before = len(fake.calls)
    assert poll(engine, fake, guard_for(engine), primary).succeeded == 1
    assert not [c for c in fake.calls[sent_before:] if c[0] == "POST"]  # polling buys nothing
    stored = {
        str(a.document_id): a for a in rows(engine, Annotation, Annotation.document_id.in_(ids))
    }
    assert set(stored) == {str(i) for i in ids[1:]} and all(a.ok for a in stored.values())
    with Session(engine) as session:
        run = session.get(ExtractionRun, stored[str(ids[1])].extraction_run_id)
        assert run is not None and set(run.document_ids) == set(ids)  # the whole call
    assert batch_api.pending_document_ids(engine, seat=name) == {ids[0]}

    repair_fake = FakeOpenAI()
    report = run_seat(engine, name, repair_fake)
    assert report.repairs == (f"{primary}:{req.custom_id}:dispatched",), report
    (repair,) = [j for j in jobs_of(engine, name) if j != primary]
    job = job_row(engine, repair)
    assert (job.task, job.status, job.model) == (REASK_TASK, "submitted", "gpt-6.1-terra")
    (line,) = repair_fake.lines
    assert ids_in(line["body"]) == [first]
    assert "quote_fixes" in json.dumps(line["body"]) and MISSING_QUOTE in json.dumps(line["body"])
    (reserve,) = [r for r in ledger(engine, repair) if r.entry == "reserve"]
    assert reserve.delivery == "batch" and [r["id"] for r in reserve.document_refs] == [first]
    # A retry or a recovery cannot buy the repair twice.
    again = run_seat(engine, name, repair_fake)
    assert again.repairs == () and again.recovered == ()
    assert repair_fake.calls.count(("POST", "/v1/batches")) == 1

    (repair_req,) = requests_of(engine, repair)
    repair_fake.texts[repair_req.custom_id] = lambda ids_: json.dumps(
        {
            "results": [
                {
                    "doc_id": i,
                    "result": {
                        "quotes": [
                            {
                                "index": 1,
                                "evidence_quote": FIXED_QUOTE,
                                "unresolved_text": "Company",
                            }
                        ]
                    },
                }
                for i in ids_
            ]
        }
    )
    repair_fake.status = "completed"
    assert poll(engine, repair_fake, guard_for(engine), repair).succeeded == 1
    (ann,) = rows(engine, Annotation, Annotation.document_id == ids[0])
    assert ann.ok, ann.error
    validation = ann.data["validation"]
    assert (validation["entities_kept"], validation["dropped_entities"]) == (2, 0)
    reask = validation["reask"]
    assert (reask["status"], reask["asked"], reask["fixed"]) == ("ok", [1], [1])
    assert reask["fixed_quotes"] == reask["fixed_surfaces"] == [1]
    assert reask["call_ids"] == [str(repair_req.call_id)]
    assert ann.data["raw_output"]["entities"][1]["evidence_quote"] == MISSING_QUOTE
    assert ann.data["provenance"]["call_ids"] == [str(req.call_id)]
    assert ann.data["selection"]["basis"] == "triage_positive"
    with Session(engine) as session:
        quotes = [
            e.evidence_quote
            for e in session.scalars(
                select(AnnotationEntity)
                .where(AnnotationEntity.annotation_id == ann.id)
                .order_by(AnnotationEntity.ordinal)
            )
        ]
        run = session.get(ExtractionRun, ann.extraction_run_id)
        assert run is not None and set(run.document_ids) == set(ids)
        call = session.get(LLMCall, repair_req.call_id)
        assert call is not None
        assert (call.task, call.delivery, call.status) == (REASK_TASK, "batch", "OK")
        assert [r["id"] for r in call.document_refs] == [first]
    assert quotes == [FILLER, FIXED_QUOTE]
    (record,) = call_log_records_for(repair)
    assert record["caller"]["reask_of"] == [str(req.call_id)]
    assert batch_api.pending_document_ids(engine, seat=name) == set()
    poll(engine, repair_fake, guard_for(engine), repair, all_reports=True)  # nothing twice
    assert len(rows(engine, Annotation, Annotation.document_id == ids[0])) == 1


def test_a_rejected_batch_reply_keeps_each_documents_item_as_raw_output(
    engine: Any, api_root: Path
) -> None:
    """Teacher data (owner amendment B): the raw output of discarded annotations. A reply that
    fails the batch schema outright (a document's result missing) keeps the items it has."""
    fake, guard = FakeOpenAI(), guard_for(engine)
    docs = make_docs(engine, 5)
    report = submit(engine, "openai", fake, docs, guard)
    (req,) = requests_of(engine, report.job_id)
    fake.texts[req.custom_id] = lambda ids: json.dumps(
        {"results": [{"doc_id": i, "result": result()} for i in ids[:-1]]}
    )
    fake.status = "completed"
    assert poll(engine, fake, guard, report.job_id).invalid == 1
    stored = by_doc(engine, docs)
    assert not any(a.ok for a in stored.values())
    *answered, missing = [str(i) for i in req.document_ids]
    assert all(stored[i].data["raw_output"] == result() for i in answered)
    assert stored[missing].data["raw_output"] is None


def test_a_never_sent_job_prepared_under_another_contract_is_released(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job prepared before the upgrade (prompt v1) and never sent must not buy new v1
    annotations: its documents return to selection and go out under the current prompt."""
    _account, name, ids = runner_seat(engine, data_root, monkeypatch, 5)
    fake = FakeOpenAI()
    with monkeypatch.context() as patch:
        patch.setattr(runner, "CURRENT_ANNOTATION_CONTRACT", ANNOTATION_CONTRACT_V1)
        old = crash_before_send(engine, name, fake, monkeypatch)
    assert job_row(engine, old).prompt_sha == ANNOTATION_CONTRACT_V1.template_sha

    report = run_seat(engine, name, fake)
    assert report.recovered == (f"{old}:released:annotation_contract_changed",)
    assert job_row(engine, old).status == "failed"
    (job_id,) = [j for j in jobs_of(engine, name) if j != old]
    assert job_row(engine, job_id).prompt_sha == CURRENT_ANNOTATION_PROMPT_SHA
    assert {d for r in requests_of(engine, job_id) for d in r.document_ids} == set(ids)
    assert len(fake.created) == 1
