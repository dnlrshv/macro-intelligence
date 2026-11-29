"""Q11a x Q9d integration: a ``delivery: batch`` paid seat selects documents by Q11a's paid teacher
rule, sends an owed cross-family tail and stores each attempt's selection snapshot (database,
fake HTTP only, no paid calls).

On the merge, the batch path selected by the seat's source selector alone (no triage gate, no
zero-information exclusion, no audit sample, no pair completions or overlap candidates), a
recovered never-sent job was sent without that rule, and batch attempts stored no
``data.selection`` (the Q5 export's audit, overlap and gold flags)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from mi.annotation.panel import write_panel_config
from mi.annotation.prompts import ANNOTATION_PROMPT_V2
from mi.annotation.selection import SelectionPolicy
from mi.annotation.store import SeatConfig as StorageSeat
from mi.annotation.store import ingest_annotation_attempt
from mi.annotation.triage import store_triage_results
from mi.db.models import Annotation, Document
from mi.llm import batch_api
from tests.annotation.test_api_seats import api_env, api_seat, only_sources
from tests.annotation.test_batch_api import (
    FakeOpenAI,
    crash_before_send,
    ids_in,
    job_row,
    only_job,
    requests_of,
    run_seat,
    runner_seat,
)
from tests.annotation.test_q11a_q9d_contract_db import jobs_of, result
from tests.annotation.test_q11a_selection_db import NEWS, make_source, rows
from tests.annotation.test_q11a_selection_db import make_docs as make_text_docs

pytestmark = pytest.mark.db


@pytest.fixture
def engine(teacher_engine: Any) -> Any:
    return teacher_engine


# --- the paid teacher selection rule and its provenance ------------------------------------------


def decide(
    engine: Any, ids: list[uuid.UUID], *, worth: bool, gate: str = "triage-gpt-6-luna"
) -> None:
    """LLM triage decisions for ``ids`` (no model call)."""
    with Session(engine) as session, session.begin():
        store_triage_results(
            session,
            docs=[session.get(Document, i) for i in ids],
            llm_docs={},
            seat=gate,
            seat_revision=f"{gate}:api:000000000000",
            provider="openai",
            mode="api",
            model="gpt-6-luna",
            policy=SelectionPolicy(),
            items={
                str(i): {
                    "worth_annotating": worth,
                    "doc_class": "news" if worth else "boilerplate",
                    "reason": "Fixture decision.",
                    "confidence": 0.9,
                }
                for i in ids
            },
        )


def batch_seat_env(
    engine: Any,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    selection: dict[str, Any] | None = None,
    **seat: Any,
) -> tuple[str, Any]:
    """An OpenAI ``delivery: batch`` seat (owner-triggered) on this test's own source."""
    api_env(data_root, account="openai", models=("gpt-6.1-terra",))
    source = make_source(engine)
    only_sources(monkeypatch, source)
    name = f"api-{uuid.uuid4().hex[:10]}"
    config: dict[str, Any] = {
        "seats": {name: api_seat("openai", model="gpt-6.1-terra", delivery="batch", **seat)}
    }
    if selection is not None:
        config["selection"] = selection
    write_panel_config(config)
    return name, source


def submitted_ids(engine: Any, job_id: uuid.UUID) -> set[uuid.UUID]:
    return {d for r in requests_of(engine, job_id) for d in r.document_ids}


def test_a_paid_batch_seat_submits_only_the_paid_teacher_selection(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Owner amendment A: a paid seat that requires triage takes only positive decisions (and
    the audit sample of negatives), and no paid seat ever sends a zero-information document.
    The batch path selected by the source selector alone."""
    name, source = batch_seat_env(
        engine, data_root, monkeypatch, triage="required", selection={"audit_fraction": 0.0}
    )
    positive = make_text_docs(engine, source, [f"{NEWS} Positive {i}." for i in range(5)])
    untriaged = make_text_docs(engine, source, [f"{NEWS} Untriaged {i}." for i in range(3)])
    negative = make_text_docs(engine, source, [f"{NEWS} Negative {i}." for i in range(3)])
    tiny = make_text_docs(engine, source, [f"Headline only {i}." for i in range(3)])
    decide(engine, positive + tiny, worth=True)
    decide(engine, negative, worth=False)
    fake = FakeOpenAI()
    report = run_seat(engine, name, fake)
    assert report.status == "submitted", report
    assert submitted_ids(engine, only_job(engine, name)) == set(positive)
    sent = {uuid.UUID(i) for line in fake.lines for i in ids_in(line["body"])}
    assert sent == set(positive) and not sent & set(untriaged + negative + tiny)


def test_batch_attempts_store_the_selection_snapshot_with_the_audit_flag(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Q5 export reads audit, overlap and gold flags from each attempt's ``data.selection``;
    a batch seat's attempts had none, so its audit-sample annotations (the triage training
    negatives) were indistinguishable from ordinary ones."""
    name, source = batch_seat_env(
        engine, data_root, monkeypatch, triage="required", selection={"audit_fraction": 1.0}
    )
    positive = make_text_docs(engine, source, [f"{NEWS} Positive {i}." for i in range(4)])
    negative = make_text_docs(engine, source, [f"{NEWS} Negative {i}." for i in range(1)])
    decide(engine, positive, worth=True)
    decide(engine, negative, worth=False)
    fake = FakeOpenAI()
    assert run_seat(engine, name, fake).status == "submitted"
    job_id = only_job(engine, name)
    fake.status = "completed"
    second = run_seat(engine, name, fake)
    assert second.polled == (f"{job_id}:ingested",)
    stored = rows(engine, Annotation, Annotation.seat_revision.like(f"{name}:%"))
    assert {a.document_id for a in stored} == set(positive + negative) and all(a.ok for a in stored)
    for ann in stored:
        selection = ann.data["selection"]
        audit = ann.document_id in negative
        assert selection["audit"] is audit
        assert selection["basis"] == ("audit_sample" if audit else "triage_positive")
        assert selection["triage"]["worth_annotating"] is (not audit)
        assert selection["triage_required"] is True and selection["via"] == "sources"


def test_a_never_sent_batch_job_is_released_once_its_documents_need_triage(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job prepared with triage off and never sent: the owner then required triage. Sending
    it needs the seat's current policy (Q9d), which includes the paid teacher rule (Q11a)."""
    _account, name, ids = runner_seat(engine, data_root, monkeypatch, 5)
    fake = FakeOpenAI()
    job_id = crash_before_send(engine, name, fake, monkeypatch)
    write_panel_config(
        {
            "selection": {"triage_gate": "new-gate"},
            "seats": {
                name: api_seat("openai", model="gpt-6.1-terra", delivery="batch", triage="required")
            },
        }
    )
    report = run_seat(engine, name, fake)
    assert report.recovered == (f"{job_id}:released:documents_no_longer_eligible",)
    assert fake.calls == [] and job_row(engine, job_id).status == "failed"
    assert report.reason == "fewer_than_five_missing_documents"
    decide(engine, ids, worth=True, gate="new-gate")  # once triaged, they go out again
    assert run_seat(engine, name, fake).status == "submitted"
    (new,) = [j for j in jobs_of(engine, name) if j != job_id]
    assert submitted_ids(engine, new) == set(ids)


def annotate_by_another_family(engine: Any, ids: list[uuid.UUID]) -> None:
    """Successful current-revision annotations of ``ids`` by an Anthropic seat (no model call):
    sampled documents an OpenAI seat then owes a cross-family pair completion."""
    sonnet = StorageSeat(
        seat="sonnet",
        provider="anthropic",
        mode="api",
        requested_model="claude-sonnet-5-5",
        effort="high",
        cli_version="api",
    )
    with Session(engine) as session, session.begin():
        for doc_id in ids:
            stored = ingest_annotation_attempt(
                session,
                doc=session.get(Document, doc_id),
                seat_config=sonnet,
                raw_payload=result(),
                prompt=ANNOTATION_PROMPT_V2,
                schema_version="v2",
            )
            assert stored.ok


def test_an_overlap_batch_seat_sends_its_owed_cross_family_tail(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q11a Round 2: an overlap seat's backlog may never reach five, so a tail owing
    cross-family coverage goes at once. Two sampled documents another family annotated are an
    OpenAI batch overlap seat's whole backlog (outside its sources)."""
    name, source = batch_seat_env(
        engine,
        data_root,
        monkeypatch,
        sources=["no-such-source"],
        overlap=True,
        selection={"overlap_fraction": 1.0},
    )
    ids = make_text_docs(
        engine, source, [f"{NEWS} Sampled {i}." for i in range(2)], gate_approved=True
    )
    annotate_by_another_family(engine, ids)
    fake = FakeOpenAI()
    report = run_seat(engine, name, fake)
    assert report.status == "submitted", report
    job_id = only_job(engine, name)
    assert submitted_ids(engine, job_id) == set(ids)
    meta = batch_api._job_meta(job_row(engine, job_id))
    for doc_id in ids:
        selection = meta["document_data"][str(doc_id)]["selection"]
        assert selection["via"] == "overlap" and selection["pair_completion"] is True
        assert selection["pair_with"] == ["anthropic"]


@pytest.mark.parametrize("owed", [True, False], ids=["owed_coverage", "ordinary_tail"])
def test_one_document_of_weekly_cap_left_sends_an_owed_tail_and_keeps_the_ordinary_minimum(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, owed: bool
) -> None:
    """The runner asked the gate for min(5, batch_size) documents before a batch seat reached
    its owed-coverage exception: with one document of the weekly cap left the gate refused,
    and the cross-family completion waited for the weekly reset. The owed tail now uses the
    last document; a tail that owes nothing still waits under Q9d's ordinary minimum, blocked
    by the gate's own reason as before."""
    if owed:
        name, source = batch_seat_env(
            engine,
            data_root,
            monkeypatch,
            sources=["no-such-source"],
            overlap=True,
            weekly_cap=1,
            selection={"overlap_fraction": 1.0},
        )
    else:
        name, source = batch_seat_env(engine, data_root, monkeypatch, weekly_cap=1)
    (doc_id,) = make_text_docs(engine, source, [f"{NEWS} The last one."], gate_approved=True)
    if owed:
        annotate_by_another_family(engine, [doc_id])
    fake = FakeOpenAI()
    report = run_seat(engine, name, fake)
    if owed:
        assert report.status == "submitted", report
        job_id = only_job(engine, name)
        assert submitted_ids(engine, job_id) == {doc_id}
        assert [ids_in(line["body"]) for line in fake.lines] == [[str(doc_id)]]
        selection = batch_api._job_meta(job_row(engine, job_id))["document_data"][str(doc_id)]
        assert selection["selection"]["pair_completion"] is True
    else:
        assert (report.status, report.reason) == ("blocked", "weekly_cap_exhausted"), report
        assert fake.calls == [] and jobs_of(engine, name) == []
