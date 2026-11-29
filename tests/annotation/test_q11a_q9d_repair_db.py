"""Q11a x Q9d final check: the bounded same-seat quote repair of a batch reply (database, fake
HTTP only, no paid calls).

The binding spec asks for one re-ask of the same seat before an entity with an exact-quote
failure drops. A batch seat re-asks in a batch: ingest records a repair intent and holds the
document, the runner sends one linked request of the same seat through the night-window and seat
policy gates, and its reply stores the document. A refused, unavailable or failed repair stores
the reply with the failing entity dropped and the reason recorded; nothing is bought twice, and
older (schema v1) jobs keep their all-or-nothing rule."""

from __future__ import annotations

import json
import uuid
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy.orm import Session

from mi.annotation.panel import write_panel_config
from mi.annotation.prompts import ANNOTATION_CONTRACT_V1
from mi.annotation.runner import REASK_TASK
from mi.core.redistribution import WITHHELD, premium_body_meta
from mi.db.models import Annotation, Document
from mi.llm import batch_api
from mi.llm.types import BudgetExceeded
from tests.annotation.test_api_seats import api_seat
from tests.annotation.test_batch_api import (
    Crash,
    FakeOpenAI,
    guard_for,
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
)
from tests.annotation.test_batch_api import api_root as api_root  # (fixture)
from tests.annotation.test_q11a_q9d_config_db import edit_seat_during_polling
from tests.annotation.test_q11a_q9d_contract_db import (
    FILLER,
    FIXED_QUOTE,
    MISSING_QUOTE,
    entity,
    jobs_of,
    reply,
    result,
)
from tests.annotation.test_q11a_q9d_inputs_db import revise
from tests.annotation.test_q11a_selection_db import rows

pytestmark = pytest.mark.db


@pytest.fixture
def engine(teacher_engine: Any) -> Any:
    return teacher_engine


def ingested_with_failing_quote(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, **seat: Any
) -> tuple[str, list[uuid.UUID], uuid.UUID, Any]:
    """A batch seat's first job ingested, its first document's second quote failing: that
    document is held for its repair. Returns (seat, documents, primary job, its request)."""
    _account, name, ids = runner_seat(engine, data_root, monkeypatch, 5, **seat)
    fake = FakeOpenAI()
    assert run_seat(engine, name, fake).status == "submitted"
    primary = only_job(engine, name)
    (req,) = requests_of(engine, primary)
    fake.texts[req.custom_id] = reply(
        {i: result(entity(FILLER)) for i in map(str, ids)}
        | {str(ids[0]): result(entity(FILLER), entity(MISSING_QUOTE, measure="disclosure"))}
    )
    fake.status = "completed"
    assert poll(engine, fake, guard_for(engine), primary).succeeded == 1
    assert not rows(engine, Annotation, Annotation.document_id == ids[0])
    return name, ids, primary, req


def stored_without_the_failing_entity(engine: Any, doc_id: uuid.UUID) -> dict[str, Any]:
    """The held document stored from the primary reply, its failing entity dropped; returns
    the re-ask record."""
    (ann,) = rows(engine, Annotation, Annotation.document_id == doc_id)
    assert ann.ok, ann.error
    validation = ann.data["validation"]
    assert (validation["entities_kept"], validation["dropped_entities"]) == (1, 1)
    assert [d["reason"] for d in validation["dropped"]] == ["quote_not_found"]
    assert ann.data["raw_output"]["entities"][1]["evidence_quote"] == MISSING_QUOTE
    reask = validation["reask"]
    assert (reask["status"], reask["asked"]) == ("failed", [1])
    return reask


def repair_job_of(engine: Any, name: str, primary: uuid.UUID) -> uuid.UUID:
    (repair,) = [j for j in jobs_of(engine, name) if j != primary]
    assert job_row(engine, repair).task == REASK_TASK
    return repair


def repair_reply(ids_: list[str]) -> str:
    """A quote repair's reply: entity 1's quote fixed for every asked document."""
    return json.dumps(
        {
            "results": [
                {"doc_id": i, "result": {"quotes": [{"index": 1, "evidence_quote": FIXED_QUOTE}]}}
                for i in ids_
            ]
        }
    )


def test_a_repair_the_weekly_cap_refuses_waits_and_goes_out_first_once_the_cap_allows(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The night's submission can use the whole weekly cap before its replies' repairs come
    up (the repair's document counts against the cap again, as a sync re-ask's does). Giving
    the repair up then would drop nearly every repair of a busy seat: it waits, holding its
    document, and goes out before any new work once the cap allows."""
    name, ids, primary, req = ingested_with_failing_quote(
        engine, data_root, monkeypatch, weekly_cap=5
    )
    repair_fake = FakeOpenAI()
    report = run_seat(engine, name, repair_fake)
    assert report.repairs == (f"{primary}:{req.custom_id}:waiting:weekly_cap_exhausted",)
    assert (report.status, report.reason) == ("blocked", "weekly_cap_exhausted")
    assert repair_fake.calls == [] and jobs_of(engine, name) == [primary]
    assert not rows(engine, Annotation, Annotation.document_id == ids[0])
    assert batch_api.pending_document_ids(engine, seat=name) == {ids[0]}
    intent = batch_api._job_meta(job_row(engine, primary))["repairs"][req.custom_id]
    assert (intent["status"], intent["last_refusal"]) == ("pending", "weekly_cap_exhausted")

    write_panel_config(  # the owner raises the cap (or the week resets)
        {"seats": {name: api_seat("openai", model="gpt-6.1-terra", delivery="batch", weekly_cap=6)}}
    )
    report = run_seat(engine, name, repair_fake)
    assert report.repairs == (f"{primary}:{req.custom_id}:dispatched",), report
    repair = repair_job_of(engine, name, primary)
    (repair_req,) = requests_of(engine, repair)
    repair_fake.texts[repair_req.custom_id] = repair_reply
    repair_fake.status = "completed"
    assert poll(engine, repair_fake, guard_for(engine), repair).succeeded == 1
    (ann,) = rows(engine, Annotation, Annotation.document_id == ids[0])
    assert ann.ok and ann.data["validation"]["reask"]["fixed"] == [1]


def test_a_repair_still_refused_after_the_wait_is_given_up_with_its_last_refusal(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repair the seat's caps keep refusing is not held forever: after REPAIR_WAIT polling
    stores the document from the primary reply, the failing entity dropped and the refusal
    recorded."""
    name, ids, _primary, _req = ingested_with_failing_quote(
        engine, data_root, monkeypatch, weekly_cap=5
    )
    repair_fake = FakeOpenAI()
    run_seat(engine, name, repair_fake)
    monkeypatch.setattr(batch_api, "REPAIR_WAIT", timedelta(0))
    batch_api.poll_batches(engine, seat=name, guard=guard_for(engine))
    reask = stored_without_the_failing_entity(engine, ids[0])
    assert reask["error"] == batch_api.repair_not_made(
        "not sent within 0 days (last refusal: weekly_cap_exhausted)"
    )
    assert repair_fake.calls == [] and batch_api.pending_document_ids(engine, seat=name) == set()


def test_a_refused_repair_reservation_waits_and_the_repair_is_sent_once_later(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reservation itself is refused (the repair's estimate exceeds what is left of the
    seat's USD cap): nothing was sent or bought, so the released repair job is not the end of
    the repair; a later run sends it exactly once."""
    name, ids, primary, req = ingested_with_failing_quote(engine, data_root, monkeypatch)
    repair_fake = FakeOpenAI()
    real_reserve = batch_api._reserve_job

    def refused(*args: Any, **kwargs: Any) -> Any:
        raise BudgetExceeded("seat weekly USD cap: the repair's estimate does not fit")

    monkeypatch.setattr(batch_api, "_reserve_job", refused)
    report = run_seat(engine, name, repair_fake)
    assert report.repairs == (f"{primary}:{req.custom_id}:waiting:reservation_refused",)
    released = repair_job_of(engine, name, primary)
    assert job_row(engine, released).status == "failed" and repair_fake.calls == []
    assert batch_api.pending_document_ids(engine, seat=name) == {ids[0]}

    monkeypatch.setattr(batch_api, "_reserve_job", real_reserve)
    report = run_seat(engine, name, repair_fake)
    assert report.repairs == (f"{primary}:{req.custom_id}:dispatched",), report
    assert run_seat(engine, name, repair_fake).repairs == ()
    assert repair_fake.calls.count(("POST", "/v1/batches")) == 1
    (sent,) = [j for j in jobs_of(engine, name) if j not in (primary, released)]
    assert job_row(engine, sent).status == "submitted"


def test_a_repair_whose_reservation_cannot_fit_waits_without_a_job(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As a new request waits for USD allowance, a repair whose upper-bound reservation does not
    fit what is left of the seat's weekly USD cap waits: no job is created or sent."""
    name, ids, primary, req = ingested_with_failing_quote(engine, data_root, monkeypatch)

    def tight(request: Any) -> batch_api.SendDecision:
        return batch_api.SendDecision(True, seat_weekly_usd_cap=Decimal("0.000001"))

    outcomes = batch_api.dispatch_repairs(
        engine, seat=name, authorize=tight, guard=guard_for(engine)
    )
    assert outcomes == (f"{primary}:{req.custom_id}:waiting:usd_allowance",)
    assert jobs_of(engine, name) == [primary]
    assert batch_api.pending_document_ids(engine, seat=name) == {ids[0]}


def test_a_repair_the_seat_can_no_longer_make_is_given_up_at_once(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A policy that releases the repair (the seat is gone or no longer a batch seat) never
    lets it go out: the document is stored from the primary reply with the reason."""
    name, ids, primary, req = ingested_with_failing_quote(engine, data_root, monkeypatch)

    def gone(request: Any) -> batch_api.SendDecision:
        return batch_api.SendDecision(False, "seat_not_batch_delivery", release=True)

    outcomes = batch_api.dispatch_repairs(engine, seat=name, authorize=gone)
    assert outcomes == (f"{primary}:{req.custom_id}:denied:seat_not_batch_delivery",)
    reask = stored_without_the_failing_entity(engine, ids[0])
    assert reask["error"] == batch_api.repair_not_made("seat_not_batch_delivery")
    assert jobs_of(engine, name) == [primary]


@pytest.mark.parametrize(
    "refusal", ["request_refused", "never_connected"], ids=["request_refused", "never_connected"]
)
def test_a_repair_the_provider_refuses_is_given_up_and_one_never_sent_waits(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    """The provider refuses the repair's create (HTTP 400): sending it again would not help, so
    the document is stored with the refusal. A create that never connected bought nothing: the
    repair waits and a later run sends it once."""
    name, ids, primary, req = ingested_with_failing_quote(engine, data_root, monkeypatch)
    repair_fake = FakeOpenAI()
    if refusal == "request_refused":
        repair_fake.status_overrides["/v1/batches"] = 400
    else:
        repair_fake.create_errors = [httpx.ConnectError("connection refused")]
    report = run_seat(engine, name, repair_fake)
    if refusal == "request_refused":
        assert report.repairs == (f"{primary}:{req.custom_id}:failed:refused",), report
        reask = stored_without_the_failing_entity(engine, ids[0])
        assert reask["error"].startswith("re-ask not made: refused by the provider: ")
        assert batch_api.pending_document_ids(engine, seat=name) == set()
        return
    assert report.repairs == (f"{primary}:{req.custom_id}:waiting:not_sent",), report
    assert batch_api.pending_document_ids(engine, seat=name) == {ids[0]}
    report = run_seat(engine, name, repair_fake)
    assert report.repairs == (f"{primary}:{req.custom_id}:dispatched",), report
    assert len(repair_fake.created) == 1  # the only create the provider accepted


def test_a_repair_the_provider_fails_stores_the_reply_and_releases_its_reservation(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name, ids, primary, _req = ingested_with_failing_quote(engine, data_root, monkeypatch)
    repair_fake = FakeOpenAI()
    run_seat(engine, name, repair_fake)
    repair = repair_job_of(engine, name, primary)
    (repair_req,) = requests_of(engine, repair)
    repair_fake.outcomes[repair_req.custom_id] = "error"
    repair_fake.status = "completed"
    assert poll(engine, repair_fake, guard_for(engine), repair).errored == 1
    reask = stored_without_the_failing_entity(engine, ids[0])
    assert reask["error"].startswith("re-ask failed: ")
    assert open_reservations(ledger(engine, repair)) == []
    assert [r.entry for r in ledger(engine, repair)].count("release") == 1  # never billed
    assert batch_api.pending_document_ids(engine, seat=name) == set()


def test_a_repair_interrupted_before_it_was_sent_is_sent_exactly_once_by_recovery(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name, ids, primary, _req = ingested_with_failing_quote(engine, data_root, monkeypatch)
    repair_fake = FakeOpenAI()
    real_submit = batch_api._submit_job

    def killed(*args: Any, **kwargs: Any) -> None:
        raise Crash("killed between the repair's reservation and its submission")

    monkeypatch.setattr(batch_api, "_submit_job", killed)
    with pytest.raises(Crash):
        run_seat(engine, name, repair_fake)
    monkeypatch.setattr(batch_api, "_submit_job", real_submit)
    repair = repair_job_of(engine, name, primary)
    assert job_row(engine, repair).status == "prepared" and repair_fake.calls == []
    assert batch_api.pending_document_ids(engine, seat=name) == {ids[0]}

    report = run_seat(engine, name, repair_fake)
    assert report.recovered == (f"{repair}:submitted",) and report.repairs == ()
    assert run_seat(engine, name, repair_fake).repairs == ()
    assert repair_fake.calls.count(("POST", "/v1/batches")) == 1
    assert jobs_of(engine, name) == [primary, repair]
    (repair_req,) = requests_of(engine, repair)
    repair_fake.texts[repair_req.custom_id] = repair_reply
    repair_fake.status = "completed"
    assert poll(engine, repair_fake, guard_for(engine), repair).succeeded == 1
    (ann,) = rows(engine, Annotation, Annotation.document_id == ids[0])
    assert ann.ok and ann.data["validation"]["reask"]["fixed"] == [1]


def test_a_repair_cancelled_before_it_was_sent_is_given_up_once(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner cancels a repair job that never reached the provider: polling stores the held
    document from the primary reply, and no later run sends the repair again."""
    name, ids, primary, _req = ingested_with_failing_quote(engine, data_root, monkeypatch)
    repair_fake = FakeOpenAI()
    real_submit = batch_api._submit_job

    def killed(*args: Any, **kwargs: Any) -> None:
        raise Crash("killed before the repair was sent")

    monkeypatch.setattr(batch_api, "_submit_job", killed)
    with pytest.raises(Crash):
        run_seat(engine, name, repair_fake)
    monkeypatch.setattr(batch_api, "_submit_job", real_submit)
    repair = repair_job_of(engine, name, primary)
    assert batch_api.cancel_batch(engine, repair, guard=guard_for(engine)) == "cancelled"
    batch_api.poll_batches(engine, seat=name, guard=guard_for(engine))
    reask = stored_without_the_failing_entity(engine, ids[0])
    assert reask["error"].startswith("re-ask not completed: cancelled by the owner")
    assert run_seat(engine, name, repair_fake).repairs == ()
    assert repair_fake.calls == [] and jobs_of(engine, name) == [primary, repair]


def test_a_repair_no_run_sends_is_given_up_by_polling_after_the_wait(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The seat never runs again (turned off, removed, or switched to sync delivery): its held
    document is not lost. After REPAIR_WAIT, polling stores it from the primary reply."""
    name, ids, _primary, _req = ingested_with_failing_quote(engine, data_root, monkeypatch)
    batch_api.poll_batches(engine, seat=name, guard=guard_for(engine))
    assert batch_api.pending_document_ids(engine, seat=name) == {ids[0]}  # still waiting
    monkeypatch.setattr(batch_api, "REPAIR_WAIT", timedelta(0))
    batch_api.poll_batches(engine, seat=name, guard=guard_for(engine))
    reask = stored_without_the_failing_entity(engine, ids[0])
    assert reask["error"] == batch_api.repair_not_made("not sent within 0 days")
    assert batch_api.pending_document_ids(engine, seat=name) == set()


def test_a_v1_batch_reply_keeps_its_all_or_nothing_quote_rule_and_holds_nothing(
    engine: Any, api_root: Path
) -> None:
    """Older jobs prepared under prompt v1 are ingested as before: one non-verbatim quote
    discards that annotation (schema v1); no repair is recorded or held."""
    fake, guard = FakeOpenAI(), guard_for(engine)
    docs = make_docs(engine, 5)
    report = submit(engine, "openai", fake, docs, guard, contract=ANNOTATION_CONTRACT_V1)
    (req,) = requests_of(engine, report.job_id)
    first = str(docs[0].id)
    old = [
        {
            key: value
            for key, value in entity(quote).items()
            if key not in {"signal_type", "measure"}
        }
        for quote in ("Company update 0.", MISSING_QUOTE)
    ]
    fake.texts[req.custom_id] = reply({first: result(*old)})
    fake.status = "completed"
    assert poll(engine, fake, guard, report.job_id).succeeded == 1
    (ann,) = rows(engine, Annotation, Annotation.document_id == docs[0].id)
    assert (ann.ok, ann.status, ann.schema_version) == (False, "discarded", "v1")
    job = job_row(engine, report.job_id)
    assert "repairs" not in batch_api._job_meta(job)
    assert batch_api.pending_document_ids(engine, seat=job.seat or "") == set()


# --- Delta review 1: never-sent repair jobs, the unpaid wait and seat edits ----------------------


def prepared_repair(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, **seat: Any
) -> tuple[str, list[uuid.UUID], uuid.UUID, Any, uuid.UUID]:
    """A repair job reserved in full whose worker was killed before it was submitted: the intent
    is ``dispatched`` to it, its reservation open, nothing sent. Returns (seat, documents,
    primary job, its request, repair job)."""
    name, ids, primary, req = ingested_with_failing_quote(engine, data_root, monkeypatch, **seat)
    fake = FakeOpenAI()
    real_submit = batch_api._submit_job

    def killed(*args: Any, **kwargs: Any) -> None:
        raise Crash("killed between the repair's reservation and its submission")

    monkeypatch.setattr(batch_api, "_submit_job", killed)
    with pytest.raises(Crash):
        run_seat(engine, name, fake)
    monkeypatch.setattr(batch_api, "_submit_job", real_submit)
    repair = repair_job_of(engine, name, primary)
    assert job_row(engine, repair).status == "prepared" and fake.calls == []
    assert open_reservations(ledger(engine, repair))
    intent = batch_api._job_meta(job_row(engine, primary))["repairs"][req.custom_id]
    assert (intent["status"], intent["repair_job_id"]) == ("dispatched", str(repair))
    return name, ids, primary, req, repair


def make_premium(engine: Any, doc_id: uuid.UUID) -> None:
    """The document's body was read again through a premium session (version and text kept):
    it is never sent to a model provider."""
    with Session(engine) as session, session.begin():
        doc = session.get(Document, doc_id)
        assert doc is not None
        doc.meta = {**(doc.meta or {}), **premium_body_meta()}


def test_a_prepared_repair_is_never_sent_once_its_document_is_premium(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Delta review 1 (P1): recovery released a never-sent job only for a revised document and
    left a body read through a premium session to the send policy, which checks only the seat's
    caps for a quote repair. The repair's saved line, carrying the document's text, was uploaded
    and created. The job is released before anything is sent, and the held document is settled
    later without any model call: a premium body is never stored from a model's reply, so the
    repair completes with the document withheld (giving it up used to fail on the premium body,
    which an attempt cannot record, and stopped the run)."""
    name, ids, primary, req, repair = prepared_repair(engine, data_root, monkeypatch)
    make_premium(engine, ids[0])
    fake = FakeOpenAI()
    report = run_seat(engine, name, fake)
    assert report.recovered == (f"{repair}:released:{WITHHELD}",), report
    assert fake.calls == []
    assert job_row(engine, repair).status == "failed"
    assert open_reservations(ledger(engine, repair)) == []

    # Nothing was bought, so the repair waits again; it can no longer be made for this input.
    report = run_seat(engine, name, fake)
    assert report.repairs == (f"{primary}:{req.custom_id}:unavailable:documents_revised",), report
    assert fake.calls == []
    assert rows(engine, Annotation, Annotation.document_id == ids[0]) == []
    intent = batch_api._job_meta(job_row(engine, primary))["repairs"][req.custom_id]
    assert (intent["status"], intent["withheld"]) == ("done", [str(ids[0])])
    assert batch_api.pending_document_ids(engine, seat=name) == set()


@pytest.mark.parametrize("path", ["run", "poll"], ids=["run", "poll"])
def test_a_held_document_read_through_a_premium_session_is_withheld_never_stored(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """A document held for its repair whose body was then read through a premium session: the
    repair can no longer be made, and the document is never stored from the model's reply. Giving
    it up stored it as a failed attempt, which cannot record a premium body's input: the run
    raised (and stopped every later run of the seat), and polling after the wait failed on it
    each time, so the repair never completed. It completes now, with the document withheld."""
    name, ids, primary, req = ingested_with_failing_quote(engine, data_root, monkeypatch)
    make_premium(engine, ids[0])
    fake = FakeOpenAI()
    if path == "run":
        report = run_seat(engine, name, fake)
        assert report.repairs == (f"{primary}:{req.custom_id}:unavailable:documents_revised",)
    else:
        monkeypatch.setattr(batch_api, "REPAIR_WAIT", timedelta(0))
        batch_api.poll_batches(engine, seat=name, guard=guard_for(engine))
    assert fake.calls == []
    assert rows(engine, Annotation, Annotation.document_id == ids[0]) == []
    intent = batch_api._job_meta(job_row(engine, primary))["repairs"][req.custom_id]
    assert (intent["status"], intent["withheld"]) == ("done", [str(ids[0])])
    assert batch_api.pending_document_ids(engine, seat=name) == set()


@pytest.mark.parametrize("edit", ["premium", "revised"], ids=["premium", "revised"])
def test_a_prepared_repair_is_decided_on_the_rows_its_saved_line_carries(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, edit: str
) -> None:
    """Delta review 1 (P1): the saved-input check and the send decision read the documents in
    separate snapshots, and a repair's decision read none at all. An edit committed between the
    two (a premium session, a new revision) still let the old saved line go out. The decision
    now checks the saved inputs against the rows it decides on."""
    name, ids, _primary, _req, repair = prepared_repair(engine, data_root, monkeypatch)
    real_check = batch_api._inputs_changed
    edited: list[uuid.UUID] = []

    def check_then_edit(engine_: Any, job: Any, requests: Any) -> Any:
        outcome = real_check(engine_, job, requests)
        if job.id == repair and not edited:
            assert outcome is None  # the saved line still matches the stored rows here
            if edit == "premium":
                make_premium(engine, ids[0])
            else:
                revise(engine, ids[0], f"{FIXED_QUOTE}. Rewritten after the repair was prepared.")
            edited.append(ids[0])
        return outcome

    monkeypatch.setattr(batch_api, "_inputs_changed", check_then_edit)
    fake = FakeOpenAI()
    report = run_seat(engine, name, fake)
    assert edited == [ids[0]]
    reason = WITHHELD if edit == "premium" else batch_api.INPUT_CHANGED
    assert report.recovered == (f"{repair}:released:{reason}",), report
    assert fake.calls == []
    assert open_reservations(ledger(engine, repair)) == []


def test_a_fully_reserved_repair_no_run_sends_expires_and_stores_the_primary_once(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Delta review 1 (P1): a repair intent is ``dispatched`` once its job row exists, and the
    wait expired only pending intents and closed repair jobs. A worker killed between the
    repair's reservation and its submission left the job prepared and fully reserved; with the
    seat turned off, polling held the reservation and the valid primary result for good. After
    REPAIR_WAIT the job, known never sent, is released and the document is stored from the
    primary reply, once."""
    name, ids, primary, req, repair = prepared_repair(engine, data_root, monkeypatch)
    write_panel_config(
        {"seats": {name: api_seat("openai", model="gpt-6.1-terra", mode="off", delivery="batch")}}
    )
    fake = FakeOpenAI()
    transport = httpx.MockTransport(fake)
    batch_api.poll_batches(engine, seat=name, guard=guard_for(engine), transport=transport)
    assert open_reservations(ledger(engine, repair))  # within the wait: still held
    assert batch_api.pending_document_ids(engine, seat=name) == {ids[0]}

    monkeypatch.setattr(batch_api, "REPAIR_WAIT", timedelta(0))
    for _ in range(2):  # polling again stores nothing twice
        batch_api.poll_batches(engine, seat=name, guard=guard_for(engine), transport=transport)
    assert fake.calls == []
    assert job_row(engine, repair).status == "failed"
    assert open_reservations(ledger(engine, repair)) == []
    assert [r.entry for r in ledger(engine, repair)].count("release") == 1
    reask = stored_without_the_failing_entity(engine, ids[0])
    assert reask["error"] == batch_api.repair_not_made("not sent within 0 days")
    intent = batch_api._job_meta(job_row(engine, primary))["repairs"][req.custom_id]
    assert (intent["status"], intent["outcome"]) == ("done", "not_repaired")
    assert batch_api.pending_document_ids(engine, seat=name) == set()

    # The seat on again: the given-up repair is never sent.
    write_panel_config(
        {"seats": {name: api_seat("openai", model="gpt-6.1-terra", delivery="batch")}}
    )
    report = run_seat(engine, name, fake)
    assert (report.recovered, report.repairs) == ((), ()), report
    assert fake.calls == []


@pytest.mark.parametrize("state", ["unknown", "submitted"], ids=["unknown", "submitted"])
def test_the_wait_never_releases_a_repair_that_may_have_reached_the_provider(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """Only a repair known never sent expires. One whose create may have been accepted (its
    reply lost) or that is at the provider keeps its reservation and its document held: its
    ingest, adoption or the owner settles it."""
    name, ids, primary, req = ingested_with_failing_quote(engine, data_root, monkeypatch)
    fake = FakeOpenAI()
    fake.drop_create_reply = state == "unknown"
    report = run_seat(engine, name, fake)
    expected = "unknown" if state == "unknown" else "dispatched"
    assert report.repairs == (f"{primary}:{req.custom_id}:{expected}",), report
    repair = repair_job_of(engine, name, primary)
    monkeypatch.setattr(batch_api, "REPAIR_WAIT", timedelta(0))
    for _ in range(2):
        batch_api.poll_batches(
            engine, seat=name, guard=guard_for(engine), transport=httpx.MockTransport(fake)
        )
    assert job_row(engine, repair).status == ("prepared" if state == "unknown" else "submitted")
    assert open_reservations(ledger(engine, repair))
    intent = batch_api._job_meta(job_row(engine, primary))["repairs"][req.custom_id]
    assert intent["status"] == "dispatched"
    assert not rows(engine, Annotation, Annotation.document_id == ids[0])
    assert batch_api.pending_document_ids(engine, seat=name) == {ids[0]}
    assert fake.calls.count(("POST", "/v1/batches")) == 1


def test_the_wait_leaves_a_repair_job_another_worker_holds_and_expires_it_later(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The expiry releases the repair job under its job lock, as the owner's cancel and recovery
    do: while another worker holds it, polling leaves the job and the document alone; the next
    poll releases the job and stores the document once."""
    name, ids, _primary, _req, repair = prepared_repair(engine, data_root, monkeypatch)
    monkeypatch.setattr(batch_api, "REPAIR_WAIT", timedelta(0))
    with batch_api._job_lock(engine, repair) as locked:
        assert locked
        batch_api.poll_batches(engine, seat=name, guard=guard_for(engine))
        assert job_row(engine, repair).status == "prepared"
        assert open_reservations(ledger(engine, repair))
        assert not rows(engine, Annotation, Annotation.document_id == ids[0])
    batch_api.poll_batches(engine, seat=name, guard=guard_for(engine))
    assert job_row(engine, repair).status == "failed"
    assert open_reservations(ledger(engine, repair)) == []
    stored_without_the_failing_entity(engine, ids[0])
    assert batch_api.cancel_batch(engine, repair, guard=guard_for(engine)) in (
        "failed",
        "cancelled",
    )
    batch_api.poll_batches(engine, seat=name, guard=guard_for(engine))
    stored_without_the_failing_entity(engine, ids[0])  # still exactly one attempt


def test_a_seat_edited_during_polling_never_gets_a_repair_built_with_its_old_settings(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Delta review 1 (P1): repair dispatch compared the primary job with the settings the run
    read before polling, and the send decision read the edited seat for its caps only. With the
    effort lowered during polling, the repair went out with the old effort. The seat that would
    make the repair is no longer the one the reply came from: the repair is given up and the
    document stored from the primary reply."""
    name, ids, primary, req = ingested_with_failing_quote(engine, data_root, monkeypatch)
    edit_seat_during_polling(monkeypatch, name, effort="low")
    fake = FakeOpenAI()
    report = run_seat(engine, name, fake)
    assert report.repairs == (f"{primary}:{req.custom_id}:denied:seat_settings_changed",), report
    assert fake.calls == []
    reask = stored_without_the_failing_entity(engine, ids[0])
    assert reask["error"] == batch_api.repair_not_made("seat_settings_changed")


def test_a_prepared_repair_is_released_when_the_seat_changed_during_polling(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same for a never-sent repair job: recovery compared it with the settings read before
    polling and the decision checked caps only, so it went out with the old effort."""
    name, _ids, _primary, _req, repair = prepared_repair(engine, data_root, monkeypatch)
    edit_seat_during_polling(monkeypatch, name, effort="low")
    fake = FakeOpenAI()
    report = run_seat(engine, name, fake)
    assert report.recovered == (f"{repair}:released:seat_settings_changed",), report
    assert fake.calls == []
    assert open_reservations(ledger(engine, repair)) == []
