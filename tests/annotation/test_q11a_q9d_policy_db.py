"""Q11a x Q9d merge retry: no new paid work is selected or sent under a panel selection policy the
configuration no longer has (database, fake HTTP only, no paid calls).

A run reads the panel once: every seat's settings and the panel-wide ``selection`` block (the
zero-information length, the audit and overlap samples, the triage excerpt length). It then polls
batch jobs, recovers and calls providers, which can take a while. Delta review 2 found that an edit
of the selection policy landing meanwhile still let the run select and send under the policy it
had read: with the audit sample turned off while a batch seat's jobs were polled, the run uploaded
and created a job of five triage-negative documents, even right after it had released a prepared
job of the same documents as no longer eligible under the edited policy. The same snapshot fed the
sync annotation seats and the triage seat. A seat's new selection now reads the configuration again
and sends nothing new when the selection policy changed (``blocked``, ``selection_policy_changed``);
the next run selects under the edit. Polling, ingest and the recovery of prepared jobs (decided
under the policy as it is now) go on as before.

The retry review then found a second recovery pass behind that check: a batch seat's new
submission recovered the seat's prepared jobs again, after the run had checked the policy and
selected, and so looked up once more an earlier job whose submission is uncertain (the provider's
batch list, page by page). The audit sample turned off during that second lookup still sent five
triage-negative documents in a new job. A run now recovers once, before the check."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from mi.annotation import runner
from mi.annotation.panel import load_panel_config, write_panel_config
from mi.annotation.runner import run_panel
from mi.annotation.triage import TRIAGE_TASK
from mi.db.models import Annotation, AnnotationTriage
from mi.llm import batch_api
from tests.annotation.test_api_seats import api_seat, gate, only_sources
from tests.annotation.test_batch_api import (
    FakeOpenAI,
    crash_before_send,
    ids_in,
    job_row,
    ledger,
    only_job,
    open_reservations,
    unrelated_batches,
)
from tests.annotation.test_q11a_q9d_contract_db import jobs_of
from tests.annotation.test_q11a_q9d_selection_db import batch_seat_env, decide, submitted_ids
from tests.annotation.test_q11a_selection_db import (
    NEWS,
    PRIVACY,
    PanelMock,
    hook,
    make_source,
    paid_seat,
    rows,
    setup_env,
    triage_seat,
)
from tests.annotation.test_q11a_selection_db import make_docs as make_text_docs

pytestmark = pytest.mark.db

# The reviewer's seat: a paid batch seat the nightly run takes (``mode: auto``) under the paid
# teacher rule (``triage: required``).
AUTO = {"mode": "auto", "triage": "required"}


@pytest.fixture
def engine(teacher_engine: Any) -> Any:
    return teacher_engine


def write_config(name: str, selection: dict[str, Any]) -> None:
    """The panel: the batch seat ``name`` exactly as ``batch_seat_env`` configured it (unchanged)
    and the given ``selection`` block."""
    write_panel_config(
        {
            "seats": {name: api_seat("openai", model="gpt-6.1-terra", delivery="batch", **AUTO)},
            "selection": selection,
        }
    )


def edit_selection_during_polling(
    monkeypatch: pytest.MonkeyPatch, name: str, selection: dict[str, Any]
) -> None:
    """The owner edits the panel's ``selection`` block while a run polls the seat's jobs, after
    the run read the panel (each poll writes it, so later runs read the edit)."""
    real_poll = batch_api.poll_batches

    def poll_then_edit(*args: Any, **kwargs: Any) -> Any:
        reports = real_poll(*args, **kwargs)
        write_config(name, selection)
        return reports

    monkeypatch.setattr(batch_api, "poll_batches", poll_then_edit)


class FakeBatches(FakeOpenAI):
    """``FakeOpenAI`` whose every created batch gets its own provider id, as at the provider, and
    which keeps every uploaded request file: a run creating a second job is seen as such (not as
    a clash of the fake's single batch id)."""

    def __init__(self) -> None:
        super().__init__()
        self.uploads: list[list[dict[str, Any]]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        method, path = request.method, request.url.path
        if method == "POST" and path == "/v1/batches" and self.created:
            self.id = f"batch_{uuid.uuid4().hex[:12]}"
        response = super().__call__(request)
        if method == "POST" and path == "/v1/files":
            self.uploads.append(list(self.lines))
        return response


def nightly(engine: Any, fake: FakeBatches) -> Any:
    """The scheduled run of every auto seat (no explicit seat), as in the reviewer's probe."""
    (report,) = run_panel(
        engine,
        gate=gate(),
        route_options_hook=lambda cfg: {"transport": httpx.MockTransport(fake)},
    )
    return report


def sent_documents(fake: FakeBatches) -> set[str]:
    """Every document id of every request file uploaded to the fake provider."""
    return {i for lines in fake.uploads for line in lines for i in ids_in(line["body"])}


# --- batch seats: new submission after polling ------------------------------------------------


@pytest.mark.parametrize("edit", ["audit_turned_off", "min_chars_raised"])
def test_no_batch_job_is_created_under_a_selection_policy_edited_during_polling(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, edit: str
) -> None:
    """The reviewer's first probe: five triage-negative documents taken only as the audit sample
    (``audit_fraction: 1.0``), and the owner turns the sample off while the run polls. The run
    still uploaded and created a job of all five under the fraction it read before polling. The
    same holds for the zero-information length: raised past the documents' length, they are
    zero-information and no paid seat may send them. Nothing goes out now; the next run selects
    under the edit and has nothing to send."""
    name, source = batch_seat_env(
        engine, data_root, monkeypatch, selection={"audit_fraction": 1.0}, **AUTO
    )
    ids = make_text_docs(engine, source, [f"{NEWS} Item {i}." for i in range(5)])
    if edit == "audit_turned_off":
        decide(engine, ids, worth=False)
        edited: dict[str, Any] = {"audit_fraction": 0.0}
    else:
        decide(engine, ids, worth=True)
        edited = {"audit_fraction": 1.0, "min_chars": 400}  # each text is about 215 characters
    edit_selection_during_polling(monkeypatch, name, edited)
    fake = FakeBatches()
    report = nightly(engine, fake)
    assert fake.calls == [] and sent_documents(fake) == set(), report
    assert jobs_of(engine, name) == []
    assert (report.status, report.reason) == ("blocked", "selection_policy_changed")

    report = nightly(engine, fake)
    assert (report.status, report.reason) == ("idle", "fewer_than_five_missing_documents")
    assert fake.calls == [] and jobs_of(engine, name) == []


def test_documents_of_a_job_released_under_the_edited_policy_are_not_resubmitted(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reviewer's second probe: a never-sent job of five audit-sample negatives, and the
    audit sample turned off while the run polls. Recovery decides under the policy as it is now
    and releases the job (``documents_no_longer_eligible``); the same run then selected the same
    five revisions again under the fraction it read before polling and sent them in a new job.
    The released documents stay unsent and the job's reservations stay released."""
    name, source = batch_seat_env(
        engine, data_root, monkeypatch, selection={"audit_fraction": 1.0}, **AUTO
    )
    negative = make_text_docs(engine, source, [f"{NEWS} Negative {i}." for i in range(5)])
    decide(engine, negative, worth=False)
    job_id = crash_before_send(engine, name, FakeOpenAI(), monkeypatch)
    assert submitted_ids(engine, job_id) == set(negative)
    edit_selection_during_polling(monkeypatch, name, {"audit_fraction": 0.0})
    fake = FakeBatches()
    report = nightly(engine, fake)
    assert report.recovered == (f"{job_id}:released:documents_no_longer_eligible",), report
    assert fake.calls == [] and jobs_of(engine, name) == [job_id], report
    assert (report.status, report.reason) == ("blocked", "selection_policy_changed")
    assert job_row(engine, job_id).status == "failed"
    assert open_reservations(ledger(engine, job_id)) == []

    report = nightly(engine, fake)
    assert report.recovered == () and report.status == "idle", report
    assert fake.calls == [] and jobs_of(engine, name) == [job_id]


def test_a_prepared_job_the_edited_policy_still_admits_is_sent_and_nothing_new_is_selected(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recovery stays intact: a never-sent job of positives is still admitted under the edited
    policy and goes out once, re-reserved under the seat's current caps. The run's new selection
    took the negatives that only the old audit sample admitted; it selects nothing now."""
    name, source = batch_seat_env(
        engine, data_root, monkeypatch, selection={"audit_fraction": 1.0}, **AUTO
    )
    positive = make_text_docs(engine, source, [f"{NEWS} Positive {i}." for i in range(5)])
    decide(engine, positive, worth=True)
    job_id = crash_before_send(engine, name, FakeOpenAI(), monkeypatch)
    negative = make_text_docs(engine, source, [f"{NEWS} Negative {i}." for i in range(5)])
    decide(engine, negative, worth=False)
    edit_selection_during_polling(monkeypatch, name, {"audit_fraction": 0.0})
    fake = FakeBatches()
    report = nightly(engine, fake)
    assert report.recovered == (f"{job_id}:submitted",), report
    assert fake.calls.count(("POST", "/v1/batches")) == 1, report
    assert sent_documents(fake) == {str(i) for i in positive}
    assert jobs_of(engine, name) == [job_id]
    assert (report.status, report.reason) == ("blocked", "selection_policy_changed")
    assert len(open_reservations(ledger(engine, job_id))) == 1  # re-reserved once


def test_a_job_at_the_provider_is_ingested_when_the_policy_changes_mid_poll(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Polling and ingest never select, so an edit landing mid-poll (here while the provider
    reports the job's status) leaves them alone: the finished job is stored in the same run.
    Only the run's new submission, which took the old audit sample, sends nothing."""
    name, source = batch_seat_env(
        engine, data_root, monkeypatch, selection={"audit_fraction": 1.0}, **AUTO
    )
    positive = make_text_docs(engine, source, [f"{NEWS} Positive {i}." for i in range(5)])
    decide(engine, positive, worth=True)
    fake = FakeBatches()
    assert nightly(engine, fake).status == "submitted"
    job_id = only_job(engine, name)
    negative = make_text_docs(engine, source, [f"{NEWS} Negative {i}." for i in range(5)])
    decide(engine, negative, worth=False)
    fake.status = "completed"

    def edit_on_status(request: httpx.Request) -> None:
        if request.method == "GET" and request.url.path == f"/v1/batches/{fake.id}":
            write_config(name, {"audit_fraction": 0.0})

    fake.before = edit_on_status
    report = nightly(engine, fake)
    assert fake.calls.count(("POST", "/v1/batches")) == 1, report
    assert jobs_of(engine, name) == [job_id]
    assert report.polled == (f"{job_id}:ingested",), report
    stored = rows(engine, Annotation, Annotation.seat_revision.like(f"{name}:%"))
    assert {a.document_id for a in stored} == set(positive) and all(a.ok for a in stored)
    assert (report.status, report.reason) == ("blocked", "selection_policy_changed")


def test_a_panel_rewritten_with_the_same_policy_during_polling_still_submits(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Normal dispatch is intact: the check compares the policy's values, so a rewrite of the file
    with the same seat and selection (an integer fraction, the default length spelled out) is no
    edit, and the audit sample goes out once as before."""
    name, source = batch_seat_env(
        engine, data_root, monkeypatch, selection={"audit_fraction": 1.0}, **AUTO
    )
    negative = make_text_docs(engine, source, [f"{NEWS} Negative {i}." for i in range(5)])
    decide(engine, negative, worth=False)
    edit_selection_during_polling(monkeypatch, name, {"min_chars": 80, "audit_fraction": 1})
    fake = FakeBatches()
    report = nightly(engine, fake)
    assert report.status == "submitted", report
    assert submitted_ids(engine, only_job(engine, name)) == set(negative)
    assert fake.calls.count(("POST", "/v1/batches")) == 1
    assert sent_documents(fake) == {str(i) for i in negative}


# --- batch seats: all of a run's recovery comes before its policy check ------------------------

# The lookup of an earlier job whose submission is uncertain: every page of the provider's batch
# list (two pages of unrelated batches here).
LOOKUP: list[tuple[str, Any]] = [("GET", "/v1/batches")] * 2
# A new job's own send: its request file upload, then the batch create.
OWN_SEND: list[tuple[str, Any]] = [("POST", "/v1/files"), ("POST", "/v1/batches")]


def lost_reply_job(
    engine: Any, name: str, source: Any, fake: FakeBatches, monkeypatch: pytest.MonkeyPatch
) -> uuid.UUID:
    """An earlier nightly job of five positives whose create reply was lost: it may be at the
    provider, so it stays ``prepared`` with its documents in flight and its reservation open, and
    each later run looks it up (at once here: no grace period) through the whole batch list."""
    positive = make_text_docs(engine, source, [f"{NEWS} Positive {i}." for i in range(5)])
    decide(engine, positive, worth=True)
    fake.drop_create_reply = True
    assert nightly(engine, fake).status == "failed"
    job_id = only_job(engine, name)
    assert job_row(engine, job_id).provider_status["mi"]["submission_unknown"] is True
    assert len(open_reservations(ledger(engine, job_id))) == 1
    monkeypatch.setattr(batch_api, "RECONCILE_GRACE", timedelta(0))
    fake.listed = unrelated_batches(150, int(datetime.now(UTC).timestamp()))
    fake.calls.clear()
    fake.uploads.clear()
    return job_id


def log_policy_checks(monkeypatch: pytest.MonkeyPatch, fake: FakeBatches) -> None:
    """Put each check of the live configuration the runner makes before it selects new paid work
    into the fake's call log, in order with the provider requests: ``("policy_check", reason)``,
    ``"unchanged"`` when the seat and the selection policy are as the run read them."""
    real = runner._config_changed

    def check(*args: Any, **kwargs: Any) -> str | None:
        changed = real(*args, **kwargs)
        fake.calls.append(("policy_check", changed or "unchanged"))
        return changed

    monkeypatch.setattr(runner, "_config_changed", check)


@pytest.mark.parametrize(
    "edit", ["none", "during_recovery_lookup", "after_policy_check", "during_own_upload"]
)
def test_an_uncertain_earlier_job_is_looked_up_once_and_before_the_policy_check(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, edit: str
) -> None:
    """Retry review: an earlier job whose create reply was lost may be at the provider, so a run
    looks it up (the whole batch list) and holds it while nothing matches. The runner did so while
    recovering, checked the live selection policy and selected the audit sample; then the new
    submission recovered the seat's prepared jobs again, so the same lookup ran a second time
    between the check and the new job's upload, and the audit sample turned off during it
    (1.0 -> 0.0) still uploaded and created a job of five triage-negative documents.

    Recovery now runs once per run, before the check: the run's provider requests are the
    lookup, then the check, then only the new job's own upload and create. An edit during the
    lookup blocks the new submission (``selection_policy_changed``); after the check no lookup is
    left for an edit to land on; one landing during the new job's own upload lets that job finish
    (never a file uploaded without its batch). Either way the earlier job stays held with its
    reservation, the next run looks it up exactly once again, and nothing more goes out."""
    name, source = batch_seat_env(
        engine, data_root, monkeypatch, selection={"audit_fraction": 1.0}, **AUTO
    )
    fake = FakeBatches()
    previous = lost_reply_job(engine, name, source, fake, monkeypatch)
    negative = make_text_docs(engine, source, [f"{NEWS} Negative {i}." for i in range(5)])
    decide(engine, negative, worth=False)
    log_policy_checks(monkeypatch, fake)
    uploaded_under: list[float] = []  # the live audit fraction as each upload began

    def owner(request: httpx.Request) -> None:
        call = (request.method, request.url.path)
        if call == OWN_SEND[0]:
            uploaded_under.append(load_panel_config().selection.audit_fraction)
        checked = any(kind == "policy_check" for kind, _ in fake.calls)
        if (
            (edit == "during_recovery_lookup" and fake.calls == LOOKUP)  # its last page
            or (edit == "after_policy_check" and checked and call not in OWN_SEND)
            or (edit == "during_own_upload" and call == OWN_SEND[0])
        ):
            write_config(name, {"audit_fraction": 0.0})

    fake.before = owner
    report = nightly(engine, fake)
    blocked = edit == "during_recovery_lookup"
    # Nothing new is sent under a policy edited before its send began.
    assert uploaded_under == ([] if blocked else [1.0]), (report, fake.calls, sent_documents(fake))
    assert fake.calls == [
        *LOOKUP,
        ("policy_check", "selection_policy_changed" if blocked else "unchanged"),
        *([] if blocked else OWN_SEND),
    ], report
    assert report.recovered == (f"{previous}:unknown",), report
    held = job_row(engine, previous)
    assert (held.status, held.provider_status["mi"]["submission_unknown"]) == ("prepared", True)
    assert len(open_reservations(ledger(engine, previous))) == 1
    if blocked:
        assert (report.status, report.reason) == ("blocked", "selection_policy_changed")
        assert sent_documents(fake) == set() and jobs_of(engine, name) == [previous]
    else:
        assert report.status == "submitted", report
        assert sent_documents(fake) == {str(i) for i in negative}
        first, new = jobs_of(engine, name)
        assert first == previous
        assert (job_row(engine, new).status, submitted_ids(engine, new)) == (
            "submitted",
            set(negative),
        )
        assert len(open_reservations(ledger(engine, new))) == 1

    # The next run polls the new job, looks the earlier one up once more (still held) and selects
    # nothing: every document is in flight or, with the audit sample off, no longer admitted.
    fake.before = None
    fake.calls.clear()
    fake.uploads.clear()
    report = nightly(engine, fake)
    polled = [] if blocked else [("GET", f"/v1/batches/{fake.id}")]
    assert fake.calls == [*polled, *LOOKUP, ("policy_check", "unchanged")], report
    assert report.recovered == (f"{previous}:unknown",), report
    assert (report.status, report.reason) == ("idle", "fewer_than_five_missing_documents")
    assert job_row(engine, previous).status == "prepared"
    assert len(open_reservations(ledger(engine, previous))) == 1


def test_an_earlier_job_the_lookup_finds_is_adopted_before_the_policy_check(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adoption is unchanged: the run's one lookup finds the earlier job's batch on the list's
    second page and records it as submitted, its reservation still open for its results; the run
    then checks the policy and sends the audit sample once, as before."""
    name, source = batch_seat_env(
        engine, data_root, monkeypatch, selection={"audit_fraction": 1.0}, **AUTO
    )
    fake = FakeBatches()
    previous = lost_reply_job(engine, name, source, fake, monkeypatch)
    lost = fake.batch()  # the batch the provider made of the create whose reply was lost
    fake.listed = [*fake.listed, lost]
    negative = make_text_docs(engine, source, [f"{NEWS} Negative {i}." for i in range(5)])
    decide(engine, negative, worth=False)
    log_policy_checks(monkeypatch, fake)
    report = nightly(engine, fake)
    assert report.recovered == (f"{previous}:adopted",), report
    assert fake.calls == [*LOOKUP, ("policy_check", "unchanged"), *OWN_SEND], report
    adopted = job_row(engine, previous)
    assert (adopted.status, adopted.provider_batch_id) == ("submitted", lost["id"])
    assert len(open_reservations(ledger(engine, previous))) == 1
    assert report.status == "submitted", report
    assert sent_documents(fake) == {str(i) for i in negative}
    first, new = jobs_of(engine, name)
    assert first == previous and submitted_ids(engine, new) == set(negative)


# --- sync seats: the same snapshot on the panel's other fresh call paths ----------------------


class EditingPanelMock(PanelMock):
    """The sync provider double; the owner edits the panel while the first request of ``kind``
    is in flight (after the run read the panel)."""

    def __init__(self, edit: Callable[[], Any], kind: str = TRIAGE_TASK) -> None:
        super().__init__()
        self.edit, self.edit_on, self.edited = edit, kind, False

    def handle(self, request: httpx.Request) -> httpx.Response:
        reply = super().handle(request)
        if not self.edited and self.kind(self.requests[-1]) == self.edit_on:
            self.edited = True
            self.edit()
        return reply


def test_a_sync_seat_sends_nothing_under_an_audit_sample_turned_off_while_triage_ran(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The nightly run takes the triage seat first. The owner turns the audit sample off while
    its paid call is in flight; the sync annotation seat, next in the same run, then selected
    the five fresh negative decisions as the audit sample the run had read and paid for their
    annotation. It sends nothing now; the next run applies the edit."""
    setup_env(data_root)
    source = make_source(engine)
    privacy = make_text_docs(engine, source, [f"{PRIVACY} {i}" for i in range(5)])
    only_sources(monkeypatch, source)
    config = {
        "selection": {"audit_fraction": 1.0},
        "seats": {"annotator": paid_seat(), "triage-gpt-6-luna": triage_seat()},
    }
    write_panel_config(config)
    mock = EditingPanelMock(
        lambda: write_panel_config({**config, "selection": {"audit_fraction": 0.0}})
    )
    mock.worth = {str(i): False for i in privacy}
    reports = {r.seat: r for r in run_panel(engine, gate=gate(), route_options_hook=hook(mock))}
    assert mock.sent("annotation") == [], reports
    annotator = reports["annotator"]
    assert (annotator.status, annotator.reason) == ("blocked", "selection_policy_changed")
    assert set(mock.sent(TRIAGE_TASK)) == {str(i) for i in privacy}
    triager = reports[
        "triage-gpt-6-luna"
    ]  # decided before the edit; selects nothing more in this run
    assert (triager.completed, triager.status, triager.reason) == (
        5,
        "blocked",
        "selection_policy_changed",
    )
    decisions = rows(engine, AnnotationTriage, AnnotationTriage.stage == "llm")
    assert {d.document_id for d in decisions} == set(privacy)
    assert not any(d.worth_annotating for d in decisions)

    reports = {r.seat: r for r in run_panel(engine, gate=gate(), route_options_hook=hook(mock))}
    assert mock.sent("annotation") == [], reports
    assert reports["annotator"].reason == "fewer_than_five_missing_documents"
    assert not rows(engine, Annotation, Annotation.seat_revision.like("annotator:%"))


def test_a_triage_seat_makes_no_more_calls_under_a_zero_information_length_raised_meanwhile(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A paid triage seat applied the run's snapshot to each of its calls: with the
    zero-information length raised past the documents' length during its first call, its second
    call still sent five documents that are zero-information under the edit. It stops after the
    call in flight; the next run records the rest as pre-filter skips and sends nothing."""
    setup_env(data_root)
    source = make_source(engine)
    docs = make_text_docs(engine, source, [f"{NEWS} Item {i}." for i in range(10)])
    only_sources(monkeypatch, source)
    config = {"seats": {"triage-gpt-6-luna": triage_seat(batch_size=5)}}
    write_panel_config(config)
    mock = EditingPanelMock(lambda: write_panel_config({**config, "selection": {"min_chars": 400}}))
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    assert len(mock.requests) == 1, report
    assert (report.status, report.reason) == ("blocked", "selection_policy_changed")
    assert report.completed == 5
    decided = {
        d.document_id for d in rows(engine, AnnotationTriage, AnnotationTriage.stage == "llm")
    }
    assert len(decided) == 5 and decided < set(docs)

    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    assert len(mock.requests) == 1, report
    skipped = {
        r.document_id for r in rows(engine, AnnotationTriage, AnnotationTriage.stage == "prefilter")
    }
    assert set(docs) - decided <= skipped
