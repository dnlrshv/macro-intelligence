"""Q11a x Q9d final check: a paid batch request sends exactly the input its documents were
selected on (database, fake HTTP only, no paid calls).

The paid teacher rule (Q11a: triage, the zero-information minimum, the audit sample) is decided
on a document revision. A batch request is rendered from the stored row later, and a never-sent
job is sent from its saved request lines later still: an edit in between must never put a newer
short or untriaged text under the old selection, nor let a newer revision's eligibility admit
the old request lines."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from mi.annotation.panel import write_panel_config
from mi.core.redistribution import WITHHELD, premium_body_meta
from mi.db.models import Document
from mi.llm import batch_api
from tests.annotation.test_api_seats import api_seat
from tests.annotation.test_batch_api import (
    FakeOpenAI,
    crash_before_send,
    ids_in,
    job_row,
    ledger,
    only_job,
    open_reservations,
    run_seat,
)
from tests.annotation.test_q11a_q9d_contract_db import jobs_of
from tests.annotation.test_q11a_q9d_selection_db import batch_seat_env, decide, submitted_ids
from tests.annotation.test_q11a_selection_db import NEWS
from tests.annotation.test_q11a_selection_db import make_docs as make_text_docs

pytestmark = pytest.mark.db


@pytest.fixture
def engine(teacher_engine: Any) -> Any:
    return teacher_engine


def revise(engine: Any, doc_id: uuid.UUID, text: str) -> None:
    """A new revision of a stored document, as an edit (or a re-collection) would make it."""
    with Session(engine) as session:
        doc = session.get(Document, doc_id)
        assert doc is not None
        doc.clean_text = text
        doc.text_sha256 = hashlib.sha256(text.encode()).hexdigest()
        doc.content_version += 1
        session.commit()


def sent_ids(fake: FakeOpenAI) -> set[uuid.UUID]:
    return {uuid.UUID(i) for line in fake.lines for i in ids_in(line["body"])}


def request_refs(engine: Any, job_id: uuid.UUID) -> dict[str, dict[str, Any]]:
    meta = batch_api._job_meta(job_row(engine, job_id))
    return {ref["id"]: ref for request in meta["requests"].values() for ref in request["documents"]}


# --- P1: the initial submission renders the selected revision only -------------------------------


@pytest.mark.parametrize("revision", ["untriaged", "short"], ids=["untriaged", "short"])
def test_a_document_edited_between_selection_and_render_is_left_out_of_the_request(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, revision: str
) -> None:
    """The runner selects triage-approved revisions and snapshots their selection, then
    submission reads the documents again by id before it renders them. An edit landing right
    then (deterministically, inside the reload) replaced an approved text with a newer
    untriaged or zero-information revision: it was rendered and paid for under the old
    selection's provenance."""
    name, source = batch_seat_env(
        engine, data_root, monkeypatch, triage="required", selection={"audit_fraction": 0.0}
    )
    ids = make_text_docs(engine, source, [f"{NEWS} Approved {i}." for i in range(6)])
    decide(engine, ids, worth=True)
    edited, kept = ids[0], set(ids[1:])
    new_text = f"{NEWS} Rewritten after triage." if revision == "untriaged" else "Headline only."
    real_reload = batch_api._reload_documents

    def edit_then_reload(engine_: Any, docs: Any) -> Any:
        revise(engine, edited, new_text)  # the edit lands after selection, before render
        return real_reload(engine_, docs)

    monkeypatch.setattr(batch_api, "_reload_documents", edit_then_reload)
    fake = FakeOpenAI()
    report = run_seat(engine, name, fake)
    assert report.status == "submitted", report
    job_id = only_job(engine, name)
    assert submitted_ids(engine, job_id) == kept
    assert sent_ids(fake) == kept
    assert new_text not in json.dumps(fake.lines)
    meta = batch_api._job_meta(job_row(engine, job_id))
    assert set(meta["document_data"]) == {str(i) for i in kept}
    assert all(ref["content_version"] == 1 for ref in request_refs(engine, job_id).values())
    with Session(engine) as session:
        assert session.get(Document, edited).content_version == 2  # the edit did land


# --- P1: a never-sent job is checked against the request it would send -------------------------

# (selection when the job was prepared, selection afterwards, the revision's text, its triage)
NEVER_SENT = {
    # Audit sample shrinks to nothing; the negative document's newer revision is positive.
    "positive_revision_after_audit_shrinks": (
        {"audit_fraction": 1.0},
        {"audit_fraction": 0.0},
        f"{NEWS} {NEWS} Revised.",
        True,
    ),
    # The same, but the newer revision has no triage decision yet: it waits.
    "untriaged_revision_after_audit_shrinks": (
        {"audit_fraction": 1.0},
        {"audit_fraction": 0.0},
        f"{NEWS} {NEWS} Revised.",
        None,
    ),
    # The minimum text length tightens past the old text; the newer revision is longer.
    "longer_revision_after_minimum_tightens": (
        {"audit_fraction": 0.0},
        {"audit_fraction": 0.0, "min_chars": len(NEWS) + 50},
        f"{NEWS} {NEWS} Revised.",
        True,
    ),
}


@pytest.mark.parametrize("case", list(NEVER_SENT), ids=list(NEVER_SENT))
def test_a_never_sent_job_is_never_sent_with_a_revised_documents_old_input(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Recovery sends a never-sent job's saved request lines unchanged, while its send decision
    read the latest rows. A newly positive revision admitted an old negative request after the
    audit sample shrank, and a longer revision admitted an old request whose text fell below a
    tightened minimum. The job is released instead, and the runner selects the new revision,
    only when the rule admits it."""
    before, after, revised_text, worth = NEVER_SENT[case]
    name, source = batch_seat_env(
        engine, data_root, monkeypatch, triage="required", selection=before
    )
    long_texts = [f"{NEWS} {NEWS} Approved {i}." for i in range(4)]
    approved = make_text_docs(engine, source, long_texts)
    decide(engine, approved, worth=True)
    (target,) = make_text_docs(engine, source, [NEWS], title="Target")
    decide(engine, [target], worth=case == "longer_revision_after_minimum_tightens")
    job_id = crash_before_send(engine, name, FakeOpenAI(), monkeypatch)
    assert submitted_ids(engine, job_id) == {*approved, target}
    old_line = next(iter(batch_api._read_lines(job_row(engine, job_id))[1]))
    assert NEWS in json.dumps(old_line)

    write_panel_config(
        {
            "seats": {
                name: api_seat("openai", model="gpt-6.1-terra", delivery="batch", triage="required")
            },
            "selection": after,
        }
    )
    revise(engine, target, revised_text)
    if worth is not None:
        decide(engine, [target], worth=worth)
    fake = FakeOpenAI()
    report = run_seat(engine, name, fake)
    assert report.recovered == (f"{job_id}:released:document_input_changed",), report
    assert job_row(engine, job_id).status == "failed"
    # The old request line was never sent (its custom ids are unique to the released job).
    assert all(line != old_line for line in fake.lines)
    if worth:
        (new,) = [j for j in jobs_of(engine, name) if j != job_id]
        assert submitted_ids(engine, new) == {*approved, target}
        assert request_refs(engine, new)[str(target)]["content_version"] == 2
        assert sent_ids(fake) == {*approved, target}
        assert revised_text in json.dumps(fake.lines)
    else:
        assert fake.calls == [] and jobs_of(engine, name) == [job_id]
        assert report.reason == "fewer_than_five_missing_documents"


# --- Delta review 1: the send decision reads the inputs it checks ---------------------------------


def uploaded_lines(fake: FakeOpenAI) -> list[dict[str, Any]]:
    """Every request line of every input file the fake receives from now on (``fake.lines`` keeps
    only the last file)."""
    lines: list[dict[str, Any]] = []

    def before(request: Any) -> None:
        if request.method == "POST" and request.url.path == "/v1/files":
            lines.extend(
                json.loads(raw)
                for raw in request.content.split(b"\n")
                if raw.startswith(b'{"custom_id"')
            )

    fake.before = before
    return lines


@pytest.mark.parametrize(
    "edit", ["positive_revision", "premium"], ids=["positive_revision", "premium"]
)
def test_a_never_sent_job_is_decided_on_the_revision_its_saved_lines_carry(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, edit: str
) -> None:
    """Delta review 1 (P1): recovery compared the saved request lines with the stored rows, then
    the send decision read the rows again in another snapshot. With the audit sample turned off,
    a newly positive revision committed between the two reads admitted the old negative request:
    the provider received the exact saved line of the old revision. The decision now reads the
    inputs it checks and the eligibility it applies from the same rows, so the job is released
    and the runner selects the new revision under the rule. (A premium body committed there was
    already ineligible; it is now named as such.)"""
    name, source = batch_seat_env(
        engine, data_root, monkeypatch, triage="required", selection={"audit_fraction": 1.0}
    )
    approved = make_text_docs(engine, source, [f"{NEWS} {NEWS} Approved {i}." for i in range(4)])
    decide(engine, approved, worth=True)
    (target,) = make_text_docs(engine, source, [f"{NEWS} {NEWS} Target."], title="Target")
    decide(engine, [target], worth=False)  # sent only as the audit sample
    job_id = crash_before_send(engine, name, FakeOpenAI(), monkeypatch)
    assert submitted_ids(engine, job_id) == {*approved, target}
    old_lines = batch_api._read_lines(job_row(engine, job_id))[1]
    write_panel_config(
        {
            "seats": {
                name: api_seat("openai", model="gpt-6.1-terra", delivery="batch", triage="required")
            },
            "selection": {"audit_fraction": 0.0},
        }
    )
    real_check = batch_api._inputs_changed
    edited: list[uuid.UUID] = []

    def check_then_edit(engine_: Any, job: Any, requests: Any) -> Any:
        outcome = real_check(engine_, job, requests)
        if job.id == job_id and not edited:
            assert outcome is None  # the saved lines still match the stored rows here
            if edit == "premium":
                with Session(engine) as session, session.begin():
                    doc = session.get(Document, target)
                    assert doc is not None
                    doc.meta = {**(doc.meta or {}), **premium_body_meta()}
            else:
                revise(engine, target, f"{NEWS} {NEWS} Newly eligible revision.")
                decide(engine, [target], worth=True)
            edited.append(target)
        return outcome

    monkeypatch.setattr(batch_api, "_inputs_changed", check_then_edit)
    fake = FakeOpenAI()
    sent = uploaded_lines(fake)
    report = run_seat(engine, name, fake)
    assert edited == [target]
    reason = batch_api.INPUT_CHANGED if edit == "positive_revision" else WITHHELD
    assert report.recovered == (f"{job_id}:released:{reason}",), report
    assert job_row(engine, job_id).status == "failed"
    assert open_reservations(ledger(engine, job_id)) == []
    assert not [line for line in old_lines if line in sent]  # no old line ever reached it
    if edit == "positive_revision":
        (new,) = [j for j in jobs_of(engine, name) if j != job_id]
        assert submitted_ids(engine, new) == {*approved, target}
        assert request_refs(engine, new)[str(target)]["content_version"] == 2
        assert "Newly eligible revision." in json.dumps(sent)
    else:
        assert fake.calls == [] and jobs_of(engine, name) == [job_id]


@pytest.mark.parametrize("when", ["after_selection", "after_preparation"])
def test_batch_dispatch_excludes_owed_premium_summary(engine, data_root, monkeypatch, when):
    from mi.db.models import LicenseClass, Source
    from tests.collectors.test_rss_premium import _session

    name, source = batch_seat_env(engine, data_root, monkeypatch, triage="required")
    ids = make_text_docs(engine, source, [f"{NEWS} Approved {i}." for i in range(6)])
    decide(engine, ids, worth=True)
    target, controls = ids[0], set(ids[1:])
    _session(data_root)

    def enable_premium_full_text():
        with Session(engine) as session, session.begin():
            doc = session.get(Document, target)
            src = session.get(Source, doc.source_id)
            src.source_type = "rss"
            src.license_class = LicenseClass.PREMIUM
            src.config = {"premium_full_text": {"enabled": True}}
            doc.url = "https://www.wsj.com/articles/owed"
            doc.meta = {**doc.meta, "collector": "rss"}

    prepared = None
    if when == "after_selection":
        real_reload = batch_api._reload_documents

        def enable_then_reload(engine_, docs):
            enable_premium_full_text()
            return real_reload(engine_, docs)

        monkeypatch.setattr(batch_api, "_reload_documents", enable_then_reload)
    else:
        prepared = crash_before_send(engine, name, FakeOpenAI(), monkeypatch)
        enable_premium_full_text()

    fake = FakeOpenAI()
    report = run_seat(engine, name, fake)
    assert report.status == "submitted", report
    assert sent_ids(fake) == controls
    if prepared is not None:
        assert report.recovered == (f"{prepared}:released:awaiting_full_text",)
        assert job_row(engine, prepared).status == "failed"
        assert open_reservations(ledger(engine, prepared)) == []
