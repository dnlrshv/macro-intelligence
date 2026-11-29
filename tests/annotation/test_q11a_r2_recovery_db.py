"""Q11a Round 2: sync recovery never buys an archived paid reply again: whatever its age, under the
policy the call rendered its inputs with, after a transient archive read error, and when every
reply of the request was rejected (database, fake HTTP only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy import text

import mi.annotation.runner as runner
import mi.annotation.sync_recovery as recovery
import mi.annotation.triage as triage
from mi.annotation.panel import write_panel_config
from mi.annotation.runner import REASK_TASK, run_panel
from mi.annotation.triage import TRIAGE_TASK
from mi.db.models import Annotation, AnnotationTriage, LLMCall, LLMCostLedger
from tests.annotation.test_api_seats import gate, only_sources
from tests.annotation.test_q11a_r1_runner_db import GOOD_QUOTE, EditingMock, _kill_storage
from tests.annotation.test_q11a_selection_db import (
    NEWS,
    PanelMock,
    hook,
    make_docs,
    make_source,
    paid_seat,
    rows,
    setup_env,
    triage_seat,
)

pytestmark = pytest.mark.db


@pytest.fixture
def engine(teacher_engine: Any) -> Any:
    return teacher_engine


def _age_calls(engine: Any, days: int = 9) -> None:
    """Every logged call happened ``days`` ago (the call index is append-only: triggers off)."""
    with engine.begin() as conn:
        conn.execute(text("SET LOCAL session_replication_role = replica"))
        conn.execute(
            text("UPDATE llm_calls SET created_at = now() - (:days * interval '1 day')"),
            {"days": days},
        )


def _kill_triage_storage(monkeypatch: pytest.MonkeyPatch) -> Any:
    real = triage.store_triage_results

    def killed(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("worker killed after the paid triage call")

    monkeypatch.setattr(triage, "store_triage_results", killed)
    return lambda: monkeypatch.setattr(triage, "store_triage_results", real)


def _triage_env(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, texts: list[str] | None = None
) -> list[Any]:
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, texts or [f"{NEWS} {i}" for i in range(5)])
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {"triage-gpt-6-luna": triage_seat()}})
    return ids


class ReadCounter:
    """Counts archive reads of the sync recovery (``_logged_call``)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.real = recovery._logged_call
        self.reads: list[str] = []
        monkeypatch.setattr(recovery, "_logged_call", self)

    def __call__(self, row: LLMCall) -> Any:
        self.reads.append(str(row.id))
        return self.real(row)


# --- Round 2 P1: an archived paid reply is replayed whatever its age --------------------------


def test_an_archived_triage_reply_is_replayed_after_a_nine_day_pause(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 review probe: storage was interrupted after a successful five-document triage
    response; a restart nine days later sent the same revisions again (the recovery's age cutoff
    excluded the archived reply) and stored only the second response."""
    ids = _triage_env(engine, data_root, monkeypatch)
    mock = PanelMock()
    restore = _kill_triage_storage(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    (first,) = rows(engine, LLMCall, LLMCall.seat == "triage-gpt-6-luna")
    assert first.status == "OK" and first.body_path
    restore()
    _age_calls(engine)
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    assert len(mock.requests) == 1, "the archived paid triage reply was bought again"
    assert f"sync:{first.id}:recovered=5" in report.recovered, report.recovered
    decisions = rows(engine, AnnotationTriage, AnnotationTriage.document_id.in_(ids))
    assert len(decisions) == 5 and all(d.status == "ok" for d in decisions)
    assert all(d.provenance["call_ids"] == [str(first.id)] for d in decisions)
    # Done documents keep the old call out of later runs: no archive read, no request.
    reads = ReadCounter(monkeypatch)
    (again,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    assert reads.reads == [] and len(mock.requests) == 1, again.recovered


def test_an_archived_annotation_reply_and_its_reask_are_replayed_after_a_long_pause(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same age cutoff applied to annotation calls and to the quote re-ask they led to."""
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)], gate_approved=True)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {"annotator": paid_seat(triage="off", mode="manual")}})
    mock = PanelMock()
    mock.annotation_quote = "Coal output collapsed."
    mock.reask_quote = GOOD_QUOTE
    restore = _kill_storage(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert [mock.kind(b) for b in mock.requests] == ["annotation", REASK_TASK]
    restore()
    _age_calls(engine, days=30)
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert [mock.kind(b) for b in mock.requests] == ["annotation", REASK_TASK], report.recovered
    stored = rows(engine, Annotation, Annotation.document_id.in_(ids))
    assert len(stored) == 5 and all(a.ok for a in stored)
    for ann in stored:
        reask = ann.data["validation"]["reask"]
        assert reask["status"] == "ok" and reask["fixed"] == [0] and reask["recovered"] is True
        assert ann.data["annotation"]["entities"][0]["evidence_quote"] == GOOD_QUOTE


def test_an_archived_reply_the_index_never_got_is_replayed_after_a_long_pause(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The call index insert failed after the paid reply was archived, and the next run came
    nine days later: stale reconciliation settled the reservation from the archive, but the call
    repair looked only at reservations of the last RECOVERY_DAYS, so the archived reply was never
    indexed or replayed and the documents were bought again."""
    from sqlalchemy.exc import OperationalError

    from mi.llm import rawlog

    ids = _triage_env(engine, data_root, monkeypatch)
    mock = PanelMock()
    real_insert = rawlog._insert_row

    def unindexed(bound: Any, call: Any, body_path: str) -> None:
        raise OperationalError("INSERT", {}, Exception("server closed the connection"))

    with monkeypatch.context() as patch:
        patch.setattr(rawlog, "_insert_row", unindexed)
        with pytest.raises(OperationalError, match="server closed the connection"):
            run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    assert rawlog._insert_row is real_insert
    assert rows(engine, LLMCall, LLMCall.seat == "triage-gpt-6-luna") == []
    (reserve,) = rows(engine, LLMCostLedger, LLMCostLedger.entry == "reserve")
    with engine.begin() as conn:
        conn.execute(text("SET LOCAL session_replication_role = replica"))
        conn.execute(text("UPDATE llm_cost_ledger SET created_at = now() - interval '9 days'"))
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    assert len(mock.requests) == 1, report.recovered
    assert f"sync:{reserve.call_id}:recovered=5" in report.recovered, report.recovered
    settles = rows(engine, LLMCostLedger, LLMCostLedger.reservation_id == reserve.id)
    assert [s.reason for s in settles] == [recovery._SETTLED_FROM_ARCHIVE]
    decisions = rows(engine, AnnotationTriage, AnnotationTriage.document_id.in_(ids))
    assert len(decisions) == 5 and all(d.status == "ok" for d in decisions)


@pytest.mark.parametrize("cause", ["read_error", "body_missing"])
@pytest.mark.parametrize("days", [0, 9])
def test_an_unreadable_archive_holds_the_documents_then_is_given_up(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, days: int, cause: str
) -> None:
    """An archive that cannot be read holds the paid call's documents while the call is within
    RECOVERY_DAYS. Round 3 advisor ruling: a read error and a missing body are different facts.
    After a read error the reply most likely still exists, so the documents are held whatever
    the call's age (an older call used to be given up and bought again); with no archived body
    the reply is gone and an older call is given up (paying again is the only way to obtain the
    data)."""
    ids = _triage_env(engine, data_root, monkeypatch)
    mock = PanelMock()
    restore = _kill_triage_storage(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    restore()
    (first,) = rows(engine, LLMCall, LLMCall.seat == "triage-gpt-6-luna")
    if days:
        _age_calls(engine, days)
    if cause == "read_error":

        def unreadable(row: LLMCall) -> Any:
            raise OSError("simulated archive read error")

        monkeypatch.setattr(recovery, "_logged_call", unreadable)
    else:  # the day's archive file is gone (read_private_bytes returns None)
        archive = data_root / first.body_path
        archive.rename(archive.with_name(archive.name + ".lost"))
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    decisions = rows(engine, AnnotationTriage, AnnotationTriage.document_id.in_(ids))
    if cause == "read_error":
        held = f"sync:{first.id}:archive_error:OSError" + (
            ":held_past_recovery_days" if days else ""
        )
        assert held in report.recovered, report.recovered
        assert len(mock.requests) == 1 and decisions == []
    elif not days:
        assert f"sync:{first.id}:body_missing" in report.recovered, report.recovered
        assert len(mock.requests) == 1 and decisions == []
    else:
        assert f"sync:{first.id}:body_missing:given_up" in report.recovered
        assert len(mock.requests) == 2 and len(decisions) == 5


# --- Round 2 P1: a transient archive read error never repeats a settled quote repair ---------


def test_a_settled_reask_is_never_bought_again_on_an_archive_read_error(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 review probe: recovery swallowed an OSError reading the successful re-ask's
    archive, treated the re-ask as absent and sent a second quote repair for the same
    annotation. The documents now wait; once the archive reads, the paid repair is used."""
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)], gate_approved=True)
    only_sources(monkeypatch, source)
    write_panel_config(
        {"seats": {"annotator": paid_seat(triage="off", mode="manual", weekly_cap=100)}}
    )
    mock = PanelMock()
    mock.annotation_quote = "Coal output collapsed."
    mock.reask_quote = GOOD_QUOTE
    restore = _kill_storage(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    (annotation_call,) = rows(engine, LLMCall, LLMCall.task == "annotation")
    (paid_reask,) = rows(engine, LLMCall, LLMCall.task == REASK_TASK)
    assert paid_reask.status == "OK" and paid_reask.body_path
    restore()
    real_read = recovery._logged_call

    def unreadable(row: LLMCall) -> Any:
        if str(row.id) == str(paid_reask.id):
            raise OSError("simulated archive read error")
        return real_read(row)

    with monkeypatch.context() as patch:
        patch.setattr(recovery, "_logged_call", unreadable)
        (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert [mock.kind(b) for b in mock.requests] == ["annotation", REASK_TASK]
    assert f"sync:{annotation_call.id}:reask_unresolved" in report.recovered, report.recovered
    assert rows(engine, Annotation, Annotation.document_id.in_(ids)) == []
    # The archive reads again: the paid re-ask is replayed, nothing is bought.
    run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert [mock.kind(b) for b in mock.requests] == ["annotation", REASK_TASK]
    stored = rows(engine, Annotation, Annotation.document_id.in_(ids))
    assert len(stored) == 5
    assert all(a.data["validation"]["reask"]["call_ids"] == [str(paid_reask.id)] for a in stored)


# --- Round 2 P1: triage restart keeps paid outputs (policy change, rejected replies) ---------


def test_a_lead_chars_change_does_not_make_a_paid_triage_call_look_changed(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 review probe: after an interruption, raising ``lead_chars`` from 200 to 400 made
    recovery render the unchanged documents differently, classify them as changed and buy them
    again. The call's policy is archived with it and the replay renders under it."""
    texts = [(f"{NEWS} {i} " * 20) for i in range(5)]
    ids = _triage_env(engine, data_root, monkeypatch, texts)
    write_panel_config(
        {"selection": {"lead_chars": 200}, "seats": {"triage-gpt-6-luna": triage_seat()}}
    )
    mock = PanelMock()
    restore = _kill_triage_storage(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    restore()
    write_panel_config(
        {"selection": {"lead_chars": 400}, "seats": {"triage-gpt-6-luna": triage_seat()}}
    )
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    assert len(mock.requests) == 1, report.recovered
    decisions = rows(engine, AnnotationTriage, AnnotationTriage.document_id.in_(ids))
    assert len(decisions) == 5 and all(d.status == "ok" for d in decisions)
    assert all(d.features["excerpt_chars"] == 200 for d in decisions)
    assert all(d.provenance["policy"]["lead_chars"] == 200 for d in decisions)


def _drop_last_result(handle: Any, kind: str, mock: PanelMock) -> Any:
    """A transport whose ``kind`` replies omit the last document's result (an invalid batch
    envelope: the provider repairs it, then gives up)."""

    def transport(request: httpx.Request) -> httpx.Response:
        response = handle(request)
        if mock.kind(mock.requests[-1]) != kind:
            return response
        reply = response.json()
        message = reply["output"][0]["content"][0]
        contents = json.loads(message["text"])
        contents["results"].pop()
        message["text"] = json.dumps(contents)
        return httpx.Response(200, json=reply)

    return httpx.MockTransport(transport)


def test_a_rejected_triage_request_is_stored_with_its_last_reply_not_bought_again(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 review probe: interrupted after three billed replies with an invalid batch
    envelope, recovery (reading only OK calls) lost the four decisions of the last reply and the
    restart bought the documents again at once."""
    ids = _triage_env(engine, data_root, monkeypatch)
    mock = PanelMock()
    real_handle = mock.handle
    mock.transport = _drop_last_result(real_handle, TRIAGE_TASK, mock)
    restore = _kill_triage_storage(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    attempts = rows(engine, LLMCall, LLMCall.seat == "triage-gpt-6-luna")
    assert len(mock.requests) == 3 and {c.status for c in attempts} == {"INVALID"}
    restore()
    mock.transport = httpx.MockTransport(real_handle)
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    assert len(mock.requests) == 3, "the rejected request was bought again in the same run"
    final = max(attempts, key=lambda c: c.attempt)
    assert f"sync:{final.id}:recovered_failed=5" in report.recovered, report.recovered
    decisions = rows(engine, AnnotationTriage, AnnotationTriage.document_id.in_(ids))
    assert len(decisions) == 5 and all(d.status == "failed" for d in decisions)
    with_raw = [d for d in decisions if d.raw_output is not None]
    assert len(with_raw) == 4 and all(d.raw_output["worth_annotating"] for d in with_raw)
    assert all(
        sorted(d.provenance["call_ids"]) == sorted(str(c.id) for c in attempts) for d in decisions
    )
    assert all("output invalid after 2 repair retries" in d.error for d in decisions)
    # Like a failed group of the live path, the documents are retried by the next run.
    run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    assert len(mock.requests) == 4
    ok = rows(engine, AnnotationTriage, AnnotationTriage.status == "ok")
    assert {d.document_id for d in ok} == set(ids)
    reserves = rows(
        engine,
        LLMCostLedger,
        LLMCostLedger.seat == "triage-gpt-6-luna",
        LLMCostLedger.entry == "reserve",
    )
    assert len(reserves) == 4


def test_a_rejected_annotation_request_is_stored_with_its_last_reply_not_bought_again(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same for an annotation request (recovery read only OK annotation calls too)."""
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)], gate_approved=True)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {"annotator": paid_seat(triage="off", mode="manual")}})
    mock = EditingMock(lambda results: results.pop())
    mock.annotation_quote = GOOD_QUOTE
    real_store = runner.store_batch_annotations

    def killed(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("errors_by_doc_id"):
            raise RuntimeError("worker killed before storing the failed group")
        return real_store(*args, **kwargs)

    monkeypatch.setattr(runner, "store_batch_annotations", killed)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert len(mock.requests) == 3
    monkeypatch.setattr(runner, "store_batch_annotations", real_store)
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert len(mock.requests) == 3, report.recovered
    assert any(line.endswith(":recovered_failed=5") for line in report.recovered)
    stored = {a.document_id: a for a in rows(engine, Annotation, Annotation.document_id.in_(ids))}
    assert len(stored) == 5 and not any(a.ok for a in stored.values())
    with_raw = [a for a in stored.values() if a.data["raw_output"] is not None]
    assert len(with_raw) == 4 and all(a.data["raw_output"]["summary_en"] for a in with_raw)
    assert all(a.data["selection"]["recovered"] is True for a in stored.values())
