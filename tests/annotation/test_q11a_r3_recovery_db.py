"""Q11a Round 3 (advisor ruling): sync recovery never buys a settled paid reply again. An OK reply
that does not split by document id is stored as the live path stores that failed group, an old
call whose documents have no text hash is still found pending, and an unreadable settled quote
repair is held after a read error whatever its age (database, fake HTTP only)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from sqlalchemy import update

import mi.annotation.runner as runner
import mi.annotation.sync_recovery as recovery
from mi.annotation.panel import write_panel_config
from mi.annotation.runner import REASK_TASK, run_panel
from mi.annotation.triage import TRIAGE_TASK
from mi.db.models import Annotation, AnnotationTriage, Document, ExtractionRun, LLMCall
from tests.annotation.test_api_seats import gate, only_sources
from tests.annotation.test_q11a_r1_runner_db import GOOD_QUOTE, _kill_storage
from tests.annotation.test_q11a_r2_recovery_db import _age_calls, _kill_triage_storage, _triage_env
from tests.annotation.test_q11a_selection_db import (
    NEWS,
    PanelMock,
    hook,
    make_docs,
    make_source,
    paid_seat,
    rows,
    setup_env,
)

pytestmark = pytest.mark.db


@pytest.fixture
def engine(teacher_engine: Any) -> Any:
    return teacher_engine


@pytest.mark.parametrize("before_repair", [False, True])
def test_recovery_replays_paid_summary_repair_without_buying_it_again(
    engine: Any, data_root: Any, monkeypatch: pytest.MonkeyPatch, before_repair: bool
) -> None:
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)], gate_approved=True)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {"annotator": paid_seat(triage="off", mode="manual")}})
    mock = PanelMock()
    mock.annotation_quote = GOOD_QUOTE

    def handle(request: httpx.Request) -> httpx.Response:
        response = mock.handle(request).json()
        body = json.loads(request.content)
        summary_call = "TASK: annotation_summary_reask" in mock.text_of(body)
        message = response["output"][0]["content"][0]
        payload = json.loads(message["text"])
        for item in payload["results"]:
            if summary_call:
                item["result"] = {"summary_en": "Exporters' payments fell below normal."}
            else:
                item["result"]["summary_en"] = (
                    "Exporters' payments fell below normal. More news. Third sentence."
                )
        message["text"] = json.dumps(payload)
        return httpx.Response(200, json=response)

    mock.transport = httpx.MockTransport(handle)
    restore = _kill_storage(monkeypatch)
    original_reask = runner.reask_long_summaries
    if before_repair:

        def interrupted(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("worker killed before repair")

        monkeypatch.setattr(runner, "reask_long_summaries", interrupted)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert len(mock.requests) == (1 if before_repair else 2)
    restore()
    monkeypatch.setattr(runner, "reask_long_summaries", original_reask)
    run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert len(mock.requests) == 2
    stored = rows(engine, Annotation, Annotation.document_id.in_(ids))
    assert len(stored) == 5 and all(a.ok for a in stored)
    for ann in stored:
        assert ann.summary_en == "Exporters' payments fell below normal."
        assert ann.data["validation"]["entities_kept"] == 1
        assert ann.data["raw_output"]["summary_en"].endswith("Third sentence.")


def _duplicate_last_id(handle: Any) -> httpx.MockTransport:
    """Replies whose last result repeats the first document id: the reply passes the batch JSON
    schema (it has no uniqueness rule), the provider logs it ``OK``, and the split by document
    id fails (``BatchSplitError``)."""

    def transport(request: httpx.Request) -> httpx.Response:
        reply = handle(request).json()
        message = reply["output"][0]["content"][0]
        payload = json.loads(message["text"])
        payload["results"][-1]["doc_id"] = payload["results"][0]["doc_id"]
        message["text"] = json.dumps(payload)
        return httpx.Response(200, json=reply)

    return httpx.MockTransport(transport)


def _the_archived_reply(run: ExtractionRun) -> None:
    results = run.raw_json["results"]
    assert len(results) == 5 and len({r["doc_id"] for r in results}) == 4


# --- Round 3: an OK reply with duplicate document ids -----------------------------------------


def test_a_settled_duplicate_id_triage_reply_is_stored_failed_not_bought_again(
    engine: Any, data_root: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 3 review probe: a five-entry triage reply with four distinct ids was logged ``OK``;
    after an interruption before storage, recovery noted ``invalid:BatchSplitError``, stored
    nothing and sent the same five documents again. It is now stored as the live path stores the
    failed group (five failed decisions, the call id, the reply as the run's raw_json, no
    per-document raw output: nothing is salvaged from a misattributed reply), and the documents
    wait for the next run, which retries them."""
    ids = _triage_env(engine, data_root, monkeypatch)
    mock = PanelMock()
    real_handle = mock.handle
    mock.transport = _duplicate_last_id(real_handle)
    restore = _kill_triage_storage(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    (first,) = rows(engine, LLMCall, LLMCall.task == TRIAGE_TASK)
    assert first.status == "OK" and len(mock.requests) == 1
    restore()
    mock.transport = httpx.MockTransport(real_handle)
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    assert len(mock.requests) == 1, report.recovered  # nothing bought in the recovery run
    assert f"sync:{first.id}:recovered_failed=5:BatchSplitError" in report.recovered
    decisions = rows(engine, AnnotationTriage, AnnotationTriage.document_id.in_(ids))
    assert len(decisions) == 5 and all(d.status == "failed" for d in decisions)
    assert all(d.raw_output is None and d.worth_annotating is None for d in decisions)
    assert all("duplicate result for document" in (d.error or "") for d in decisions)
    assert all(d.provenance["call_ids"] == [str(first.id)] for d in decisions)
    (run,) = rows(engine, ExtractionRun, ExtractionRun.id == decisions[0].extraction_run_id)
    _the_archived_reply(run)
    assert sorted(map(str, run.document_ids)) == sorted(map(str, ids))
    # Like a failed group of the live path, the next run retries the documents (and does not
    # replay the stored call again).
    (retry,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    assert len(mock.requests) == 2, retry.recovered
    assert not any("recovered" in line for line in retry.recovered), retry.recovered
    ok = rows(
        engine,
        AnnotationTriage,
        AnnotationTriage.document_id.in_(ids),
        AnnotationTriage.status == "ok",
    )
    assert {d.document_id for d in ok} == set(ids)


def test_a_settled_duplicate_id_annotation_reply_is_stored_failed_not_bought_again(
    engine: Any, data_root: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The annotation replay had the same split-error path."""
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)], gate_approved=True)
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {"annotator": paid_seat(triage="off", mode="manual")}})
    mock = PanelMock()
    real_handle = mock.handle
    mock.transport = _duplicate_last_id(real_handle)
    real_store = runner.store_batch_annotations

    def killed(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("worker killed before storing the paid group")

    monkeypatch.setattr(runner, "store_batch_annotations", killed)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    (first,) = rows(engine, LLMCall, LLMCall.task == "annotation")
    assert first.status == "OK" and len(mock.requests) == 1
    monkeypatch.setattr(runner, "store_batch_annotations", real_store)
    mock.transport = httpx.MockTransport(real_handle)
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert len(mock.requests) == 1, report.recovered
    assert f"sync:{first.id}:recovered_failed=5:BatchSplitError" in report.recovered
    stored = rows(engine, Annotation, Annotation.document_id.in_(ids))
    assert len(stored) == 5 and not any(a.ok for a in stored)
    assert all(a.status == "failed" and "duplicate result" in (a.error or "") for a in stored)
    assert all(a.data["raw_output"] is None for a in stored)
    assert all(a.data["selection"]["recovered"] is True for a in stored)
    (run,) = rows(engine, ExtractionRun, ExtractionRun.id == stored[0].extraction_run_id)
    _the_archived_reply(run)
    assert run.provenance["call_ids"] == [str(first.id)]
    assert sorted(map(str, run.document_ids)) == sorted(map(str, ids))
    (retry,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert len(mock.requests) == 2 and retry.completed == 5, retry
    ok = [a for a in rows(engine, Annotation, Annotation.document_id.in_(ids)) if a.ok]
    assert {a.document_id for a in ok} == set(ids)


# --- Round 3: an old archived reply for documents without a text hash ---------------------------


def _without_text_hashes(engine: Any, ids: list[Any]) -> None:
    with engine.begin() as conn:
        conn.execute(update(Document).where(Document.id.in_(ids)).values(text_sha256=None))


def test_an_old_triage_reply_for_documents_without_a_text_hash_is_replayed(
    engine: Any, data_root: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 3 review probe: nine days after an interrupted triage call for five unchanged
    documents with no text hash, the pending check compared NULL = NULL (never true), so the
    archived reply was skipped and the documents were bought again."""
    ids = _triage_env(engine, data_root, monkeypatch)
    _without_text_hashes(engine, ids)
    mock = PanelMock()
    restore = _kill_triage_storage(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    restore()
    (first,) = rows(engine, LLMCall, LLMCall.task == TRIAGE_TASK)
    assert all(ref["text_sha256"] is None for ref in first.document_refs)
    _age_calls(engine)
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    assert len(mock.requests) == 1, report.recovered
    assert f"sync:{first.id}:recovered=5" in report.recovered, report.recovered
    decisions = rows(engine, AnnotationTriage, AnnotationTriage.document_id.in_(ids))
    assert len(decisions) == 5 and all(d.status == "ok" for d in decisions)
    assert all(d.provenance["call_ids"] == [str(first.id)] for d in decisions)


def test_an_old_annotation_reply_for_documents_without_a_text_hash_is_replayed(
    engine: Any, data_root: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)], gate_approved=True)
    only_sources(monkeypatch, source)
    _without_text_hashes(engine, ids)
    write_panel_config({"seats": {"annotator": paid_seat(triage="off", mode="manual")}})
    mock = PanelMock()
    restore = _kill_storage(monkeypatch)
    with pytest.raises(RuntimeError, match="worker killed"):
        run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    restore()
    (first,) = rows(engine, LLMCall, LLMCall.task == "annotation")
    assert all(ref["text_sha256"] is None for ref in first.document_refs)
    _age_calls(engine)
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert len(mock.requests) == 1, report.recovered
    assert f"sync:{first.id}:recovered=5" in report.recovered, report.recovered
    stored = rows(engine, Annotation, Annotation.document_id.in_(ids))
    assert len(stored) == 5 and all(a.ok for a in stored)


# --- Round 3: an unreadable settled quote repair is held or given up by cause --------------------


@pytest.mark.parametrize("cause", ["read_error", "body_missing"])
@pytest.mark.parametrize("days", [0, 9])
def test_a_settled_reask_that_cannot_be_read_is_held_or_given_up_by_cause(
    engine: Any, data_root: Any, monkeypatch: pytest.MonkeyPatch, days: int, cause: str
) -> None:
    """Round 3 review probe (both reviewers): a temporary ``OSError`` reading a nine-day-old
    settled quote repair triggered a second repair for the same annotation (the hold applied
    only within RECOVERY_DAYS). A read error now holds the documents whatever the call's age and
    the paid repair is used once the archive reads again; a missing body holds them within
    RECOVERY_DAYS, and after that the repair is gone and is made again, once."""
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
    assert paid_reask.status == "OK"
    restore()
    if days:
        _age_calls(engine, days)
    real_read = recovery._logged_call

    def unreadable(row: LLMCall) -> Any:
        if str(row.id) == str(paid_reask.id):
            if cause == "read_error":
                raise OSError("simulated transient archive read error")
            return None  # the archive holds no record of the repair
        return real_read(row)

    with monkeypatch.context() as patch:
        patch.setattr(recovery, "_logged_call", unreadable)
        (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    kinds = [mock.kind(body) for body in mock.requests]
    if cause == "body_missing" and days:
        assert kinds == ["annotation", REASK_TASK, REASK_TASK], report.recovered
        (again,) = rows(engine, LLMCall, LLMCall.task == REASK_TASK, LLMCall.id != paid_reask.id)
        stored = rows(engine, Annotation, Annotation.document_id.in_(ids))
        assert len(stored) == 5 and all(a.ok for a in stored)
        assert all(a.data["validation"]["reask"]["call_ids"] == [str(again.id)] for a in stored)
        return
    assert kinds == ["annotation", REASK_TASK], report.recovered  # no second repair
    assert f"sync:{annotation_call.id}:reask_unresolved" in report.recovered, report.recovered
    assert rows(engine, Annotation, Annotation.document_id.in_(ids)) == []
    # The archive reads again: the paid repair is replayed and nothing is bought.
    run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert [mock.kind(body) for body in mock.requests] == ["annotation", REASK_TASK]
    stored = rows(engine, Annotation, Annotation.document_id.in_(ids))
    assert len(stored) == 5 and all(a.ok for a in stored)
    assert all(a.data["validation"]["reask"]["call_ids"] == [str(paid_reask.id)] for a in stored)
