"""Q11e sync recovery across the v4 template upgrade, using fake HTTP and real storage."""

from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from sqlalchemy import Engine

from mi.annotation import runner
from mi.annotation.prompts import ARCHIVED_ANNOTATION_CONTRACTS, CURRENT_ANNOTATION_CONTRACT
from mi.annotation.runner import REASK_TASK, run_panel
from mi.db.models import Annotation, LLMCall
from tests.annotation.test_api_seats import gate
from tests.annotation.test_q11a_r1_runner_db import (
    GOOD_QUOTE,
    EditingMock,
    _kill_storage,
    _seat_only,
)
from tests.annotation.test_q11a_r2_recovery_db import _age_calls
from tests.annotation.test_q11a_selection_db import PanelMock, hook, rows

pytestmark = pytest.mark.db
ARCHIVED_V4 = ARCHIVED_ANNOTATION_CONTRACTS[0]


@pytest.fixture
def docs_with_archived_v4_cells(
    teacher_engine: Engine, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> list[UUID]:
    ids = _seat_only(monkeypatch, teacher_engine, data_root)
    mock = PanelMock()
    mock.annotation_quote = GOOD_QUOTE
    with monkeypatch.context() as old_run:
        old_run.setattr(runner, "CURRENT_ANNOTATION_CONTRACT", ARCHIVED_V4)
        (report,) = run_panel(
            teacher_engine, gate=gate(), route_options_hook=hook(mock), seat="annotator"
        )
    assert report.completed == 5
    stored = rows(teacher_engine, Annotation, Annotation.document_id.in_(ids))
    assert len(stored) == 5 and all(
        a.ok and a.template_sha == ARCHIVED_V4.template_sha for a in stored
    )
    return ids


@pytest.mark.parametrize("days", [0, 30], ids=["recent", "past_recovery_window"])
def test_current_v4_reply_is_recovered_over_stored_archived_v4(
    teacher_engine: Engine,
    docs_with_archived_v4_cells: list[UUID],
    monkeypatch: pytest.MonkeyPatch,
    days: int,
) -> None:
    engine, ids = teacher_engine, docs_with_archived_v4_cells
    mock = PanelMock()
    mock.annotation_quote = GOOD_QUOTE
    with monkeypatch.context() as crashed:
        _kill_storage(crashed)
        with pytest.raises(RuntimeError, match="worker killed"):
            run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert len(mock.requests) == 1
    if days:
        _age_calls(engine, days)

    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")

    assert len(mock.requests) == 1, report.recovered
    assert report.completed == 5
    assert len(report.recovered) == 1 and report.recovered[0].endswith(":recovered=5")
    current = rows(
        engine,
        Annotation,
        Annotation.document_id.in_(ids),
        Annotation.template_sha == CURRENT_ANNOTATION_CONTRACT.template_sha,
    )
    assert len(current) == 5 and all(a.ok and a.data["selection"]["recovered"] for a in current)


def test_rejected_current_v4_reply_is_recovered_over_stored_archived_v4(
    teacher_engine: Engine,
    docs_with_archived_v4_cells: list[UUID],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, ids = teacher_engine, docs_with_archived_v4_cells
    mock = EditingMock(lambda results: results.pop())
    mock.annotation_quote = GOOD_QUOTE

    def killed(*args: Any, **kwargs: Any) -> None:
        assert kwargs["errors_by_doc_id"]
        raise RuntimeError("worker killed before storing failed annotations")

    with monkeypatch.context() as crashed:
        crashed.setattr(runner, "store_batch_annotations", killed)
        with pytest.raises(RuntimeError, match="worker killed"):
            run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert len(mock.requests) == 3
    _age_calls(engine, days=30)

    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")

    assert len(mock.requests) == 3, report.recovered
    assert len(report.recovered) == 1 and report.recovered[0].endswith(":recovered_failed=5")
    current = rows(
        engine,
        Annotation,
        Annotation.document_id.in_(ids),
        Annotation.template_sha == CURRENT_ANNOTATION_CONTRACT.template_sha,
    )
    assert len(current) == 5 and all(not a.ok for a in current)
    assert sum(a.data["raw_output"] is not None for a in current) == 4


@pytest.mark.parametrize(
    ("limit", "logged_reask"),
    [(5, False), (None, False), (5, True)],
    ids=["bounded_without_reask", "unbounded_without_reask", "bounded_with_logged_reask"],
)
def test_archived_v4_replay_preserves_current_limit_and_only_reuses_logged_repairs(
    teacher_engine: Engine,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: int | None,
    logged_reask: bool,
) -> None:
    engine = teacher_engine
    ids = _seat_only(monkeypatch, engine, data_root)
    mock = PanelMock()
    mock.annotation_quote = "Coal output collapsed."
    mock.reask_quote = GOOD_QUOTE

    def killed(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("worker killed before the re-ask")

    with monkeypatch.context() as crashed:
        crashed.setattr(runner, "CURRENT_ANNOTATION_CONTRACT", ARCHIVED_V4)
        if logged_reask:
            _kill_storage(crashed)
        else:
            crashed.setattr(runner, "reask_failing_quotes", killed)
        with pytest.raises(RuntimeError, match="worker killed"):
            run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    initial_kinds = ["annotation", REASK_TASK] if logged_reask else ["annotation"]
    assert [mock.kind(body) for body in mock.requests] == initial_kinds
    (archived_call,) = rows(engine, LLMCall, LLMCall.task == "annotation")
    mock.annotation_quote = GOOD_QUOTE

    (report,) = run_panel(
        engine, gate=gate(), route_options_hook=hook(mock), seat="annotator", limit=limit
    )

    assert [mock.kind(body) for body in mock.requests] == [*initial_kinds, "annotation"]
    assert report.completed == 5
    assert f"sync:{archived_call.id}:recovered_archived=5" in report.recovered
    stored = rows(engine, Annotation, Annotation.document_id.in_(ids))
    current = [a for a in stored if a.template_sha == CURRENT_ANNOTATION_CONTRACT.template_sha]
    archived = [a for a in stored if a.template_sha == ARCHIVED_V4.template_sha]
    assert len(current) == len(archived) == 5 and all(a.ok for a in stored)
    for ann in archived:
        validation = ann.data["validation"]
        if logged_reask:
            assert validation["reask"]["recovered"] is True
            assert validation["reask"]["fixed"] == [0]
            assert ann.data["annotation"]["entities"][0]["evidence_quote"] == GOOD_QUOTE
        else:
            assert validation["dropped_entities"] == 1
