"""Q11a x Q9d integration: sync recovery for a seat that is now ``delivery: batch`` replays the paid
reply a killed sync run left unstored, but makes no synchronous quote re-ask: a batch seat never
calls synchronously (Q9d), and batch delivery makes no re-ask (database, fake HTTP only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import mi.annotation.runner as runner
from mi.annotation.panel import write_panel_config
from mi.annotation.runner import REASK_TASK, run_panel
from mi.db.models import Annotation
from tests.annotation.test_api_seats import gate
from tests.annotation.test_q11a_r1_runner_db import GOOD_QUOTE, _seat_only
from tests.annotation.test_q11a_selection_db import PanelMock, hook, paid_seat, rows

pytestmark = pytest.mark.db


@pytest.fixture
def engine(teacher_engine: Any) -> Any:
    return teacher_engine


def test_a_seat_switched_to_batch_makes_no_synchronous_reask_in_recovery(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = _seat_only(monkeypatch, engine, data_root)
    mock = PanelMock()
    mock.annotation_quote = "Coal output collapsed."  # not in the document: needs a re-ask
    mock.reask_quote = GOOD_QUOTE
    real_reask = runner.reask_failing_quotes

    def killed(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("worker killed before the re-ask")

    monkeypatch.setattr(runner, "reask_failing_quotes", killed)
    with pytest.raises(RuntimeError, match="before the re-ask"):
        run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    monkeypatch.setattr(runner, "reask_failing_quotes", real_reask)
    # The owner switches the seat to provider Batch APIs (same cell identity).
    write_panel_config(
        {"seats": {"annotator": paid_seat(triage="off", mode="manual", delivery="batch")}}
    )
    (report,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    # The paid reply is stored from the call log; no synchronous re-ask is bought.
    assert [mock.kind(b) for b in mock.requests] == ["annotation"], report
    assert REASK_TASK not in {mock.kind(b) for b in mock.requests}
    stored = rows(engine, Annotation, Annotation.document_id.in_(ids))
    assert len(stored) == 5 and all(a.ok for a in stored)
    assert all(a.data["validation"]["dropped_entities"] == 1 for a in stored)
    assert all(a.data["validation"]["reask"]["status"] == "failed" for a in stored)
    assert all(a.data["selection"]["recovered"] is True for a in stored)
