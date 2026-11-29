"""Q11a Round 3 (advisor ruling): small tails never strand triage or cross-family coverage. The gate
is asked for a one-document group; a tail below MIN_BATCH (the whole remaining backlog, or the
whole remaining allowance down to one document) is sent when it owes cross-family coverage, and a
triage seat sends any tail. Ordinary annotation tails still wait (database, fake HTTP only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import mi.annotation.runner as runner
from mi.annotation.panel import write_panel_config
from mi.annotation.triage import TRIAGE_TASK
from mi.db.models import AnnotationTriage
from tests.annotation.test_api_seats import gate, only_sources
from tests.annotation.test_q11a_r1_overlap_db import (
    TwoFamilyMock,
    annotated_by,
    bulk_seat,
    run_seats,
    sonnet_seat,
    two_family_env,
)
from tests.annotation.test_q11a_r2_selection_db import _one_sampled_fraction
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


def _llm_decisions(engine: Any, ids: list[Any]) -> list[AnnotationTriage]:
    return rows(
        engine,
        AnnotationTriage,
        AnnotationTriage.document_id.in_(ids),
        AnnotationTriage.stage == "llm",
    )


# --- annotation: a tail owing cross-family coverage, down to one document ------------------------


@pytest.mark.parametrize("remaining_via_cap", [True, False], ids=["weekly-cap-1", "limit-6"])
def test_overlap_uses_the_one_document_its_allowance_leaves(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, remaining_via_cap: bool
) -> None:
    """Round 3 review probe (fallback reviewer): a second-family seat with a weekly cap of one
    was blocked before selection because the gate asked for five documents; with ``--limit 6``
    and a batch size of five it completed five pairs and left the sixth pending because the
    tail had to be smaller than the allowance."""
    two_family_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(6)], gate_approved=True)
    only_sources(monkeypatch, source)
    monkeypatch.setattr(runner, "_gold_ids", lambda root: frozenset(ids))
    write_panel_config({"seats": {"bulk": bulk_seat()}})
    mock = TwoFamilyMock()
    runner.run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="bulk")
    assert len(annotated_by(engine, "bulk")) == 6
    write_panel_config(
        {
            "seats": {
                "second": sonnet_seat(
                    sources=["no-such-source"],
                    overlap=True,
                    batch_size=5,
                    weekly_cap=1 if remaining_via_cap else 100,
                )
            }
        }
    )
    (report,) = runner.run_panel(
        engine,
        gate=gate(),
        route_options_hook=hook(mock),
        seat="second",
        limit=None if remaining_via_cap else 6,
    )
    expected = 1 if remaining_via_cap else 6
    assert len(annotated_by(engine, "second")) == expected, (report, mock.families)
    assert len(mock.ids(mock.requests[-1])) == 1  # the one-document tail
    if remaining_via_cap:  # then the weekly cap stops the seat, as before
        assert (report.status, report.reason) == ("blocked", "weekly_cap_exhausted")


def test_one_overlap_pair_with_one_weekly_slot(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 3 review probe (primary reviewer): the second-family seat owed one sampled document
    and had one document left under its weekly cap, and returned ``weekly_cap_exhausted`` with
    zero calls."""
    two_family_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)], gate_approved=True)
    only_sources(monkeypatch, source)
    write_panel_config(
        {
            "selection": {"overlap_fraction": _one_sampled_fraction(ids)},
            "seats": {
                "bulk": bulk_seat(),
                "second": sonnet_seat(sources=["no-such-source"], overlap=True, weekly_cap=1),
            },
        }
    )
    mock = TwoFamilyMock()
    reports = run_seats(engine, mock, "bulk", "second")
    assert len(annotated_by(engine, "bulk")) == 5
    assert len(annotated_by(engine, "second")) == 1, reports
    assert mock.families == ["openai", "anthropic"]


def test_an_ordinary_seat_with_fewer_than_five_left_still_stops_on_its_cap(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one-document gate request serves a tail owing coverage only: a seat with three
    documents left under its weekly cap and no coverage owed sends nothing and stops on the cap,
    as before."""
    setup_env(data_root)
    source = make_source(engine)
    make_docs(engine, source, [f"{NEWS} {i}" for i in range(8)], gate_approved=True)
    only_sources(monkeypatch, source)
    write_panel_config(
        {
            "selection": {"overlap_fraction": 0.0},
            "seats": {"annotator": paid_seat(triage="off", mode="manual", weekly_cap=8)},
        }
    )
    mock = PanelMock()
    (first,) = runner.run_panel(
        engine, gate=gate(), route_options_hook=hook(mock), seat="annotator", limit=5
    )
    assert first.completed == 5 and len(mock.requests) == 1
    (report,) = runner.run_panel(
        engine, gate=gate(), route_options_hook=hook(mock), seat="annotator"
    )
    assert len(mock.requests) == 1, report
    assert (report.status, report.reason, report.completed) == (
        "blocked",
        "weekly_cap_exhausted",
        0,
    )


def test_a_batch_size_below_five_still_blocks_ordinary_work(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_env(data_root)
    source = make_source(engine)
    make_docs(engine, source, [f"{NEWS} {i}" for i in range(6)], gate_approved=True)
    only_sources(monkeypatch, source)
    write_panel_config(
        {
            "selection": {"overlap_fraction": 0.0},
            "seats": {"annotator": paid_seat(triage="off", mode="manual", batch_size=3)},
        }
    )
    mock = PanelMock()
    (report,) = runner.run_panel(
        engine, gate=gate(), route_options_hook=hook(mock), seat="annotator"
    )
    assert mock.requests == []
    assert (report.status, report.reason) == ("blocked", "batch_size_exceeded")


# --- triage: any tail, down to one document --------------------------------------------------------


def test_a_lone_gold_document_is_triaged_and_then_annotated(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 3 review probe (primary reviewer): a lone substantive gold document returned
    ``fewer_than_five_missing_documents`` from triage, leaving it ineligible for every paid
    annotation seat. The triage seat sends the one-document tail, and the paid seat then sends
    the gold document its family lacks."""
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [NEWS])
    only_sources(monkeypatch, source)
    monkeypatch.setattr(runner, "_gold_ids", lambda root: frozenset(ids))
    write_panel_config({"seats": {"triage-gpt-6-luna": triage_seat(), "annotator": paid_seat()}})
    mock = PanelMock()
    reports = {
        r.seat: r for r in runner.run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    }
    assert mock.sent(TRIAGE_TASK) == [str(ids[0])], reports
    (decision,) = _llm_decisions(engine, ids)
    assert decision.status == "ok" and decision.worth_annotating is True
    assert mock.sent("annotation") == [str(ids[0])], reports
    stored = annotated_by(engine, "annotator")
    assert set(stored) == {ids[0]}
    selection = stored[ids[0]].data["selection"]
    assert selection["basis"] == "triage_positive" and selection["gold"] is True


@pytest.mark.parametrize("remaining_via_cap", [True, False], ids=["weekly-cap-1", "limit-6"])
def test_a_triage_tail_uses_the_whole_allowance_down_to_one_document(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, remaining_via_cap: bool
) -> None:
    """Equal allowance: a one-document triage tail whose allowance is exactly one (a weekly cap
    of one with a larger backlog, or the sixth document under ``--limit 6`` at a batch size of
    five) is sent; a tail no longer has to be smaller than the allowance."""
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(3 if remaining_via_cap else 6)])
    only_sources(monkeypatch, source)
    cap = {"weekly_cap": 1} if remaining_via_cap else {"batch_size": 5}
    write_panel_config({"seats": {"triage-gpt-6-luna": triage_seat(**cap)}})
    mock = PanelMock()
    (report,) = runner.run_panel(
        engine, gate=gate(), route_options_hook=hook(mock), limit=None if remaining_via_cap else 6
    )
    sizes = [len(mock.ids(body)) for body in mock.requests]
    decisions = _llm_decisions(engine, ids)
    if remaining_via_cap:
        assert sizes == [1] and len(decisions) == 1, report
        assert (report.status, report.reason) == ("blocked", "weekly_cap_exhausted")
    else:
        assert sizes == [5, 1] and len(decisions) == 6, report
        assert {d.document_id for d in decisions} == set(ids)
    assert all(d.status == "ok" for d in decisions)
