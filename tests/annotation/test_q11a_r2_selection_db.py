"""Q11a Round 2: paid selection keeps the amended triage rule for gold documents (with explicit
selection provenance), and cross-family coverage below MIN_BATCH never stalls (database, fake
HTTP only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

import mi.annotation.runner as runner
from mi.annotation.panel import write_panel_config
from mi.annotation.selection import SelectionPolicy, in_overlap_sample
from mi.llm.sandbox import write_private
from tests.annotation.test_api_seats import gate, only_sources
from tests.annotation.test_q11a_r1_overlap_db import (
    TwoFamilyMock,
    annotated_by,
    bulk_seat,
    run_seats,
    sonnet_seat,
    two_family_env,
)
from tests.annotation.test_q11a_selection_db import (
    NEWS,
    PanelMock,
    hook,
    make_docs,
    make_source,
    paid_seat,
    setup_env,
    triage_seat,
)

pytestmark = pytest.mark.db


@pytest.fixture
def engine(teacher_engine: Any) -> Any:
    return teacher_engine


# --- Round 2 P1: gold membership never bypasses the paid teacher selection rule ---------------


def test_gold_documents_triage_rejected_are_not_bought_without_the_audit_sample(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 review probe: with ``triage: required`` and ``audit_fraction: 0`` the paid seat
    sent all five substantive gold documents after triage rejected them, each with
    ``audit=false``."""
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)])
    only_sources(monkeypatch, source)
    monkeypatch.setattr(runner, "_gold_ids", lambda root: frozenset(ids))
    write_panel_config(
        {
            "selection": {"audit_fraction": 0.0},
            "seats": {"annotator": paid_seat(), "triage-gpt-6-luna": triage_seat()},
        }
    )
    mock = PanelMock()
    mock.worth = {str(i): False for i in ids}
    reports = {
        r.seat: r for r in runner.run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    }
    assert reports["triage-gpt-6-luna"].completed == 5
    assert mock.sent("annotation") == [], "gold bypassed the triage rule"
    assert annotated_by(engine, "annotator") == {}
    assert reports["annotator"].reason == "fewer_than_five_missing_documents"


def test_gold_documents_follow_the_triage_rule_with_explicit_provenance(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A positive gold document is selected on its triage decision, a negative one only through
    the audit sample (flagged ``audit``): the stored selection says which (``basis``) and that
    the document is gold, never "selected because gold"."""
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(10)])
    only_sources(monkeypatch, source)
    monkeypatch.setattr(runner, "_gold_ids", lambda root: frozenset(ids[:5]))
    write_panel_config(
        {
            "selection": {"audit_fraction": 1.0},
            "seats": {"annotator": paid_seat(), "triage-gpt-6-luna": triage_seat()},
        }
    )
    mock = PanelMock()
    mock.worth = {str(i): False for i in ids[:2] + ids[5:7]}
    runner.run_panel(engine, gate=gate(), route_options_hook=hook(mock))
    stored = annotated_by(engine, "annotator")
    assert set(stored) == set(ids)  # every negative is in the (full) audit sample
    for doc_id, ann in stored.items():
        selection = ann.data["selection"]
        negative = doc_id in ids[:2] + ids[5:7]
        assert selection["gold"] is (doc_id in ids[:5])
        assert selection["basis"] == ("audit_sample" if negative else "triage_positive")
        assert selection["audit"] is negative
        assert selection["policy_version"] == "q11b-v1"


def test_a_triage_off_seat_records_its_basis(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An owner-triggered run of a paid seat with ``triage: off`` (Round 3: never on auto)."""
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)])
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {"annotator": paid_seat(triage="off", mode="manual")}})
    mock = PanelMock()
    runner.run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    assert mock.requests == []
    runner.run_panel(
        engine,
        gate=gate(),
        route_options_hook=hook(mock),
        trial_ids=tuple(ids),
        trial_seats=("annotator",),
    )
    stored = annotated_by(engine, "annotator")
    assert set(stored) == set(ids)
    assert all(a.data["selection"]["basis"] == "matched_trial" for a in stored.values())


# --- Round 2 P1: cross-family coverage below MIN_BATCH never stalls ----------------------------


def _one_sampled_fraction(ids: list[Any]) -> float:
    """An overlap fraction whose sample holds exactly one of ``ids``."""
    for n in range(1, 65537):
        fraction = n / 65536
        if sum(in_overlap_sample(i, SelectionPolicy(overlap_fraction=fraction)) for i in ids) == 1:
            return fraction
    raise AssertionError("no fraction samples exactly one document")


def test_one_sampled_document_gets_its_second_family_in_the_same_run(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 review probe: the sampled document was the Anthropic overlap seat's only
    candidate, so the seat stopped with ``fewer_than_five_missing_documents`` and never sent the
    second-family request. (Round 3: the triage-off seats run owner-triggered, in the panel's
    order.)"""
    two_family_env(data_root)
    source = make_source(engine)
    news = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)], gate_approved=True)
    only_sources(monkeypatch, source)
    fraction = _one_sampled_fraction(news)
    (sampled,) = [
        i for i in news if in_overlap_sample(i, SelectionPolicy(overlap_fraction=fraction))
    ]
    write_panel_config(
        {
            "selection": {"overlap_fraction": fraction},
            "seats": {
                "bulk": bulk_seat(),
                "second": sonnet_seat(sources=["no-such-source"], overlap=True),
            },
        }
    )
    mock = TwoFamilyMock()
    reports = run_seats(engine, mock, "bulk", "second")
    assert set(annotated_by(engine, "bulk")) == set(news)
    second = annotated_by(engine, "second")
    assert set(second) == {sampled}, (mock.families, reports)
    assert mock.families == ["openai", "anthropic"]
    selection = second[sampled].data["selection"]
    assert selection["pair_completion"] is True and selection["pair_with"] == ["openai"]
    assert selection["overlap_sample"] is True and selection["via"] == "overlap"
    # Nothing more: a second run sends no request.
    run_seats(engine, mock, "bulk", "second")
    assert mock.families == ["openai", "anthropic"]


def test_one_gold_pair_is_drained_without_an_ordinary_backlog(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second Round 2 probe: one gold document stayed with one family across runs."""
    two_family_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)], gate_approved=True)
    only_sources(monkeypatch, source)
    monkeypatch.setattr(runner, "_gold_ids", lambda root: frozenset(ids[:1]))
    write_panel_config(
        {
            "selection": {"overlap_fraction": 0.0},
            "seats": {
                "bulk": bulk_seat(),
                "second": sonnet_seat(sources=["no-such-source"], overlap=True),
            },
        }
    )
    mock = TwoFamilyMock()
    run_seats(engine, mock, "bulk", "second")
    assert len(annotated_by(engine, "bulk")) == 5
    second = annotated_by(engine, "second")
    assert set(second) == {ids[0]}, mock.families
    selection = second[ids[0]].data["selection"]
    assert selection["gold"] is True and selection["via"] == "gold"
    assert selection["basis"] == "triage_positive"


def test_an_ordinary_tail_below_min_batch_still_waits(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only owed cross-family coverage is sent below MIN_BATCH; an ordinary tail waits."""
    two_family_env(data_root)
    source = make_source(engine)
    make_docs(engine, source, [f"{NEWS} {i}" for i in range(4)], gate_approved=True)
    only_sources(monkeypatch, source)
    write_panel_config({"selection": {"overlap_fraction": 0.0}, "seats": {"bulk": bulk_seat()}})
    mock = TwoFamilyMock()
    (report,) = run_seats(engine, mock, "bulk")
    assert mock.requests == [] and report.reason == "fewer_than_five_missing_documents"


def _three_seat_env(root: Path) -> None:
    """Two annotation families and an OpenAI triage seat (gpt-6-luna)."""
    two_family_env(root)
    price = {"input": 2.0, "cache_read": 0.1, "cache_write": 2.0, "output": 10.0}
    write_private(
        root,
        "etc/llm_pricing.yaml",
        yaml.safe_dump(
            {
                "version": 1,
                "effective_date": "2026-11-18",
                "currency": "USD",
                "unit": "per_1m_tokens",
                "providers": {
                    "openai": {"gpt-6.1-terra": price, "gpt-6.2-sol": price, "gpt-6-luna": price},
                    "anthropic": {"claude-sonnet-5-5": price},
                },
            }
        ),
    )


def test_a_pair_completion_still_needs_the_seats_triage_rule(
    engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A triage-off seat annotated a gold document that triage rejected: the ``triage:
    required`` overlap seat of the other family does not complete that pair (outside the audit
    sample), and completes the one triage accepted."""
    _three_seat_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(5)])
    only_sources(monkeypatch, source)
    monkeypatch.setattr(runner, "_gold_ids", lambda root: frozenset(ids[:2]))
    write_panel_config(
        {
            "selection": {"overlap_fraction": 0.0, "audit_fraction": 0.0},
            "seats": {
                "bulk": bulk_seat(),
                "second": paid_seat(  # triage: required (the paid API seat default)
                    provider="anthropic",
                    model="claude-sonnet-5-5",
                    sources=["no-such-source"],
                    overlap=True,
                ),
                "triage-gpt-6-luna": triage_seat(),
            },
        }
    )
    mock = TwoFamilyMock()
    mock.worth = {str(ids[0]): False}
    runner.run_panel(
        engine,
        gate=gate(),
        route_options_hook=hook(mock),
        trial_ids=tuple(ids),
        trial_seats=("bulk",),
    )
    runner.run_panel(engine, gate=gate(), route_options_hook=hook(mock))  # triager, second
    assert set(annotated_by(engine, "bulk")) == set(ids)
    second = annotated_by(engine, "second")
    assert set(second) == {ids[1]}, mock.families
    selection = second[ids[1]].data["selection"]
    assert selection["basis"] == "triage_positive" and selection["pair_completion"] is True
