import json
from pathlib import Path
from typing import Any

import pytest

from mi.annotation.panel import write_panel_config
from mi.annotation.runner import run_panel
from mi.db.models import AnnotationTriage
from tests.annotation.test_api_seats import gate, only_sources
from tests.annotation.test_q11a_selection_db import (
    PanelMock,
    hook,
    make_docs,
    make_source,
    rows,
    setup_env,
    triage_seat,
)

pytestmark = pytest.mark.db
CASES = json.loads((Path(__file__).parent / "fixtures/triage_financing_cases.json").read_text())


def test_gate_financing_forward_and_unchanged_yes(
    teacher_engine: Any, data_root: Path, monkeypatch: Any
):
    setup_env(data_root)
    source = make_source(teacher_engine)
    ids = make_docs(teacher_engine, source, [CASES[0]["text"], CASES[1]["text"], CASES[0]["text"]])
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {"triage-gpt-6-luna": triage_seat()}})
    mock = PanelMock()
    mock.worth = {str(ids[0]): False, str(ids[1]): False, str(ids[2]): True}
    run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock))
    decisions = {
        d.document_id: d
        for d in rows(teacher_engine, AnnotationTriage, AnnotationTriage.stage == "llm")
    }
    assert decisions[ids[0]].worth_annotating
    assert decisions[ids[0]].features["review"]["forward_reason"] == "financing_terms"
    assert not decisions[ids[1]].worth_annotating
    assert decisions[ids[2]].worth_annotating
    assert not decisions[ids[2]].features.get("review", {}).get("forward_reason")


def test_high_confidence_execution_term_audited(
    teacher_engine: Any, data_root: Path, monkeypatch: Any
):
    setup_env(data_root)
    source = make_source(teacher_engine)
    ids = make_docs(teacher_engine, source, ["Custody ISIN RU000A1090N4. " + "Long text. " * 400])
    only_sources(monkeypatch, source)
    names = ("triage-gpt-6-luna", "triage-claude-haiku-5-5")
    write_panel_config(
        {"selection": {"triage_audit_fraction": 0.0}, "seats": {n: triage_seat() for n in names}}
    )
    mock = PanelMock()
    mock.worth = {str(ids[0]): False}
    for name in names:
        run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock), seat=name)
    decisions = rows(teacher_engine, AnnotationTriage, AnnotationTriage.stage == "llm")
    assert {d.seat for d in decisions} == set(names)
    gate_row = next(d for d in decisions if d.seat == names[0])
    assert gate_row.features["review"]["sampled_reason"] == "high_confidence_execution_terms"


def test_forwarded_gate_no_is_not_audited(teacher_engine: Any, data_root: Path, monkeypatch: Any):
    setup_env(data_root)
    source = make_source(teacher_engine)
    ids = make_docs(teacher_engine, source, [CASES[0]["text"]])
    only_sources(monkeypatch, source)
    names = ("triage-gpt-6-luna", "triage-claude-haiku-5-5")
    write_panel_config(
        {"selection": {"triage_audit_fraction": 1.0}, "seats": {n: triage_seat() for n in names}}
    )
    mock = PanelMock()
    mock.worth = {str(ids[0]): False}
    for name in names:
        run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock), seat=name)
    decisions = rows(teacher_engine, AnnotationTriage, AnnotationTriage.stage == "llm")
    assert [d.seat for d in decisions] == [names[0]]
    assert decisions[0].features["review"]["sampled_reason"] == "deterministic_sample"


@pytest.mark.parametrize(
    "selection", [{"triage_audit_fraction": 1.0}, {"triage_audit_sources": ["test-source"]}]
)
@pytest.mark.parametrize(
    "body",
    [
        pytest.param("Contents\nMarkets ........ 7\n", id="toc"),
        pytest.param(
            "Report Title\n2024\n\nContents\n1. Chapter One 3\n2. Chapter Two 5\n"
            "3. Chapter Three 7\n\nDisclaimer\n" + "For information only.\n" * 2000,
            id="toc-and-disclaimer-beyond-scan",
        ),
    ],
)
def test_front_matter_forward_is_not_audited(
    teacher_engine: Any, data_root: Path, monkeypatch: Any, selection: dict, body: str
):
    setup_env(data_root)
    source = make_source(teacher_engine)
    selection["triage_audit_sources"] = [source.slug] if "triage_audit_sources" in selection else []
    ids = make_docs(teacher_engine, source, [body])
    only_sources(monkeypatch, source)
    names = ("triage-gpt-6-luna", "triage-claude-haiku-5-5")
    write_panel_config({"selection": selection, "seats": {n: triage_seat() for n in names}})
    mock = PanelMock()
    mock.worth = {str(ids[0]): False}
    for name in names:
        run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock), seat=name)
    decisions = rows(teacher_engine, AnnotationTriage, AnnotationTriage.stage == "llm")
    assert [d.seat for d in decisions] == [names[0]]
    assert decisions[0].features["review"]["forward_reason"] == "front_matter"
    assert decisions[0].features["input_meta"]["front_matter_only"] is True
    assert decisions[0].features["input_meta"]["lead_offset"] == 0
    assert decisions[0].worth_annotating is True
    assert decisions[0].raw_output["worth_annotating"] is False


def test_forwarded_sample_appears_in_trial_export(teacher_engine, data_root, monkeypatch):
    from uuid import uuid4

    from mi.annotation.trial import export_triage_trial

    setup_env(data_root)
    source = make_source(teacher_engine)
    ids = make_docs(teacher_engine, source, [CASES[0]["text"]])
    only_sources(monkeypatch, source)
    name = "triage-gpt-6-luna"
    write_panel_config(
        {"selection": {"triage_audit_fraction": 1.0}, "seats": {name: triage_seat()}}
    )
    mock = PanelMock()
    mock.worth = {str(ids[0]): False}
    run_id = str(uuid4())
    run_panel(
        teacher_engine,
        gate=gate(),
        route_options_hook=hook(mock),
        trial_ids=tuple(ids),
        trial_seats=(name,),
        trial_task="triage",
        trial_run_id=run_id,
    )
    path = data_root / "forwarded-sample-export"
    assert export_triage_trial(teacher_engine, run_id, path) == 1
    decision = json.loads(next(path.glob("*.json")).read_text())["triage"]
    assert decision["review"]["forward_reason"] == "financing_terms"
    assert decision["review"]["sampled_reason"] == "deterministic_sample"
    assert decision["review"]["sampled_gate_no"] is False


@pytest.mark.parametrize("recover", [False, True], ids=["live", "recovered"])
def test_forwarded_sample_recorded_on_live_and_recovered_gate(
    teacher_engine, data_root, monkeypatch, recover
):
    from tests.annotation.test_q11a_r2_recovery_db import _kill_triage_storage, _triage_env

    ids = _triage_env(teacher_engine, data_root, monkeypatch, [CASES[0]["text"]])
    name = "triage-gpt-6-luna"
    write_panel_config(
        {"selection": {"triage_audit_fraction": 1.0}, "seats": {name: triage_seat()}}
    )
    mock = PanelMock()
    mock.worth = {str(ids[0]): False}
    if recover:
        with monkeypatch.context() as interrupted:
            _kill_triage_storage(interrupted)
            with pytest.raises(RuntimeError, match="worker killed"):
                run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock))
    run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock))
    (decision,) = rows(teacher_engine, AnnotationTriage, AnnotationTriage.stage == "llm")
    assert decision.features["review"] == {
        "forward_reason": "financing_terms",
        "sampled_reason": "deterministic_sample",
    }
    assert len(mock.requests) == 1
