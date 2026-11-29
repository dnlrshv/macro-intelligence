from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from mi.annotation.panel import write_panel_config
from mi.annotation.runner import run_panel
from mi.db.models import AnnotationTriage, Document, ExtractionRun
from tests.annotation.test_api_seats import gate, only_sources
from tests.annotation.test_q11a_selection_db import (
    NEWS,
    PanelMock,
    hook,
    make_docs,
    make_source,
    rows,
    setup_env,
    triage_seat,
)

pytestmark = pytest.mark.db


@pytest.fixture
def engine(teacher_engine: Any) -> Any:
    return teacher_engine


def test_fresh_paired_triage_trial(engine: Any, data_root: Path, monkeypatch: Any) -> None:
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [NEWS])
    only_sources(monkeypatch, source)
    names = ("triage-gpt-6-luna", "triage-claude-haiku-5-5")
    write_panel_config({"seats": {name: triage_seat() for name in names}})
    mock = PanelMock()
    (production,) = run_panel(engine, gate=gate(), route_options_hook=hook(mock), seat=names[0])
    assert production.completed == 1
    (original,) = rows(engine, AnnotationTriage, AnnotationTriage.stage == "llm")
    run_ids = [str(uuid4()), str(uuid4())]
    for run_id in run_ids:
        reports = run_panel(
            engine,
            gate=gate(),
            route_options_hook=hook(mock),
            trial_ids=tuple(ids),
            trial_seats=names,
            trial_task="triage",
            trial_run_id=run_id,
        )
        assert [r.completed for r in reports] == [1, 1]
    assert len(mock.requests) == 5
    (after,) = rows(
        engine,
        AnnotationTriage,
        AnnotationTriage.document_id.in_(ids),
        AnnotationTriage.stage == "llm",
    )
    assert (after.id, after.worth_annotating) == (original.id, original.worth_annotating)
    runs = rows(engine, ExtractionRun, ExtractionRun.task == "annotation_triage_trial")
    assert len(runs) == 4
    decisions = [r.provenance["trial_decisions"][0] for r in runs]
    (doc,) = rows(engine, Document, Document.id == ids[0])
    assert {d["role"] for d in decisions} == {"gate", "audit"}
    assert all(
        d["document_id"] == str(ids[0])
        and d["input_lead"] == doc.clean_text
        and d["content_version"] == doc.content_version
        and d["text_sha256"] == doc.text_sha256
        and d["template_sha"] == runs[0].prompt_sha
        and d["decision_id"]
        and "prefilter_reason" in d
        for d in decisions
    )


def test_trial_export_pairs_decisions(
    engine: Any, data_root: Path, tmp_path: Path, monkeypatch: Any
) -> None:
    from mi.annotation.rescore import rescore_directory
    from mi.annotation.trial import export_triage_trial

    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [NEWS])
    only_sources(monkeypatch, source)
    names = ("triage-gpt-6-luna", "triage-claude-haiku-5-5")
    write_panel_config({"seats": {name: triage_seat() for name in names}})
    run_id = str(uuid4())
    mock = PanelMock()
    run_panel(
        engine,
        gate=gate(),
        route_options_hook=hook(mock),
        trial_ids=tuple(ids),
        trial_seats=names,
        trial_task="triage",
        trial_run_id=run_id,
    )
    tmp_path = data_root / "triage-export"
    assert export_triage_trial(engine, run_id, tmp_path) == 2
    (comparison,) = rescore_directory(tmp_path, compare_triage=[names]).as_dict()["comparisons"][
        "triage"
    ]
    assert comparison["documents_matched"] == 1


def test_trial_respects_weekly_cap(engine: Any, data_root: Path, monkeypatch: Any) -> None:
    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [f"{NEWS} {i}" for i in range(2)])
    only_sources(monkeypatch, source)
    name = "triage-gpt-6-luna"
    write_panel_config({"seats": {name: triage_seat(weekly_cap=1)}})
    mock = PanelMock()
    (report,) = run_panel(
        engine,
        gate=gate(),
        route_options_hook=hook(mock),
        trial_ids=tuple(ids),
        trial_seats=(name,),
        trial_task="triage",
    )
    assert report.completed == 1
    assert (report.status, report.reason) == ("blocked", "weekly_cap_exhausted")
    assert len(mock.requests) == 1


def test_trial_budget_refusal_before_provider(
    engine: Any, data_root: Path, monkeypatch: Any
) -> None:
    from tests.annotation.test_api_seats import api_env

    api_env(data_root, account="openai", models=("gpt-6-luna",), budget=0.05)
    source = make_source(engine)
    ids = make_docs(engine, source, [NEWS])
    only_sources(monkeypatch, source)
    name = "triage-gpt-6-luna"
    write_panel_config({"seats": {name: triage_seat()}})
    mock = PanelMock()
    (report,) = run_panel(
        engine,
        gate=gate(),
        route_options_hook=hook(mock),
        trial_ids=tuple(ids),
        trial_seats=(name,),
        trial_task="triage",
    )
    assert report.status == "blocked" and report.reason.startswith("budget: ")
    assert not mock.requests
    assert not rows(engine, ExtractionRun, ExtractionRun.task == "annotation_triage_trial")


def test_trial_export_enforces_root_and_existing_provenance(
    engine, data_root, tmp_path, monkeypatch
):
    from sqlalchemy import update

    from mi.annotation.trial import export_triage_trial
    from mi.core.guard import DataRootError

    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [NEWS])
    only_sources(monkeypatch, source)
    name = "triage-gpt-6-luna"
    write_panel_config({"seats": {name: triage_seat()}})
    run_id = str(uuid4())
    run_panel(
        engine,
        gate=gate(),
        route_options_hook=hook(PanelMock()),
        trial_ids=tuple(ids),
        trial_seats=(name,),
        trial_task="triage",
        trial_run_id=run_id,
    )
    with pytest.raises((DataRootError, ValueError)):
        export_triage_trial(engine, run_id, tmp_path / "outside")
    (data_root / "escape").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        export_triage_trial(engine, run_id, data_root / "escape" / "export")
    with engine.begin() as conn:
        conn.execute(
            update(Document)
            .where(Document.id == ids[0])
            .values(meta={"full_text_access": "premium_session"})
        )
    with pytest.raises(ValueError):
        export_triage_trial(engine, run_id, data_root / "premium")
    assert not list((data_root / "premium").glob("*.json"))


def test_trial_export_checks_recorded_input_metadata(engine, data_root, monkeypatch):
    from sqlalchemy.orm import Session

    from mi.annotation.trial import export_triage_trial

    setup_env(data_root)
    source = make_source(engine)
    ids = make_docs(engine, source, [NEWS])
    only_sources(monkeypatch, source)
    name = "triage-gpt-6-luna"
    write_panel_config({"seats": {name: triage_seat()}})
    run_panel(
        engine,
        gate=gate(),
        route_options_hook=hook(PanelMock()),
        trial_ids=tuple(ids),
        trial_seats=(name,),
        trial_task="triage",
        trial_run_id=str(uuid4()),
    )
    (original,) = rows(engine, ExtractionRun, ExtractionRun.task == "annotation_triage_trial")
    run_id = str(uuid4())
    decision = {
        **original.provenance["trial_decisions"][0],
        "input_meta": {"full_text_access": "premium_session"},
    }
    with Session(engine) as session, session.begin():
        session.add(
            ExtractionRun(
                task=original.task,
                provider=original.provider,
                mode=original.mode,
                model=original.model,
                prompt_sha=original.prompt_sha,
                schema_version=original.schema_version,
                document_id=original.document_id,
                document_ids=original.document_ids,
                raw_json=original.raw_json,
                provenance={"trial_run_id": run_id, "trial_decisions": [decision]},
            )
        )
    with pytest.raises(ValueError, match="withheld"):
        export_triage_trial(engine, run_id, data_root / "recorded-premium")
    assert not (data_root / "recorded-premium").exists()
