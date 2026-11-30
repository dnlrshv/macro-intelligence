from pathlib import Path
from typing import Any

import pytest

from mi.annotation.panel import write_panel_config
from mi.annotation.runner import run_panel
from mi.db.models import Annotation, AnnotationTriage
from tests.annotation.test_api_seats import gate, only_sources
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


def test_front_only_overrides_fake_gate_no(
    teacher_engine: Any, data_root: Path, monkeypatch: Any
) -> None:
    setup_env(data_root)
    source = make_source(teacher_engine)
    ids = make_docs(
        teacher_engine,
        source,
        ["Disclaimer\n" + "This document is for informational purposes only. " * 8],
    )
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {"triage-gpt-6-luna": triage_seat()}})
    mock = PanelMock()
    mock.worth = {str(ids[0]): False}
    run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock))
    (decision,) = rows(teacher_engine, AnnotationTriage, AnnotationTriage.stage == "llm")
    assert decision.worth_annotating is True
    assert decision.reason == "front matter only; routed forward"
    assert decision.features["input_meta"]["front_matter_only"] is True
    assert decision.raw_output["worth_annotating"] is False


def test_audit_cannot_flip_gate_and_samples_agreement(
    teacher_engine: Any, data_root: Path, monkeypatch: Any
) -> None:
    setup_env(data_root)
    source = make_source(teacher_engine)
    ids = make_docs(teacher_engine, source, [NEWS + str(i) for i in range(2)])
    only_sources(monkeypatch, source)
    names = ("triage-gpt-6-luna", "triage-claude-haiku-5-5")
    write_panel_config(
        {
            "selection": {"triage_audit_fraction": 1.0, "audit_fraction": 0.0},
            "seats": {names[0]: triage_seat(), names[1]: triage_seat(), "annotator": paid_seat()},
        }
    )
    mock = PanelMock()
    mock.worth = {str(i): False for i in ids}
    run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock), seat=names[0])
    mock.worth[str(ids[0])] = True
    run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock), seat=names[1])
    run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock), seat="annotator")
    decisions = rows(teacher_engine, AnnotationTriage, AnnotationTriage.stage == "llm")
    assert len(decisions) == 4
    assert all(not d.worth_annotating for d in decisions if d.seat == names[0])
    assert {d.worth_annotating for d in decisions if d.seat == names[1]} == {False, True}
    assert not rows(teacher_engine, Annotation)
    from mi.annotation.triage import triage_review_rows

    review = triage_review_rows(
        [
            {
                "document_id": d.document_id,
                "content_version": d.content_version,
                "seat": d.seat,
                "status": d.status,
                "worth_annotating": d.worth_annotating,
                "created_at": d.created_at,
            }
            for d in decisions
        ],
        gate_seat=names[0],
        fraction=1.0,
    )
    assert len(review) == 2 and all(row["sampled_gate_no"] for row in review)
    assert sorted(len(row["disagreements"]) for row in review) == [0, 1]


def test_sampled_audit_respects_manual_mode_and_weekly_cap(
    teacher_engine: Any, data_root: Path, monkeypatch: Any
) -> None:
    from mi.annotation.panel import load_panel_config

    setup_env(data_root)
    source = make_source(teacher_engine)
    ids = make_docs(teacher_engine, source, [NEWS + str(i) for i in range(2)])
    only_sources(monkeypatch, source)
    names = ("triage-gpt-6-luna", "triage-claude-haiku-5-5")
    write_panel_config(
        {
            "selection": {"triage_audit_fraction": 1.0},
            "seats": {names[0]: triage_seat(), names[1]: triage_seat(mode="manual", weekly_cap=1)},
        }
    )
    mock = PanelMock()
    mock.worth = {str(i): False for i in ids}
    run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock))
    assert all(
        d.seat != names[1]
        for d in rows(teacher_engine, AnnotationTriage, AnnotationTriage.stage == "llm")
    )
    (report,) = run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock), seat=names[1])
    assert report.completed == 1 and report.reason == "weekly_cap_exhausted"
    assert load_panel_config().seat(names[1]).mode == "manual"


@pytest.mark.parametrize(
    "body",
    [
        "Disclaimer\nFor information only.",
        "This document is not investment advice.",
        "Contents\n\n" + "Markets ........ 7\n\n" * 2500 + "Inflation fell to 3 percent.",
        pytest.param(
            "Table of contents\n"
            + "Markets ........ 7\n" * 2500
            + "\nInflation fell to 3 percent.",
            id="long-single-newline-contents",
        ),
        pytest.param(
            "Table of contents\n"
            + "FX Market: USD/RUB and EUR/USD Outlook ........ 5\n"
            + "Financial Markets and Interest Rates ........ 8\n" * 1000
            + "\nInflation fell to 3 percent.",
            id="long-contents-with-market-cues",
        ),
    ],
)
def test_short_front_only_is_forwarded(
    teacher_engine: Any, data_root: Path, monkeypatch: Any, body: str
) -> None:
    setup_env(data_root)
    source = make_source(teacher_engine)
    ids = make_docs(teacher_engine, source, [body])
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {"triage-gpt-6-luna": triage_seat()}})
    mock = PanelMock()
    mock.worth = {str(ids[0]): False}
    run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock))
    (decision,) = rows(teacher_engine, AnnotationTriage, AnnotationTriage.stage == "llm")
    assert decision.worth_annotating is True
    assert decision.features["input_meta"]["front_matter_only"] is True


@pytest.mark.parametrize("recover", [False, True], ids=["live", "recovered"])
def test_v6_stores_unchanged_lead_signature(
    teacher_engine: Any, data_root: Path, monkeypatch: pytest.MonkeyPatch, recover: bool
) -> None:
    from mi.annotation import triage
    from mi.annotation.selection import SelectionPolicy
    from mi.db.models import Document, Source
    from tests.annotation.test_q11a_r2_recovery_db import _kill_triage_storage, _triage_env

    body = "Contents\n\nMarkets ........ 7\n\n" + NEWS
    (doc_id,) = _triage_env(teacher_engine, data_root, monkeypatch, [body])
    mock = PanelMock()
    if recover:
        with monkeypatch.context() as interrupted:
            _kill_triage_storage(interrupted)
            with pytest.raises(RuntimeError, match="worker killed"):
                run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock))
    (report,) = run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock))
    if recover:
        assert any(call.endswith(":recovered=1") for call in report.recovered), report.recovered
    assert len(mock.requests) == 1
    (decision,) = rows(teacher_engine, AnnotationTriage, AnnotationTriage.document_id == doc_id)
    assert decision.status == "ok"
    assert decision.template_sha == triage.TRIAGE_TEMPLATE_SHA
    (doc,) = rows(teacher_engine, Document, Document.id == doc_id)
    (source,) = rows(teacher_engine, Source, Source.id == doc.source_id)
    q11k = triage.triage_document(
        doc, source_slug=source.slug, policy=SelectionPolicy(), v5_q11k=True
    )
    assert q11k.text == NEWS
    assert decision.features["input_meta"] == {**q11k.meta, "lead_skip_kinds": ["toc"]}
    assert decision.input_signature == triage._input_signature(q11k, triage.TRIAGE_TEMPLATE_SHA)


@pytest.mark.parametrize(
    "renderer", ["original_v5", "expanded_v5", "line_v5", "v5_q11k", "v4", "v6_q11m", "v7"]
)
def test_recovery_of_archived_lead_after_detector_and_policy_change(
    teacher_engine: Any, data_root: Path, monkeypatch: Any, renderer: str
) -> None:
    import mi.annotation.triage as triage
    from mi.llm.prompt import sha256_hex
    from tests.annotation.test_q11a_r2_recovery_db import _kill_triage_storage, _triage_env

    if renderer == "v6_q11m":
        body = "Contents Page\nFirst entry 2\nSecond entry 3\n\n" + NEWS * 5
    elif renderer == "expanded_v5":
        body = "Contents of the leaked memo concerns markets and its implications for investors.\n\nCredits: Research"
    elif renderer in ("line_v5", "v5_q11k"):
        body = "Contents\n" + "Markets ........ 7\n" * 200 + (NEWS + "\n") * 500
    else:
        body = "Contents\n\nMarkets ........ 7\n\n" + NEWS * 5
    ids = _triage_env(teacher_engine, data_root, monkeypatch, [body])
    write_panel_config(
        {"selection": {"lead_chars": 200}, "seats": {"triage-gpt-6-luna": triage_seat()}}
    )
    mock = PanelMock()
    restore = _kill_triage_storage(monkeypatch)
    with monkeypatch.context() as old:
        if renderer == "v7":
            old.setattr(triage, "TRIAGE_PROMPT", triage.TRIAGE_PROMPT_V7)
            old.setattr(triage, "TRIAGE_PROMPT_VERSION", "triage-v7")
            old.setattr(triage, "TRIAGE_TEMPLATE_SHA", sha256_hex(triage.TRIAGE_PROMPT_V7.strip()))
        elif renderer == "v6_q11m":
            old.setattr(triage, "TRIAGE_PROMPT", triage.TRIAGE_PROMPT_V6)
            old.setattr(triage, "TRIAGE_PROMPT_VERSION", "triage-v6")
            old.setattr(triage, "TRIAGE_TEMPLATE_SHA", sha256_hex(triage.TRIAGE_PROMPT_V6.strip()))
            original = triage.triage_document

            def render_v6(*args, **kwargs):
                return original(*args, **{**kwargs, "v6_q11m": True})

            old.setattr(triage, "triage_document", render_v6)
        elif renderer == "v4":
            old.setattr(triage, "TRIAGE_PROMPT", triage.TRIAGE_PROMPT_V4)
            old.setattr(triage, "TRIAGE_PROMPT_VERSION", "triage-v4")
            old.setattr(triage, "TRIAGE_TEMPLATE_SHA", sha256_hex(triage.TRIAGE_PROMPT_V4.strip()))
            original = triage.triage_document

            def render_v4(*args, **kwargs):
                return original(*args, **{**kwargs, "legacy": True})

            old.setattr(triage, "triage_document", render_v4)
        else:
            old.setattr(triage, "TRIAGE_PROMPT", triage.TRIAGE_PROMPT_V5)
            old.setattr(triage, "TRIAGE_PROMPT_VERSION", "triage-v5")
            old.setattr(triage, "TRIAGE_TEMPLATE_SHA", sha256_hex(triage.TRIAGE_PROMPT_V5.strip()))
            original = triage.triage_document
            option = "previous_v5" if renderer == "line_v5" else renderer

            def render_v5(*args, **kwargs):
                return original(*args, **{**kwargs, option: True})

            old.setattr(triage, "triage_document", render_v5)
        with pytest.raises(RuntimeError, match="worker killed"):
            run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock))
    assert len(mock.requests) == 1
    restore()
    write_panel_config(
        {"selection": {"lead_chars": 400}, "seats": {"triage-gpt-6-luna": triage_seat()}}
    )
    (report,) = run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock))
    assert "recovered=1" in " ".join(report.recovered), report.recovered
    assert len(mock.requests) == 2  # Recovery plus the new v6 decision.
    decisions = rows(
        teacher_engine,
        AnnotationTriage,
        AnnotationTriage.document_id.in_(ids),
        AnnotationTriage.stage == "llm",
    )
    recovered = [d for d in decisions if d.provenance["policy"]["lead_chars"] == 200]
    assert len(recovered) == 1 and recovered[0].status == "ok"
    assert recovered[0].prompt_version == (
        "triage-v4"
        if renderer == "v4"
        else "triage-v6"
        if renderer == "v6_q11m"
        else "triage-v7"
        if renderer == "v7"
        else "triage-v5"
    )
    if renderer == "line_v5":
        (decision,) = recovered
        assert decision.features["input_meta"]["lead_offset"] == 0
        assert decision.features["input_meta"]["front_matter_only"] is False
        run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock))
        assert len(mock.requests) == 2


@pytest.mark.parametrize("audit_first", [False, True])
def test_trial_export_records_sample_and_disagreement_in_isolated_run(
    teacher_engine: Any, data_root: Path, monkeypatch: Any, audit_first: bool
) -> None:
    import json
    from uuid import uuid4

    from mi.annotation.trial import export_triage_trial

    setup_env(data_root)
    source = make_source(teacher_engine)
    ids = make_docs(teacher_engine, source, [NEWS])
    only_sources(monkeypatch, source)
    names = ("triage-gpt-6-luna", "triage-claude-haiku-5-5")
    write_panel_config(
        {
            "selection": {"triage_audit_fraction": 1.0},
            "seats": {name: triage_seat() for name in names},
        }
    )
    mock = PanelMock()
    run_id = str(uuid4())
    mock.worth = {str(ids[0]): audit_first}
    run_panel(
        teacher_engine,
        gate=gate(),
        route_options_hook=hook(mock),
        trial_ids=tuple(ids),
        trial_seats=(names[1] if audit_first else names[0],),
        trial_task="triage",
        trial_run_id=run_id,
    )
    mock.worth[str(ids[0])] = not audit_first
    run_panel(
        teacher_engine,
        gate=gate(),
        route_options_hook=hook(mock),
        trial_ids=tuple(ids),
        trial_seats=(names[0] if audit_first else names[1],),
        trial_task="triage",
        trial_run_id=run_id,
    )
    path = data_root / "review-export"
    assert export_triage_trial(teacher_engine, run_id, path) == 2
    decisions = [json.loads(p.read_text())["triage"] for p in path.glob("*.json")]
    gate_row = next(d for d in decisions if d["role"] == "gate")
    audit_row = next(d for d in decisions if d["role"] == "audit")
    assert gate_row["review"]["sampled_gate_no"] is True
    assert audit_row["review"]["gate_decision_id"] == gate_row["decision_id"]
    assert audit_row["review"]["disagreement"] is True
    other_run = str(uuid4())
    run_panel(
        teacher_engine,
        gate=gate(),
        route_options_hook=hook(mock),
        trial_ids=tuple(ids),
        trial_seats=(names[1],),
        trial_task="triage",
        trial_run_id=other_run,
    )
    other_path = data_root / "other-review-export"
    assert export_triage_trial(teacher_engine, other_run, other_path) == 1
    other = json.loads(next(other_path.glob("*.json")).read_text())["triage"]
    assert other["review"]["gate_decision_id"] is None
    assert other["review"]["disagreement"] is None


def test_triage_review_cli_reports_live_decisions(
    teacher_engine: Any, data_root: Path, monkeypatch: Any
) -> None:
    import json

    from typer.testing import CliRunner

    from mi.annotation import cli

    setup_env(data_root)
    source = make_source(teacher_engine)
    ids = make_docs(teacher_engine, source, [NEWS, NEWS + " second"])
    only_sources(monkeypatch, source)
    names = ("triage-gpt-6-luna", "triage-claude-haiku-5-5")
    write_panel_config(
        {
            "selection": {"triage_audit_fraction": 1.0},
            "seats": {name: triage_seat() for name in names},
        }
    )
    mock = PanelMock()
    mock.worth = {str(i): False for i in ids}
    run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock), seat=names[0])
    mock.worth[str(ids[0])] = True
    run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock), seat=names[1])
    monkeypatch.setattr(cli, "_optional_engine", lambda: teacher_engine)
    monkeypatch.setattr(teacher_engine, "dispose", lambda: None)
    result = CliRunner().invoke(cli.annotate_app, ["triage-review", "--since", "2000-01-01"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert len(report) == 2
    assert all(row["sampled_gate_no"] for row in report)
    assert sorted(len(row["disagreements"]) for row in report) == [0, 1]
    assert CliRunner().invoke(cli.annotate_app, ["triage-review", "--since", "bad"]).exit_code == 2


def test_front_matter_prefilter_sql_python_parity(teacher_engine: Any) -> None:
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from mi.annotation.selection import SelectionPolicy, prefilter_reason
    from mi.annotation.triage import has_information
    from mi.db.models import Document

    source = make_source(teacher_engine)
    bodies = [
        "Disclaimer",
        "Disclaimer\nFor information only.",
        "Содержание нового закона",
        "This document is not investment advice.",
        "Contents: Markets ........ 7",
        "Contents of the market report",
    ]
    ids = make_docs(teacher_engine, source, bodies)
    with Session(teacher_engine) as session:
        docs = list(session.scalars(select(Document).where(Document.id.in_(ids))))
        for doc in docs:
            doc.title = "Disclaimer" if doc.clean_text.startswith("Disclaimer") else "Unrelated"
        session.flush()
        eligible = set(
            session.scalars(
                select(Document.id).where(Document.id.in_(ids), has_information(SelectionPolicy()))
            )
        )
        reasons = {
            doc.clean_text: prefilter_reason(doc.clean_text, SelectionPolicy(), title=doc.title)
            for doc in docs
        }
        assert reasons[bodies[0]] == "title_only"
        assert reasons[bodies[1]] == "title_only"
        assert reasons[bodies[2]] == "too_short"
        assert reasons[bodies[3]] is None
        assert reasons[bodies[4]] is None
        assert reasons[bodies[5]] == "too_short"
        assert eligible == {doc.id for doc in docs if reasons[doc.clean_text] is None}


def test_positive_front_only_gate_preserves_model_classification(
    teacher_engine: Any, data_root: Path, monkeypatch: Any
) -> None:
    setup_env(data_root)
    source = make_source(teacher_engine)
    make_docs(teacher_engine, source, ["Disclaimer\nFor information only."])
    only_sources(monkeypatch, source)
    write_panel_config({"seats": {"triage-gpt-6-luna": triage_seat()}})
    run_panel(teacher_engine, gate=gate(), route_options_hook=hook(PanelMock()))
    (decision,) = rows(teacher_engine, AnnotationTriage, AnnotationTriage.stage == "llm")
    assert decision.doc_class == "news"
    assert decision.reason == "Fake triage decision."


def test_review_cli_withholds_premium_decisions(
    teacher_engine: Any, data_root: Path, monkeypatch: Any
) -> None:
    import json

    from sqlalchemy.orm import Session
    from typer.testing import CliRunner

    from mi.annotation import cli
    from mi.core.redistribution import premium_body_meta
    from mi.db.models import Document

    setup_env(data_root)
    source = make_source(teacher_engine)
    ids = make_docs(teacher_engine, source, [NEWS, NEWS + " second"])
    only_sources(monkeypatch, source)
    write_panel_config(
        {"selection": {"triage_audit_fraction": 1.0}, "seats": {"triage-gpt-6-luna": triage_seat()}}
    )
    mock = PanelMock()
    mock.worth = {str(i): False for i in ids}
    run_panel(teacher_engine, gate=gate(), route_options_hook=hook(mock))
    with Session(teacher_engine) as session:
        session.get(Document, ids[0]).meta = premium_body_meta()
        session.commit()
    monkeypatch.setattr(cli, "_optional_engine", lambda: teacher_engine)
    monkeypatch.setattr(teacher_engine, "dispose", lambda: None)
    result = CliRunner().invoke(cli.annotate_app, ["triage-review", "--since", "2000-01-01"])
    assert result.exit_code == 0, result.output
    assert {row["document_id"] for row in json.loads(result.output)} == {str(ids[1])}


def test_title_front_matter_queues_refetch(
    teacher_engine: Any, data_root: Path, monkeypatch: Any
) -> None:
    from sqlalchemy.orm import Session

    import mi.collectors.scheduler as scheduler
    from mi.annotation.selection import SelectionPolicy
    from mi.annotation.triage import record_prefilter_skips
    from mi.db.models import Document

    setup_env(data_root)
    source = make_source(teacher_engine)
    ids = make_docs(teacher_engine, source, ["Disclaimer", "Disclaimer\nFor information only."])
    queued = []
    monkeypatch.setattr(
        scheduler, "queue_article_refetch", lambda session, source, doc: queued.append(doc.id)
    )
    with Session(teacher_engine) as session:
        for doc_id in ids:
            session.get(Document, doc_id).title = "Disclaimer"
        session.flush()
        record_prefilter_skips(session, SelectionPolicy())
        assert set(queued) == set(ids)


def test_trial_short_front_matter_preserves_positive_gate(
    teacher_engine: Any, data_root: Path, monkeypatch: Any
) -> None:
    import json
    from uuid import uuid4

    from mi.annotation.trial import export_triage_trial

    setup_env(data_root)
    source = make_source(teacher_engine)
    ids = make_docs(teacher_engine, source, ["Disclaimer\nFor information only."])
    only_sources(monkeypatch, source)
    name = "triage-gpt-6-luna"
    write_panel_config({"seats": {name: triage_seat()}})
    run_id = str(uuid4())
    run_panel(
        teacher_engine,
        gate=gate(),
        route_options_hook=hook(PanelMock()),
        trial_ids=tuple(ids),
        trial_seats=(name,),
        trial_task="triage",
        trial_run_id=run_id,
    )
    path = data_root / "front-trial"
    assert export_triage_trial(teacher_engine, run_id, path) == 1
    decision = json.loads(next(path.glob("*.json")).read_text())["triage"]
    assert decision["prefilter_reason"] is None
    assert decision["worth_annotating"] is True
    assert decision["doc_class"] == "news"
    assert decision["reason"] == "Fake triage decision."
