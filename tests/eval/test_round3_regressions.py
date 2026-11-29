"""Destination integrity and repeated-entity regressions from escalation round 3."""

from __future__ import annotations

import json

import pytest

from mi.db.export import export_training_jsonl
from mi.eval.artifacts import append_output
from mi.eval.bakeoff import run_bakeoff
from mi.eval.metrics import evaluate_annotations
from mi.eval.schema import EvalSet, load_eval_set, write_eval_set
from mi.eval.workflow import draft_labels
from mi.llm.router import RouteEntry
from mi.llm.types import LLMResult, Provenance, SandboxError


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("MI_DATA_ROOT", str(root))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    return root


def test_training_export_rejects_outside_root_before_creating_directories(data_root, tmp_path):
    destination = tmp_path / "outside" / "training.jsonl"
    with pytest.raises(ValueError, match="inside MI_DATA_ROOT"):
        export_training_jsonl(
            [], destination, frozen_gold_sets=[EvalSet(frozen=True, documents=[])]
        )
    assert not destination.parent.exists()


@pytest.mark.parametrize("component", ["file", "directory"])
def test_training_export_does_not_follow_destination_symlinks(data_root, tmp_path, component):
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "training.jsonl"
    target.write_text("untouched\n")
    if component == "file":
        (data_root / "training").mkdir()
        destination = data_root / "training" / "rows.jsonl"
        destination.symlink_to(target)
    else:
        (data_root / "linked").symlink_to(outside, target_is_directory=True)
        destination = data_root / "linked" / "training.jsonl"
    with pytest.raises(SandboxError):
        export_training_jsonl(
            [], destination, frozen_gold_sets=[EvalSet(frozen=True, documents=[])]
        )
    assert target.read_text() == "untouched\n"


@pytest.mark.parametrize("suffix", ["yaml", "jsonl", "ndjson"])
@pytest.mark.parametrize("gold_input", ["loaded", "path"])
def test_training_export_preserves_frozen_destination(data_root, suffix, gold_input):
    destination = data_root / "eval" / f"gold.{suffix}"
    gold = EvalSet(frozen=True, gold_version="round3", documents=[])
    write_eval_set(gold, destination)
    original = destination.read_bytes()
    with pytest.raises(ValueError, match="frozen gold set already exists"):
        export_training_jsonl(
            [{"id": "train"}],
            destination,
            frozen_gold_sets=[destination if gold_input == "path" else gold],
        )
    assert destination.read_bytes() == original
    assert load_eval_set(destination) == gold


def test_training_export_resolves_relative_destination_and_can_replace_training_file(
    data_root, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    gold = EvalSet(frozen=True, gold_document_ids=["gold"], documents=[])
    for doc_id in ("first", "second"):
        assert (
            export_training_jsonl(
                [{"id": "gold"}, {"id": doc_id}], "training/rows.jsonl", frozen_gold_sets=[gold]
            )
            == 1
        )
        destination = data_root / "eval" / "training" / "rows.jsonl"
        assert json.loads(destination.read_text()) == {"id": doc_id}
    assert not (tmp_path / "training").exists()


@pytest.mark.parametrize("writer", ["bakeoff", "draft"])
@pytest.mark.parametrize("absolute", [False, True])
def test_raw_writers_cannot_append_to_frozen_gold(data_root, monkeypatch, writer, absolute):
    from mi.eval import bakeoff, workflow

    class FakeRouter:
        def __init__(self, _routing):
            pass

        def complete(self, task, _prompt, _schema, docs):
            row = {"views": [], "forecasts": []}
            data = (
                {"documents": [{"id": doc.id, **row} for doc in docs]}
                if task == "eval_draft"
                else row
            )
            return LLMResult(
                data,
                "{}",
                Provenance(task, "fake", "cli", "m", "s", "v", 1, "r", "now", 1),
            )

    monkeypatch.setattr(bakeoff, "Router", FakeRouter)
    monkeypatch.setattr(workflow, "Router", FakeRouter)
    directory = data_root / "eval" / f"{writer}-raw"
    path = directory / ("outputs.jsonl" if writer == "bakeoff" else "claude.jsonl")
    gold = EvalSet(
        frozen=True,
        gold_version="round3",
        documents=[
            {"id": "d", "publisher": "P", "published_at": "2025-01-01"},
        ],
    )
    write_eval_set(gold, path)
    original = path.read_bytes()
    output = directory if absolute else f"{writer}-raw"
    with pytest.raises(ValueError, match="frozen gold set already exists"):
        if writer == "bakeoff":
            run_bakeoff(
                gold, {"claude": RouteEntry("agy", "claude-sonnet", "cli")}, raw_output_dir=output
            )
        else:
            draft_labels(
                gold,
                {
                    "claude": RouteEntry("agy", "claude-sonnet", "cli"),
                    "gemini": RouteEntry("agy", "gemini-4-argon", "cli"),
                },
                output,
            )
    assert path.read_bytes() == original
    assert load_eval_set(path) == gold


def test_raw_append_still_retains_multiple_records(data_root):
    directory = data_root / "raw"
    for doc_id in ("first", "second"):
        append_output(directory, "raw.jsonl", json.dumps({"id": doc_id}) + "\n")
    assert [
        json.loads(line)["id"] for line in (directory / "raw.jsonl").read_text().splitlines()
    ] == [
        "first",
        "second",
    ]


@pytest.mark.parametrize("case", ["missing", "extra", "reordered", "same_horizon"])
@pytest.mark.parametrize("unresolved", [False, True])
def test_annotation_metrics_preserve_repeated_entity_identities(case, unresolved):
    entity = {
        "kind": "ticker",
        "canonical_id": "MOEX:SBER",
        "direction": 1,
        "magnitude": 2,
        "sentiment": 0.5,
        "expected_horizon": "days",
        "confidence": 0.9,
        "evidence_quote": "raised its outlook",
    }
    if unresolved:
        entity.update(canonical_id=None, unresolved_text="Company")
    entities = [entity, {**entity, "expected_horizon": "months", "direction": -1}]
    if case == "same_horizon":
        entities[1] = dict(entity)
    annotation = {
        "event_type": "earnings",
        "is_new_information": True,
        "surprise": 1,
        "summary_en": "The company raised its outlook.",
        "entities": entities,
    }
    gold_entities = entities[1:] if case == "extra" else entities
    pred_entities = list(reversed(entities)) if case in {"extra", "reordered"} else entities[1:]
    gold = EvalSet(
        task="annotation",
        documents=[
            {
                "id": "d",
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": "Company raised its outlook",
                "annotation": {**annotation, "entities": gold_entities},
            }
        ],
    )
    metrics = evaluate_annotations(gold.documents, {"d": {**annotation, "entities": pred_entities}})
    for field in ("entity.direction", "entity.expected_horizon"):
        assert metrics[field]["total"] == 2
        if case == "reordered":
            assert metrics[field]["value"] == 1
        else:
            assert metrics[field]["value"] < 1
    assert metrics["entity.confidence"]["total"] == 2
