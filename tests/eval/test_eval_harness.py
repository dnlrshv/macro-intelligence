from __future__ import annotations

import json
from datetime import date

import pytest
from typer.testing import CliRunner

from mi.eval.artifacts import output_dir
from mi.eval.bakeoff import run_bakeoff
from mi.eval.metrics import evaluate, wilson_interval
from mi.eval.schema import EvalDocument, EvalSet, load_eval_set, serialize_eval_set, write_eval_set
from mi.eval.workflow import (
    adjudicate_interactive,
    disagreements,
    draft_labels,
    publisher_time_split,
    union_labels,
)
from mi.llm.router import RouteEntry
from mi.llm.types import LLMResult, Provenance


def test_eval_set_yaml_and_jsonl_round_trip_documents_keyed_by_id(tmp_path, monkeypatch):
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    value = EvalSet(
        documents=[
            {
                "id": "a",
                "publisher": "Desk",
                "published_at": "2025-01-02",
                "text": "Oil will rise",
                "forecasts": [
                    {
                        "target": "oil",
                        "direction": 1,
                        "horizon_months": 6,
                        "forecaster": "A",
                        "condition": None,
                        "quote": "Oil will rise",
                    }
                ],
            },
            {
                "id": "b",
                "publisher": "Wire",
                "published_at": "2025-01-03",
                "text": "No calls",
                "forecasts": [],
                "views": [{"subject": "growth", "stance": "cautious", "rationale": "weak demand"}],
            },
        ]
    )
    for suffix in ("yaml", "jsonl"):
        path = tmp_path / "eval" / f"set.{suffix}"
        write_eval_set(value, path)
        loaded = load_eval_set(path)
        assert set(loaded.by_id()) == {"a", "b"}
        assert loaded.by_id()["b"].forecasts == []
        assert loaded.by_id()["b"].views[0].subject == "growth"


def test_eval_artifacts_are_confined_to_guarded_data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    root, parts, directory = output_dir("drafts")
    assert root == (tmp_path / "data").resolve()
    assert parts == ("eval", "drafts")
    assert directory.is_dir()
    with pytest.raises(ValueError, match="inside MI_DATA_ROOT"):
        output_dir(tmp_path / "outside")


def test_all_eval_writers_preserve_gold_at_resolved_relative_and_absolute_paths(
    tmp_path, monkeypatch
):
    from mi.eval.bakeoff import write_report
    from mi.eval.schema import write_eval_artifact

    data_root = tmp_path / "data"
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("MI_DATA_ROOT", str(data_root))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    gold = EvalSet(frozen=True, gold_version="v1", documents=[])
    write_eval_set(gold, "gold.yaml")
    frozen_text = (data_root / "eval" / "gold.yaml").read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="frozen gold set already exists"):
        write_eval_set(gold.model_copy(update={"gold_version": "v2"}), "gold.yaml")
    with pytest.raises(ValueError, match="frozen gold set already exists"):
        write_eval_artifact("gold.yaml", "metrics: overwritten\n")
    with pytest.raises(ValueError, match="frozen gold set already exists"):
        write_report("# overwritten\n", data_root / "eval" / "gold.yaml")

    assert (data_root / "eval" / "gold.yaml").read_text(encoding="utf-8") == frozen_text


def test_metrics_score_each_required_field_horizon_tolerance_and_wilson_and_traps():
    gold = EvalSet(
        documents=[
            {
                "id": "yes",
                "publisher": "P",
                "published_at": "2025-01-01",
                "forecasts": [
                    {
                        "target": "oil",
                        "direction": 1,
                        "horizon_months": 4,
                        "forecaster": {
                            "person": "Alice",
                            "institution": "Bank A",
                            "role": "Chief Economist",
                        },
                        "condition": "if CPI falls",
                        "quote": "Oil could rise sharply",
                    }
                ],
            },
            {"id": "trap", "publisher": "P", "published_at": "2025-01-02", "forecasts": []},
        ]
    )
    score = evaluate(
        gold.documents,
        {
            "yes": {
                "forecasts": [
                    {
                        "target": "oil",
                        "direction": 1,
                        "horizon_months": 5,
                        "forecaster": {
                            "person": "alice",
                            "institution": "bank a",
                            "role": "chief economist",
                        },
                        "condition": "if CPI falls",
                        "quote": "Oil could rise sharply",
                    }
                ]
            },
            "trap": {"forecasts": [{"target": "gold"}]},
        },
    )
    assert {
        field
        for field in score
        if field in {"target", "direction", "horizon_months", "forecaster", "condition", "quote"}
    } == {"target", "direction", "horizon_months", "forecaster", "condition", "quote"}
    assert all(
        score[field]["accuracy"] == 0.5
        for field in ("target", "direction", "horizon_months", "forecaster", "condition", "quote")
    )
    assert score["trap_false_positive_rate"]["rate"] == 1
    assert (
        score["trap_false_positive_rate"]["wilson_low"]
        < 1
        < score["trap_false_positive_rate"]["wilson_high"]
        or score["trap_false_positive_rate"]["wilson_high"] == 1
    )
    assert score["ranking_eligible"] is False
    assert wilson_interval(0, 0) == (0, 0)
    too_long = evaluate(
        gold.documents[:1],
        {
            "yes": {
                "forecasts": [
                    {
                        "target": "oil",
                        "direction": 1,
                        "horizon_months": 5.1,
                        "forecaster": {
                            "person": "Alice",
                            "institution": "Bank A",
                            "role": "Chief Economist",
                        },
                        "condition": "if CPI falls",
                        "quote": "Oil could rise sharply",
                    }
                ]
            }
        },
    )
    assert too_long["horizon_months"]["accuracy"] == 0


def test_metrics_keep_zero_direction_distinct_and_canonicalize_production_forecaster():
    gold = EvalSet(
        documents=[
            {
                "id": "x",
                "publisher": "P",
                "published_at": "2025-01-01",
                "forecasts": [{"target": "oil", "direction": 0, "forecaster": "Alice"}],
            }
        ]
    )
    score = evaluate(
        gold.documents,
        {
            "x": {
                "forecasts": [
                    {
                        "target": "oil",
                        "direction": None,
                        "forecaster": {"person": "Alice", "institution": None, "role": None},
                    }
                ]
            }
        },
    )
    assert score["direction"]["accuracy"] == 0
    assert score["forecaster"]["accuracy"] == 1


def test_metrics_reject_missing_document_predictions_instead_of_shrinking_denominator():
    gold = EvalSet(
        documents=[
            {
                "id": f"d{i}",
                "publisher": "P",
                "published_at": "2025-01-01",
                "forecasts": [{"target": "oil", "direction": 1}],
            }
            for i in range(50)
        ]
    )
    with pytest.raises(ValueError, match="predictions are missing documents"):
        evaluate(gold.documents, {"d0": {"forecasts": [{"target": "oil", "direction": 1}]}})


def test_jsonl_preserves_annotation_task_and_frozen_checksum(tmp_path, monkeypatch):
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    frozen = EvalSet(
        task="annotation",
        frozen=True,
        gold_version="v1",
        gold_document_ids=["d"],
        documents=[
            {
                "id": "d",
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": "raised its outlook",
                "annotation": _annotation(),
            }
        ],
    )
    path = tmp_path / "eval" / "gold.jsonl"
    write_eval_set(frozen, path)
    loaded = load_eval_set(path)
    assert loaded.task == "annotation"
    assert loaded.frozen is True
    assert loaded.gold_version == "v1"
    copy_path = tmp_path / "eval" / "copy.yaml"
    write_eval_set(loaded, copy_path)
    assert load_eval_set(copy_path).frozen is True


def test_frozen_destination_cannot_be_replaced_by_unfrozen_set(tmp_path, monkeypatch):
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    frozen = EvalSet(
        task="annotation",
        frozen=True,
        documents=[
            {
                "id": "d",
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": "raised its outlook",
                "annotation": _annotation(),
            }
        ],
    )
    path = tmp_path / "eval" / "gold.yaml"
    write_eval_set(frozen, path)
    with pytest.raises(ValueError, match="frozen gold set already exists"):
        write_eval_set(frozen.model_copy(update={"frozen": False}), path)


def test_eval_cli_jsonl_writer_uses_jsonl_and_respects_frozen_destinations(tmp_path, monkeypatch):
    from mi.eval.cli import eval_app

    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    source = tmp_path / "eval" / "source.yaml"
    source.parent.mkdir(parents=True)
    source.write_text(
        serialize_eval_set(
            EvalSet(
                task="annotation",
                documents=[
                    {
                        "id": "d",
                        "publisher": "P",
                        "published_at": "2025-01-01",
                        "text": "raised its outlook",
                    },
                    {
                        "id": "d2",
                        "publisher": "Q",
                        "published_at": "2025-01-02",
                        "text": "revenue grew",
                    },
                ],
            ),
            ".yaml",
        ),
        encoding="utf-8",
    )
    output = tmp_path / "eval" / "split.jsonl"
    result = CliRunner().invoke(
        eval_app, ["split", str(source), "--out", str(output), "--test-fraction", "0.5"]
    )
    assert result.exit_code == 0, result.output
    assert output.read_text(encoding="utf-8").splitlines()[0].startswith('{"_eval_set"')
    assert load_eval_set(output).task == "annotation"

    frozen = EvalSet(
        task="annotation",
        frozen=True,
        documents=[
            {
                "id": "gold",
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": "raised its outlook",
                "annotation": _annotation(),
            }
        ],
    )
    output.unlink()
    write_eval_set(frozen, output)
    blocked = CliRunner().invoke(
        eval_app, ["split", str(source), "--out", str(output), "--test-fraction", "0.5"]
    )
    assert blocked.exit_code != 0
    assert "frozen gold set already exists" in str(blocked.exception)


def test_gold_exclusion_normalizes_database_uuid_ids():
    import uuid

    from mi.db.models import Document
    from mi.eval.schema import exclude_gold_documents

    doc_id = uuid.uuid4()
    database_doc = Document(id=doc_id, story_cluster_id=None)
    gold = EvalSet(frozen=True, gold_document_ids=[str(doc_id)], documents=[])
    assert exclude_gold_documents([database_doc], [gold]) == []


def test_draft_cli_excludes_frozen_gold_ids_and_story_clusters(tmp_path, monkeypatch):
    from mi.eval import cli as eval_cli

    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    source = EvalSet(
        documents=[
            {
                "id": "gold",
                "publisher": "P",
                "published_at": "2025-01-01",
                "story_cluster_id": "story-gold",
            },
            {
                "id": "repost",
                "publisher": "Q",
                "published_at": "2025-01-02",
                "story_cluster_id": "story-gold",
            },
            {
                "id": "keep",
                "publisher": "R",
                "published_at": "2025-01-03",
                "story_cluster_id": "story-other",
            },
        ]
    )
    source_path = tmp_path / "data" / "eval" / "candidates.yaml"
    source_path.parent.mkdir(parents=True)
    source_path.write_text(serialize_eval_set(source, ".yaml"), encoding="utf-8")
    gold = EvalSet(
        frozen=True,
        gold_document_ids=["gold"],
        gold_story_cluster_ids=["story-gold"],
        documents=[],
    )
    gold_path = tmp_path / "data" / "eval" / "gold.yaml"
    write_eval_set(gold, gold_path)
    seen = []
    monkeypatch.setattr(eval_cli, "_routes_default", lambda _task: {})

    def capture(source_set, *_args, **_kwargs):
        seen.extend(doc.id for doc in source_set.documents)
        return {}

    monkeypatch.setattr(eval_cli, "draft_labels", capture)
    result = CliRunner().invoke(
        eval_cli.eval_app,
        [
            "draft",
            str(source_path),
            "--out",
            str(tmp_path / "data" / "eval" / "drafts"),
            "--exclude-gold",
            str(gold_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert seen == ["keep"]


def test_pairing_reserves_exact_targets_before_unmatched_fallbacks():
    gold = EvalSet(
        documents=[
            {
                "id": "x",
                "publisher": "P",
                "published_at": "2025-01-01",
                "forecasts": [{"target": "oil"}, {"target": "gold"}],
            }
        ]
    )
    score = evaluate(
        gold.documents,
        {"x": {"forecasts": [{"target": "gold"}, {"target": "unmatched"}]}},
    )
    assert score["target"]["correct"] == 1
    assert score["target"]["accuracy"] == 0.5


def test_scoring_selects_only_heldout_split_and_rejects_split_without_test():
    from mi.eval.metrics import evaluation_documents

    rows = EvalSet(
        documents=[
            {
                "id": "train",
                "publisher": "A",
                "published_at": "2025-01-01",
                "forecasts": [],
                "split": "train",
            },
            {
                "id": "test",
                "publisher": "B",
                "published_at": "2025-01-02",
                "forecasts": [],
                "split": "test",
            },
            {
                "id": "excluded",
                "publisher": "A",
                "published_at": "2025-01-03",
                "forecasts": [],
                "split": "excluded",
            },
        ]
    )
    assert [d.id for d in evaluation_documents(rows.documents)] == ["test"]
    with pytest.raises(ValueError, match="no test documents"):
        evaluation_documents([d.model_copy(update={"split": "train"}) for d in rows.documents[:1]])


def test_publisher_and_time_heldout_split_has_disjoint_publishers_and_later_dates():
    rows = []
    for day in range(1, 11):
        for publisher in ("A", "B", "Z"):
            rows.append(
                {
                    "id": f"{publisher}{day}",
                    "publisher": publisher,
                    "published_at": date(2025, 1, day),
                    "forecasts": [],
                }
            )
    split = publisher_time_split(EvalSet(documents=rows), test_fraction=0.34)
    train = [d for d in split.documents if d.split == "train"]
    test = [d for d in split.documents if d.split == "test"]
    assert {d.publisher for d in train}.isdisjoint({d.publisher for d in test})
    assert max(d.published_at for d in train) < min(d.published_at for d in test)
    assert any(d.split == "excluded" for d in split.documents)


def test_publisher_time_split_handles_two_documents_deterministically():
    data = EvalSet(
        documents=[
            {"id": "early", "publisher": "A", "published_at": "2025-01-01"},
            {"id": "late", "publisher": "B", "published_at": "2025-01-02"},
        ]
    )
    split = publisher_time_split(data)
    assert [(doc.id, doc.split) for doc in split.documents] == [
        ("early", "train"),
        ("late", "test"),
    ]


def test_disagreement_union_and_owner_adjudicates_only_differing_documents():
    drafts = {
        "a": {
            "documents": {
                "x": {"views": [], "forecasts": [{"target": "oil"}]},
                "y": {"views": [], "forecasts": []},
            }
        },
        "b": {
            "documents": {
                "x": {"views": [], "forecasts": [{"target": "gold"}]},
                "y": {"views": [], "forecasts": []},
            }
        },
    }
    diff = disagreements(drafts)
    assert set(diff) == {"x"}
    union = union_labels(drafts)
    assert {f["target"] for f in union["x"]["forecasts"]} == {"oil", "gold"}
    answers = iter(["a"])
    resolved = adjudicate_interactive(
        diff, input_fn=lambda _: next(answers), output_fn=lambda _: None
    )
    assert set(resolved) == {"x"}
    assert resolved["x"]["forecasts"][0]["target"] == "oil"


def test_disagreements_include_conflicting_drafts_and_missing_family_coverage():
    drafts = {
        "one": {"documents": {"x": {"views": [], "forecasts": [{"target": "oil"}]}}},
        "two": {"documents": {"x": {"views": [], "forecasts": [{"target": "gold"}]}}},
        "three": {"documents": {}},
    }

    diff = disagreements(drafts, {"x"})

    assert set(diff) == {"x"}
    assert "coverage" in diff["x"]["fields"]
    assert "forecasts" in diff["x"]["fields"]
    assert diff["x"]["drafts"]["three"] is None
    assert {label["target"] for label in union_labels(drafts)["x"]["forecasts"]} == {
        "gold",
        "oil",
    }
    resolved = adjudicate_interactive(diff, input_fn=lambda _: "one", output_fn=lambda _: None)
    assert resolved["x"]["forecasts"][0]["target"] == "oil"

    empty_choice = disagreements(
        {
            "one": {"documents": {"trap": {"views": [], "forecasts": []}}},
            "two": {"documents": {"trap": {"views": [], "forecasts": [{"target": "oil"}]}}},
            "three": {"documents": {}},
        },
        {"trap"},
    )
    chosen = adjudicate_interactive(
        empty_choice, input_fn=lambda _: "one", output_fn=lambda _: None
    )
    assert chosen["trap"]["forecasts"] == []
    assert chosen["trap"]["reviewed_zero_labels"] is True


@pytest.mark.parametrize("wrapped", [False, True])
def test_annotation_adjudication_accepts_owner_label_when_every_family_omitted(wrapped):
    annotation = _annotation()
    answer = json.dumps({"annotation": annotation} if wrapped else annotation)
    diff = {
        "doc": {
            "fields": ["annotation", "coverage"],
            "drafts": {"family-a": None, "family-b": None},
        }
    }
    resolved = adjudicate_interactive(
        diff,
        task="annotation",
        input_fn=lambda _prompt: answer,
        output_fn=lambda _message: None,
    )
    from mi.extraction.contracts import AnnotationPayload

    assert AnnotationPayload.model_validate(resolved["doc"]["annotation"]) == (
        AnnotationPayload.model_validate(annotation)
    )


def test_training_jsonl_export_excludes_frozen_gold_by_id_and_story_cluster(tmp_path, monkeypatch):
    from mi.db.export import export_training_jsonl

    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    gold = EvalSet(
        task="annotation",
        frozen=True,
        gold_document_ids=["gold-id"],
        gold_story_cluster_ids=["gold-story"],
        documents=[
            {
                "id": "gold-id",
                "publisher": "P",
                "published_at": "2025-01-01",
                "story_cluster_id": "gold-story",
            }
        ],
    )
    destination = tmp_path / "training" / "rows.jsonl"
    count = export_training_jsonl(
        [
            {"id": "gold-id", "story_cluster_id": "unrelated", "text": "gold"},
            {"id": "repost", "story_cluster_id": "gold-story", "text": "repost"},
            {"id": "keep", "story_cluster_id": "other-story", "text": "train"},
        ],
        destination,
        frozen_gold_sets=[gold],
    )
    rows = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
    assert count == 1
    assert rows == [{"id": "keep", "story_cluster_id": "other-story", "text": "train"}]


def test_training_jsonl_export_requires_frozen_gold_set(tmp_path):
    from mi.db.export import export_training_jsonl

    with pytest.raises(ValueError, match="requires at least one frozen eval set"):
        export_training_jsonl(
            [], tmp_path / "training.jsonl", frozen_gold_sets=[EvalSet(documents=[])]
        )
    with pytest.raises(ValueError, match="requires at least one frozen eval set"):
        export_training_jsonl([], tmp_path / "training.jsonl", frozen_gold_sets=[])


def test_all_family_omissions_block_gold_until_owner_marks_reviewed_zero_labels(
    tmp_path, monkeypatch
):
    from mi.eval import cli as eval_cli

    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    artifact_dir = tmp_path / "eval" / "drafts"
    artifact_dir.mkdir(parents=True)
    source = EvalSet(
        documents=[
            {
                "id": "missing",
                "publisher": "Desk",
                "published_at": "2025-01-01",
                "text": "source text",
                "forecasts": [],
            }
        ]
    )
    (artifact_dir / "source-eval.yaml").write_text(
        serialize_eval_set(source, ".yaml"), encoding="utf-8"
    )
    diff = disagreements(
        {
            "one": {"requested_document_ids": ["missing"], "documents": {}},
            "two": {"requested_document_ids": ["missing"], "documents": {}},
        },
        {"missing"},
    )
    assert diff["missing"]["drafts"] == {"one": None, "two": None}
    (artifact_dir / "disagreements.json").write_text(json.dumps(diff), encoding="utf-8")
    (artifact_dir / "union.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "eval" / "gold.yaml"
    runner = CliRunner()

    monkeypatch.setattr(eval_cli, "adjudicate_interactive", lambda _diff, **_kwargs: {})
    blocked = runner.invoke(
        eval_cli.eval_app,
        ["adjudicate", str(artifact_dir / "disagreements.json"), "--out", str(out)],
    )
    assert blocked.exit_code != 0
    assert "requires owner adjudication" in blocked.output
    assert not out.exists()

    monkeypatch.setattr(
        eval_cli,
        "adjudicate_interactive",
        lambda _diff, **_kwargs: {"missing": {"views": [], "forecasts": []}},
    )
    unmarked = runner.invoke(
        eval_cli.eval_app,
        ["adjudicate", str(artifact_dir / "disagreements.json"), "--out", str(out)],
    )
    assert unmarked.exit_code != 0
    assert "reviewed_zero_labels: true" in unmarked.output

    monkeypatch.setattr(
        eval_cli,
        "adjudicate_interactive",
        lambda _diff, **_kwargs: {
            "missing": {"views": [], "forecasts": [], "reviewed_zero_labels": True}
        },
    )
    finalized = runner.invoke(
        eval_cli.eval_app,
        ["adjudicate", str(artifact_dir / "disagreements.json"), "--out", str(out)],
    )
    assert finalized.exit_code == 0, finalized.output
    gold = load_eval_set(out).by_id()["missing"]
    assert gold.publisher == "Desk"
    assert gold.text == "source text"
    assert gold.forecasts == []
    assert gold.reviewed_zero_labels is True


def test_drafting_requires_two_or_three_families_and_appends_raw_provenance(tmp_path, monkeypatch):
    import mi.eval.workflow as workflow

    class FakeRouter:
        def __init__(self, _routing):
            pass

        def complete(self, *_args, **_kwargs):
            return LLMResult(
                {"documents": [{"id": "x", "views": [], "forecasts": []}]},
                '{"documents": []}',
                Provenance("eval_draft", "fake", "cli", "m", "sha", "v1", 1, "r", "now", 1),
            )

    monkeypatch.setattr(workflow, "Router", FakeRouter)
    monkeypatch.setattr(
        workflow,
        "output_dir",
        lambda _path: (tmp_path, ("eval",), tmp_path / "eval"),
    )
    monkeypatch.setattr(
        workflow,
        "append_output",
        lambda directory, name, content: (
            (directory / name).open("a", encoding="utf-8").write(content)
        ),
    )
    (tmp_path / "eval").mkdir(exist_ok=True)
    data = EvalSet(
        documents=[{"id": "x", "publisher": "P", "published_at": "2025-01-01", "text": "none"}]
    )
    with pytest.raises(ValueError, match="2–3"):
        draft_labels(data, {"only": RouteEntry("codex", "gpt-6.1-sol", "cli")}, tmp_path)
    with pytest.raises(ValueError, match="distinct model families"):
        draft_labels(
            data,
            {
                "one": RouteEntry("codex", "gpt-6.1-sol", "cli"),
                "two": RouteEntry("codex", "gpt-6-luna", "cli"),
            },
            tmp_path,
        )
    rows = draft_labels(
        data,
        {
            "one": RouteEntry("codex", "gpt-6.1-sol", "cli"),
            "two": RouteEntry("claude", "sonnet", "cli"),
        },
        tmp_path,
    )
    assert set(rows) == {"one", "two"}
    saved = json.loads((tmp_path / "eval" / "one.jsonl").read_text().splitlines()[0])
    assert saved["raw_text"] == '{"documents": []}'
    assert saved["provenance"]["provider"] == "fake"


def test_draft_batches_documents_retries_omissions_and_keeps_completed_labels(
    tmp_path, monkeypatch
):
    import mi.eval.workflow as workflow

    calls = []

    class FakeRouter:
        def __init__(self, _routing):
            pass

        def complete(self, _task, _prompt, _schema, docs):
            calls.append([doc.id for doc in docs])
            rows = [
                {"id": doc.id, "views": [], "forecasts": []}
                for doc in docs
                if not (doc.id == "d0" and len(docs) > 1)
            ]
            return LLMResult(
                {"documents": rows},
                json.dumps({"documents": rows}),
                Provenance("eval_draft", "fake", "cli", "m", "sha", "v1", 1, "r", "now", 1),
            )

    monkeypatch.setattr(workflow, "Router", FakeRouter)
    monkeypatch.setattr(workflow, "output_dir", lambda _path: (tmp_path, (), tmp_path))
    monkeypatch.setattr(workflow, "append_output", lambda *_args: None)
    data = EvalSet(
        documents=[
            {"id": f"d{i}", "publisher": "P", "published_at": "2025-01-01", "text": "x"}
            for i in range(7)
        ]
    )
    rows = draft_labels(
        data,
        {
            "one": RouteEntry("codex", "gpt-6.1-sol", "cli"),
            "two": RouteEntry("claude", "sonnet", "cli"),
        },
        tmp_path,
    )
    assert calls[0] == ["d0", "d1", "d2", "d3", "d4"]
    assert calls[1] == ["d5", "d6"]
    assert calls[2] == ["d0"]
    assert set(rows["one"]["documents"]) == {f"d{i}" for i in range(7)}
    assert rows["one"]["omissions"] == []
    assert len(rows["one"]["raw_replies"]) == 3


def test_draft_reports_omission_after_single_document_retry(tmp_path, monkeypatch):
    import mi.eval.workflow as workflow

    class FakeRouter:
        def __init__(self, _routing):
            pass

        def complete(self, _task, _prompt, _schema, docs):
            rows = [
                {"id": doc.id, "views": [], "forecasts": []} for doc in docs if doc.id != "missing"
            ]
            return LLMResult(
                {"documents": rows},
                json.dumps({"documents": rows}),
                Provenance("eval_draft", "fake", "cli", "m", "sha", "v1", 1, "r", "now", 1),
            )

    monkeypatch.setattr(workflow, "Router", FakeRouter)
    monkeypatch.setattr(workflow, "output_dir", lambda _path: (tmp_path, (), tmp_path))
    monkeypatch.setattr(workflow, "append_output", lambda *_args: None)
    data = EvalSet(
        documents=[
            {"id": "missing", "publisher": "P", "published_at": "2025-01-01"},
            {"id": "kept", "publisher": "P", "published_at": "2025-01-01"},
        ]
    )
    rows = draft_labels(
        data,
        {
            "one": RouteEntry("codex", "gpt-6.1-sol", "cli"),
            "two": RouteEntry("claude", "sonnet", "cli"),
        },
        tmp_path,
    )
    assert set(rows["one"]["documents"]) == {"kept"}
    assert rows["one"]["omissions"] == ["missing"]


def test_adjudicate_cli_writes_complete_eval_set_with_source_metadata(tmp_path, monkeypatch):
    from mi.eval import cli as eval_cli

    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    artifact_dir = tmp_path / "eval" / "drafts"
    artifact_dir.mkdir(parents=True)
    source = EvalSet(
        documents=[
            {
                "id": "agreed",
                "publisher": "Desk",
                "published_at": "2025-01-01",
                "text": "source text",
                "forecasts": [{"target": "oil"}],
                "views": [{"subject": "energy"}],
            },
            {
                "id": "disputed",
                "publisher": "Wire",
                "published_at": "2025-01-02",
                "text": "other text",
                "forecasts": [],
            },
        ]
    )
    (artifact_dir / "source-eval.yaml").write_text(
        serialize_eval_set(source, ".yaml"), encoding="utf-8"
    )
    (artifact_dir / "union.json").write_text(
        json.dumps({"agreed": {"forecasts": [{"target": "oil"}], "views": []}}),
        encoding="utf-8",
    )
    (artifact_dir / "disagreements.json").write_text(
        json.dumps(
            {
                "disputed": {
                    "fields": ["forecasts"],
                    "drafts": {"family": {"forecasts": [], "views": []}},
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        eval_cli,
        "adjudicate_interactive",
        lambda _diff, **_kwargs: {"disputed": {"forecasts": [{"target": "gold"}], "views": []}},
    )
    out = tmp_path / "eval" / "gold.yaml"
    result = CliRunner().invoke(
        eval_cli.eval_app,
        ["adjudicate", str(artifact_dir / "disagreements.json"), "--out", str(out)],
    )
    assert result.exit_code == 0, result.output
    loaded = load_eval_set(out)
    assert loaded.by_id()["agreed"].forecasts[0].target == "oil"
    assert loaded.by_id()["agreed"].publisher == "Desk"
    assert loaded.by_id()["agreed"].text == "source text"
    assert loaded.by_id()["disputed"].forecasts[0].target == "gold"


def test_bakeoff_report_contains_field_metrics_routing_suggestion_and_ranking_gate(monkeypatch):
    import mi.eval.bakeoff as bakeoff
    from mi.extraction.contracts import EXTRACTION_SCHEMA

    class FakeRouter:
        def __init__(self, _routing):
            pass

        def complete(self, *_args, **_kwargs):
            assert _args[2] == EXTRACTION_SCHEMA
            return LLMResult(
                {"views": [], "forecasts": []},
                "{}",
                Provenance("x", "fake", "cli", "m", "s", "v", 1, "r", "now", 1),
            )

    monkeypatch.setattr(bakeoff, "Router", FakeRouter)
    gold = EvalSet(
        documents=[{"id": "x", "publisher": "P", "published_at": "2025-01-01", "forecasts": []}]
    )
    report, results = run_bakeoff(gold, {"codex": RouteEntry("codex", "m", "cli")})
    assert "trap_false_positive_rate" in results["codex"]["metrics"]
    assert "Suggested routing config" in report and "codex, m, cli" in report
    assert "[0.000, 0.000]" in report
    assert "Scored 1 eval documents; 1 traps (100.0%)." in report
    assert "does not grant ranking eligibility" in report
    assert results["codex"]["raw_replies"][0]["raw_text"] == "{}"


def test_bakeoff_adapts_production_fields_scores_and_preserves_route_options(monkeypatch):
    import yaml

    import mi.eval.bakeoff as bakeoff
    from mi.extraction.contracts import EXTRACTION_SCHEMA

    class FakeRouter:
        def __init__(self, _routing):
            pass

        def complete(self, _task, _prompt, schema, documents):
            assert schema == EXTRACTION_SCHEMA
            doc = documents[0]
            return LLMResult(
                {
                    "views": [],
                    "forecasts": [
                        {
                            "target_text": "oil",
                            "direction": 1,
                            "made_at": "2025-01-01T00:00:00Z",
                            "horizon_end": "2025-07-01T00:00:00Z",
                            "forecaster": {"person": "Alice", "institution": None, "role": None},
                            "condition_text": "if CPI falls",
                            "quote": "Oil will rise",
                        }
                    ],
                },
                f"raw {doc.id}",
                Provenance("x", "fake", "api", "m", "s", "v", 1, "r", "now", 1),
            )

    monkeypatch.setattr(bakeoff, "Router", FakeRouter)
    gold = EvalSet(
        documents=[
            {
                "id": "x",
                "publisher": "P",
                "published_at": "2025-01-01",
                "forecasts": [
                    {
                        "target": "oil",
                        "direction": 1,
                        "horizon_months": 6,
                        "forecaster": "Alice",
                        "condition": "if CPI falls",
                        "quote": "Oil will rise",
                    }
                ],
            }
        ]
    )
    route = RouteEntry(
        "openai_compat",
        "local-model",
        "api",
        {
            "base_url": "http://127.0.0.1:1234/v1",
            "api_key_env": "LOCAL_LLM_KEY",
            "executable": "custom-cli",
            "runtime": {"device": "gpu"},
        },
    )
    report, results = run_bakeoff(gold, {"local": route})
    assert all(
        results["local"]["metrics"][field]["accuracy"] == 1
        for field in ("target", "direction", "horizon_months", "forecaster", "condition", "quote")
    )
    suggested = yaml.safe_load(report.split("```yaml\n", 1)[1].split("\n```", 1)[0])
    assert suggested["tasks"]["extraction"][0] == {
        "provider": "openai_compat",
        "model": "local-model",
        "mode": "api",
        **dict(route.options),
    }
    assert results["local"]["raw_replies"][0]["raw_text"] == "raw x"
    assert results["local"]["raw_replies"][0]["prediction"]["forecasts"][0]["target"] == "oil"


def test_bakeoff_cli_persists_raw_reply_provenance_and_prediction_under_data_root(
    tmp_path, monkeypatch
):
    from mi.eval import cli as eval_cli
    from mi.llm.router import Routing

    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    data_root = tmp_path / "data"
    data_root.mkdir()
    eval_path = data_root / "set.yaml"
    eval_path.write_text(
        serialize_eval_set(
            EvalSet(
                documents=[
                    {
                        "id": "x",
                        "publisher": "P",
                        "published_at": "2025-01-01",
                        "forecasts": [],
                    }
                ]
            ),
            ".yaml",
        ),
        encoding="utf-8",
    )
    routing_path = data_root / "routing.yaml"
    routing_path.write_text("version: 1\n", encoding="utf-8")
    entry = RouteEntry(
        "openai_compat",
        "local",
        "api",
        {"base_url": "http://127.0.0.1:1234/v1", "api_key_env": "LOCAL_LLM_KEY"},
    )

    class FakeRouter:
        def __init__(self, _routing):
            pass

        def complete(self, *_args, **_kwargs):
            return LLMResult(
                {"views": [], "forecasts": []},
                '{"views":[],"forecasts":[]}',
                Provenance(
                    "eval_bakeoff", "openai_compat", "api", "local", "sha", "1", 1, "id", "now", 1
                ),
            )

    monkeypatch.setattr(
        eval_cli.Routing, "load", lambda *_args: Routing({"eval_bakeoff": (entry,)})
    )
    monkeypatch.setattr("mi.eval.bakeoff.Router", FakeRouter)
    out = data_root / "reports" / "result.md"
    result = CliRunner().invoke(
        eval_cli.eval_app,
        ["bakeoff", str(eval_path), str(routing_path), "--out", str(out)],
    )
    assert result.exit_code == 0, result.output
    raw = json.loads((data_root / "reports" / "result-raw" / "outputs.jsonl").read_text())
    assert raw["raw_text"] == '{"views":[],"forecasts":[]}'
    assert raw["provenance"]["provider"] == "openai_compat"
    assert raw["prediction"]["forecasts"] == []
    assert raw["route"]["base_url"] == "http://127.0.0.1:1234/v1"


def test_bakeoff_scores_only_test_partition(monkeypatch):
    import mi.eval.bakeoff as bakeoff

    seen = []

    class FakeRouter:
        def __init__(self, _routing):
            pass

        def complete(self, *_args, **_kwargs):
            doc = _args[-1][0]
            seen.append(doc.id)
            return LLMResult(
                {"documents": [{"id": doc.id, "views": [], "forecasts": []}]},
                "{}",
                Provenance("x", "fake", "cli", "m", "s", "v", 1, "r", "now", 1),
            )

    monkeypatch.setattr(bakeoff, "Router", FakeRouter)
    data = EvalSet(
        documents=[
            {
                "id": "train",
                "publisher": "A",
                "published_at": "2025-01-01",
                "forecasts": [],
                "split": "train",
            },
            {
                "id": "test",
                "publisher": "B",
                "published_at": "2025-01-02",
                "forecasts": [],
                "split": "test",
            },
            {
                "id": "excluded",
                "publisher": "A",
                "published_at": "2025-01-03",
                "forecasts": [],
                "split": "excluded",
            },
        ]
    )
    _, result = run_bakeoff(data, {"codex": RouteEntry("codex", "m", "cli")})
    assert seen == ["test"]
    assert result["codex"]["metrics"]["trap_false_positive_rate"]["trap_documents"] == 1


def test_extraction_bakeoff_ranking_applies_trap_false_positive_penalty(monkeypatch):
    import mi.eval.bakeoff as bakeoff

    class FakeRouter:
        def __init__(self, routing):
            self.entry = next(iter(routing.tasks.values()))[0]

        def complete(self, _task, _prompt, _schema, docs):
            doc = docs[0]
            forecasts = []
            if self.entry.model == "hallucinator" or doc.id == "forecast":
                forecasts = [
                    {
                        "target_text": "oil",
                        "direction": 1,
                        "made_at": "2025-01-01T00:00:00Z",
                        "horizon_end": "2025-07-01T00:00:00Z",
                        "forecaster": {"person": "Alice"},
                        "condition_text": None,
                        "quote": "Oil will rise",
                    }
                ]
            return LLMResult(
                {"views": [], "forecasts": forecasts},
                "{}",
                Provenance(
                    "eval_bakeoff", "fake", "cli", self.entry.model, "s", "1", 1, "r", "now", 1
                ),
            )

    monkeypatch.setattr(bakeoff, "Router", FakeRouter)
    docs = [
        {
            "id": "forecast",
            "publisher": "P",
            "published_at": "2025-01-01",
            "forecasts": [{"target": "oil", "direction": 1}],
        },
        *[
            {
                "id": f"trap-{i}",
                "publisher": "P",
                "published_at": "2025-01-01",
                "forecasts": [],
            }
            for i in range(9)
        ],
    ]
    _report, results = run_bakeoff(
        EvalSet(documents=docs),
        {
            "hallucinator": RouteEntry("fake", "hallucinator", "cli"),
            "cautious": RouteEntry("fake", "cautious", "cli"),
        },
    )
    assert results["hallucinator"]["metrics"]["trap_false_positive_rate"]["rate"] == 1
    assert results["cautious"]["metrics"]["trap_false_positive_rate"]["rate"] == 0
    assert "Suggested eval ranking: **cautious**" in _report


def test_eval_cli_registers_required_commands():
    from mi.cli import app

    runner = CliRunner()
    result = runner.invoke(app, ["eval", "--help"])
    assert result.exit_code == 0
    for name in ("draft", "adjudicate", "bakeoff", "split", "score"):
        assert name in result.stdout
    for name in ("blind-sample", "blind-adjudicate", "freeze"):
        assert name in result.stdout


def test_default_routes_have_three_independent_draft_families_and_multiple_bakeoff_routes():
    from mi.eval.cli import _routes

    assert len(_routes(None, "eval_draft")) == 3
    assert len(_routes(None, "eval_bakeoff")) >= 3


def _annotation(event_type="earnings", surprise=1.0, *, sentiment=0.5):
    return {
        "event_type": event_type,
        "is_new_information": True,
        "surprise": surprise,
        "summary_en": "The company raised its outlook.",
        "entities": [
            {
                "kind": "ticker",
                "canonical_id": "MOEX:SBER",
                "direction": 1,
                "magnitude": 2.0,
                "sentiment": sentiment,
                "expected_horizon": "days",
                "confidence": 0.9,
                "evidence_quote": "raised its outlook",
            }
        ],
    }


def test_annotation_drafting_accepts_distinct_model_families_on_same_agy_provider(
    tmp_path, monkeypatch
):
    import mi.eval.workflow as workflow

    calls = []

    class FakeRouter:
        def __init__(self, _routing):
            pass

        def complete(self, _task, _prompt, schema, docs):
            assert schema == workflow.ANNOTATION_DRAFT_SCHEMA
            assert "annotation" in schema["properties"]["documents"]["items"]["properties"]
            calls.append([doc.id for doc in docs])
            return LLMResult(
                {"documents": [{"id": doc.id, "annotation": _annotation()} for doc in docs]},
                "{}",
                Provenance(
                    "eval_draft", "agy", "cli", "claude-opus-5-5", "s", "1", 1, "r", "now", 1
                ),
            )

    monkeypatch.setattr(workflow, "Router", FakeRouter)
    monkeypatch.setattr(workflow, "output_dir", lambda _path: (tmp_path, (), tmp_path))
    monkeypatch.setattr(workflow, "append_output", lambda *_args: None)
    data = EvalSet(
        task="annotation",
        documents=[
            {
                "id": "d",
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": "raised its outlook",
            }
        ],
    )
    routes = {
        "claude-seat": RouteEntry("agy", "claude-opus-5-5", "cli"),
        "gemini-seat": RouteEntry("agy", "gemini-4-argon", "cli"),
    }
    drafts = draft_labels(data, routes, tmp_path, task="annotation")
    assert set(drafts) == set(routes)
    assert drafts["claude-seat"]["family"] == "anthropic"
    assert drafts["gemini-seat"]["family"] == "google"
    assert calls == [["d"], ["d"]]
    with pytest.raises(ValueError, match="distinct model families"):
        draft_labels(
            data,
            {
                "gpt-codex": RouteEntry("codex", "gpt-6-luna", "cli"),
                "gpt-agy": RouteEntry("agy", "gpt-6.1-sol", "cli"),
            },
            tmp_path,
            task="annotation",
        )
    with pytest.raises(ValueError, match="distinct model families"):
        draft_labels(
            data,
            {
                "alias": RouteEntry("agy", "sonnet", "cli"),
                "full-name": RouteEntry("claude", "claude-sonnet-5-5", "cli"),
            },
            tmp_path,
            task="annotation",
        )


def test_annotation_draft_schema_is_self_contained_and_claude_aliases_share_family():
    from jsonschema import Draft202012Validator

    from mi.eval.workflow import ANNOTATION_DRAFT_SCHEMA, model_family

    Draft202012Validator.check_schema(ANNOTATION_DRAFT_SCHEMA)
    valid = {
        "documents": [{"id": "d", "annotation": _annotation()}],
    }
    Draft202012Validator(ANNOTATION_DRAFT_SCHEMA).validate(valid)
    assert model_family(RouteEntry("agy", "sonnet", "cli")) == model_family(
        RouteEntry("agy", "claude-sonnet-5-5", "cli")
    )
    with pytest.raises(ValueError, match="unknown model family"):
        model_family(RouteEntry("codex", "mystery-model", "cli"))


def test_annotation_score_cli_rejects_bad_evidence_and_string_boolean(tmp_path, monkeypatch):
    from mi.eval.cli import eval_app

    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    eval_path = tmp_path / "data" / "eval" / "gold.yaml"
    eval_path.parent.mkdir(parents=True)
    gold = EvalSet(
        task="annotation",
        documents=[
            {
                "id": "d",
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": "raised its outlook",
                "annotation": _annotation(),
            }
        ],
    )
    eval_path.write_text(serialize_eval_set(gold, ".yaml"), encoding="utf-8")
    prediction_path = tmp_path / "predictions.json"
    invalid = _annotation()
    invalid["entities"][0]["evidence_quote"] = "not in source"
    prediction_path.write_text(json.dumps({"d": {"annotation": invalid}}), encoding="utf-8")
    result = CliRunner().invoke(eval_app, ["score", str(eval_path), str(prediction_path)])
    assert result.exit_code != 0
    invalid = _annotation()
    invalid["is_new_information"] = "false"
    prediction_path.write_text(json.dumps({"d": {"annotation": invalid}}), encoding="utf-8")
    result = CliRunner().invoke(eval_app, ["score", str(eval_path), str(prediction_path)])
    assert result.exit_code != 0


def test_annotation_score_cli_normalizes_supported_target_id_alias(tmp_path, monkeypatch):
    from mi.eval.cli import eval_app

    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    eval_path = tmp_path / "data" / "eval" / "gold.yaml"
    eval_path.parent.mkdir(parents=True)
    gold = EvalSet(
        task="annotation",
        documents=[
            {
                "id": "d",
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": "raised its outlook",
                "annotation": _annotation(),
            }
        ],
    )
    eval_path.write_text(serialize_eval_set(gold, ".yaml"), encoding="utf-8")
    prediction = _annotation()
    prediction["entities"][0]["target_id"] = prediction["entities"][0].pop("canonical_id")
    prediction_path = tmp_path / "predictions.json"
    prediction_path.write_text(json.dumps({"d": {"annotation": prediction}}), encoding="utf-8")
    result = CliRunner().invoke(eval_app, ["score", str(eval_path), str(prediction_path)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["entity.kind"]["value"] == 1


def test_annotation_draft_stores_normalized_contract_aliases(tmp_path, monkeypatch):
    import mi.eval.workflow as workflow

    class FakeRouter:
        def __init__(self, _routing):
            pass

        def complete(self, _task, _prompt, _schema, docs):
            annotation = _annotation()
            annotation["entities"][0]["target_id"] = annotation["entities"][0].pop("canonical_id")
            return LLMResult(
                {"documents": [{"id": doc.id, "annotation": annotation} for doc in docs]},
                "raw alias response",
                Provenance(
                    "eval_draft", "fake", "cli", "claude-sonnet", "s", "1", 1, "r", "now", 1
                ),
            )

    monkeypatch.setattr(workflow, "Router", FakeRouter)
    monkeypatch.setattr(workflow, "output_dir", lambda _path: (tmp_path, (), tmp_path))
    monkeypatch.setattr(workflow, "append_output", lambda *_args: None)
    data = EvalSet(
        task="annotation",
        documents=[
            {
                "id": "d",
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": "raised its outlook",
            }
        ],
    )
    drafts = draft_labels(
        data,
        {
            "anthropic": RouteEntry("agy", "claude-sonnet", "cli"),
            "google": RouteEntry("agy", "gemini-4-argon", "cli"),
        },
        tmp_path,
        task="annotation",
    )
    entity = drafts["anthropic"]["documents"]["d"]["annotation"]["entities"][0]
    assert entity["canonical_id"] == "MOEX:SBER"
    assert "target_id" not in entity


def test_annotation_metrics_use_kappa_correlation_and_wilson_only_for_binary_accuracy():
    from mi.eval.metrics import evaluate_annotations

    gold = EvalSet(
        task="annotation",
        documents=[
            {
                "id": "a",
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": "raised its outlook",
                "annotation": _annotation(surprise=-1, sentiment=-0.5),
            },
            {
                "id": "b",
                "publisher": "P",
                "published_at": "2025-01-02",
                "text": "raised its outlook",
                "annotation": _annotation(surprise=1, sentiment=0.5),
            },
        ],
    )
    metrics = evaluate_annotations(
        gold.documents,
        {doc.id: {"annotation": doc.annotation} for doc in gold.documents},
    )
    assert metrics["event_type"]["metric"] == "cohen_kappa"
    assert metrics["event_type"]["value"] == 1
    assert metrics["surprise"]["metric"] == "pearson_correlation"
    assert metrics["surprise"]["value"] == 1
    assert metrics["entity.sentiment"]["value"] == 1
    assert metrics["is_new_information"]["metric"] == "binary_accuracy"
    assert metrics["is_new_information"]["wilson_low"] > 0
    assert not any(
        "wilson" in key
        for field, metric in metrics.items()
        if field != "is_new_information" and isinstance(metric, dict)
        for key in metric
    )


def test_annotation_metrics_count_missing_fields_and_reject_missing_documents():
    from mi.eval.metrics import evaluate_annotations

    gold = EvalSet(
        task="annotation",
        documents=[
            {
                "id": "d",
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": "raised its outlook",
                "annotation": _annotation(),
            }
        ],
    )
    metrics = evaluate_annotations(gold.documents, {"d": {"annotation": {}}})
    assert metrics["event_type"]["total"] == 1
    assert metrics["event_type"]["value"] == 0
    assert metrics["is_new_information"]["total"] == 1
    assert metrics["is_new_information"]["accuracy"] == 0
    with pytest.raises(ValueError, match="predictions are missing documents"):
        evaluate_annotations(gold.documents, {})


def test_blind_owner_sample_is_50_documents_deterministic_and_strips_existing_labels():
    from mi.eval.workflow import blind_annotation_sample

    source = EvalSet(
        documents=[
            {
                "id": f"d{i:02}",
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": f"document {i}; raised its outlook",
                "annotation": _annotation(),
                "story_cluster_id": f"cluster-{i}",
            }
            for i in range(60)
        ]
    )
    first = blind_annotation_sample(source)
    second = blind_annotation_sample(source)
    assert first.task == "annotation"
    assert len(first.documents) == 50
    assert [doc.id for doc in first.documents] == [doc.id for doc in second.documents]
    assert all(
        doc.annotation is None and not doc.forecasts and not doc.views for doc in first.documents
    )
    assert set(first.gold_document_ids) == {doc.id for doc in first.documents}
    with pytest.raises(ValueError, match="requires 50 documents"):
        blind_annotation_sample(EvalSet(documents=source.documents[:49]))


def test_annotation_agreement_audit_keeps_agreements_and_disagreements():
    from mi.eval.workflow import disagreements

    drafts = {
        "anthropic": {
            "requested_document_ids": ["same", "diff"],
            "documents": {
                "same": {"annotation": _annotation()},
                "diff": {"annotation": _annotation("earnings")},
            },
        },
        "google": {
            "requested_document_ids": ["same", "diff"],
            "documents": {
                "same": {"annotation": _annotation()},
                "diff": {"annotation": _annotation("guidance")},
            },
        },
    }
    audit = disagreements(drafts, include_agreements=True)
    assert audit["same"]["agreement"] is True
    assert audit["same"]["fields"] == []
    assert audit["diff"]["agreement"] is False
    assert "annotation" in audit["diff"]["fields"]


def test_annotation_draft_cli_samples_50_agreements_for_owner_audit(tmp_path, monkeypatch):
    from mi.eval import cli as eval_cli

    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    source = EvalSet(
        documents=[
            {
                "id": f"doc-{i:02}",
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": "raised its outlook",
            }
            for i in range(55)
        ]
    )
    source_path = tmp_path / "data" / "eval" / "candidates.yaml"
    source_path.parent.mkdir(parents=True)
    source_path.write_text(serialize_eval_set(source, ".yaml"), encoding="utf-8")
    annotation = _annotation()
    docs = {doc.id: {"annotation": annotation} for doc in source.documents}
    monkeypatch.setattr(
        eval_cli, "_routes_default", lambda _task: {"anthropic": object(), "google": object()}
    )
    monkeypatch.setattr(
        eval_cli,
        "draft_labels",
        lambda *_args, **_kwargs: {
            "anthropic": {"requested_document_ids": list(docs), "documents": docs},
            "google": {"requested_document_ids": list(docs), "documents": docs},
        },
    )
    result = CliRunner().invoke(
        eval_cli.eval_app,
        [
            "draft",
            str(source_path),
            "--kind",
            "annotation",
            "--out",
            str(tmp_path / "data" / "eval" / "drafts"),
        ],
    )
    assert result.exit_code == 0, result.output
    audit_path = tmp_path / "data" / "eval" / "drafts" / "disagreements.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert len(audit) == 50
    assert all(row["agreement"] is True for row in audit.values())


def test_annotation_bakeoff_uses_annotation_contract_and_field_metrics(monkeypatch):
    import mi.eval.bakeoff as bakeoff
    from mi.extraction.contracts import ANNOTATION_SCHEMA

    class FakeRouter:
        def __init__(self, _routing):
            pass

        def complete(self, _task, _prompt, schema, _documents):
            assert schema == ANNOTATION_SCHEMA
            return LLMResult(
                _annotation(),
                "{}",
                Provenance("eval_bakeoff", "fake", "cli", "m", "s", "1", 1, "r", "now", 1),
            )

    monkeypatch.setattr(bakeoff, "Router", FakeRouter)
    gold = EvalSet(
        task="annotation",
        documents=[
            {
                "id": "x",
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": "raised its outlook",
                "annotation": _annotation(),
            }
        ],
    )
    report, result = run_bakeoff(
        gold, {"agy/claude/cli": RouteEntry("agy", "claude-opus-5-5", "cli")}
    )
    metrics = result["agy/claude/cli"]["metrics"]
    assert metrics["event_type"]["value"] == 1
    assert metrics["is_new_information"]["accuracy"] == 1
    assert "entity.direction (κ)" in report
    assert "entity.confidence (r)" in report
    assert "[0.000, 0.000]" not in report
    assert "trap_false_positive_rate" not in metrics
    table_lines = [line for line in report.splitlines() if line.startswith("|")]
    assert len(table_lines[0].split("|")) == len(table_lines[1].split("|"))
    assert len(table_lines[0].split("|")) == len(table_lines[2].split("|"))


def test_blind_adjudication_freeze_checksum_and_gold_story_export_exclusion(tmp_path, monkeypatch):
    from mi.eval.cli import eval_app
    from mi.eval.schema import exclude_gold_documents

    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    source = EvalSet(
        task="annotation",
        documents=[
            {
                "id": "gold-1",
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": "The company raised its outlook.",
                "annotation": _annotation(),
                "story_cluster_id": "story-1",
            }
        ],
    )
    source_path = tmp_path / "data" / "eval" / "candidate.yaml"
    source_path.parent.mkdir(parents=True)
    source_path.write_text(serialize_eval_set(source, ".yaml"), encoding="utf-8")
    gold_path = tmp_path / "data" / "eval" / "gold-v1.yaml"
    result = CliRunner().invoke(
        eval_app,
        ["freeze", str(source_path), "--out", str(gold_path), "--gold-version", "q4a-v1"],
    )
    assert result.exit_code == 0, result.output
    frozen = load_eval_set(gold_path)
    assert frozen.frozen is True and frozen.gold_version == "q4a-v1"
    assert frozen.gold_document_ids == ["gold-1"]
    assert frozen.gold_story_cluster_ids == ["story-1"]
    with pytest.raises(ValueError, match="frozen gold set already exists"):
        write_eval_set(frozen, gold_path)
    rerun = CliRunner().invoke(
        eval_app,
        ["freeze", str(source_path), "--out", str(gold_path), "--gold-version", "q4a-v2"],
    )
    assert rerun.exit_code != 0
    frozen_text = gold_path.read_text(encoding="utf-8")
    gold_path.write_text(frozen_text.replace("q4a-v1", "q4a-tampered"), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        load_eval_set(gold_path)
    candidates = [
        EvalDocument(
            id="gold-1", publisher="P", published_at=date(2025, 1, 1), story_cluster_id="story-1"
        ),
        EvalDocument(
            id="repost", publisher="Wire", published_at=date(2025, 1, 2), story_cluster_id="story-1"
        ),
        EvalDocument(
            id="keep", publisher="Other", published_at=date(2025, 1, 3), story_cluster_id="story-2"
        ),
    ]
    assert [doc.id for doc in exclude_gold_documents(candidates, [frozen])] == ["keep"]


def test_blind_adjudication_validates_owner_payload_without_showing_model_drafts():
    from mi.eval.workflow import adjudicate_blind_interactive, blind_annotation_sample

    source = EvalSet(
        documents=[
            {
                "id": f"d{i}",
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": "raised its outlook",
            }
            for i in range(50)
        ]
    )
    blind = blind_annotation_sample(source)
    output = []
    answers = iter([json.dumps(_annotation())] * 50)
    labeled = adjudicate_blind_interactive(
        blind, input_fn=lambda _prompt: next(answers), output_fn=output.append
    )
    assert all(
        doc.annotation["event_type"] == "earnings"
        and doc.annotation["entities"][0]["canonical_id"] == "MOEX:SBER"
        for doc in labeled.documents
    )
    assert not any("draft" in line.casefold() or "gold" in line.casefold() for line in output)


def test_annotation_score_cli_dispatches_to_annotation_metrics(tmp_path, monkeypatch):
    from mi.eval.cli import eval_app

    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    eval_path = tmp_path / "data" / "eval" / "gold.yaml"
    eval_path.parent.mkdir(parents=True)
    gold = EvalSet(
        task="annotation",
        documents=[
            {
                "id": "d",
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": "raised its outlook",
                "annotation": _annotation(),
            }
        ],
    )
    eval_path.write_text(serialize_eval_set(gold, ".yaml"), encoding="utf-8")
    prediction_path = tmp_path / "predictions.json"
    prediction_path.write_text(json.dumps({"d": {"annotation": _annotation()}}), encoding="utf-8")
    result = CliRunner().invoke(eval_app, ["score", str(eval_path), str(prediction_path)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["event_type"]["metric"] == "cohen_kappa"
    assert report["surprise"]["metric"] == "pearson_correlation"
    assert report["is_new_information"]["wilson_high"] > 0


def test_annotation_eval_set_rejects_non_contract_payload_and_non_verbatim_evidence():
    valid = {
        "id": "d",
        "publisher": "P",
        "published_at": "2025-01-01",
        "text": "A short source sentence.",
        "annotation": _annotation(),
    }
    with pytest.raises(ValueError):
        EvalSet(task="annotation", documents=[{**valid, "annotation": {"event_type": "bad"}}])
    invalid_evidence = _annotation()
    invalid_evidence["entities"][0]["evidence_quote"] = "not in the source"
    with pytest.raises(ValueError, match="exact substring"):
        EvalSet(task="annotation", documents=[{**valid, "annotation": invalid_evidence}])


def test_annotation_adjudicate_cli_merges_owner_reviewed_agreements_and_disagreements(
    tmp_path, monkeypatch
):
    from mi.eval import cli as eval_cli

    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    artifact_dir = tmp_path / "data" / "eval" / "annotation-drafts"
    artifact_dir.mkdir(parents=True)
    labels = {
        "agreement": _annotation(),
        "disagreement": _annotation("guidance"),
    }
    source = EvalSet(
        task="annotation",
        documents=[
            {
                "id": doc_id,
                "publisher": "P",
                "published_at": "2025-01-01",
                "text": "raised its outlook",
            }
            for doc_id in labels
        ],
    )
    source_path = artifact_dir / "source-eval.yaml"
    source_path.write_text(serialize_eval_set(source, ".yaml"), encoding="utf-8")
    diff = {
        "agreement": {
            "fields": [],
            "agreement": True,
            "drafts": {"anthropic": {"annotation": labels["agreement"]}},
        },
        "disagreement": {
            "fields": ["annotation"],
            "agreement": False,
            "drafts": {"anthropic": {"annotation": labels["disagreement"]}},
        },
    }
    diff_path = artifact_dir / "disagreements.json"
    diff_path.write_text(json.dumps(diff), encoding="utf-8")
    (artifact_dir / "union.json").write_text(
        json.dumps({doc_id: {"annotation": label} for doc_id, label in labels.items()}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        eval_cli,
        "adjudicate_interactive",
        lambda _diff, *, task: (
            {
                "agreement": {"annotation": labels["agreement"]},
                "disagreement": {"annotation": labels["disagreement"]},
            }
            if task == "annotation"
            else pytest.fail("source task was not passed to annotation adjudication")
        ),
    )
    out = tmp_path / "data" / "eval" / "gold-candidate.yaml"
    result = CliRunner().invoke(
        eval_cli.eval_app, ["adjudicate", str(diff_path), "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    completed = load_eval_set(out)
    assert completed.task == "annotation"
    assert {doc.id for doc in completed.documents} == set(labels)
    assert all(doc.annotation is not None for doc in completed.documents)
