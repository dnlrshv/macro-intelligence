import hashlib
import json
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlalchemy import event, text
from sqlalchemy.orm import Session

from mi.annotation.contracts import ANNOTATION_SCHEMA
from mi.annotation.store import (
    SeatConfig,
    record_failed_annotation,
    store_annotation,
    store_batch_annotations,
)
from mi.core.ids import sha256_text
from mi.core.redistribution import premium_body_meta
from mi.db import export as db_export
from mi.db import migrate
from mi.db.models import (
    Annotation,
    Document,
    ExtractionRun,
    PriceVintage,
    ReactionContract,
    ReactionEvaluation,
    ReactionLabel,
    ReactionReturn,
    Source,
)
from mi.eval.schema import EvalDocument, EvalSet, write_eval_set
from mi.llm.batching import batch_schema
from mi.llm.types import SchemaValidationError
from mi.llm.validate import parse_and_validate

pytestmark = pytest.mark.db


def seed(engine):
    """Six ordered dates: two train, two crossovers, two held-out publisher dates."""
    ids = []
    with Session(engine) as s, s.begin():
        sources = [Source(slug=x, name=x, source_type="rss") for x in ("a", "z")]
        s.add_all(sources)
        s.flush()
        for i in range(6):
            at = datetime(2026, 1, i + 1, 8, tzinfo=UTC)
            body = f"quoted story {i}"
            doc = Document(
                source_id=sources[i % 2].id,
                clean_text=body,
                text_sha256=sha256_text(body),
                title=f"Title {i}",
                published_at=at,
                published_at_confidence="high",
                published_at_tz="UTC",
                first_seen_at=at,
                ingested_at=at,
                available_at=at,
                created_at=at,
                updated_at=at,
                story_cluster_id=f"story-{i}",
                meta={"origin": i},
            )
            s.add(doc)
            s.flush()
            ids.append(doc.id)
            for seat, surprise in (("seat-a", 2), ("seat-b", 0)):
                ann = store_annotation(
                    s,
                    doc=doc,
                    seat_config=SeatConfig(
                        seat=seat,
                        provider="test",
                        mode="cli",
                        requested_model="model",
                        effort="high",
                        cli_version="v1",
                    ),
                    payload={
                        "event_type": "earnings",
                        "is_new_information": True,
                        "surprise": surprise,
                        "summary_en": "A summary.",
                        "entities": [
                            {
                                "kind": "ticker",
                                "unresolved_text": "Company",
                                "direction": 1,
                                "magnitude": 2,
                                "sentiment": 0.5,
                                "expected_horizon": "days",
                                "confidence": 0.8,
                                "evidence_quote": "quoted",
                            }
                        ],
                    },
                    raw_output={"secret_gold_batch_text": "must not enter export"},
                )
                # Append-only DB trigger prevents changing times; real runner times remain
                # retrospective here, which also exercises the explicit timing stratum.
                assert ann.id
    return ids


def gold():
    return EvalSet(
        frozen=True,
        gold_version="gold-1",
        documents=[EvalDocument(id=str(uuid4()), publisher="gold", published_at="2026-01-01")],
    )


def read(directory):
    records = [json.loads(line) for line in (directory / "dataset.jsonl").read_text().splitlines()]
    return records, json.loads((directory / "dataset_card.json").read_text())


def export(engine, **kwargs):
    return db_export.export_dataset(engine, frozen_gold_sets=[gold()], test_fraction=0.5, **kwargs)


def label(s, doc, *, anchor_day=1, horizon=1, evaluated=True, revision=1):
    vintage = PriceVintage(
        id=uuid4(),
        source="fixture",
        cutoff=datetime(2026, 1, 10, tzinfo=UTC),
        manifest={"checksum": "prices"},
    )
    s.add(vintage)
    version = str(uuid4())
    opens = [datetime(2026, 1, day, 10, tzinfo=UTC).isoformat() for day in range(1, 15)]
    contract = ReactionContract(
        policy_version=version,
        calendar_version=version,
        manifest={"policy": {"version": version}, "calendar": {"opens": opens, "timezone": "UTC"}},
    )
    s.add(contract)
    s.flush()
    dimensions = {
        "asset": "SPX",
        "anchor": datetime(2026, 1, anchor_day, 10, tzinfo=UTC),
        "horizon": horizon,
        "policy_version": version,
        "calendar_version": version,
        "vintage_id": vintage.id,
    }
    window = ReactionReturn(**dimensions, inputs={"input_price": 100, "vendor": "fixture"})
    s.add(window)
    s.flush()
    s.add(
        ReactionLabel(
            document_id=doc,
            document_revision=revision,
            prospective=True,
            **dimensions,
            return_id=window.id,
            inputs={"selection": "context"},
        )
    )
    if evaluated:
        for day in (10, 11):
            s.add(
                ReactionEvaluation(
                    return_id=window.id,
                    evaluated_at=datetime(2026, 1, day, tzinfo=UTC),
                    unit="fraction",
                    matured=True,
                    raw=0.1,
                    excess=None,
                    scaled=None,
                    raw_reason=None,
                    excess_reason="benchmark_missing",
                    scaled_reason="volatility_missing",
                    final=True,
                )
            )
    return window.id


def test_export_document_annotations_consensus_labels_card_and_reproducibility(engine):
    ids = seed(engine)
    with Session(engine) as s, s.begin():
        label(s, ids[0])
    frozen = gold()
    path = db_export.export_dataset(engine, frozen_gold_sets=[frozen], test_fraction=0.5)
    records, card = read(path)
    assert path.parent.name == "v1"
    assert len(records) == 6
    record = next(r for r in records if r["id"] == str(ids[0]))
    doc = record["document"]
    assert doc["clean_text"] == "quoted story 0"
    assert doc["meta"] == {"origin": 0}
    assert doc["source"]["slug"] == "a"
    assert doc["published_at_tz"] == "UTC" and doc["content_version"] == 1
    assert len(doc["annotations"]) == 2
    ann = doc["annotations"][0]
    assert ann["run"]["provider"] == "test"
    assert ann["input_signature"] and ann["seat_revision"] and ann["cli_version"] == "v1"
    assert ann["entities"][0]["evidence_quote"] == "quoted"
    assert ann["data"]["annotation"]["entities"][0]["char_end"] == 6
    assert ann["run"]["raw_json_sha256"] and "raw_json" not in ann["run"]
    assert "must not enter export" not in (path / "dataset.jsonl").read_text()
    assert record["consensus"]["surprise"] == 1
    reaction = doc["reaction_labels"][0]
    assert len(reaction["evaluations"]) == 2
    assert reaction["evaluation"]["evaluated_at"].startswith("2026-01-11")
    assert reaction["evaluation"]["excess_reason"] == "benchmark_missing"
    assert reaction["window"]["inputs"]["input_price"] == 100
    assert reaction["vintage"]["manifest"]["checksum"] == "prices"
    assert reaction["contract"]["manifest"]["calendar"]["opens"]
    assert card["schema_version"] == 2 and card["consensus_policy"] == "equal-seat-v1"
    assert len(card["seats"]) == 2 and card["template_hashes"] and card["prompt_hashes"]
    assert card["gold_sets"][0]["gold_version"] == "gold-1"
    assert card["date_range"]["start"].startswith("2026-01-01")
    assert card["label_coverage"]["SPX|h=1|prospective=True"] == 1
    assert card["missing_label_reasons"]["excess:benchmark_missing"] == 1
    assert card["label_support"] == {
        "documents": 6,
        "documents_with_labels": 1,
        "documents_without_labels": 5,
        "labels": 1,
        "current_revision_labels": 1,
        "evaluated": 1,
        "matured": 1,
        "raw_present": 1,
        "excess_present": 0,
        "scaled_present": 0,
    }
    assert card["annotation_timing"]["retrospective"] == 12
    manifest = json.loads((path / "manifest.json").read_text())
    for name, info in manifest["files"].items():
        assert hashlib.sha256((path / name).read_bytes()).hexdigest() == info["sha256"]
    assert manifest["dataset_id"] == path.name
    assert migrate.heads() == (manifest["alembic_revision"],)
    train = [r for r in records if r["split"] == "train"]
    test = [r for r in records if r["split"] == "test"]
    assert {r["document"]["publisher"] for r in train}.isdisjoint(
        {r["document"]["publisher"] for r in test}
    )
    assert max(r["document"]["split_at"] for r in train) < min(
        r["document"]["split_at"] for r in test
    )
    before = {p.name: p.read_bytes() for p in path.iterdir()}
    assert db_export.export_dataset(engine, frozen_gold_sets=[frozen], test_fraction=0.5) == path
    assert before == {p.name: p.read_bytes() for p in path.iterdir()}
    assert path.stat().st_mode & 0o777 == 0o700
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in path.iterdir())


def test_export_gold_ids_and_reposts_excluded_even_if_gold_predates_clustering(engine):
    ids = seed(engine)
    with Session(engine) as s, s.begin():
        s.get(Document, ids[2]).story_cluster_id = "gold-story"
        s.get(Document, ids[3]).story_cluster_id = "gold-story"
    frozen = EvalSet(
        frozen=True,
        gold_version="old",
        documents=[EvalDocument(id=str(ids[2]), publisher="a", published_at="2026-01-03")],
    )
    destination = db_export.export_dataset(engine, frozen_gold_sets=[frozen], test_fraction=0.5)
    records, card = read(destination)
    assert {r["id"] for r in records}.isdisjoint({str(ids[2]), str(ids[3])})
    assert card["gold_documents_and_reposts_excluded"] == 2


def test_export_story_reposts_cross_publishers_excluded_and_provenance_kept(engine):
    ids = seed(engine)
    with Session(engine) as s, s.begin():
        s.get(Document, ids[2]).story_cluster_id = "shared"
        s.get(Document, ids[3]).story_cluster_id = "shared"
    records, card = read(export(engine))
    story = next(r for r in records if r["story_id"] == "shared")
    assert story["split"] == "excluded"
    assert len(story["sightings"]) == 1
    assert len(story["sightings"][0]["annotations"]) == 2
    assert len(records) == 5 and card["reposts_collapsed"] == 1


def test_export_purges_cross_boundary_outcomes_and_unknown_endpoints(engine):
    ids = seed(engine)
    with Session(engine) as s, s.begin():
        label(s, ids[2], anchor_day=3, horizon=3)
        label(s, ids[0], anchor_day=14, horizon=1, revision=2)
    records, card = read(export(engine))
    assert next(r for r in records if r["id"] == str(ids[2]))["exclusion_reasons"] == [
        "outcome_crosses_split_or_unknown_end"
    ]
    assert next(r for r in records if r["id"] == str(ids[0]))["split"] == "train"
    assert card["outcome_purged_stories"] == 1


def test_export_current_revision_backfill_time_and_failed_attempts(engine):
    ids = seed(engine)
    with Session(engine) as s, s.begin():
        doc = s.get(Document, ids[2])
        doc.content_version = 2
        doc.backfill = True
        doc.ingested_at = datetime(2026, 1, 6, tzinfo=UTC)
        run = ExtractionRun(
            task="annotation",
            provider="test",
            mode="cli",
            model="m",
            prompt_sha="a" * 64,
            schema_version="v1",
            raw_json={},
        )
        s.add(run)
        s.flush()
        s.add(
            Annotation(
                extraction_run_id=run.id,
                document_id=doc.id,
                content_version=2,
                input_signature="b" * 64,
                seat_revision="failed",
                template_sha="c" * 64,
                schema_version="v1",
                effort="high",
                requested_model="m",
                resolved_model="m",
                cli_version="v1",
                ok=False,
                status="failed",
                error="quota",
            )
        )
    records, _ = read(export(engine))
    record = next(r for r in records if r["id"] == str(ids[2]))
    assert record["split"] == "excluded" and record["consensus"] is None
    assert len(record["document"]["annotations"]) == 3
    assert sum(a["ok"] for a in record["document"]["annotations"]) == 2
    assert all(a["timing"] == "retrospective" for a in record["document"]["annotations"])


def test_export_snapshot_repeatable_read_read_only_and_concurrent_writer(engine):
    ids = seed(engine)
    fired = False
    observed = []

    def after(conn, cursor, statement, parameters, context, executemany):
        nonlocal fired
        if statement.startswith("SELECT") and "documents" in statement and not fired:
            fired = True
            observed.append(conn.execute(text("SHOW transaction_isolation")).scalar_one())
            observed.append(conn.execute(text("SHOW transaction_read_only")).scalar_one())
            with engine.begin() as writer:
                writer.execute(
                    text("UPDATE documents SET title='concurrent' WHERE id=:id"), {"id": ids[0]}
                )

    event.listen(engine, "after_cursor_execute", after)
    try:
        records, _ = read(export(engine))
    finally:
        event.remove(engine, "after_cursor_execute", after)
    assert fired and observed == ["repeatable read", "on"]
    assert next(r for r in records if r["id"] == str(ids[0]))["document"]["title"] == "Title 0"


def test_export_atomic_failure_cleanup_and_previous_generation_survives(engine, monkeypatch):
    seed(engine)
    frozen = gold()
    path = db_export.export_dataset(engine, frozen_gold_sets=[frozen], test_fraction=0.5)
    old = (path / "dataset.jsonl").read_bytes()
    original = db_export._fsync

    def fail(path):
        if path.name == "dataset_card.json":
            raise OSError("simulated crash before install")
        original(path)

    monkeypatch.setattr(db_export, "_fsync", fail)
    # Different split policy produces a new content generation.
    with pytest.raises(OSError, match="simulated crash"):
        db_export.export_dataset(engine, frozen_gold_sets=[frozen], test_fraction=0.4)
    assert (path / "dataset.jsonl").read_bytes() == old
    assert not list(path.parent.glob(".*.partial-*"))
    assert list(path.parent.iterdir()) == [path]


def test_export_guard_symlinks_and_invalid_gold_fail_before_database(
    engine, offline_data, tmp_path
):
    from mi.core.guard import DataRootError
    from mi.core.settings import Settings

    with pytest.raises(ValueError, match="frozen"):
        db_export.export_dataset(None, frozen_gold_sets=[])
    with pytest.raises(ValueError, match="frozen"):
        db_export.export_dataset(None, frozen_gold_sets=[EvalSet(documents=[])])
    with pytest.raises(DataRootError):
        db_export.export_dataset(
            None,
            frozen_gold_sets=[gold()],
            settings=Settings(data_root=tmp_path / "absent", allow_any_data_root=False),
        )
    offline_data.mkdir(exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (offline_data / "exports").symlink_to(outside, target_is_directory=True)
    with pytest.raises((ValueError, DataRootError), match="symlink"):
        db_export.export_dataset(None, frozen_gold_sets=[gold()])
    assert list(outside.iterdir()) == []


def test_export_frozen_gold_checksum_and_tampered_generation_refused(engine, offline_data):
    seed(engine)
    frozen = gold()
    gold_path = offline_data / "eval" / "gold.yaml"
    write_eval_set(frozen, gold_path)
    directory = db_export.export_dataset(engine, frozen_gold_sets=[gold_path], test_fraction=0.5)
    (directory / "dataset.jsonl").write_text("corrupt")
    with pytest.raises(ValueError, match="integrity"):
        db_export.export_dataset(engine, frozen_gold_sets=[gold_path], test_fraction=0.5)
    gold_path.write_text(gold_path.read_text().replace("gold-1", "tampered"))
    with pytest.raises(ValueError, match="checksum"):
        db_export.export_dataset(None, frozen_gold_sets=[gold_path])


def test_export_unknown_endpoint_and_empty_splits_fail_closed(engine):
    ids = seed(engine)
    with Session(engine) as s, s.begin():
        label(s, ids[0], anchor_day=14, horizon=3)
    records, _ = read(export(engine))
    assert next(r for r in records if r["id"] == str(ids[0]))["split"] == "excluded"
    with Session(engine) as s, s.begin():
        label(s, ids[2], anchor_day=14, horizon=3)
    with pytest.raises(ValueError, match="empty train or test"):
        export(engine)


def test_export_missing_evaluations_and_missing_text(engine):
    ids = seed(engine)
    with Session(engine) as s, s.begin():
        label(s, ids[5], evaluated=False)
        doc = s.get(Document, ids[3])
        doc.clean_text = None
    records, card = read(export(engine))
    assert str(ids[3]) not in {r["id"] for r in records}
    assert card["missing_text_excluded"] == 1
    assert card["missing_label_reasons"] == {
        "raw:not_evaluated": 1,
        "excess:not_evaluated": 1,
        "scaled:not_evaluated": 1,
    }
    reaction = next(r for r in records if r["id"] == str(ids[5]))["document"]["reaction_labels"][0]
    assert reaction["evaluation"] is None and reaction["evaluations"] == []


def test_export_reports_prospective_annotation_before_anchor(engine):
    ids = seed(engine)
    with Session(engine) as s, s.begin():
        label(s, ids[0])
        at = datetime(2026, 1, 1, 9, tzinfo=UTC)
        run = ExtractionRun(
            task="annotation",
            provider="test",
            mode="cli",
            model="m",
            prompt_sha="a" * 64,
            schema_version="v1",
            raw_json={},
            created_at=at,
            provenance={"seat": "early-seat"},
        )
        s.add(run)
        s.flush()
        s.add(
            Annotation(
                extraction_run_id=run.id,
                document_id=ids[0],
                content_version=1,
                input_signature="b" * 64,
                seat_revision="early-revision",
                template_sha="c" * 64,
                schema_version="v1",
                effort="high",
                requested_model="m",
                resolved_model="m",
                cli_version="v1",
                event_type="earnings",
                is_new_information=True,
                surprise=0,
                summary_en="Early summary.",
                created_at=at,
            )
        )
    records, card = read(export(engine))
    annotations = next(r for r in records if r["id"] == str(ids[0]))["document"]["annotations"]
    assert next(a for a in annotations if a["seat"] == "early-seat")["timing"] == "prospective"
    assert card["annotation_timing"]["prospective"] == 1


def test_export_gold_inputs_cannot_escape_root_or_follow_symlinks(offline_data, tmp_path):
    outside = tmp_path / "outside.yaml"
    # Validation occurs before any attempted read of even a nonexistent outside file.
    with pytest.raises(ValueError, match="beneath MI_DATA_ROOT"):
        db_export.export_dataset(None, frozen_gold_sets=[outside])
    with pytest.raises(ValueError, match="beneath MI_DATA_ROOT"):
        db_export.export_dataset(None, frozen_gold_sets=["../outside.yaml"])
    offline_data.mkdir(exist_ok=True)
    (offline_data / "gold.yaml").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        db_export.export_dataset(None, frozen_gold_sets=["gold.yaml"])


def test_export_rejects_symlink_generation_and_cleans_interrupted_staging(engine):
    seed(engine)
    frozen = gold()
    path = db_export.export_dataset(engine, frozen_gold_sets=[frozen], test_fraction=0.5)
    leftover = path.parent / ".2026-01-01.partial-dead"
    leftover.mkdir()
    (leftover / "unfinished").write_text("interrupted")
    db_export.export_dataset(engine, frozen_gold_sets=[frozen], test_fraction=0.5)
    assert not leftover.exists()
    (path / "dataset_card.json").unlink()
    (path / "dataset_card.json").symlink_to(path / "manifest.json")
    with pytest.raises(ValueError, match="integrity"):
        db_export.export_dataset(engine, frozen_gold_sets=[frozen], test_fraction=0.5)


def test_export_only_publishes_complete_generation(engine, monkeypatch):
    seed(engine)
    original = db_export._swap_into_place
    called = False

    def install(staging, final, parent):
        nonlocal called
        called = True
        assert not final.exists()
        assert {p.name for p in staging.iterdir()} == {
            "dataset.jsonl",
            "dataset_card.json",
            "manifest.json",
        }
        assert read(staging)[0]
        original(staging, final, parent)
        assert read(final)[0]

    monkeypatch.setattr(db_export, "_swap_into_place", install)
    export(engine)
    assert called


def test_export_failed_batch_raw_output_cannot_leak_gold_text(engine):
    """A raw output of a call shared with a document outside the export (here a textless one;
    a gold or premium document is outside it too) stays a fingerprint (Q11a keeps the Q5
    protection)."""
    ids = seed(engine)
    seat = SeatConfig(
        seat="failed",
        provider="test",
        mode="cli",
        requested_model="m",
        effort="high",
        cli_version="v1",
    )
    with Session(engine) as s, s.begin():
        outside = Document(
            source_id=s.get(Document, ids[0]).source_id, clean_text="", content_version=1
        )
        s.add(outside)
        s.flush()
        store_batch_annotations(
            s,
            docs=[s.get(Document, ids[0]), outside],
            seat_config=seat,
            errors_by_doc_id=dict.fromkeys(
                [str(ids[0]), str(outside.id)], "provider rejected response"
            ),
            raw_by_doc_id={
                str(ids[0]): {"other_document": "GOLD TEXT"},
                str(outside.id): {"other_document": "GOLD TEXT"},
            },
        )
    directory = export(engine)
    assert "GOLD TEXT" not in (directory / "dataset.jsonl").read_text()
    records, card = read(directory)
    failed = next(
        a
        for a in next(r for r in records if r["id"] == str(ids[0]))["document"]["annotations"]
        if not a["ok"]
    )
    assert failed["data"]["raw_output_sha256"]
    assert failed["data"]["raw_output_withheld"] == "producing_run_crosses_export_boundary"
    assert failed["error_sha256"] == failed["data"]["error_sha256"]
    assert "error" not in failed and "error" not in failed["data"]
    assert card["distillation"]["raw_outputs"]["withheld"] == 1


@pytest.mark.parametrize("status", ["failed", "discarded"])
def test_export_single_document_call_retains_failed_raw_but_excludes_discard(engine, status):
    """Raw audit records remain in storage. Only eligible failed calls reach the export."""
    ids = seed(engine)
    raw = {"event_type": "earnings", "summary_en": "Teacher output kept in storage."}
    with Session(engine) as s, s.begin():
        attempt = record_failed_annotation(
            s,
            doc=s.get(Document, ids[0]),
            seat_config=SeatConfig(
                seat="failed",
                provider="test",
                mode="cli",
                requested_model="m",
                effort="high",
                cli_version="v1",
            ),
            error="invalid JSON",
            status=status,
            raw_output=raw,
            schema_version="v4",
        )
        attempt_id = attempt.id
    records, card = read(export(engine))
    annotations = next(r for r in records if r["id"] == str(ids[0]))["document"]["annotations"]
    matches = [a for a in annotations if a["id"] == str(attempt_id)]
    if status == "discarded":
        assert matches == []
        assert card["distillation"]["annotations_excluded_all_entities_dropped"] == 1
    else:
        (failed,) = matches
        assert failed["data"]["raw_output"] == raw
        assert (
            failed["error_sha256"] == failed["data"]["error_sha256"] == _fingerprint("invalid JSON")
        )
        assert failed["join_keys"] == {"document_id": str(ids[0]), "content_version": 1}
        assert card["distillation"]["raw_outputs"]["included"] == 1
    assert card["distillation"]["join_keys"]["reaction_label"] == [
        "document_id",
        "document_revision",
    ]
    with Session(engine) as s:
        assert s.get(Annotation, attempt_id).data["raw_output"] == raw


@pytest.mark.parametrize("failure_kind", ["rejected_value", "oversized_batch"])
def test_export_shared_batch_validation_errors_cannot_leak_gold_text(engine, failure_kind):
    """Both review probes: real schema diagnostics shared across a mixed gold batch."""
    ids = seed(engine)
    marker = "GOLD_ONLY_CANARY_921c"
    gold_index = 2 if failure_kind == "rejected_value" else 1
    with Session(engine) as s, s.begin():
        docs = [s.get(Document, doc_id) for doc_id in ids]
        docs[gold_index].clean_text = marker
        docs[gold_index].text_sha256 = sha256_text(marker)
        response = {
            "results": [
                {
                    "doc_id": str(doc.id),
                    "result": {
                        "event_type": "earnings",
                        "is_new_information": True,
                        "surprise": 0,
                        "summary_en": "Valid summary.",
                        "entities": [],
                    },
                }
                for doc in docs
            ]
        }
        if failure_kind == "rejected_value":
            response["results"][gold_index]["result"]["event_type"] = marker
        else:
            response["results"][gold_index]["result"]["summary_en"] = marker
            response["results"].append(response["results"][gold_index])
        _, errors = parse_and_validate(
            json.dumps(response), batch_schema(ANNOTATION_SCHEMA, [str(d.id) for d in docs])
        )
        assert marker in str(errors)
        failure = SchemaValidationError(
            f"test: output invalid after 2 repair retries: {errors[:3]}",
            errors=errors,
            last_text=json.dumps(response),
        )
        message = str(failure)
        attempts = store_batch_annotations(
            s,
            docs=docs,
            seat_config=SeatConfig(
                seat="failed-batch",
                provider="test",
                mode="cli",
                requested_model="m",
                effort="high",
                cli_version="v1",
            ),
            errors_by_doc_id={str(doc.id): message for doc in docs},
        )
        attempt_id, run_id = attempts[0].id, attempts[0].extraction_run_id
        signature, revision = attempts[0].input_signature, attempts[0].seat_revision
        original_run_provenance = dict(s.get(ExtractionRun, run_id).provenance)
    frozen = EvalSet(
        frozen=True,
        gold_version="canary-gold",
        documents=[
            EvalDocument(
                id=str(ids[gold_index]), publisher="gold", published_at="2026-01-03", text=marker
            )
        ],
    )
    directory = db_export.export_dataset(engine, frozen_gold_sets=[frozen], test_fraction=0.5)
    records, _ = read(directory)
    assert str(ids[gold_index]) not in {r["id"] for r in records}
    train = next(r for r in records if r["id"] == str(ids[0]))
    assert train["split"] == "train"
    assert marker not in (directory / "dataset.jsonl").read_text()
    failed = next(a for a in train["document"]["annotations"] if a["id"] == str(attempt_id))
    assert failed["error_sha256"] == failed["data"]["error_sha256"] == _fingerprint(message)
    assert "error" not in failed and "error" not in failed["data"]
    assert failed["run"]["id"] == str(run_id)
    assert (
        failed["run"]["provenance"]["document_inputs"] == original_run_provenance["document_inputs"]
    )
    assert failed["input_signature"] == signature and failed["seat_revision"] == revision
    assert failed["seat"] == "failed-batch" and failed["provider"] == "test"
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    assert (
        db_export.export_dataset(engine, frozen_gold_sets=[frozen], test_fraction=0.5) == directory
    )
    assert before == {p.name: p.read_bytes() for p in directory.iterdir()}
    with Session(engine) as s:
        original = s.get(Annotation, attempt_id)
        assert original.error == original.data["error"] == message


def _fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@pytest.mark.parametrize("status", ["failed", "ok"])
def test_export_fingerprints_diagnostics_in_retained_provenance(engine, status):
    ids = seed(engine)
    marker = "GOLD_PROVENANCE_CANARY_78421"
    message = f"schema validation failed: rejected {marker!r}"
    provenance = {
        "request_id": "request-001",
        "attempts": 3,
        "prompt_sha": "a" * 64,
        "error": message,
        "diagnostics": [{"errors": [message], "last_text": marker}],
        "provider_extension": {marker: {"nested": {"message": message}}},
    }
    with Session(engine) as s, s.begin():
        doc = s.get(Document, ids[0])
        config = SeatConfig(
            seat="diagnostic-seat",
            provider="test",
            mode="cli",
            requested_model="m",
            effort="high",
            cli_version="v1",
            options={"diagnostic": marker},
        )
        if status == "ok":
            ann = store_annotation(
                s,
                doc=doc,
                seat_config=config,
                payload={
                    "event_type": "earnings",
                    "is_new_information": True,
                    "surprise": 0,
                    "summary_en": "Valid summary.",
                    "entities": [],
                },
                provenance=provenance,
            )
        else:
            ann = record_failed_annotation(
                s,
                doc=doc,
                seat_config=config,
                error=message,
                status=status,
                provenance=provenance,
                # Q11a: the raw output of a single-document call is exported teacher data
                # (owner amendment B); the canary lives in the diagnostics only.
                raw_output={"summary_en": "teacher output"},
            )
        attempt_id, run_id = ann.id, ann.extraction_run_id
        identity = dict(ann.data["identity"])
        original_run_provenance = dict(s.get(ExtractionRun, run_id).provenance)
    directory = export(engine)
    records, _ = read(directory)
    train = next(r for r in records if r["id"] == str(ids[0]))
    assert train["split"] == "train"
    assert marker not in (directory / "dataset.jsonl").read_text()
    exported = next(a for a in train["document"]["annotations"] if a["id"] == str(attempt_id))
    for prov in (exported["data"]["provenance"], exported["run"]["provenance"]):
        assert prov["request_id"] == "request-001" and prov["attempts"] == 3
        assert prov["prompt_sha"] == "a" * 64
        assert prov["opaque_sha256"]
        assert "error" not in prov and "diagnostics" not in prov
    opaque = {k: provenance[k] for k in ("error", "diagnostics", "provider_extension")}
    assert exported["data"]["provenance"]["opaque_sha256"] == _fingerprint(opaque)
    assert exported["run"]["provenance"]["opaque_sha256"] == _fingerprint(
        {**opaque, "options": {"diagnostic": marker}}
    )
    assert exported["data"]["identity"] == identity
    assert exported["run"]["id"] == str(run_id)
    assert exported["run"]["provenance"]["seat"] == "diagnostic-seat"
    assert exported["run"]["provenance"]["seat_revision"] == identity["seat_revision"]
    assert exported["ok"] == (status == "ok") and exported["status"] == status
    if status != "ok":
        assert exported["data"]["raw_output"] == {"summary_en": "teacher output"}
    with Session(engine) as s:
        assert s.get(ExtractionRun, run_id).provenance == original_run_provenance
        assert s.get(Annotation, attempt_id).data["provenance"] == provenance


@pytest.mark.parametrize("allow", [False, True])
def test_dataset_export_follows_premium_body_policy(engine, monkeypatch, allow):
    from mi.core.settings import get_settings

    monkeypatch.setenv("MI_PREMIUM_BODIES", "allow" if allow else "withhold")
    get_settings.cache_clear()
    try:
        _assert_dataset_policy(engine, allow)
    finally:
        get_settings.cache_clear()


def _assert_dataset_policy(engine, allow):
    """Q10b: a body read through a premium session is never training data."""
    ids = seed(engine)
    with Session(engine) as s, s.begin():
        doc = s.get(Document, ids[3])
        doc.clean_text = "premium-only paragraph read through the stored session"
        doc.text_sha256 = sha256_text(doc.clean_text)
        doc.meta = {**doc.meta, "license_class": "premium", "full_text_access": "premium_session"}
    directory = export(engine)
    records, card = read(directory)
    if allow:
        record = next(r for r in records if r["id"] == str(ids[3]))
        assert record["document"]["license_class"] == "premium"
        assert record["document"]["full_text_access"] == "premium_session"
        assert card["document_access"]["full_text_access"]["premium_session"] == 1
        assert all("license_class" in r["document"] for r in records)
        return
    assert str(ids[3]) not in {r["id"] for r in records}
    assert str(ids[3]) not in {s["id"] for r in records for s in r["sightings"]}
    assert "premium-only paragraph" not in (directory / "dataset.jsonl").read_text()
    assert {str(i) for i in ids} - {str(ids[3])} <= {r["id"] for r in records} | {
        s["id"] for r in records for s in r["sightings"]
    }


@pytest.mark.parametrize("listed", ["documents", "gold_document_ids"])
def test_a_premium_gold_document_still_excludes_its_current_story(engine, listed):
    """Q10b round 3: the premium filter ran before the current story clusters of a gold set
    frozen before clustering were resolved, so a gold document whose body was read through a
    premium session hid its own story: the unmarked repost in that story was exported. The gold
    boundary is resolved over every document; the premium body is still never exported."""
    ids = seed(engine)
    with Session(engine) as s, s.begin():
        s.get(Document, ids[2]).story_cluster_id = "gold-story"
        s.get(Document, ids[3]).story_cluster_id = "gold-story"
        gold_doc = s.get(Document, ids[2])
        gold_doc.meta = {**gold_doc.meta, **premium_body_meta()}
    frozen = EvalSet(
        frozen=True,
        gold_version="old",
        documents=[EvalDocument(id=str(ids[2]), publisher="a", published_at="2026-01-03")],
        **({"gold_document_ids": [str(ids[2])]} if listed == "gold_document_ids" else {}),
    )
    destination = db_export.export_dataset(engine, frozen_gold_sets=[frozen], test_fraction=0.5)
    records, _card = read(destination)
    exported = {r["id"] for r in records} | {s["id"] for r in records for s in r["sightings"]}
    assert exported == {str(ids[i]) for i in (0, 1, 4, 5)}
    content = (destination / "dataset.jsonl").read_text()
    assert "quoted story 2" not in content and "quoted story 3" not in content
