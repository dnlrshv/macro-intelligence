"""CLI for extraction label drafting, adjudication, scoring and route comparison."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated

import typer
import yaml

from mi.eval.artifacts import output_dir
from mi.eval.bakeoff import BakeoffError, run_bakeoff
from mi.eval.metrics import evaluate, evaluate_annotations, evaluation_documents
from mi.eval.schema import (
    EvalDocument,
    EvalSet,
    exclude_gold_documents,
    load_eval_set,
    write_eval_artifact,
    write_eval_set,
)
from mi.eval.workflow import (
    adjudicate_blind_interactive,
    adjudicate_interactive,
    blind_annotation_sample,
    disagreements,
    draft_labels,
    publisher_time_split,
    union_labels,
)
from mi.llm.billing import BillingIdentityError
from mi.llm.delivery import UnsupportedDelivery
from mi.llm.router import RouteEntry, Routing
from mi.ops.window import window_command

eval_app = typer.Typer(
    no_args_is_help=True, help="Build and score forecast extraction and news annotation evals."
)


def _routes(path: Path | None, task: str) -> dict[str, RouteEntry]:
    config = Routing.load(path)
    entries = config.route(task)
    families = {}
    for entry in entries:
        from mi.eval.workflow import model_family

        families.setdefault(model_family(entry), entry)
    return families


@eval_app.command("draft")
def draft_command(
    eval_set: Annotated[Path, typer.Argument(exists=True, readable=True)],
    out_dir: Annotated[
        Path, typer.Option("--out", help="Directory for immutable raw draft JSONL.")
    ],
    routing: Annotated[Path | None, typer.Option(help="Optional mi.llm routing YAML.")] = None,
    task: Annotated[
        str, typer.Option(help="Routing task containing the independent draft families.")
    ] = "eval_draft",
    kind: Annotated[
        str, typer.Option(help="Evaluation contract: extraction or annotation.")
    ] = "extraction",
    exclude_gold: Annotated[
        list[Path] | None,
        typer.Option("--exclude-gold", help="Frozen gold eval set to exclude by ID and story."),
    ] = None,
) -> None:
    """Draft labels independently with two or three provider families and list disagreements."""
    try:
        if kind not in {"extraction", "annotation"}:
            raise ValueError("kind must be extraction or annotation")
        source_set = load_eval_set(eval_set).model_copy(update={"task": kind})
        if exclude_gold:
            gold_sets = [load_eval_set(path) for path in exclude_gold]
            if any(not gold.frozen for gold in gold_sets):
                raise ValueError("--exclude-gold requires frozen gold eval sets")
            candidates = exclude_gold_documents(source_set.documents, gold_sets)
            source_set = source_set.model_copy(update={"documents": candidates})
        drafts = draft_labels(
            source_set,
            _routes(routing, task) if routing else _routes_default(task),
            out_dir,
            task=kind,
        )
    except (ValueError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _, _, out_dir = output_dir(out_dir)
    diff = disagreements(
        drafts,
        set(source_set.by_id()),
        include_agreements=kind == "annotation",
    )
    if kind == "annotation":
        # Keep every disagreement and a deterministic 50-document sample of agreements for audit.
        import hashlib

        agreements = sorted(
            (doc_id for doc_id, row in diff.items() if row["agreement"]),
            key=lambda doc_id: hashlib.sha256(f"q4a-agreement-audit:{doc_id}".encode()).digest(),
        )
        audit_ids = set(agreements[:50])
        diff = {
            doc_id: row
            for doc_id, row in diff.items()
            if not row["agreement"] or doc_id in audit_ids
        }
    write_eval_set(source_set, out_dir / "source-eval.yaml")
    write_eval_artifact(
        out_dir / "union.json",
        json.dumps(union_labels(drafts), ensure_ascii=False, indent=2) + "\n",
    )
    path = out_dir / "disagreements.json"
    write_eval_artifact(path, json.dumps(diff, ensure_ascii=False, indent=2) + "\n")
    typer.echo(
        f"Drafted {len(drafts)} families; {len(diff)} documents need owner adjudication: {path}"
    )


def _routes_default(task: str) -> dict[str, RouteEntry]:
    return _routes(None, task)


@eval_app.command("adjudicate")
def adjudicate_command(
    disagreements_file: Annotated[Path, typer.Argument(exists=True, readable=True)],
    out: Annotated[Path, typer.Option("--out", help="Output YAML, JSON, or JSONL gold eval set.")],
    eval_set: Annotated[
        Path | None,
        typer.Option(
            "--eval-set", help="Source set; defaults to draft artifacts/source-eval.yaml."
        ),
    ] = None,
) -> None:
    """Resolve disagreements and write a complete loadable gold eval set."""
    diff = json.loads(disagreements_file.read_text(encoding="utf-8"))
    source = eval_set or disagreements_file.parent / "source-eval.yaml"
    if not source.is_file():
        raise typer.BadParameter("source eval set not found; pass it with --eval-set")
    source_set = load_eval_set(source)
    resolved = adjudicate_interactive(diff, task=source_set.task)
    union_path = disagreements_file.parent / "union.json"
    union = json.loads(union_path.read_text(encoding="utf-8")) if union_path.exists() else {}
    unresolved = set(diff) - set(resolved)
    if unresolved:
        raise typer.BadParameter(
            "gold generation requires owner adjudication for every disagreement or omission; "
            f"unresolved documents: {', '.join(sorted(unresolved))}"
        )
    documents = []
    for document in source_set.documents:
        if document.id in resolved:
            labels = resolved[document.id]
        elif document.id in union:
            labels = union[document.id]
        else:
            raise typer.BadParameter(
                f"gold generation has no covered draft or owner decision for {document.id}"
            )
        omission = any(
            label is None for label in diff.get(document.id, {}).get("drafts", {}).values()
        )
        if source_set.task == "annotation":
            from mi.extraction.contracts import AnnotationPayload, validate_annotation

            annotation = labels.get("annotation")
            if not isinstance(annotation, dict):
                raise typer.BadParameter(
                    f"owner labels for {document.id} need an annotation object"
                )
            try:
                checked = AnnotationPayload.model_validate(annotation)
            except ValueError as exc:
                raise typer.BadParameter(f"invalid annotation for {document.id}: {exc}") from exc
            try:
                validate_annotation(checked, document.text)
            except ValueError as exc:
                raise typer.BadParameter(
                    f"invalid annotation evidence for {document.id}: {exc}"
                ) from exc
            documents.append(
                document.model_copy(update={"annotation": checked.model_dump(mode="json")})
            )
            continue
        forecasts = labels.get("forecasts")
        views = labels.get("views")
        if not isinstance(forecasts, list) or not isinstance(views, list):
            raise typer.BadParameter(
                f"owner labels for {document.id} must include views and forecasts arrays"
            )
        if omission and not forecasts and labels.get("reviewed_zero_labels") is not True:
            raise typer.BadParameter(
                f"{document.id} has a missing family draft; empty forecasts require "
                "reviewed_zero_labels: true"
            )
        documents.append(
            EvalDocument.model_validate(
                {
                    **document.model_dump(mode="python"),
                    "views": views,
                    "forecasts": forecasts,
                    "reviewed_zero_labels": labels.get("reviewed_zero_labels", False),
                }
            )
        )
    complete = EvalSet(task=source_set.task, version=source_set.version, documents=documents)
    write_eval_set(complete, out)
    typer.echo(f"Saved complete {len(complete.documents)}-document gold eval set to {out}")


@eval_app.command("split")
def split_command(
    eval_set: Annotated[Path, typer.Argument(exists=True, readable=True)],
    out: Annotated[Path, typer.Option("--out")],
    test_fraction: Annotated[float, typer.Option(min=0.01, max=0.99)] = 0.2,
) -> None:
    """Mark held-out documents by publisher and publication time."""
    split = publisher_time_split(load_eval_set(eval_set), test_fraction=test_fraction)
    write_eval_set(split, out)
    test = [d for d in split.documents if d.split == "test"]
    train = [d for d in split.documents if d.split == "train"]
    typer.echo(f"Wrote {len(train)} train and {len(test)} held-out test documents to {out}")


@eval_app.command("score")
def score_command(
    eval_set: Annotated[Path, typer.Argument(exists=True, readable=True)],
    predictions: Annotated[Path, typer.Argument(exists=True, readable=True)],
    out: Annotated[Path | None, typer.Option("--out")] = None,
) -> None:
    """Score a JSON mapping of document ids to extracted labels against gold."""
    loaded = load_eval_set(eval_set)
    scorer = evaluate_annotations if loaded.task == "annotation" else evaluate
    prediction_rows = json.loads(predictions.read_text(encoding="utf-8"))
    if not isinstance(prediction_rows, dict):
        raise typer.BadParameter("predictions must be a JSON object keyed by document ID")
    test_documents = evaluation_documents(loaded.documents)
    if loaded.task == "annotation":
        from mi.extraction.contracts import AnnotationPayload, validate_annotation

        normalized = {}
        for doc in test_documents:
            if doc.id not in prediction_rows:
                continue
            row = prediction_rows[doc.id]
            payload = row.get("annotation", row) if isinstance(row, dict) else row
            if not isinstance(payload, dict) or type(payload.get("is_new_information")) is not bool:
                raise typer.BadParameter(
                    f"prediction for {doc.id} needs a boolean is_new_information field"
                )
            checked = AnnotationPayload.model_validate(payload)
            validate_annotation(checked, doc.text)
            normalized[doc.id] = {"annotation": checked.model_dump(mode="json")}
        prediction_rows = normalized
    result = scorer(test_documents, prediction_rows)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if out:
        write_eval_artifact(out, text)
    typer.echo(text, nl=False)


@eval_app.command("bakeoff")
@window_command
def bakeoff_command(
    eval_set: Annotated[Path, typer.Argument(exists=True, readable=True)],
    routing: Annotated[Path, typer.Argument(exists=True, readable=True)],
    out: Annotated[Path, typer.Option("--out")],
    task: Annotated[str, typer.Option()] = "eval_bakeoff",
) -> None:
    """Run all configured task routes and write a Markdown report and routing suggestion."""
    from mi.core.settings import Settings
    from mi.db.engine import make_engine

    try:
        entries = Routing.load(routing).route(task)
    except (UnsupportedDelivery, BillingIdentityError) as exc:  # e.g. delivery: batch, or
        # an alias of a first-party provider's billing: nothing runs
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    routes = {f"{entry.provider}/{entry.model}/{entry.mode}": entry for entry in entries}
    raw_output = out.parent / f"{out.stem}-raw"
    # Paid API routes price and record every call in the USD ledger (MI_PG_DSN).
    dsn = Settings().pg_dsn
    engine = make_engine(dsn) if dsn else None
    try:
        report, _ = run_bakeoff(
            load_eval_set(eval_set), routes, raw_output_dir=raw_output, engine=engine
        )
    except BakeoffError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        if engine is not None:
            engine.dispose()
    write_eval_artifact(out, report)
    typer.echo(f"Wrote bake-off report and auditable raw outputs to {out}")


@eval_app.command("blind-sample")
def blind_sample_command(
    eval_set: Annotated[Path, typer.Argument(exists=True, readable=True)],
    out: Annotated[Path, typer.Option("--out")],
    seed: Annotated[str, typer.Option()] = "mi-q4a-v1",
) -> None:
    """Select a blind owner-label subset (50 documents by default)."""
    subset = blind_annotation_sample(load_eval_set(eval_set), size=50, seed=seed)
    write_eval_set(subset, out)
    typer.echo(f"Wrote blind {len(subset.documents)}-document annotation subset to {out}")


@eval_app.command("blind-adjudicate")
def blind_adjudicate_command(
    eval_set: Annotated[Path, typer.Argument(exists=True, readable=True)],
    out: Annotated[Path, typer.Option("--out")],
) -> None:
    """Collect owner labels without showing model drafts, then save an unfrozen gold candidate."""
    source = load_eval_set(eval_set)
    if source.task != "annotation" or any(doc.annotation is not None for doc in source.documents):
        raise typer.BadParameter("blind adjudication requires an unlabeled annotation subset")
    labeled = adjudicate_blind_interactive(source)
    write_eval_set(labeled, out)
    typer.echo(f"Saved {len(labeled.documents)} blind owner labels to {out}")


@eval_app.command("freeze")
def freeze_command(
    eval_set: Annotated[Path, typer.Argument(exists=True, readable=True)],
    out: Annotated[Path, typer.Option("--out")],
    gold_version: Annotated[str, typer.Option()],
) -> None:
    """Create an immutable, checksummed version of a completed annotation gold set."""
    source = load_eval_set(eval_set)
    if not gold_version.strip():
        raise typer.BadParameter("gold-version must be non-empty")
    if (
        source.task != "annotation"
        or not source.documents
        or any(doc.annotation is None for doc in source.documents)
    ):
        raise typer.BadParameter("freeze requires a fully owner-labeled annotation eval set")
    frozen = source.model_copy(
        update={
            "gold_version": gold_version,
            "frozen": True,
            "gold_document_ids": [doc.id for doc in source.documents],
            "gold_story_cluster_ids": sorted(
                {doc.story_cluster_id for doc in source.documents if doc.story_cluster_id}
            ),
        }
    )
    digest = hashlib.sha256(
        yaml.safe_dump(frozen.model_dump(mode="json"), allow_unicode=True, sort_keys=True).encode(
            "utf-8"
        )
    ).hexdigest()
    write_eval_set(frozen, out)
    typer.echo(
        f"Froze gold set {gold_version} ({len(source.documents)} documents, sha256 {digest})"
    )
