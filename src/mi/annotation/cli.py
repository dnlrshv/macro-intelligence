"""CLI subcommands for ``mi annotate`` (Q2c: ``mi annotate suggest``)."""

from __future__ import annotations

import json
import re
from datetime import UTC
from pathlib import Path
from typing import TYPE_CHECKING, Annotated
from uuid import UUID

import typer

from mi.annotation.budget import budget_payload, render_budget
from mi.annotation.gate import AnnotationQuotaBlocked, AnnotationQuotaGate
from mi.annotation.panel import PanelConfigError
from mi.core.guard import DataRootError
from mi.llm.sandbox import SandboxError
from mi.ops.window import window_command

if TYPE_CHECKING:
    from sqlalchemy import Engine

    from mi.annotation.panel import PanelConfig

annotate_app = typer.Typer(
    no_args_is_help=True,
    help="Multi-model news annotation panel tools and quota-aware suggestions.",
)


@annotate_app.callback()
def _group() -> None:
    """Multi-model news annotation panel tools and quota-aware suggestions."""


@annotate_app.command("suggest")
def suggest_command(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON instead of human-readable prompts."),
    ] = False,
    seat: Annotated[
        str | None,
        typer.Option("--seat", help="Check only a single seat from annotation_panel.yaml."),
    ] = None,
    quota_status: Annotated[
        Path | None,
        typer.Option(
            "--quota-status",
            envvar="MI_QUOTA_STATUS_PATH",
            help="Path to trading-bot quota_status.json snapshot.",
        ),
    ] = None,
) -> None:
    """Report seats with spare quota and suggested document counts (no Telegram buttons).

    Paid API seats are judged by the USD guard (weekly doc and USD caps, account budget), read
    from the database when ``MI_PG_DSN`` is set; without it they report
    ``cost_ledger_unavailable``.
    """
    engine = _optional_engine()
    gate = AnnotationQuotaGate(quota_status_path=quota_status, engine=engine)
    try:
        report = gate.suggest(seat=seat)
    except (DataRootError, PanelConfigError, KeyError, AnnotationQuotaBlocked) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        if engine is not None:
            engine.dispose()

    typer.echo(report.to_json() if as_json else report.render_text())


def _optional_engine() -> Engine | None:
    from mi.core.settings import Settings
    from mi.db.engine import make_engine

    dsn = Settings().pg_dsn
    return make_engine(dsn) if dsn else None


_MONTH_RE = re.compile(r"\d{4}-(0[1-9]|1[0-2])")


@annotate_app.command("budget")
def budget_command(
    as_json: Annotated[bool, typer.Option("--json", help="Emit structured JSON.")] = False,
    month: Annotated[
        str | None, typer.Option("--month", help="UTC month YYYY-MM (default: current).")
    ] = None,
    unblock: Annotated[
        str | None,
        typer.Option(
            "--unblock",
            metavar="ACCOUNT",
            help="Lift a billing block on ACCOUNT for the current month (needs --reason).",
        ),
    ] = None,
    reason: Annotated[
        str | None, typer.Option("--reason", help="Why the account is unblocked (audit log).")
    ] = None,
    reconcile_stale_hours: Annotated[
        float | None,
        typer.Option(
            "--reconcile-stale-hours",
            min=1.0,
            help="Settle sync reservations left open longer than this using recorded usage "
            "when available, or their reserved estimate.",
        ),
    ] = None,
) -> None:
    """Paid-API spend vs budget per account and per seat for the month (Q9b)."""
    from mi.annotation.panel import load_panel_config
    from mi.core.guard import check_data_root
    from mi.core.settings import Settings
    from mi.db.engine import make_engine
    from mi.llm.spend import BudgetConfigError, SpendGuard
    from mi.llm.types import LLMError

    if month is not None and not _MONTH_RE.fullmatch(month):
        typer.echo("error: --month must be YYYY-MM", err=True)
        raise typer.Exit(code=2)
    if unblock is not None and not (reason or "").strip():
        typer.echo("error: --unblock needs --reason", err=True)
        raise typer.Exit(code=2)
    engine = None
    try:
        check_data_root(Settings())
        engine = make_engine()
        guard = SpendGuard(engine)
        if reconcile_stale_hours is not None:
            from datetime import timedelta

            settled = guard.reconcile_stale(older_than=timedelta(hours=reconcile_stale_hours))
            typer.echo(f"reconciled {len(settled)} stale sync reservation(s)")
        if unblock is not None:
            known = {a.account for a in guard.summary().accounts}
            if unblock not in known:
                typer.echo(f"error: unknown budget account {unblock!r}", err=True)
                raise typer.Exit(code=2)
            guard.unblock(unblock, str(reason).strip())
            typer.echo(f"unblocked {unblock} for {guard.summary().month}")
        try:
            panel: PanelConfig | None = load_panel_config()
        except PanelConfigError:
            panel = None  # spend is still reportable without a valid panel file
        payload = budget_payload(guard.summary(month), panel)
    except typer.Exit:
        raise
    except (DataRootError, BudgetConfigError, LLMError, RuntimeError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        if engine is not None:
            engine.dispose()
    typer.echo(json.dumps(payload, sort_keys=True) if as_json else render_budget(payload))


@annotate_app.command("rescore")
def rescore_command(
    directory: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
            dir_okay=True,
            readable=True,
            resolve_path=True,
            help="Directory of NNN-<seat>.json attempt records (like the trial export).",
        ),
    ],
    as_json: Annotated[bool, typer.Option("--json", help="Emit structured JSON.")] = False,
    min_chars: Annotated[
        int | None,
        typer.Option("--min-chars", min=0, help="Pre-filter minimum text length (default 80)."),
    ] = None,
    compare: Annotated[
        list[str] | None,
        typer.Option(
            "--compare",
            help="Annotation seats to compare on matched document revisions, as SEAT_A,SEAT_B "
            "(repeatable; default: every pair of annotation seats present).",
        ),
    ] = None,
    compare_triage: Annotated[
        list[str] | None,
        typer.Option(
            "--compare-triage",
            help="Triage seats to compare on matched document revisions, as SEAT_A,SEAT_B "
            "(repeatable; default: every pair of triage seats present).",
        ),
    ] = None,
) -> None:
    """Re-score stored annotation outputs offline (Q11a): pre-filter, boilerplate features and
    the schema v2 per-entity validator; per-seat kept/dropped/skipped, per-task availability and
    matched seat comparisons on the same document revisions. No model calls, no database."""
    from mi.annotation.rescore import parse_pair, render_text, rescore_directory
    from mi.annotation.selection import SelectionPolicy

    policy = SelectionPolicy() if min_chars is None else SelectionPolicy(min_chars=min_chars)
    try:
        report = rescore_directory(
            directory,
            policy=policy,
            compare=[parse_pair(p) for p in compare] if compare else None,
            compare_triage=[parse_pair(p) for p in compare_triage] if compare_triage else None,
        )
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(
        json.dumps(report.as_dict(), sort_keys=True, ensure_ascii=False)
        if as_json
        else render_text(report)
    )


@annotate_app.command("re-resolve")
def re_resolve_command(
    apply: Annotated[
        bool, typer.Option("--apply", help="Save resolved target IDs and events.")
    ] = False,
    include_resolved: Annotated[
        bool, typer.Option("--include-resolved", help="Also check existing registry matches.")
    ] = False,
) -> None:
    """Resolve stored entities against the current registry, using each document's date."""
    from sqlalchemy.orm import Session

    from mi.annotation.backfill import re_resolve

    engine = _optional_engine()
    if engine is None:
        typer.echo("error: a database connection is required", err=True)
        raise typer.Exit(code=2)
    try:
        with Session(engine) as session, session.begin():
            examined, matched = re_resolve(session, apply=apply, include_resolved=include_resolved)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    finally:
        engine.dispose()
    scope = "stored" if include_resolved else "unresolved"
    typer.echo(
        f"{'Updated' if apply else 'Would update'} {matched} of {examined} {scope} entities."
    )


trial_set_app = typer.Typer(no_args_is_help=True, help="Build a matched-trial document set.")
annotate_app.add_typer(trial_set_app, name="trial-set")


@trial_set_app.command("suggest")
def trial_set_suggest_command(
    seed: Annotated[int, typer.Option("--seed")] = 0,
    limit: Annotated[int, typer.Option("--limit", min=1)] = 21,
) -> None:
    """Print a deterministic balanced list of document IDs, one per line."""
    from sqlalchemy.orm import Session

    from mi.annotation.panel import load_panel_config
    from mi.annotation.sources import load_tier1_list
    from mi.annotation.trial import suggest_trial_set

    engine = _optional_engine()
    if engine is None:
        typer.echo("error: a database connection is required", err=True)
        raise typer.Exit(code=2)
    try:
        with Session(engine) as session:
            ids = suggest_trial_set(
                session,
                seed=seed,
                limit=limit,
                policy=load_panel_config().selection,
                tier1=load_tier1_list(),
            )
    except (DataRootError, PanelConfigError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        engine.dispose()
    for doc_id in ids:
        typer.echo(doc_id)


@annotate_app.command("trial")
@window_command
def trial_command(
    docs: Annotated[Path, typer.Option("--docs", exists=True, dir_okay=False, readable=True)],
    seats: Annotated[str, typer.Option("--seats", help="Comma-separated annotation seat names.")],
    limit: Annotated[int | None, typer.Option("--limit", min=1)] = None,
    task: Annotated[str, typer.Option("--task")] = "annotation",
) -> None:
    """Run the named annotation seats on the same explicit document revisions."""
    from mi.annotation.runner import run_panel

    engine = None
    try:
        doc_ids = tuple(dict.fromkeys(UUID(line) for line in docs.read_text().split()))
        seat_names = tuple(dict.fromkeys(name.strip() for name in seats.split(",") if name.strip()))
        if not doc_ids or not seat_names:
            raise ValueError("--docs and --seats must each contain at least one entry")
        engine = _optional_engine()
        if engine is None:
            raise ValueError("a database connection is required")
        from uuid import uuid4

        run_id = str(uuid4())
        reports = run_panel(
            engine,
            trial_ids=doc_ids[:limit],
            trial_seats=seat_names,
            trial_task=task,
            trial_run_id=run_id,
            limit=limit,
        )
        if task == "triage":
            typer.echo(f"Triage trial run: {run_id}")
    except (
        OSError,
        DataRootError,
        PanelConfigError,
        KeyError,
        AnnotationQuotaBlocked,
        ValueError,
    ) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        if engine is not None:
            engine.dispose()
    _render_run_reports(reports)


@annotate_app.command("triage-review")
def triage_review_command(
    since: Annotated[
        str, typer.Option("--since", help="Gate decisions since UTC date YYYY-MM-DD.")
    ],
) -> None:
    """Report live gate/audit disagreements and sampled gate negatives as JSON."""
    from datetime import date, datetime, time

    from sqlalchemy import select
    from sqlalchemy.orm import Session, aliased

    from mi.annotation.panel import load_panel_config
    from mi.annotation.triage import triage_review_rows
    from mi.core.redistribution import redistributable_body
    from mi.db.models import AnnotationTriage, Document

    engine = None
    try:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", since):
            raise ValueError("--since must be a date in YYYY-MM-DD format")
        start = datetime.combine(date.fromisoformat(since), time.min, tzinfo=UTC)
        policy = load_panel_config().selection
        engine = _optional_engine()
        if engine is None:
            raise ValueError("a database connection is required")
        with Session(engine) as session:
            gate = aliased(AnnotationTriage)
            recent_gate = (
                select(gate.id)
                .where(
                    gate.document_id == AnnotationTriage.document_id,
                    gate.content_version == AnnotationTriage.content_version,
                    gate.stage == "llm",
                    gate.status == "ok",
                    gate.seat == policy.triage_gate,
                    gate.created_at >= start,
                )
                .exists()
            )
            decisions = session.scalars(
                select(AnnotationTriage)
                .join(Document, Document.id == AnnotationTriage.document_id)
                .where(
                    AnnotationTriage.stage == "llm",
                    AnnotationTriage.status == "ok",
                    redistributable_body(Document.meta),
                    recent_gate,
                )
                .order_by(AnnotationTriage.created_at, AnnotationTriage.id)
            ).all()
            rows = [
                {
                    "decision_id": str(d.id),
                    "document_id": str(d.document_id),
                    "content_version": d.content_version,
                    "seat": d.seat,
                    "status": d.status,
                    "worth_annotating": d.worth_annotating,
                    "doc_class": d.doc_class,
                    "reason": d.reason,
                    "prompt_version": d.prompt_version,
                    "template_sha": d.template_sha,
                    "created_at": d.created_at,
                }
                for d in decisions
            ]
        report = triage_review_rows(
            rows, gate_seat=policy.triage_gate, fraction=policy.triage_audit_fraction, since=start
        )
        typer.echo(json.dumps(report, ensure_ascii=False, default=str, indent=2))
    except (ValueError, DataRootError, PanelConfigError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        if engine is not None:
            engine.dispose()


@annotate_app.command("trial-export")
def trial_export_command(
    run_id: Annotated[str, typer.Option("--run-id")],
    output: Annotated[Path, typer.Option("--output", file_okay=False)],
) -> None:
    """Export one triage trial for paired rescore."""
    from mi.annotation.trial import export_triage_trial

    engine = None
    try:
        engine = _optional_engine()
        if engine is None:
            raise ValueError("a database connection is required")
        count = export_triage_trial(engine, run_id, output)
    except (OSError, ValueError, DataRootError, SandboxError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        if engine is not None:
            engine.dispose()
    typer.echo(f"Exported {count} triage decisions to {output}")


@annotate_app.command("run")
@window_command
def run_command(
    seat: Annotated[str | None, typer.Option("--seat", help="Explicitly run one seat.")] = None,
    limit: Annotated[
        int | None,
        typer.Option("--limit", min=5, help="Maximum attempted documents per seat (minimum 5)."),
    ] = None,
) -> None:
    """Run every auto seat, or explicitly authorize a manual/ask/auto seat."""
    from mi.annotation.runner import run_panel
    from mi.db.engine import make_engine

    engine = None
    try:
        # Check the root before even opening the configured database.
        from mi.core.guard import check_data_root
        from mi.core.settings import Settings

        check_data_root(Settings())
        engine = make_engine()
        reports = run_panel(engine, seat=seat, limit=limit)
    except (DataRootError, PanelConfigError, KeyError, AnnotationQuotaBlocked, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        if engine is not None:
            engine.dispose()
    _render_run_reports(reports)


def _render_run_reports(reports) -> None:
    for report in reports:
        typer.echo(
            f"{report.seat}\t{report.status}\tcompleted={report.completed} "
            f"failed={report.failed} batches={report.batches}\t{report.reason}"
        )
        for line in getattr(report, "recovered", ()):
            typer.echo(f"{report.seat}\trecovered\t{line}")
        for line in getattr(report, "repairs", ()):
            typer.echo(f"{report.seat}\tquote_repair\t{line}")
    stale = max((getattr(report, "stale_settled", 0) for report in reports), default=0)
    if stale:
        typer.echo(f"reconciled stale sync reservations: {stale}")
    if any(report.status in {"blocked", "failed", "partial"} for report in reports):
        raise typer.Exit(code=1)


from mi.annotation.batch_cli import batches_app  # noqa: E402  (Q9d provider Batch APIs)

annotate_app.add_typer(batches_app, name="batches")


@annotate_app.command("revalidate")
def revalidate_command(
    since: Annotated[str, typer.Option("--since", help="Include attempts since YYYY-MM-DD (UTC).")],
    seat: Annotated[str | None, typer.Option("--seat", help="Limit to one seat.")] = None,
) -> None:
    """Replay saved raw outputs without model calls."""
    from datetime import date

    from sqlalchemy.orm import Session

    from mi.annotation.store import revalidate_annotations
    from mi.db.engine import make_engine

    try:
        start = date.fromisoformat(since)
    except ValueError as exc:
        raise typer.BadParameter("must be YYYY-MM-DD", param_hint="--since") from exc
    engine = make_engine()
    try:
        with Session(engine) as session, session.begin():
            changes = revalidate_annotations(session, start, seat=seat)
        for change in changes:
            typer.echo(
                f"{change['id']}: {change['before']} -> {change['after']} ({change['reason']})"
            )
    finally:
        engine.dispose()
