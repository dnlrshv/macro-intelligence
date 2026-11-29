"""Resolution and leaderboard jobs, callable directly or enqueued for a scheduler."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime

import typer

leaderboard_app = typer.Typer(no_args_is_help=True, help="Materialized forecaster leaderboards.")


def _run(kind: str, as_of: str | None, enqueue_job: bool):
    from mi.db.engine import make_engine
    from mi.resolution.jobs import enqueue, run_job
    from mi.scoring.timestamps import utc_instant

    try:
        cutoff = utc_instant(as_of or datetime.now(UTC), "as_of")
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--as-of") from exc
    try:
        engine = make_engine()
    except RuntimeError as exc:
        raise typer.BadParameter(str(exc)) from exc
    try:
        result = (
            asdict(enqueue(engine, kind, as_of=cutoff))
            if enqueue_job
            else run_job(engine, kind, {"as_of": cutoff.isoformat()})
        )
        typer.echo(json.dumps(result, default=str, sort_keys=True))
    finally:
        engine.dispose()


def resolve_command(
    as_of: str | None = typer.Option(None, help="UTC data cutoff (default: now)."),
    enqueue: bool = typer.Option(False, "--enqueue", help="Queue an idempotent resolution job."),
) -> None:
    """Resolve due explicit and 3/6/12-month soft horizons from ingested data."""
    _run("resolution.resolve", as_of, enqueue)


@leaderboard_app.command("build")
def build_command(
    as_of: str | None = typer.Option(None, help="UTC score cutoff (default: now)."),
    enqueue: bool = typer.Option(False, "--enqueue", help="Queue an idempotent leaderboard job."),
) -> None:
    """Atomically rebuild leaderboard cells for the current scoring policy."""
    _run("resolution.leaderboard", as_of, enqueue)
