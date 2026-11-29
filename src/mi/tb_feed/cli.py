"""Local export and verification commands; no service or consumer integration."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Annotated

import typer

from mi.ops.window import window_command

feed_app = typer.Typer(no_args_is_help=True, help="Versioned offline Russian news/disclosure feed.")


@feed_app.command("export")
@window_command
def export_command(
    as_of: str | None = typer.Option(
        None, help="Inclusive UTC knowledge cutoff (ISO timestamp with timezone)."
    ),
    since: str | None = typer.Option(
        None, help="Retained v1 snapshot watermark for an incremental delta."
    ),
) -> None:
    """Write full daily Parquet plus an optional delta under the guarded data root."""
    from mi.core.guard import DataRootError
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine
    from mi.tb_feed.snapshot import export_snapshot, verify_snapshot

    try:
        cutoff = datetime.fromisoformat(as_of) if as_of else None
        settings = get_settings()
        engine = make_engine(settings.require_pg_dsn())
        try:
            directory = export_snapshot(engine, settings=settings, as_of=cutoff, since=since)
        finally:
            engine.dispose()
        manifest = verify_snapshot(directory)
    except (ValueError, OSError, RuntimeError, DataRootError) as exc:
        typer.echo(f"feed export failed: {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(json.dumps({"directory": str(directory), "watermark": manifest["watermark"]}))


@feed_app.command("verify")
def verify_command(
    directory: Annotated[Path, typer.Argument(help="Locally copied snapshot directory.")],
    day: str | None = typer.Option(None, help="Require this UTC snapshot day (YYYY-MM-DD)."),
) -> None:
    """Check completeness, schema, counts and integrity with no MI/DB connection."""
    from mi.tb_feed.snapshot import verify_snapshot

    try:
        expected = date.fromisoformat(day) if day else None
        manifest = verify_snapshot(directory)
        if expected is not None and manifest["day"] != expected.isoformat():
            raise ValueError("snapshot is from a different day")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        typer.echo(f"feed snapshot unavailable: {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(json.dumps(manifest, ensure_ascii=False, sort_keys=True))


@feed_app.command("parity")
def parity_command(
    directory: Path,
    reference: Path,
    start: str = typer.Option(..., help="First overlapping UTC publication day, inclusive."),
    end: str = typer.Option(..., help="Last overlapping UTC publication day, inclusive."),
) -> None:
    """Compare against an owner-supplied normalized legacy Parquet reference, offline."""
    from mi.tb_feed.parity import parity_report

    try:
        report = parity_report(
            directory, reference, start=date.fromisoformat(start), end=date.fromisoformat(end)
        )
    except (ValueError, OSError, KeyError, TypeError) as exc:
        typer.echo(f"feed parity failed: {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, sort_keys=True))
    if not report["passed"]:
        raise typer.Exit(1)
