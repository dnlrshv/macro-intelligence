"""``mi registry`` commands for seeding and reviewing unresolved clusters."""

from __future__ import annotations

from pathlib import Path

import typer
from sqlalchemy.orm import Session

registry_app = typer.Typer(no_args_is_help=True, help="Entity and target registries.")


def _engine():
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine

    try:
        return make_engine(get_settings().require_pg_dsn())
    except RuntimeError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc


@registry_app.command("sync")
def sync_cmd(directory: Path | None = typer.Option(None, "--directory", "-d")) -> None:  # noqa: B008
    """Idempotently load the tracked YAML registry into Postgres."""
    from mi.registry.loader import load_registry

    engine = _engine()
    try:
        counts = load_registry(engine, directory)
    finally:
        engine.dispose()
    typer.echo("synced " + ", ".join(f"{count} {name}" for name, count in counts.items()))


@registry_app.command("review")
def review_cmd(
    minimum_sightings: int = typer.Option(5, min=1, help="Minimum sightings to surface."),
) -> None:
    """Print recurring unresolved entity clusters for the weekly review digest."""
    from mi.registry.entities import review_clusters

    engine = _engine()
    try:
        with Session(engine) as session:
            rows = review_clusters(session, minimum_sightings=minimum_sightings)
            for row in rows:
                typer.echo(f"{row.entity_kind}\t{row.display_name}\t{row.sightings}")
    finally:
        engine.dispose()
    if not rows:
        typer.echo("No unmapped entity clusters meet the review threshold.")


@registry_app.command("refresh-moex")
def refresh_moex_cmd(
    output: Path | None = typer.Option(  # noqa: B008
        None, "--output", help="CSV destination (default: tracked registry)."
    ),
) -> None:
    """Refresh the tracked MOEX securities CSV from public MOEX ISS reference endpoints."""
    from mi.core.guard import DataRootError
    from mi.registry.moex import (
        DEFAULT_CSV,
        fetch_moex_reference,
        merge_reference_rows,
        read_csv,
        validate_refresh_destination,
        write_csv,
    )

    destination = output or DEFAULT_CSV
    try:
        destination = validate_refresh_destination(destination)
    except DataRootError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    curated = read_csv(destination if destination.exists() else DEFAULT_CSV)
    rows = merge_reference_rows(fetch_moex_reference(), curated)
    write_csv(rows, destination)
    typer.echo(f"wrote MOEX reference snapshot: {destination}")


@registry_app.command("coverage")
def coverage_cmd() -> None:
    """Print registry coverage, including dated and renamed MOEX securities."""
    from mi.registry.loader import registry_health, registry_health_message
    from mi.registry.moex import coverage_report

    engine = _engine()
    try:
        with Session(engine) as session:
            health, count = registry_health(session)
    finally:
        engine.dispose()
    typer.echo(registry_health_message(health, count), err=health != "current")
    report = coverage_report()
    typer.echo(
        f"MOEX securities: {report['securities']}; open bindings: {report['open_bindings']}; "
        f"dated/delisted: {report['dated_or_delisted']}; "
        f"renamed/delisted: {report['delisted_or_renamed']}"
    )
    missing = [
        symbol
        for symbol, details in report["required_symbols"].items()
        if not details.get("present")
    ]
    typer.echo("Required rename symbols: " + (", ".join(report["required_symbols"]) or "none"))
    for symbol, binding in report["required_symbols"].items():
        typer.echo(
            f"{symbol}: target={binding['target_id'] or 'missing'}; "
            f"status={binding['status'] or 'missing'}; "
            f"valid_from={binding['valid_from'] or 'open'}; "
            f"valid_to={binding['valid_to'] or 'open'}"
        )
    if missing:
        typer.echo("Missing required symbols: " + ", ".join(missing), err=True)
    if missing or health != "current":
        raise typer.Exit(code=1)
