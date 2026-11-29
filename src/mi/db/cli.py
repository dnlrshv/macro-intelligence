"""``mi db``: migrations and the nightly export."""

from __future__ import annotations

from datetime import date

import typer

from mi.ops.window import window_command

db_app = typer.Typer(no_args_is_help=True, help="Database migrations and exports.")


def _fail(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(code=2)


@db_app.command()
def upgrade(
    revision: str = typer.Argument("head", help="Target revision (default: head)."),
) -> None:
    """Apply migrations up to REVISION."""
    from mi.core.settings import get_settings
    from mi.db import migrate
    from mi.db.engine import make_engine

    try:
        dsn = get_settings().require_pg_dsn()
    except RuntimeError as exc:
        raise _fail(str(exc)) from exc
    migrate.upgrade(dsn, revision)
    engine = make_engine(dsn)
    try:
        typer.echo(f"upgraded to {_describe(migrate.current(engine), migrate.heads())}")
    finally:
        engine.dispose()


@db_app.command()
def current(
    check: bool = typer.Option(False, "--check", help="Exit 1 unless the database is at head."),
) -> None:
    """Show the database's migration revision."""
    from mi.core.settings import get_settings
    from mi.db import migrate
    from mi.db.engine import make_engine

    try:
        dsn = get_settings().require_pg_dsn()
    except RuntimeError as exc:
        raise _fail(str(exc)) from exc
    engine = make_engine(dsn)
    try:
        revs = migrate.current(engine)
    finally:
        engine.dispose()
    heads = migrate.heads()
    typer.echo(_describe(revs, heads))
    if check and set(revs) != set(heads):
        raise typer.Exit(code=1)


def _describe(revs: tuple[str, ...], heads: tuple[str, ...]) -> str:
    if not revs:
        return f"(none) - head is {', '.join(heads)}"
    at_head = set(revs) == set(heads)
    return ", ".join(revs) + (" (head)" if at_head else f" (head is {', '.join(heads)})")


@db_app.command("export")
@window_command
def export_cmd(
    day: str | None = typer.Option(None, help="Export date YYYY-MM-DD (default: today, UTC)."),
) -> None:
    """Export every table to Parquet + JSONL under MI_DATA_ROOT/exports/YYYY-MM-DD."""
    from mi.core.guard import DataRootError
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine
    from mi.db.export import export_all

    try:
        export_day = date.fromisoformat(day) if day else None
    except ValueError as exc:
        raise _fail(f"invalid --day {day!r}") from exc
    settings = get_settings()
    try:
        engine = make_engine(settings.require_pg_dsn())
    except RuntimeError as exc:
        raise _fail(str(exc)) from exc
    try:
        result = export_all(engine, settings=settings, day=export_day)
    except DataRootError as exc:
        raise _fail(f"data root refused: {exc}") from exc
    finally:
        engine.dispose()
    rows = sum(t.rows for t in result.tables.values())
    typer.echo(
        f"exported {len(result.tables)} tables ({rows} rows, {result.blob_count} blobs) "
        f"to {result.directory}"
    )
