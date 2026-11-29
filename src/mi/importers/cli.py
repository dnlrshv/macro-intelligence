"""``mi import``: backfill archives into the document store."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Annotated

import typer

from mi.ops.window import window_command

import_app = typer.Typer(no_args_is_help=True, help="Import source archives.")


# trading-bot checkout whose config/ holds the source registry and source_tiers
DEFAULT_CONFIG_DIR = Path.home() / "trading-bot" / "config"


def _fail(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(code=2)


@import_app.command("jsonl")
@window_command
def jsonl_cmd(
    path: Annotated[Path, typer.Argument(help="JSONL archive file (read only).")],
    source: Annotated[str, typer.Option("--source", help="Slug of the registered source.")],
) -> None:
    """Import a trading-bot JSONL archive (Sponsr or Telegram) into SOURCE.

    Exits 1 when some lines were malformed (the valid ones are still imported).
    """
    from mi.core.guard import DataRootError
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine
    from mi.importers.custom import ImportSourceError, import_jsonl

    settings = get_settings()
    try:
        engine = make_engine(settings.require_pg_dsn())
    except RuntimeError as exc:
        raise _fail(str(exc)) from exc
    try:
        summary = import_jsonl(engine, settings, path, source)
    except ImportSourceError as exc:
        raise _fail(str(exc)) from exc
    except DataRootError as exc:
        raise _fail(f"data root refused: {exc}") from exc
    finally:
        engine.dispose()
    typer.echo(json.dumps(summary, ensure_ascii=False))
    if summary["invalid"]:
        raise typer.Exit(code=1)


@import_app.command("legacy")
@window_command
def legacy_cmd(
    duckdb: Annotated[
        Path,
        typer.Option(
            "--duckdb", help="Trading-bot research_documents.duckdb serving clone (read-only)."
        ),
    ],
    archive_root: Annotated[
        Path,
        typer.Option("--archive-root", help="Raw archive root on ARCHIVE (raw blobs and parsed/)."),
    ],
    since: Annotated[
        str | None,
        typer.Option("--since", help="Only documents first collected on/after YYYY-MM-DD."),
    ] = None,
    config_dir: Annotated[
        Path,
        typer.Option(
            "--config-dir",
            help="trading-bot config/ with research_document_sources.yaml and "
            "research_processing.yaml.",
        ),
    ] = DEFAULT_CONFIG_DIR,
    batch_size: Annotated[
        int, typer.Option("--batch-size", min=1, help="Documents per transaction.")
    ] = 200,
) -> None:
    """Import the legacy research archive: sources, blobs (by URI), documents and chunks.

    Safe to repeat or resume: nothing is duplicated and unchanged documents are skipped.
    """
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine
    from mi.importers.legacy import import_legacy

    try:
        since_at = (
            datetime.combine(date.fromisoformat(since), datetime.min.time()) if since else None
        )
    except ValueError as exc:
        raise _fail(f"invalid --since {since!r} (expected YYYY-MM-DD)") from exc
    if not duckdb.is_file():
        raise _fail(f"DuckDB clone not found: {duckdb}")
    if not archive_root.is_dir():
        raise _fail(f"archive root is not a directory: {archive_root}")
    try:
        engine = make_engine(get_settings().require_pg_dsn())
    except RuntimeError as exc:
        raise _fail(str(exc)) from exc
    try:
        stats = import_legacy(
            engine,
            duckdb,
            archive_root,
            since=since_at,
            config_dir=config_dir if config_dir.is_dir() else None,
            batch_size=batch_size,
            progress=typer.echo,
        )
    finally:
        engine.dispose()
    for error in stats.errors:
        typer.echo(f"error: {error}", err=True)
    if stats.errors:
        raise typer.Exit(code=1)


@import_app.command("news-unified")
@window_command
def news_unified_cmd(
    directory: Annotated[
        Path,
        typer.Argument(help="Directory of trading-bot news_unified *.parquet files (read-only)."),
    ],
    since: Annotated[
        str | None,
        typer.Option("--since", help="Only import slices on/after YYYY-MM-DD."),
    ] = None,
    until: Annotated[
        str | None,
        typer.Option("--until", help="Only import slices on/before YYYY-MM-DD."),
    ] = None,
    rescan: Annotated[
        bool,
        typer.Option(
            "--rescan",
            help="Re-verify slices even when their BackfillRange is already marked done.",
        ),
    ] = False,
) -> None:
    """Import trading-bot raw RSS parquet files into documents, blobs and chunks.

    Idempotent and resumable per (source, day) via BackfillRange.
    """
    from mi.core.guard import DataRootError
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine
    from mi.importers.news_unified import NewsUnifiedImportError, import_news_unified

    try:
        since_date = date.fromisoformat(since) if since else None
    except ValueError as exc:
        raise _fail(f"invalid --since {since!r} (expected YYYY-MM-DD)") from exc
    try:
        until_date = date.fromisoformat(until) if until else None
    except ValueError as exc:
        raise _fail(f"invalid --until {until!r} (expected YYYY-MM-DD)") from exc

    settings = get_settings()
    try:
        engine = make_engine(settings.require_pg_dsn())
    except RuntimeError as exc:
        raise _fail(str(exc)) from exc
    try:
        result = import_news_unified(
            engine,
            settings,
            directory,
            since=since_date,
            until=until_date,
            rescan=rescan,
        )
    except NewsUnifiedImportError as exc:
        raise _fail(str(exc)) from exc
    except DataRootError as exc:
        raise _fail(f"data root refused: {exc}") from exc
    finally:
        engine.dispose()
    typer.echo(json.dumps(result.to_dict(), ensure_ascii=False, sort_keys=True))
    if result.errors or result.ranges_failed or result.invalid:
        raise typer.Exit(code=1)


@import_app.command("disclosures-prime")
@window_command
def disclosures_prime_cmd(
    directory: Annotated[
        Path,
        typer.Argument(help="Directory of daily Prime disclosure parquet files (read-only)."),
    ],
    since: Annotated[
        str | None,
        typer.Option("--since", help="Only import slices on/after YYYY-MM-DD."),
    ] = None,
    until: Annotated[
        str | None,
        typer.Option("--until", help="Only import slices on/before YYYY-MM-DD."),
    ] = None,
    rescan: Annotated[
        bool,
        typer.Option(
            "--rescan",
            help="Re-verify slices even when their BackfillRange is already marked done.",
        ),
    ] = False,
) -> None:
    """Import Prime's mandatory-disclosure archive into documents, blobs and chunks."""
    from mi.core.guard import DataRootError
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine
    from mi.importers.disclosures_prime import DisclosuresPrimeImportError, import_disclosures_prime

    try:
        since_date = date.fromisoformat(since) if since else None
    except ValueError as exc:
        raise _fail(f"invalid --since {since!r} (expected YYYY-MM-DD)") from exc
    try:
        until_date = date.fromisoformat(until) if until else None
    except ValueError as exc:
        raise _fail(f"invalid --until {until!r} (expected YYYY-MM-DD)") from exc

    settings = get_settings()
    try:
        engine = make_engine(settings.require_pg_dsn())
    except RuntimeError as exc:
        raise _fail(str(exc)) from exc
    try:
        result = import_disclosures_prime(
            engine,
            settings,
            directory,
            since=since_date,
            until=until_date,
            rescan=rescan,
        )
    except DisclosuresPrimeImportError as exc:
        raise _fail(str(exc)) from exc
    except DataRootError as exc:
        raise _fail(f"data root refused: {exc}") from exc
    finally:
        engine.dispose()
    typer.echo(json.dumps(result.to_dict(), ensure_ascii=False, sort_keys=True))
    if result.errors or result.ranges_failed or result.invalid:
        raise typer.Exit(code=1)
