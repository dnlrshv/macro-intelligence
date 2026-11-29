"""Opt-in, local training export; never calls an LLM or market-data provider."""

import json
from pathlib import Path
from typing import Annotated

import typer

from mi.ops.window import window_command

dataset_app = typer.Typer(no_args_is_help=True, help="Reproducible story-level training export.")


@dataset_app.command("export")
@window_command
def export_command(
    frozen_gold: Annotated[
        list[Path],
        typer.Option(
            "--frozen-gold",
            help="Frozen eval set beneath MI_DATA_ROOT; repeat for every gold version.",
        ),
    ],
    test_fraction: Annotated[
        float, typer.Option(help="Publisher/time holdout fraction (strictly between zero and one).")
    ] = 0.2,
) -> None:
    """Write immutable JSONL, dataset card and manifest beneath MI_DATA_ROOT on ARCHIVE."""
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine
    from mi.db.export import export_dataset

    settings = get_settings()
    engine = None
    try:
        engine = make_engine(settings.require_pg_dsn())
        directory = export_dataset(
            engine, settings=settings, frozen_gold_sets=frozen_gold, test_fraction=test_fraction
        )
    except (ValueError, OSError, RuntimeError) as exc:
        typer.echo(f"dataset export failed: {exc}", err=True)
        raise typer.Exit(2) from exc
    finally:
        if engine is not None:
            engine.dispose()
    typer.echo(json.dumps({"directory": str(directory), "dataset_id": directory.name}))
