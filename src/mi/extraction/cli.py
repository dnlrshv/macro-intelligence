"""One-shot queue workers for document triage and forecast extraction."""

from dataclasses import asdict
from typing import Annotated

import typer

from mi.ops.window import window_command

extract_app = typer.Typer(
    no_args_is_help=True, help="Triage documents and extract forecasts through the job queue."
)


def _run(stage: str, limit: int, reextract: bool, window_days: int, spare_quota: bool) -> None:
    import json

    from mi.db.engine import make_engine
    from mi.extraction.pipeline import extract

    try:
        engine = make_engine()
    except RuntimeError as exc:
        raise typer.BadParameter(str(exc)) from exc
    try:
        from datetime import UTC, datetime

        result = extract(
            engine,
            stage,
            limit=limit,
            reextract=reextract,
            window_days=window_days,
            spare_quota=spare_quota,
            now=datetime.now(UTC),
        )
        typer.echo(json.dumps(asdict(result), sort_keys=True))
        if result.failed:
            raise typer.Exit(1)
    finally:
        engine.dispose()


@extract_app.command("triage")
@window_command
def triage(
    limit: Annotated[int, typer.Option(min=1)] = 100,
    reextract: Annotated[
        bool, typer.Option(help="Append fresh runs for already processed documents.")
    ] = False,
    spare_quota: Annotated[
        bool, typer.Option(help="Allow low-priority backfill jobs when spare quota is available.")
    ] = False,
) -> None:
    """Queue and triage every document, including documents without forecasts."""
    _run("triage", limit, reextract, 7, spare_quota)


@extract_app.command("forecasts")
@window_command
def forecasts(
    limit: Annotated[int, typer.Option(min=1)] = 100,
    reextract: Annotated[
        bool, typer.Option(help="Append fresh runs without replacing results.")
    ] = False,
    window_days: Annotated[
        int, typer.Option(min=0, help="Maximum made_at distance from publication.")
    ] = 7,
    spare_quota: Annotated[
        bool, typer.Option(help="Allow low-priority backfill jobs when spare quota is available.")
    ] = False,
) -> None:
    """Queue and extract views/forecasts only from current forecast-positive triage."""
    _run("forecasts", limit, reextract, window_days, spare_quota)
