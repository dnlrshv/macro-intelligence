"""Operational reaction-label builder with an explicit evaluation clock."""

from dataclasses import asdict
from datetime import datetime
from typing import Annotated
from uuid import UUID

import typer

from mi.ops.window import window_command

labels_app = typer.Typer(no_args_is_help=True, help="Build versioned market-reaction labels.")


@labels_app.command("build")
@window_command
def build_command(
    vintage: Annotated[UUID, typer.Option(help="Immutable Q3b price vintage UUID.")],
    evaluated_at: Annotated[str, typer.Option(help="Explicit aware ISO evaluation timestamp.")],
    prospective: Annotated[
        bool,
        typer.Option("--prospective/--retrospective", help="Keep retrospective analysis separate."),
    ] = True,
    document: Annotated[
        list[UUID] | None,
        typer.Option(help="Restrict new joins to these document UUIDs; repeatable."),
    ] = None,
) -> None:
    """Add document joins and mature shared return windows; safe to rerun."""
    import json

    from sqlalchemy.orm import Session

    from mi.core.guard import DataRootError, check_data_root
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine
    from mi.labels.build import build_labels
    from mi.labels.calendars import aware

    try:
        instant = aware(datetime.fromisoformat(evaluated_at))
    except ValueError as exc:
        raise typer.BadParameter("--evaluated-at must be an aware ISO timestamp") from exc
    settings = get_settings()
    try:
        check_data_root(settings)
        engine = make_engine(settings.require_pg_dsn())
        try:
            with Session(engine) as session, session.begin():
                report = build_labels(
                    session,
                    vintage_id=vintage,
                    evaluated_at=instant,
                    prospective=prospective,
                    document_ids=document,
                    settings=settings,
                )
        finally:
            engine.dispose()
    except (ValueError, DataRootError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        json.dumps(
            {
                **asdict(report),
                "vintage_id": str(vintage),
                "evaluated_at": instant.isoformat(),
                "prospective": prospective,
            }
        )
    )
