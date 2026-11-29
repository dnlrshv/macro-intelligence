"""Explicit, read-only report command; all file outputs use the private data-root writer."""

import json
from pathlib import Path
from typing import Annotated

import typer

from mi.grading.schema import GradingPlan

grade_app = typer.Typer(no_args_is_help=True, help="Purged per-seat predictive grading.")


@grade_app.command("report")
def report_command(
    plan: Annotated[Path, typer.Option(help="Predeclared JSON grading protocol.")],
    format: Annotated[str, typer.Option(help="markdown or json")] = "markdown",
    output: Annotated[Path | None, typer.Option(help="Optional file beneath MI_DATA_ROOT.")] = None,
) -> None:
    from sqlalchemy import text
    from sqlalchemy.orm import Session

    from mi.core.guard import DataRootError, check_data_root
    from mi.core.settings import get_settings
    from mi.db.engine import make_engine
    from mi.grading.data import build_report
    from mi.grading.report import markdown
    from mi.llm.sandbox import write_private

    try:
        if format not in {"markdown", "json"}:
            raise ValueError("--format must be markdown or json")
        protocol = GradingPlan.model_validate_json(plan.read_text())
        settings = get_settings()
        root = check_data_root(settings)
        destination = None
        if output is not None:
            destination = output if output.is_absolute() else root / output
            if ".." in destination.parts or not destination.is_relative_to(root):
                raise ValueError("--output must be beneath MI_DATA_ROOT")
            # The private writer refuses symlinks, including symlinked parent directories.
            if any(
                p.is_symlink()
                for p in (destination, *destination.parents)
                if p.is_relative_to(root)
            ):
                raise ValueError("--output must not contain symlinks")
        engine = make_engine(settings.require_pg_dsn())
        try:
            with Session(engine) as session, session.begin():
                session.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
                report = build_report(session, protocol)
        finally:
            engine.dispose()
        rendered = (
            json.dumps(report, indent=2, allow_nan=False) + "\n"
            if format == "json"
            else markdown(report)
        )
        if destination is not None:
            write_private(root, str(destination.relative_to(root)), rendered)
        else:
            typer.echo(rendered)
    except (ValueError, OSError, DataRootError) as exc:
        raise typer.BadParameter(str(exc)) from exc
