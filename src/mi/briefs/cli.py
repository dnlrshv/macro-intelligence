"""CLI for brief generation and owner watchlist/thesis management."""

from __future__ import annotations

import os
from typing import Annotated

import typer

brief_app = typer.Typer(no_args_is_help=False, help="Generate cited research briefs.")
watchlist_app = typer.Typer(no_args_is_help=True, help="Manage the personal exposure watchlist.")
thesis_app = typer.Typer(no_args_is_help=True, help="Manage the owner thesis book.")


def _engine():
    from mi.briefs.engine import BriefEngine
    from mi.briefs.store import BriefLogStore, forecasts_for_hits
    from mi.db.engine import make_engine
    from mi.insights.repository import insights_for_topic

    db_engine = make_engine()
    return db_engine, BriefEngine(
        bind=db_engine,
        log_store=BriefLogStore(db_engine),
        forecast_lookup=lambda hits: forecasts_for_hits(db_engine, list(hits)),
        insight_lookup=lambda topic, owner_id: insights_for_topic(
            db_engine, owner_id=owner_id or "default", topic=topic
        ),
    )


def _owner(value: str | None) -> str:
    result = value or os.environ.get("MI_OWNER_ID")
    if not result:
        raise typer.BadParameter("set MI_OWNER_ID or pass --owner")
    return result


def brief_command(
    topic: Annotated[str | None, typer.Argument(help="Country, region, asset, or theme.")] = None,
    watchlist: Annotated[
        bool, typer.Option("--watchlist", help="Brief every watchlist item.")
    ] = False,
    since_last: Annotated[
        bool, typer.Option("--since-last", help="Only include newly cited evidence.")
    ] = False,
    owner: Annotated[
        str | None, typer.Option("--owner", help="Owner ID for private preferences.")
    ] = None,
    output_format: Annotated[
        str, typer.Option("--format", help="Output format: markdown or json.")
    ] = "markdown",
) -> None:
    """Create a cited brief for TOPIC, or for each watchlist item."""
    if output_format not in {"markdown", "json"}:
        raise typer.BadParameter("--format must be markdown or json")
    if not watchlist and not topic:
        raise typer.BadParameter("provide a topic or --watchlist")
    owner_id = _owner(owner)
    from mi.briefs.render import render_json
    from mi.briefs.store import watchlist_topics

    db_engine, engine = _engine()
    try:
        topics = watchlist_topics(db_engine, owner_id) if watchlist else [topic]
        if watchlist and not topics:
            raise typer.BadParameter("watchlist is empty")
        values = [engine.brief(value, owner_id=owner_id, since_last=since_last) for value in topics]
        if output_format == "json":
            import json

            payload = [render_json(value) for value in values]
            typer.echo(
                json.dumps(payload[0] if not watchlist else payload, ensure_ascii=False, indent=2)
            )
        else:
            typer.echo("\n".join(value.markdown for value in values))
    finally:
        db_engine.dispose()


brief = brief_command
brief_app.callback(invoke_without_command=True)(brief_command)


@watchlist_app.command("add")
def watchlist_add(
    topic: Annotated[str, typer.Argument()],
    owner: Annotated[str | None, typer.Option("--owner")] = None,
    kind: Annotated[str, typer.Option("--kind")] = "theme",
) -> None:
    """Add a country, region, asset, sector, or theme."""
    from mi.briefs.store import watchlist_add as add
    from mi.db.engine import make_engine

    bind = make_engine()
    try:
        add(bind, _owner(owner), topic, kind=kind)
    finally:
        bind.dispose()
    typer.echo(f"added {topic}")


@watchlist_app.command("list")
def watchlist_list(owner: Annotated[str | None, typer.Option("--owner")] = None) -> None:
    """List this owner's watchlist."""
    from mi.briefs.store import watchlist_list as list_items
    from mi.db.engine import make_engine

    bind = make_engine()
    try:
        for item in list_items(bind, _owner(owner)):
            typer.echo(item)
    finally:
        bind.dispose()


@watchlist_app.command("rm")
def watchlist_rm(
    topic: Annotated[str, typer.Argument()],
    owner: Annotated[str | None, typer.Option("--owner")] = None,
) -> None:
    """Remove a watchlist item."""
    from mi.briefs.store import watchlist_remove
    from mi.db.engine import make_engine

    bind = make_engine()
    try:
        removed = watchlist_remove(bind, _owner(owner), topic)
    finally:
        bind.dispose()
    typer.echo("removed" if removed else "not found")


@thesis_app.command("add")
def thesis_add(
    title: Annotated[str, typer.Argument()],
    statement: Annotated[str, typer.Argument()],
    owner: Annotated[str | None, typer.Option("--owner")] = None,
    target: Annotated[
        str | None, typer.Option("--target", help="Canonical forecast target ID.")
    ] = None,
    direction: Annotated[int | None, typer.Option("--direction", min=-1, max=1)] = None,
) -> None:
    """Add an active owner thesis, optionally linked to a directional forecast."""
    from mi.briefs.store import thesis_add as add
    from mi.db.engine import make_engine

    bind = make_engine()
    try:
        thesis_id = add(
            bind, _owner(owner), title, statement, target_id=target, direction=direction
        )
    finally:
        bind.dispose()
    typer.echo(str(thesis_id))


@thesis_app.command("list")
def thesis_list(owner: Annotated[str | None, typer.Option("--owner")] = None) -> None:
    """List this owner's active theses."""
    from mi.briefs.store import thesis_list as list_items
    from mi.db.engine import make_engine

    bind = make_engine()
    try:
        for item in list_items(bind, _owner(owner)):
            typer.echo(f"{item['id']}\t{item['title']}\t{item['statement']}")
    finally:
        bind.dispose()


@thesis_app.command("close")
def thesis_close(
    thesis_id: Annotated[str, typer.Argument()],
    owner: Annotated[str | None, typer.Option("--owner")] = None,
) -> None:
    """Close an active thesis by UUID."""
    from mi.briefs.store import thesis_close as close
    from mi.db.engine import make_engine

    bind = make_engine()
    try:
        closed = close(bind, _owner(owner), thesis_id)
    finally:
        bind.dispose()
    typer.echo("closed" if closed else "not found")
