"""`mi` command-line entry point. Subcommands are registered by each package."""

import typer

from mi.backfill.cli import backfill_app
from mi.collectors.cli import collect_app
from mi.dataset.cli import dataset_app
from mi.db.cli import db_app
from mi.eval.cli import eval_app
from mi.extraction.cli import extract_app
from mi.grading.cli import grade_app
from mi.health.cli import health_command, watch_command
from mi.importers.cli import import_app
from mi.labels.cli import labels_app
from mi.marketdata.cli import marketdata_app
from mi.ops.cli import ops_app
from mi.registry.cli import registry_app
from mi.tb_feed.cli import feed_app

app = typer.Typer(no_args_is_help=True, help="market-intelligence CLI")
app.add_typer(db_app, name="db")
app.add_typer(dataset_app, name="dataset")
app.add_typer(grade_app, name="grade")
app.add_typer(labels_app, name="labels")
app.add_typer(extract_app, name="extract")
app.add_typer(eval_app, name="eval")
app.add_typer(import_app, name="import")
app.add_typer(marketdata_app, name="marketdata")
app.add_typer(collect_app, name="collect")
app.command("health")(health_command)
app.command("health-watch")(watch_command)
app.add_typer(ops_app, name="ops")
app.add_typer(registry_app, name="registry")
app.add_typer(backfill_app, name="backfill")
app.add_typer(feed_app, name="tb-feed")


@app.command()
def version() -> None:
    """Print the package version."""
    from mi import __version__

    typer.echo(__version__)


def _register_subcommands() -> None:
    from mi.annotation.cli import annotate_app
    from mi.api.cli import serve_app
    from mi.briefs.cli import brief_command, thesis_app, watchlist_app
    from mi.insights.cli import alerts_app
    from mi.llm.preflight import app as llm_app
    from mi.resolution.cli import leaderboard_app, resolve_command
    from mi.telegram.cli import telegram_command

    serve_app.command("telegram")(telegram_command)
    app.add_typer(
        serve_app, name="serve", help="Run private API, read-only MCP and Telegram services."
    )
    app.add_typer(llm_app, name="llm")
    app.add_typer(annotate_app, name="annotate")
    app.add_typer(alerts_app, name="alerts")
    app.command("brief")(brief_command)
    app.add_typer(watchlist_app, name="watchlist")
    app.add_typer(thesis_app, name="thesis")
    app.command("resolve")(resolve_command)
    app.add_typer(leaderboard_app, name="leaderboard")


_register_subcommands()
