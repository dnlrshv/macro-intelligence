"""Owner alert job: evaluate private insights and optionally deliver them to Telegram."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime

import typer

alerts_app = typer.Typer(
    no_args_is_help=False, help="Evaluate forecast insights and alert the owner."
)


@alerts_app.callback(invoke_without_command=True)
def alerts_command(
    as_json: bool = typer.Option(
        False, "--json", help="Print the full insight report as JSON without delivery."
    ),
    no_send: bool = typer.Option(False, "--no-send", help="Evaluate without Telegram delivery."),
) -> None:
    """Send divergence, revision, thesis, and release-calendar alerts to owner chats."""
    from mi.core.settings import Settings
    from mi.db.engine import make_engine
    from mi.insights.repository import collect_insights
    from mi.telegram.api import BotAPI
    from mi.telegram.config import TelegramSettings, load_token

    try:
        settings = Settings()
        # Evaluation still needs an explicit owner, but Telegram chat validation
        # and credentials belong exclusively to the delivery path.
        config = None
        if no_send or as_json:
            owner_id = os.environ.get("MI_OWNER_ID", "").strip()
            if not owner_id:
                typer.echo("error: set MI_OWNER_ID for owner-scoped insights", err=True)
                raise typer.Exit(2)
        else:
            config = TelegramSettings()
            owner_id = config.owner_id
        database = make_engine(settings.require_pg_dsn())
    except typer.Exit:
        raise
    except Exception as exc:
        typer.echo(f"error: insights configuration unavailable ({type(exc).__name__})", err=True)
        raise typer.Exit(2) from None
    try:
        now = datetime.now(UTC)
        report = collect_insights(
            database,
            owner_id=owner_id,
            now=now,
            calendar_path=settings.data_root / "config" / "release-calendar.yaml",
        )
    except Exception as exc:
        typer.echo(f"error: insights evaluation failed ({type(exc).__name__})", err=True)
        raise typer.Exit(1) from None
    finally:
        database.dispose()

    messages = report.messages()
    if as_json:
        typer.echo(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, default=str))
    elif messages:
        typer.echo("\n".join(messages))
    else:
        typer.echo("No active forecast insights.")
    if no_send or as_json or not messages:
        return
    try:
        assert config is not None
        token = load_token(config, settings)
        with BotAPI(token) as api:
            for chat_id in sorted(config.allowed_chat_ids):
                api.send_text(chat_id, "\n".join(messages))
    except Exception as exc:
        typer.echo(f"error: Telegram alert delivery failed ({type(exc).__name__})", err=True)
        raise typer.Exit(1) from None
