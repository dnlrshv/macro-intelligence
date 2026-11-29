"""`mi serve telegram`: private outbound-only long-polling service."""

from __future__ import annotations

import logging
import signal
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import typer

from mi.briefs.engine import BriefEngine
from mi.briefs.store import BriefLogStore, forecasts_for_hits, watchlist_topics
from mi.core.settings import Settings
from mi.db.engine import make_engine
from mi.insights.repository import insights_for_topic
from mi.telegram.api import BotAPI
from mi.telegram.bot import TelegramBot
from mi.telegram.config import TelegramSettings, load_token
from mi.telegram.state import PollerConflictError, TelegramState

serve_app = typer.Typer(no_args_is_help=True, help="Run private services.")
log = logging.getLogger(__name__)


@contextmanager
def brief_backend(owner_id: str) -> Iterator[tuple[BriefEngine, Callable[[], list[str]]]]:
    db = make_engine()
    try:
        engine = BriefEngine(
            bind=db,
            log_store=BriefLogStore(db),
            forecast_lookup=lambda hits: forecasts_for_hits(db, list(hits)),
            insight_lookup=lambda topic, requested_owner: insights_for_topic(
                db, owner_id=requested_owner or owner_id, topic=topic
            ),
        )
        yield engine, lambda: watchlist_topics(db, owner_id)
    finally:
        db.dispose()


@serve_app.command("telegram")
def telegram_command() -> None:
    """Answer allowlisted owner chats using long polling (no public listener)."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        settings = Settings()
        config = TelegramSettings()
        token = load_token(config, settings)
    except Exception:
        typer.echo(
            "Telegram configuration unavailable: check MI_OWNER_ID, "
            "MI_TELEGRAM_ALLOWED_CHAT_IDS, token and guarded MI_DATA_ROOT.",
            err=True,
        )
        raise typer.Exit(1) from None

    stop = threading.Event()
    previous = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda *_args: stop.set())
    state = TelegramState(settings, config)
    try:
        with (
            BotAPI(token) as api,
            state.poller_lock(getattr(api, "token_fingerprint", None)),
            brief_backend(config.owner_id) as (engine, watchlist),
        ):
            bot = TelegramBot(
                api,
                config,
                engine=engine,
                state=state,
                watchlist=watchlist,
            )
            bot._poller_lock_held = True
            bot.run(stop=stop)
    except KeyboardInterrupt:
        pass
    except PollerConflictError as exc:
        log.error("Telegram poller conflict: %s", exc)
        typer.echo(f"Telegram poller conflict: {exc}", err=True)
        raise typer.Exit(1) from None
    except Exception:
        log.error("Telegram service stopped; check database and guarded data-root availability")
        raise typer.Exit(1) from None
    finally:
        signal.signal(signal.SIGTERM, previous)
