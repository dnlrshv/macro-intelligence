"""Long-poll dispatcher. Inputs are research topics, never executable commands."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

from mi.briefs.engine import BriefEngine
from mi.telegram.api import BotAPI, BotAPIError
from mi.telegram.config import TelegramSettings
from mi.telegram.state import DailyCapReached, PollerConflictError, TelegramState

log = logging.getLogger(__name__)
USAGE = "Usage: /brief <topic>, /watchlist, /delta <topic>, /status; or ask a question."


class TelegramBot:
    def __init__(
        self,
        api: BotAPI,
        config: TelegramSettings,
        *,
        engine: BriefEngine,
        state: TelegramState,
        watchlist: Callable[[], list[str]],
    ) -> None:
        self.api = api
        self.config = config
        self.engine = engine
        self.state = state
        self.watchlist = watchlist
        self._poller_lock_held = False

    def run(self, *, stop: threading.Event | None = None) -> None:
        stop = stop if stop is not None else threading.Event()
        lock_cm = (
            nullcontext()
            if self._poller_lock_held
            else self.state.poller_lock(getattr(self.api, "token_fingerprint", None))
        )
        with lock_cm:
            while not stop.is_set():
                try:
                    self.poll_once()
                except BotAPIError as error:
                    if error.status == 409:
                        raise PollerConflictError(
                            "Telegram getUpdates returned 409 Conflict: another poller is active "
                            "for this bot token on the tailnet; stop the other host's Telegram "
                            "service before starting this one (docs/telegram.md)"
                        ) from None
                    log.warning("Telegram API unavailable (status %s); retrying", error.status)
                    stop.wait(error.retry_after)

    def poll_once(self) -> None:
        offset = self.state.offset
        for update in self.api.get_updates(offset=offset):
            if not isinstance(update, dict):
                continue
            update_id = update.get("update_id")
            if not isinstance(update_id, int) or update_id < offset:
                continue
            try:
                self._handle(update)
            except BotAPIError as error:
                if error.status not in {400, 403, 404}:
                    # Keep transient/unknown failures (and credential errors) pending.
                    # Cached generation prevents spending another brief call on retry.
                    raise
                # Replaying an invalid request or inaccessible chat cannot deliver the
                # reply. Advance past it so one chat cannot block the entire bot.
                log.warning(
                    "Permanent Telegram delivery failure (status %s); acknowledging update %s",
                    error.status,
                    update_id,
                )
            self.state.acknowledge(update_id)
            offset = update_id + 1

    def _handle(self, update: dict[str, Any]) -> None:
        message = update.get("message")
        if not isinstance(message, dict):
            return
        chat = message.get("chat")
        chat_id = chat.get("id") if isinstance(chat, dict) else None
        if not isinstance(chat_id, int) or chat_id not in self.config.allowed_chat_ids:
            log.info("Ignoring non-allowlisted Telegram chat %s", chat_id)
            return
        text = message.get("text")
        if not isinstance(text, str) or not text.strip():
            return
        text = text.strip()
        parts = text.split(maxsplit=1)
        command = parts[0].split("@", 1)[0].lower()
        topic = parts[1].strip() if len(parts) > 1 else ""
        try:
            if command == "/status" and not topic:
                self.api.send_text(
                    chat_id,
                    f"Telegram read-only; {self.state.used}/{self.config.daily_call_cap} "
                    "brief calls today (UTC). Recent briefs are cached.",
                )
                return
            if command == "/watchlist" and not topic:
                topics = self.watchlist()
                if not topics:
                    self.api.send_text(chat_id, "Your watchlist is empty.")
                    return
                for item in topics:
                    self._answer(chat_id, item, delta=False)
                return
            if command in {"/brief", "/delta"} and topic:
                self._answer(chat_id, topic, delta=command == "/delta")
            elif text.startswith("/"):
                self.api.send_text(chat_id, USAGE)
            else:
                self._answer(chat_id, text, delta=False)
        except DailyCapReached:
            self.api.send_text(chat_id, "Daily brief call cap reached. It resets at 00:00 UTC.")
        except BotAPIError:
            raise
        except Exception:
            # Provider and SQL exceptions can include private evidence or credentials.
            log.warning("Telegram brief unavailable")
            self.api.send_text(chat_id, "Brief temporarily unavailable. Please try again later.")

    def _answer(self, chat_id: int, topic: str, *, delta: bool) -> None:
        markdown = self.state.brief(
            topic,
            delta,
            lambda: (
                self.engine.brief(topic, owner_id=self.config.owner_id, since_last=delta).markdown
            ),
        )
        self.api.send_text(chat_id, markdown)
