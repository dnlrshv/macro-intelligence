"""Deliver health alerts to the owner through the existing Telegram alert path (Q10c).

The same owner chats, bot token and send call as the session-probe alerts
(:func:`mi.collectors.probe.deliver_session_alerts`). A watcher that runs every few minutes must
not repeat an alert each time: ``health/alert-state.json`` under the data root remembers when
each alert (stage + subject) was last sent, and the same alert is sent again only after
:data:`REPEAT_AFTER`. An alert that stops firing is forgotten, so a recurrence is new.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from mi.core.settings import Settings
from mi.health.alerts import Alert
from mi.llm.sandbox import SandboxError, read_private, write_private

STATE_PATH = "health/alert-state.json"
REPEAT_AFTER = timedelta(hours=6)

Sender = Callable[[list[str], Settings], int]


def alert_key(alert: Alert) -> str:
    return f"{alert.stage}:{alert.subject or ''}"


def _load(root: Path) -> dict[str, str]:
    try:
        raw = read_private(root, STATE_PATH)
        data = json.loads(raw) if raw else {}
    except (OSError, SandboxError, ValueError):
        return {}
    return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, str)}


def deliver_messages(messages: list[str], settings: Settings) -> int:
    """Send ``messages`` to every allowlisted owner chat; returns how many chats were sent to."""
    from mi.telegram.api import BotAPI
    from mi.telegram.config import TelegramSettings, load_token

    config = TelegramSettings()
    token = load_token(config, settings)
    sent = 0
    with BotAPI(token) as api:
        for chat_id in sorted(config.allowed_chat_ids):
            api.send_text(chat_id, "\n".join(messages))
            sent += 1
    return sent


def notify_alerts(
    alerts: Iterable[Alert],
    root: Path,
    settings: Settings,
    *,
    now: datetime | None = None,
    send: Sender | None = None,
) -> list[Alert]:
    """Send the alerts not sent within :data:`REPEAT_AFTER`; returns the ones sent. The state
    is updated only after the send succeeded (an error propagates and the next run retries)."""
    moment = now or datetime.now(UTC)
    alerts = list(alerts)
    state = _load(root)
    due: list[Alert] = []
    for alert in alerts:
        last = state.get(alert_key(alert))
        try:
            fresh = last is None or moment - datetime.fromisoformat(last) >= REPEAT_AFTER
        except ValueError:
            fresh = True
        if fresh:
            due.append(alert)
    if due:
        (send or deliver_messages)([alert.message for alert in due], settings)
    sent_keys = {alert_key(a) for a in due}
    new_state = {
        key: moment.isoformat() if key in sent_keys else state[key]
        for key in dict.fromkeys(alert_key(a) for a in alerts)
        if key in sent_keys or key in state
    }
    if new_state != state:
        write_private(root, STATE_PATH, json.dumps(new_state, sort_keys=True) + "\n")
    return due
