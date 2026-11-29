"""Telethon client adapter and error classification for ``mi.collectors.telegram``.

Supports both real ``telethon.TelegramClient`` (with ``StringSession`` in memory so Telethon never
writes an unguarded SQLite ``.session`` file to the working directory) and injected test/mock
clients (sync or async) without any network access.
"""

from __future__ import annotations

import asyncio
import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

AUTH_STOP_STATUS = "auth_error"
BAN_STOP_STATUS = "banned"
FLOOD_WAIT_STATUS = "flood_wait"
MAX_HISTORY_PAGE_SIZE = 100

_AUTH_ERROR_NAMES = frozenset(
    {
        "AuthKeyUnregisteredError",
        "AuthKeyInvalidError",
        "AuthKeyDuplicatedError",
        "AuthKeyPermEmptyError",
        "AuthKeyNotFound",
        "AuthBytesInvalidError",
        "ActiveUserRequiredError",
        "ApiIdInvalidError",
        "AccessTokenExpiredError",
        "AccessTokenInvalidError",
        "UpdateAppToLoginError",
        "SessionRevokedError",
        "SessionExpiredError",
        "SessionPasswordNeededError",
        "UnauthorizedError",
        "TelegramAuthStopError",
    }
)

_ACCOUNT_BAN_ERROR_NAMES = frozenset(
    {
        "UserDeactivatedError",
        "UserDeactivatedBanError",
        "InputUserDeactivatedError",
        "PhoneNumberBannedError",
        "AccountBannedError",
        "FrozenMethodInvalidError",
        "PeerFloodError",
        "UserRestrictedError",
        "AuthRestartError",
        "TelegramBanStopError",
    }
)

_CHANNEL_BAN_ERROR_NAMES = frozenset(
    {
        "ChannelPrivateError",
        "ChannelBannedError",
        "UserBannedInChannelError",
        "ChatForbiddenError",
        "ChatRestrictedError",
        "ChannelPublicGroupNaError",
    }
)

_FLOOD_WAIT_CLASS_NAMES = frozenset(
    {
        "FloodError",
        "SlowModeWaitError",
        "FloodPremiumWaitError",
        "FloodTestPhoneWaitError",
        "TakeoutInitDelayError",
        "TwoFaConfirmWaitError",
        "TelegramFloodWaitError",
    }
)


class TelegramFloodWaitError(RuntimeError):
    """Telethon FloodWait wrapper carrying the required wait duration in ``seconds``."""

    def __init__(self, seconds: int, message: str | None = None) -> None:
        self.seconds = max(1, int(seconds))
        super().__init__(message or f"A wait of {self.seconds} seconds is required")


class TelegramAuthStopError(RuntimeError):
    """Explicit auth failure requiring operator re-login (never retry-looped)."""

    stop_status = AUTH_STOP_STATUS
    account_wide = True


class TelegramBanStopError(RuntimeError):
    """Explicit account/channel ban requiring immediate stop and alert (never retry-looped)."""

    stop_status = BAN_STOP_STATUS

    def __init__(
        self, message: str = "account or channel banned", *, account_wide: bool = True
    ) -> None:
        self.account_wide = account_wide
        super().__init__(message)


class TelegramSessionPasswordNeededError(RuntimeError):
    """2FA password is required to complete interactive login."""

    is_2fa_required = True


def is_session_password_needed(exc: BaseException) -> bool:
    """True when ``exc`` indicates Telegram 2FA password is required during sign-in."""
    if getattr(exc, "is_2fa_required", False):
        return True
    return any(cls.__name__ == "SessionPasswordNeededError" for cls in type(exc).__mro__)


def flood_wait_seconds(exc: BaseException) -> int | None:
    """Extract the Telegram-provided FloodWait seconds from ``exc``, or ``None``."""
    mro_names = {cls.__name__ for cls in type(exc).__mro__}
    if (
        any("FloodWait" in name for name in mro_names)
        or bool(mro_names & _FLOOD_WAIT_CLASS_NAMES)
        or hasattr(exc, "flood_wait_seconds")
    ):
        raw = getattr(exc, "seconds", None)
        if raw is None:
            raw = getattr(exc, "flood_wait_seconds", None)
        if isinstance(raw, int | float) and not isinstance(raw, bool) and math.isfinite(raw):
            return max(1, math.ceil(float(raw)))
    return None


def classify_stop_error(exc: BaseException) -> tuple[str, bool] | None:
    """Return ``(stop_status, account_wide)`` if ``exc`` is an auth or ban error, else ``None``.

    Walks ``type(exc).__mro__`` from most-specific to base class so Telethon subclasses such as
    ``UserDeactivatedBanError(UnauthorizedError)`` classify as ``banned`` before ``UnauthorizedError``
    while other ``UnauthorizedError`` subclasses (e.g. ``ActiveUserRequiredError``) classify as
    ``auth_error``.
    """
    explicit = getattr(exc, "stop_status", None)
    if explicit in (AUTH_STOP_STATUS, BAN_STOP_STATUS):
        return explicit, bool(getattr(exc, "account_wide", True))
    for cls in type(exc).__mro__:
        name = cls.__name__
        if name in _CHANNEL_BAN_ERROR_NAMES:
            return BAN_STOP_STATUS, False
        if name in _ACCOUNT_BAN_ERROR_NAMES:
            return BAN_STOP_STATUS, True
        if name in _AUTH_ERROR_NAMES:
            return AUTH_STOP_STATUS, True
    return None


@dataclass(frozen=True)
class TelegramUserInfo:
    """Normalized identity of the authenticated Telethon account."""

    user_id: int
    username: str | None = None
    is_bot: bool = False
    phone: str | None = None


class SyncTelethonRunner:
    """Run a sync or async Telethon client synchronously with a dedicated event loop."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self._loop: asyncio.AbstractEventLoop | None = None

    def _call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        async def invoke() -> Any:
            # Telethon's synchronous wrappers (notably disconnect) choose their
            # loop when invoked, so invocation itself must run on our loop too.
            result = fn(*args, **kwargs)
            if inspect.isawaitable(result):
                return await result
            return result

        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
        return self._loop.run_until_complete(invoke())

    def connect(self) -> None:
        if hasattr(self._client, "connect"):
            self._call(self._client.connect)

    def disconnect(self) -> None:
        try:
            if hasattr(self._client, "disconnect"):
                self._call(self._client.disconnect)
        finally:
            if self._loop is not None and not self._loop.is_closed():
                self._loop.close()
                self._loop = None

    def is_user_authorized(self) -> bool:
        if hasattr(self._client, "is_user_authorized"):
            return bool(self._call(self._client.is_user_authorized))
        return True

    def send_code_request(self, phone: str) -> Any:
        return self._call(self._client.send_code_request, phone)

    def sign_in(
        self,
        *,
        phone: str | None = None,
        code: str | None = None,
        password: str | None = None,
    ) -> Any:
        if password is not None:
            return self._call(self._client.sign_in, password=password)
        return self._call(self._client.sign_in, phone=phone, code=code)

    def get_me(self) -> TelegramUserInfo:
        me = self._call(self._client.get_me)
        if me is None:
            raise TelegramAuthStopError("Telethon get_me() returned None (unauthorized session)")
        if isinstance(me, TelegramUserInfo):
            return me
        if isinstance(me, dict):
            uid = int(me["id"])
            username = me.get("username")
            is_bot = bool(me.get("bot", me.get("is_bot", False)))
            phone = me.get("phone")
        else:
            uid = int(me.id)
            username = getattr(me, "username", None)
            is_bot = bool(getattr(me, "bot", getattr(me, "is_bot", False)))
            phone = getattr(me, "phone", None)
        return TelegramUserInfo(
            user_id=uid,
            username=str(username) if username else None,
            is_bot=is_bot,
            phone=str(phone) if phone else None,
        )

    def export_session_string(self) -> str:
        if hasattr(self._client, "export_session_string"):
            val = self._call(self._client.export_session_string)
            if isinstance(val, str) and val.strip():
                return val.strip()
        session = getattr(self._client, "session", None)
        if session is not None and hasattr(session, "save"):
            val = session.save()
            if isinstance(val, str) and val.strip():
                return val.strip()
        raise RuntimeError("Telethon client did not produce a non-empty StringSession")

    def get_messages(
        self,
        channel: str,
        *,
        limit: int,
        offset_id: int = 0,
        min_id: int = 0,
    ) -> list[Any]:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not (1 <= limit <= MAX_HISTORY_PAGE_SIZE)
        ):
            raise ValueError(
                f"limit must be an integer between 1 and {MAX_HISTORY_PAGE_SIZE}, got {limit!r}"
            )
        if _is_real_telethon_client(self._client) and "get_messages" not in vars(self._client):
            return list(
                self._call(
                    _fetch_telethon_history_page,
                    self._client,
                    channel,
                    limit=limit,
                    offset_id=offset_id,
                    min_id=min_id,
                )
            )
        for method_name in ("get_messages", "iter_messages", "fetch_page"):
            if hasattr(self._client, method_name):
                msgs = self._call(
                    getattr(self._client, method_name),
                    channel,
                    limit=limit,
                    offset_id=offset_id,
                    min_id=min_id,
                )
                return list(msgs or [])
        raise TypeError("Telethon client has neither get_messages, iter_messages nor fetch_page")


def _is_real_telethon_client(client: Any) -> bool:
    try:
        from telethon import TelegramClient
    except ImportError:
        return False
    return isinstance(client, TelegramClient)


async def _fetch_telethon_history_page(
    client: Any,
    channel: str,
    *,
    limit: int,
    offset_id: int,
    min_id: int,
) -> list[Any]:
    """Execute at most one ``GetHistoryRequest`` RPC for ``channel`` on a real ``TelegramClient``."""
    import itertools

    from telethon import functions, types, utils

    if offset_id and min_id and offset_id - min_id <= 1:
        return []
    entity = await client.get_input_entity(channel)
    req = functions.messages.GetHistoryRequest(
        peer=entity,
        limit=limit,
        offset_date=None,
        offset_id=offset_id,
        min_id=0,
        max_id=0,
        add_offset=0,
        hash=0,
    )
    result = await client(req)
    if isinstance(result, types.messages.MessagesNotModified):
        return []
    raw_messages = list(getattr(result, "messages", None) or [])
    users = getattr(result, "users", None) or []
    chats = getattr(result, "chats", None) or []
    entities = {utils.get_peer_id(x): x for x in itertools.chain(users, chats)}
    out: list[Any] = []
    for msg in raw_messages:
        msg_id = getattr(msg, "id", None)
        if min_id > 0 and isinstance(msg_id, int) and msg_id <= min_id:
            break
        if not isinstance(msg, types.MessageEmpty) and hasattr(msg, "_finish_init"):
            msg._finish_init(client, entities, entity)
        out.append(msg)
    return out


TelethonClientFactory = Callable[[str, int, str], Any]


def default_telethon_client_factory(
    session_string: str,
    api_id: int,
    api_hash: str,
) -> Any:
    """Build a ``telethon.TelegramClient`` backed by an in-memory ``StringSession``.

    Disables Telethon's internal FloodWait sleep (``flood_sleep_threshold=0``) and multi-retry
    ValueError masking (``request_retries=1``, ``raise_last_call_error=True``) so the collector
    persists every ``FloodWait`` deadline to Postgres immediately and classifies real RPC errors,
    and disables unsolicited update pushes (``receive_updates=False``) for batch channel reads.
    """
    from telethon import TelegramClient
    from telethon.sessions import StringSession

    return TelegramClient(
        StringSession(session_string or ""),
        api_id,
        api_hash,
        flood_sleep_threshold=0,
        request_retries=1,
        raise_last_call_error=True,
        receive_updates=False,
    )
