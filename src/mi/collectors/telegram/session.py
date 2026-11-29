"""Stored Telethon session under ``<MI_DATA_ROOT>/secrets`` with ``fcntl`` locking.

Security & operational invariants (Q1c-telethon):

* The collector uses a **dedicated secondary Telegram user account/session** — never the owner's
  main account and never a bot account.
* The session lives only under ``<MI_DATA_ROOT>/secrets/telegram_collector_session.json`` with
  directory mode ``0700`` and file mode ``0600``.
* Every directory and file operation uses :func:`mi.collectors.safepaths.check_not_escaping` and
  :func:`mi.collectors.safepaths.open_dir_nofollow` with ``O_NOFOLLOW`` and ``O_NONBLOCK``,
  matching :mod:`mi.collectors.sessions`. A symlinked ``secrets/`` directory, a symlinked
  session/lock file, a FIFO, or a path component swapped for a symlink after resolution fails
  closed without reading, writing, or chmod-ing outside the data root.
* While using the Telethon session (during collection or interactive login), the process holds an
  exclusive non-blocking ``fcntl.flock`` (``LOCK_EX | LOCK_NB``) on
  ``<MI_DATA_ROOT>/secrets/telegram_collector.lock`` (mode ``0600``). Concurrent callers fail
  closed with :class:`TelegramSessionLockError` so two processes never share an MTProto session
  concurrently (which triggers ``AuthKeyDuplicatedError`` or FloodWait).
* Secrets (phone number, login code, 2FA password, ``api_hash``, ``session_string``) are never
  logged, printed, or included in exception messages or ``repr``.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import logging
import os
import re
import socket
import stat
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mi.collectors.redact import REDACTED, redact_text
from mi.collectors.safepaths import (
    UnsafePathError,
    check_not_escaping,
    open_dir_nofollow,
)

log = logging.getLogger(__name__)

SECRETS_DIRNAME = "secrets"
SESSION_FILENAME = "telegram_collector_session.json"
LOCK_FILENAME = "telegram_collector.lock"
SECONDARY_ACCOUNT_ROLE = "secondary"

# Phone numbers in international format (e.g. +79991234567, +1 555 234 5678), 32-hex api_hash,
# Telethon StringSession blobs, and key=value credential tokens.
_PHONE_RE = re.compile(r"\+[1-9]\d{6,14}\b")
_API_HASH_RE = re.compile(r"\b[0-9a-fA-F]{32}\b")
_SESSION_STR_RE = re.compile(r"\b1[A-Za-z0-9+/=_-]{32,}\b")
_SECRET_KV_RE = re.compile(
    r"(?i)\b(api_hash|session_string|session|phone|code|password)(\s*[:=]\s*)"
    r"(?:'[^']*'|\"[^\"]*\"|[^\s,;)]+)"
)


class TelegramSessionError(RuntimeError):
    """The stored Telethon session is missing, unsafe, malformed, or not a secondary account."""


class TelegramSessionLockError(TelegramSessionError):
    """Another process already holds the exclusive ``fcntl`` lock on the Telethon session."""


@dataclass(frozen=True)
class TelegramSessionInfo:
    """Validated secondary-account Telethon session loaded from ``<data_root>/secrets``."""

    path: Path
    api_id: int
    account_role: str
    user_id: int | None
    username: str | None
    phone_hint: str | None
    created_at: str | None
    age_days: float
    api_hash: str = field(repr=False, compare=False)
    session_string: str = field(repr=False, compare=False)


def secrets_dir(data_root: Path) -> Path:
    return data_root / SECRETS_DIRNAME


def session_path(data_root: Path) -> Path:
    return secrets_dir(data_root) / SESSION_FILENAME


def lock_path(data_root: Path) -> Path:
    return secrets_dir(data_root) / LOCK_FILENAME


def mask_phone(phone: str | None) -> str | None:
    """Keep only the last 2 digits of a phone number as a non-secret hint (never the full phone)."""
    if not phone:
        return None
    digits = "".join(ch for ch in phone if ch.isdigit())
    if len(digits) < 4:
        return "***"
    return f"+***{digits[-2:]}"


def redact_telegram_secrets(
    text: str,
    secrets: Sequence[str] = (),
) -> str:
    """Scrub Telethon secrets (session string, api_hash, phone, code, 2FA password) from ``text``."""
    extra = [s for s in secrets if s and len(s) >= 3]
    cleaned = redact_text(text, extra)
    for secret in sorted(set(extra), key=len, reverse=True):
        cleaned = cleaned.replace(secret, REDACTED)
    cleaned = _SECRET_KV_RE.sub(rf"\1\2{REDACTED}", cleaned)
    cleaned = _SESSION_STR_RE.sub(REDACTED, cleaned)
    cleaned = _API_HASH_RE.sub(REDACTED, cleaned)
    cleaned = _PHONE_RE.sub(REDACTED, cleaned)
    return cleaned


def _unsafe_reason(exc: OSError) -> str:
    if exc.errno in {errno.ELOOP, errno.ENOTDIR, errno.EMLINK}:
        return "a path component is a symlink or not a directory"
    return type(exc).__name__


def resolve_telegram_session_path(data_root: Path) -> Path:
    """Validate and return ``<data_root>/secrets/telegram_collector_session.json`` without symlinks."""
    try:
        return check_not_escaping(data_root, SECRETS_DIRNAME, SESSION_FILENAME)
    except UnsafePathError as exc:
        raise TelegramSessionError(f"stored telegram session path is unsafe: {exc}") from exc


def resolve_telegram_lock_path(data_root: Path) -> Path:
    """Validate and return ``<data_root>/secrets/telegram_collector.lock`` without symlinks."""
    try:
        return check_not_escaping(data_root, SECRETS_DIRNAME, LOCK_FILENAME)
    except UnsafePathError as exc:
        raise TelegramSessionError(f"telegram session lock path is unsafe: {exc}") from exc


def _validate_session_payload(
    state: Any,
    *,
    path_name: str,
    forbid_user_ids: Sequence[int] = (),
) -> dict[str, Any]:
    if not isinstance(state, dict):
        raise TelegramSessionError(f"stored telegram session {path_name} is not a JSON object")
    role = state.get("account_role")
    if role != SECONDARY_ACCOUNT_ROLE:
        raise TelegramSessionError(
            f"stored telegram session {path_name} must have account_role={SECONDARY_ACCOUNT_ROLE!r} "
            "(never the owner's main account)"
        )
    if state.get("is_bot") is True:
        raise TelegramSessionError(
            f"stored telegram session {path_name} is a bot account; Telethon channel collection "
            "requires a dedicated secondary user account"
        )
    api_id = state.get("api_id")
    if isinstance(api_id, bool) or not isinstance(api_id, int) or api_id <= 0:
        raise TelegramSessionError(
            f"stored telegram session {path_name} has invalid api_id (must be a positive int)"
        )
    api_hash = state.get("api_hash")
    if not isinstance(api_hash, str) or not api_hash.strip():
        raise TelegramSessionError(f"stored telegram session {path_name} is missing api_hash")
    session_string = state.get("session_string")
    if not isinstance(session_string, str) or not session_string.strip():
        raise TelegramSessionError(f"stored telegram session {path_name} is missing session_string")
    user_id = state.get("user_id")
    if user_id is not None:
        if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
            raise TelegramSessionError(f"stored telegram session {path_name} has invalid user_id")
        if user_id in set(forbid_user_ids):
            raise TelegramSessionError(
                "refusing to use the owner's main Telegram account; use a dedicated secondary account"
            )
    return state


def _configured_main_user_ids(environ: Mapping[str, str] | None = None) -> tuple[int, ...]:
    env = os.environ if environ is None else environ
    ids: list[int] = []
    for key in ("MI_TELEGRAM_MAIN_USER_ID", "MI_OWNER_TELEGRAM_ID"):
        raw = env.get(key, "").strip()
        if raw:
            try:
                ids.append(int(raw))
            except ValueError as exc:
                raise TelegramSessionError(f"{key} must be an integer Telegram user ID") from exc
    return tuple(ids)


from collections.abc import Mapping  # noqa: E402


def _read_session_state(path: Path) -> tuple[dict[str, Any], float]:
    """Read ``path`` one directory descriptor at a time without following symlinks."""
    path = Path(path)
    try:
        dir_fd = open_dir_nofollow(path.parent)
        try:
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
        finally:
            os.close(dir_fd)
    except FileNotFoundError as exc:
        raise TelegramSessionError(
            f"no stored telegram session at {path} (run `mi collect telegram-login`)"
        ) from exc
    except (OSError, UnsafePathError) as exc:
        reason = _unsafe_reason(exc) if isinstance(exc, OSError) else str(exc)
        raise TelegramSessionError(
            f"stored telegram session {path.name} is unreadable: {reason}"
        ) from exc
    try:
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise TelegramSessionError(
                    f"stored telegram session {path.name} is not a regular file"
                )
            if stat.S_IMODE(info.st_mode) & 0o077:
                raise TelegramSessionError(
                    f"stored telegram session {path.name} has insecure mode "
                    f"{oct(stat.S_IMODE(info.st_mode))}; expected 0600"
                )
            state = json.loads(handle.read())
    except TelegramSessionError:
        raise
    except (OSError, ValueError) as exc:
        raise TelegramSessionError(
            f"stored telegram session {path.name} is unreadable: {type(exc).__name__}"
        ) from exc
    return state, info.st_mtime


def has_stored_telegram_session(data_root: Path) -> bool:
    """Return ``True`` when a ``0600`` regular session file exists under ``<data_root>/secrets``.

    Returns ``False`` only when ``secrets/`` or ``telegram_collector_session.json`` does not exist.
    Symlinks, FIFOs, escaping paths, and insecure file permissions still fail closed by raising
    :class:`TelegramSessionError`.
    """
    path = resolve_telegram_session_path(data_root)
    try:
        dir_fd = open_dir_nofollow(path.parent)
    except FileNotFoundError:
        return False
    except (OSError, UnsafePathError) as exc:
        reason = _unsafe_reason(exc) if isinstance(exc, OSError) else str(exc)
        raise TelegramSessionError(
            f"stored telegram session {path.name} is unreadable: {reason}"
        ) from exc
    try:
        try:
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise TelegramSessionError(
                f"stored telegram session {path.name} is unreadable: {_unsafe_reason(exc)}"
            ) from exc
    finally:
        os.close(dir_fd)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise TelegramSessionError(f"stored telegram session {path.name} is not a regular file")
        if stat.S_IMODE(info.st_mode) & 0o077:
            raise TelegramSessionError(
                f"stored telegram session {path.name} has insecure mode "
                f"{oct(stat.S_IMODE(info.st_mode))}; expected 0600"
            )
        return True
    finally:
        os.close(fd)


def peek_stored_telegram_user_id(data_root: Path) -> int | None:
    """Return the ``user_id`` recorded in an existing session file, or ``None`` if absent.

    Used during ``mi collect telegram-login`` (under ``session_lock``) to detect when the operator
    switches to a new secondary Telegram account. Symlinks and non-regular files still raise
    :class:`TelegramSessionError`.
    """
    path = resolve_telegram_session_path(data_root)
    if not has_stored_telegram_session(data_root):
        return None
    try:
        raw_state, _ = _read_session_state(path)
    except TelegramSessionError as exc:
        log.warning("ignoring unreadable prior telegram session metadata during login: %s", exc)
        return None
    if not isinstance(raw_state, dict):
        return None
    uid = raw_state.get("user_id")
    if isinstance(uid, int) and not isinstance(uid, bool) and uid > 0:
        return int(uid)
    return None


def load_telegram_session(
    data_root: Path,
    *,
    now: float | None = None,
    forbid_user_ids: Sequence[int] | None = None,
) -> TelegramSessionInfo:
    """Load and validate the secondary-account Telethon session from ``<data_root>/secrets``."""
    path = resolve_telegram_session_path(data_root)
    raw_state, mtime = _read_session_state(path)
    forbidden = (
        tuple(forbid_user_ids) if forbid_user_ids is not None else _configured_main_user_ids()
    )
    state = _validate_session_payload(raw_state, path_name=path.name, forbid_user_ids=forbidden)
    now_ts = time.time() if now is None else now
    age_days = max(0.0, (now_ts - mtime) / 86_400.0)
    return TelegramSessionInfo(
        path=path,
        api_id=int(state["api_id"]),
        account_role=str(state["account_role"]),
        user_id=int(state["user_id"]) if state.get("user_id") is not None else None,
        username=str(state["username"]) if state.get("username") else None,
        phone_hint=str(state["phone_hint"]) if state.get("phone_hint") else None,
        created_at=str(state["created_at"]) if state.get("created_at") else None,
        age_days=age_days,
        api_hash=str(state["api_hash"]).strip(),
        session_string=str(state["session_string"]).strip(),
    )


def save_telegram_session(
    data_root: Path,
    *,
    session_string: str,
    api_id: int,
    api_hash: str,
    account_role: str = SECONDARY_ACCOUNT_ROLE,
    user_id: int | None = None,
    username: str | None = None,
    phone_hint: str | None = None,
    is_bot: bool = False,
    created_at: datetime | None = None,
    forbid_user_ids: Sequence[int] | None = None,
) -> Path:
    """Atomically write the secondary-account Telethon session under ``<data_root>/secrets`` (mode 0600)."""
    forbidden = (
        tuple(forbid_user_ids) if forbid_user_ids is not None else _configured_main_user_ids()
    )
    payload: dict[str, Any] = {
        "account_role": account_role,
        "is_bot": is_bot,
        "api_id": api_id,
        "api_hash": api_hash.strip() if isinstance(api_hash, str) else api_hash,
        "session_string": session_string.strip()
        if isinstance(session_string, str)
        else session_string,
        "user_id": user_id,
        "username": username,
        "phone_hint": phone_hint,
        "created_at": (created_at or datetime.now(UTC)).astimezone(UTC).isoformat(),
    }
    _validate_session_payload(payload, path_name=SESSION_FILENAME, forbid_user_ids=forbidden)
    try:
        target = check_not_escaping(data_root, SECRETS_DIRNAME, SESSION_FILENAME)
        dir_fd = open_dir_nofollow(target.parent, create=True, mode=0o700)
    except (OSError, UnsafePathError) as exc:
        reason = _unsafe_reason(exc) if isinstance(exc, OSError) else str(exc)
        raise TelegramSessionError(f"telegram session directory is unsafe: {reason}") from exc
    tmp = f".tg_session.{uuid.uuid4().hex}"
    try:
        fd = os.open(
            tmp,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=dir_fd,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                os.fchmod(handle.fileno(), 0o600)
                json.dump(payload, handle, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, SESSION_FILENAME, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp, dir_fd=dir_fd)
            raise
    finally:
        os.close(dir_fd)
    log.info("saved telegram secondary session at %s (secrets not logged)", target.name)
    return target


@contextmanager
def session_lock(
    data_root: Path,
    *,
    now: datetime | None = None,
) -> Iterator[Path]:
    """Hold an exclusive non-blocking ``fcntl.flock`` on ``<data_root>/secrets/telegram_collector.lock``.

    Opened through :func:`open_dir_nofollow` with ``O_NOFOLLOW`` and ``O_NONBLOCK`` (mode ``0600``
    inside ``0700`` ``secrets/``). Raises :class:`TelegramSessionLockError` immediately if another
    process holds the lock.
    """
    target = resolve_telegram_lock_path(data_root)
    try:
        dir_fd = open_dir_nofollow(target.parent, create=True, mode=0o700)
    except (OSError, UnsafePathError) as exc:
        reason = _unsafe_reason(exc) if isinstance(exc, OSError) else str(exc)
        raise TelegramSessionError(f"telegram session directory is unsafe: {reason}") from exc
    try:
        fd = os.open(
            LOCK_FILENAME,
            os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
            0o600,
            dir_fd=dir_fd,
        )
    except (OSError, UnsafePathError) as exc:
        reason = _unsafe_reason(exc) if isinstance(exc, OSError) else str(exc)
        raise TelegramSessionError(f"telegram session lock is unsafe: {reason}") from exc
    finally:
        os.close(dir_fd)

    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise TelegramSessionError(
                f"telegram session lock {LOCK_FILENAME} is not a regular file"
            )
        os.fchmod(fd, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN):
                raise TelegramSessionError(
                    f"could not lock telegram session: {_unsafe_reason(exc)}"
                ) from exc
            holder = ""
            with contextlib.suppress(Exception):
                os.lseek(fd, 0, os.SEEK_SET)
                raw = os.read(fd, 4096).decode("utf-8", errors="replace").strip()
                if raw:
                    meta = json.loads(raw)
                    if isinstance(meta, dict):
                        holder = f" (held by pid={meta.get('pid')} on host={meta.get('host')})"
            raise TelegramSessionLockError(
                f"telegram collector session at {target} is already locked{holder}"
            ) from None
        try:
            meta = {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "acquired_at": (now or datetime.now(UTC)).astimezone(UTC).isoformat(),
            }
            payload = (json.dumps(meta, sort_keys=True) + "\n").encode("utf-8")
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
            os.write(fd, payload)
            os.fsync(fd)
            yield target
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)
