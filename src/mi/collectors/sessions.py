"""Stored Playwright ``storage_state`` sessions for ``authenticated_manual`` sources.

Ported from trading-bot ``premium_session``. Responsible use: this is for publications the
operator subscribes to personally. The operator logs in once (guided, in a headed browser, or by
importing a state file captured elsewhere) and the collector replays the saved cookies to read
the full articles that subscription already grants. It does not bypass paywalls, share
credentials or republish content: bodies read this way are marked premium and, by default,
withheld from every outward surface (:mod:`mi.core.redistribution`). Respect each publisher's
terms of service.

* Sessions live under ``<MI_DATA_ROOT>/secrets/premium_<source>_state.json``; the directory is
  ``0700`` and the files ``0600``. Nothing here ever logs or returns cookie values.
* A symlinked ``secrets`` directory or session file is refused (fail closed) for both saving and
  loading, so a session is never read from, written to or chmod-ed outside the data root. The
  file is opened through descriptors that never follow a symlink in any component
  (:func:`mi.collectors.safepaths.open_dir_nofollow`), so swapping ``secrets/`` or any parent for
  a symlink after the path was checked makes the read or write fail.
* A loaded session is handed to the browser as data (:attr:`SessionInfo.state`), never as a
  path: Playwright would read the path again, following symlinks.
* Cookies are domain-scoped, so every host needs its own session (one WSJ login does not grant
  Barron's). The host decides which session a source uses; ``config.metadata.storage_state_path``
  can name another file, but only inside the data root.
* A session whose auth cookie has expired is refused (it can only fetch paywall stubs). A state
  file older than :data:`SESSION_MAX_AGE_DAYS` is merely reported stale.
"""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import stat
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from mi.collectors.safepaths import (
    UnsafePathError,
    check_not_escaping,
    open_dir_nofollow,
)

log = logging.getLogger(__name__)

SECRETS_DIRNAME = "secrets"

# Bare lowercase host -> internal session key. All of these are DataDome/paywall walled.
PREMIUM_HOSTS: dict[str, str] = {
    "www.wsj.com": "wsj",
    "wsj.com": "wsj",
    "www.barrons.com": "barrons",
    "barrons.com": "barrons",
    "www.ft.com": "ft",
    "ft.com": "ft",
    "sponsr.ru": "sponsr",
    "www.sponsr.ru": "sponsr",
}
# NEEDS-LIVE-VERIFICATION: login entry points drift; ``mi collect login --url`` overrides them.
LOGIN_URLS: dict[str, str] = {
    "wsj": "https://www.wsj.com/client/login",
    "barrons": "https://www.barrons.com/client/login",
    "ft": "https://accounts.ft.com/login",
    "sponsr": "https://sponsr.ru/",
}
# Cookies that, when present, indicate an authenticated session (positive signal only).
LOGGED_IN_COOKIE_HINTS: dict[str, tuple[str, ...]] = {
    "wsj": ("DJSESSION", "sso", "djcs_auto", "djcs_session"),
    "barrons": ("sso", "djcs_auto", "djcs_session"),
    "ft": ("FTSession", "FTSession_s", "FT_User", "FT_Remember"),
    "sponsr": ("SESS",),
}
# The auth cookie whose expiry gates each session's life (Dow Jones: 14-day ``sso``; FT: ~6 months;
# Sponsr: ``SESS`` / ``SESS<id>``).
AUTH_COOKIES: dict[str, str] = {
    "wsj": "sso",
    "barrons": "sso",
    "ft": "FTSession_s",
    "sponsr": "SESS",
}
# The mtime heuristic for sessions without a known auth-cookie expiry.
SESSION_MAX_AGE_DAYS = 21


class SessionError(RuntimeError):
    """The stored session for a source is missing, expired, unsafe or malformed."""

    def __init__(self, message: str, *, expired_at: float | None = None) -> None:
        super().__init__(message)
        self.expired_at = expired_at


@dataclass(frozen=True)
class SessionInfo:
    source: str
    path: Path
    age_days: float
    days_remaining: float | None  # None: no known auth-cookie expiry
    stale: bool
    # the storage_state as read (once, safely); cookie values: never logged or printed
    state: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)


def premium_source_for_url(url: str | None) -> str | None:
    """The session key for ``url`` (by host, case-insensitive), or ``None``."""
    if not url:
        return None
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return None
    return PREMIUM_HOSTS.get(host)


def secrets_dir(data_root: Path) -> Path:
    return data_root / SECRETS_DIRNAME


def state_filename(source: str) -> str:
    return f"premium_{source}_state.json"


def state_path(data_root: Path, source: str) -> Path:
    return secrets_dir(data_root) / state_filename(source)


def resolve_session_path(data_root: Path, url: str | None, override: str | None = None) -> Path:
    """The storage_state file for a source (not required to exist).

    ``override`` (``config.metadata.storage_state_path``) must resolve inside the data root; this
    also rejects ``..`` traversal and symlinks pointing out of it. The default path must not go
    through a symlinked ``secrets`` directory or be a symlink itself.
    """
    if override:
        root = data_root.resolve()
        candidate = Path(override)
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved = candidate.resolve()
        if not resolved.is_relative_to(root):
            raise SessionError("metadata.storage_state_path resolves outside the data root")
        return resolved
    key = premium_source_for_url(url)
    if key is None:
        raise SessionError(
            f"no known premium host for {urlparse(url or '').hostname!r} and no "
            "metadata.storage_state_path"
        )
    try:
        return check_not_escaping(data_root, SECRETS_DIRNAME, state_filename(key))
    except UnsafePathError as exc:
        raise SessionError(f"stored session path is unsafe: {exc}") from exc


def _unsafe_reason(exc: OSError) -> str:
    if exc.errno in {errno.ELOOP, errno.ENOTDIR, errno.EMLINK}:
        return "a path component is a symlink or not a directory"
    return type(exc).__name__


def _read_state(path: Path) -> tuple[dict[str, Any], float]:
    """The parsed state and its mtime. ``path`` (resolved) is opened one component at a time,
    never following a symlink, so a component swapped after the path was checked is refused."""
    path = Path(path)
    try:
        dir_fd = open_dir_nofollow(path.parent)
        try:
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
        finally:
            os.close(dir_fd)
    except FileNotFoundError as exc:
        raise SessionError(
            f"no stored session at {path} (run `mi collect login` or import-session)"
        ) from exc
    except (OSError, UnsafePathError) as exc:
        reason = _unsafe_reason(exc) if isinstance(exc, OSError) else str(exc)
        raise SessionError(f"stored session {path.name} is unreadable: {reason}") from exc
    try:
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise SessionError(f"stored session {path.name} is not a regular file")
            state = json.loads(handle.read())
    except (OSError, ValueError) as exc:
        raise SessionError(
            f"stored session {path.name} is unreadable: {type(exc).__name__}"
        ) from exc
    if not isinstance(state, dict) or not isinstance(state.get("cookies"), list):
        raise SessionError(f"stored session {path.name} is not a Playwright storage_state")
    return state, info.st_mtime


def _matches_auth_cookie(cookie_name: str, expected: str, source: str | None) -> bool:
    if cookie_name == expected:
        return True
    return source == "sponsr" and cookie_name.startswith(expected)


def auth_cookie_expiry(state: dict[str, Any], source: str | None) -> float | None:
    """Latest expiry (POSIX seconds) of the source's auth cookie, or ``None`` when unknown
    (no known cookie, absent, or a browser-close session cookie)."""
    name = AUTH_COOKIES.get(source or "")
    if name is None:
        return None
    expiries = [
        float(c["expires"])
        for c in state["cookies"]
        if isinstance(c, dict)
        and _matches_auth_cookie(str(c.get("name", "")), name, source)
        and isinstance(c.get("expires"), int | float)
        and c["expires"] > 0
    ]
    return max(expiries) if expiries else None


def load_session(
    data_root: Path,
    url: str | None,
    *,
    override: str | None = None,
    now: float | None = None,
) -> SessionInfo:
    """Locate and sanity-check the session for a source; raises :class:`SessionError` when it is
    missing, malformed or its auth cookie has expired."""
    path = resolve_session_path(data_root, url, override)
    state, mtime = _read_state(path)
    now = time.time() if now is None else now
    source = premium_source_for_url(url)
    expiry = auth_cookie_expiry(state, source)
    remaining = None if expiry is None else (expiry - now) / 86_400.0
    if remaining is not None and remaining <= 0:
        raise SessionError(
            f"stored session {path.name} has expired; log in again", expired_at=expiry
        )
    age_days = max(0.0, (now - mtime) / 86_400.0)
    stale = remaining is None and age_days > SESSION_MAX_AGE_DAYS
    if stale:
        log.warning(
            "stored session %s is %.0f days old; fetches may return paywall stubs",
            path.name,
            age_days,
        )
    return SessionInfo(source or path.stem, path, age_days, remaining, stale, state)


def save_session(data_root: Path, source: str, state: dict[str, Any]) -> Path:
    """Validate and write ``state`` for ``source`` atomically (dir 0700, file 0600).

    A symlinked ``secrets`` directory or session file is refused before anything is created,
    chmod-ed or written. Directory creation, hardening and the atomic write all use the same
    no-follow descriptor walk of the validated path; the root is never resolved a second time."""
    if source not in LOGIN_URLS:
        raise SessionError(f"unknown premium source {source!r}")
    if not isinstance(state, dict) or not isinstance(state.get("cookies"), list):
        raise SessionError("not a Playwright storage_state (missing cookies list)")
    name = state_filename(source)
    try:
        target = check_not_escaping(data_root, SECRETS_DIRNAME, name)
        dir_fd = open_dir_nofollow(target.parent, create=True, mode=0o700)
    except (OSError, UnsafePathError) as exc:
        reason = _unsafe_reason(exc) if isinstance(exc, OSError) else str(exc)
        raise SessionError(f"session directory is unsafe: {reason}") from exc
    tmp = f".session.{uuid.uuid4().hex}"
    try:
        fd = os.open(
            tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dir_fd
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                os.fchmod(handle.fileno(), 0o600)
                json.dump(state, handle)
            os.replace(tmp, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp, dir_fd=dir_fd)
            raise
    finally:
        os.close(dir_fd)
    log.info("saved premium session for %s (cookies not logged)", source)
    return target


def import_session(data_root: Path, source: str, file: Path) -> Path:
    """Store a ``storage_state`` JSON captured elsewhere (e.g. the legacy host)."""
    try:
        state = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SessionError(f"{file.name} is unreadable: {type(exc).__name__}") from exc
    return save_session(data_root, source, state)


def logged_in_signal(state: dict[str, Any], source: str) -> bool:
    names = {str(c.get("name", "")) for c in state.get("cookies", []) if isinstance(c, dict)}
    return any(
        any(_matches_auth_cookie(cookie_name, hint, source) for cookie_name in names)
        for hint in LOGGED_IN_COOKIE_HINTS.get(source, ())
    )
