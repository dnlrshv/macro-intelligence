"""Private persistent cache, UTC daily quota and polling cursor under the data root."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import re
import socket
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mi.core.guard import DataRootError, check_data_root
from mi.core.settings import Settings
from mi.llm.sandbox import append_private, read_private, write_private
from mi.telegram.config import TelegramSettings

STATE_FILE = "cache/telegram/state.json"
LOCK_FILE = "cache/telegram/state.lock"
POLLER_LOCK_FILE = "cache/telegram/poller.lock"
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{8,64}$")


class DailyCapReached(RuntimeError):
    """The current UTC day's brief-generation budget is exhausted."""


class PollerConflictError(RuntimeError):
    """Another Telegram poller is already active for this bot token."""


def poller_lock_relpath(token_fingerprint: str | None = None) -> str:
    if not token_fingerprint:
        return POLLER_LOCK_FILE
    if not _FINGERPRINT_RE.fullmatch(token_fingerprint):
        raise ValueError("token_fingerprint must be a lowercase hex sha256 prefix")
    return f"cache/telegram/poller-{token_fingerprint}.lock"


class TelegramState:
    def __init__(
        self,
        settings: Settings,
        config: TelegramSettings,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.settings = settings
        self.config = config
        self.now = now

    @contextmanager
    def poller_lock(self, token_fingerprint: str | None = None) -> Iterator[Path]:
        """Acquire an exclusive non-blocking lock for this bot token under the guarded data root.

        Refuses with :class:`PollerConflictError` if another poller already holds the lock.
        """
        root = check_data_root(self.settings)
        relpath = poller_lock_relpath(token_fingerprint)
        with append_private(root, relpath) as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                holder = ""
                try:
                    raw_holder = read_private(root, relpath)
                    if raw_holder:
                        meta = json.loads(raw_holder)
                        if isinstance(meta, dict):
                            holder = f" by pid={meta.get('pid')} on host={meta.get('host')}"
                except Exception:
                    holder = ""
                raise PollerConflictError(
                    f"refusing to start a second Telegram poller for token fingerprint "
                    f"{token_fingerprint or 'default'!r} (lock {root / relpath} is already "
                    f"held{holder}); stop the other poller first (docs/telegram.md)"
                ) from None
            try:
                meta = {
                    "pid": os.getpid(),
                    "host": socket.gethostname(),
                    "token_fingerprint": token_fingerprint or "default",
                    "started_at": self.now().astimezone(UTC).isoformat(),
                }
                lock.seek(0)
                lock.truncate()
                lock.write((json.dumps(meta) + "\n").encode("utf-8"))
                lock.flush()
                yield root / relpath
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    @contextmanager
    def _locked(self) -> Iterator[tuple[Path, dict[str, Any]]]:
        # Recheck on every access: never keep writing to a mount point after unmount.
        root = check_data_root(self.settings)
        with append_private(root, LOCK_FILE) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                raw = read_private(root, STATE_FILE)
                data = json.loads(raw) if raw else {"offset": 0, "cache": {}, "used": 0}
                # Corruption fails closed rather than silently replenishing a quota.
                if (
                    not isinstance(data, dict)
                    or not isinstance(data.get("used"), int)
                    or data["used"] < 0
                    or not isinstance(data.get("offset"), int)
                    or not isinstance(data.get("cache"), dict)
                ):
                    raise RuntimeError("invalid Telegram state")
                day = self.now().astimezone(UTC).date().isoformat()
                if data.get("day") != day:
                    data.update(day=day, used=0)
                yield root, data
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _save(self, root: Path, data: dict[str, Any]) -> None:
        # Generation can outlive a mount. Revalidate immediately before reopening
        # paths for writing, including the cache save after the engine returns.
        if check_data_root(self.settings) != root:
            raise DataRootError("Telegram data root changed during an operation")
        write_private(root, STATE_FILE, json.dumps(data))

    @property
    def offset(self) -> int:
        with self._locked() as (_, data):
            return data["offset"]

    def acknowledge(self, update_id: int) -> None:
        with self._locked() as (root, data):
            data["offset"] = max(data["offset"], update_id + 1)
            self._save(root, data)

    @property
    def used(self) -> int:
        with self._locked() as (_, data):
            return data["used"]

    def brief(self, topic: str, delta: bool, generate: Callable[[], str]) -> str:
        scope = [self.config.owner_id, topic.strip().casefold(), delta]
        if self.settings.premium_bodies == "allow":
            scope.append(self.settings.premium_bodies)
        key = hashlib.sha256(json.dumps(scope).encode()).hexdigest()
        with self._locked() as (root, data):
            now = self.now().timestamp()
            data["cache"] = {
                key: entry
                for key, entry in data["cache"].items()
                if 0 <= now - entry["created"] < self.config.cache_ttl_seconds
            }
            cached = data["cache"].get(key)
            if cached:
                return cached["text"]
            if data["used"] >= self.config.daily_call_cap:
                raise DailyCapReached()
            data["used"] += 1
            # Reserve before generation: failures, crashes and restarts cannot evade the cap.
            self._save(root, data)
            result = generate()
            data["cache"][key] = {"created": self.now().timestamp(), "text": result}
            self._save(root, data)
            return result
