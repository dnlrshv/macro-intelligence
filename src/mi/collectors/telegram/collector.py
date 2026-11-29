"""Telethon-based collector for public Telegram channels (``collect.telegram``).

Implements Q1c-telethon:
* Uses a dedicated secondary Telegram user account/session stored under ``<data_root>/secrets``
  (mode ``0600``) with no-symlink safeguards and an exclusive ``fcntl.flock`` lock while active.
* Resolves channel handles from existing ``sources`` rows (``config.channel`` and/or
  ``https://t.me/s/<channel>`` / ``https://t.me/<channel>`` URLs), keeping ``t.me/s/`` fallback.
* Maintains a persistent per-channel cursor (``telegram_channel_state.last_message_id``).
* Caps initial backfill at 365 days by default (configurable via ``backfill_days``,
  ``config.backfill_days``, or ``MI_TELEGRAM_BACKFILL_DAYS``).
* Sleeps a 2–5 second jitter between pages.
* Honors persistent DB ``FloodWait`` deadlines (``telegram_channel_state.flood_wait_until``) and
  never retries before the Telegram-provided deadline.
* Sets explicit stop states (``auth_error`` / ``banned``) and emits alerts on auth or ban errors;
  never retry-loops them.
* Stores publication date, ``edit_date`` (``edited_at``), forward origin (``forward_origin_at`` +
  ``meta['forward_origin']``), and ``views`` (``meta['views']``) into ``documents`` using Q1a's
  document/chunk/time/revision contract and ``story_cluster_id``.
"""

from __future__ import annotations

import html
import logging
import os
import random
import re
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

import httpx
import psycopg
from sqlalchemy import Engine, select
from sqlalchemy.exc import StatementError
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.coverage import (
    STATUS_ERROR,
    STATUS_OK,
    STATUS_PARTIAL,
    VisitOutcome,
    record_visit,
)
from mi.collectors.parse import clean_line as _parse_clean_line
from mi.collectors.parse import clean_text as _parse_clean_text
from mi.collectors.sources import SourceConfigError, SourceRef
from mi.collectors.telegram.client import (
    AUTH_STOP_STATUS,
    BAN_STOP_STATUS,
    FLOOD_WAIT_STATUS,
    SyncTelethonRunner,
    TelegramAuthStopError,
    TelethonClientFactory,
    classify_stop_error,
    default_telethon_client_factory,
    flood_wait_seconds,
)
from mi.collectors.telegram.session import (
    TelegramSessionError,
    TelegramSessionInfo,
    TelegramSessionLockError,
    has_stored_telegram_session,
    load_telegram_session,
    redact_telegram_secrets,
    session_lock,
)
from mi.collectors.telegram.storage import store_telegram_post
from mi.collectors.telegram.tme_preview import parse_preview_messages
from mi.core.doc_time import (
    parse_timestamp_with_provenance,
    resolve_publisher_timezone,
)
from mi.core.guard import DataRootError
from mi.core.ids import sha256_text
from mi.core.settings import Settings
from mi.db.engine import session_factory
from mi.db.events import record_event
from mi.db.models import (
    Document,
    Job,
    JobState,
    Source,
    TelegramChannelState,
)
from mi.db.queue import LeaseLost
from mi.ops.window import WindowExpired, allowed, collector

log = logging.getLogger(__name__)

TELEGRAM_SOURCE_TYPE = "telegram"
TELEGRAM_ACCESS_MODES = frozenset({"telegram_mtproto", "public_http"})
# ``config.collector_kind`` of sources collected only by the manual full-history preview walk
# (``mi collect telegram-history``). Not a scheduler kind, so no daily job is ever enqueued.
HISTORY_COLLECTOR_KIND = "telegram_history"
DEFAULT_BACKFILL_DAYS = 365
MAX_BACKFILL_DAYS = 365
DEFAULT_PAGE_SIZE = 100
MAX_PAGE_SIZE = 100
DEFAULT_EDIT_LOOKBACK = 100
JITTER_MIN_SECONDS = 2.0
JITTER_MAX_SECONDS = 5.0
TITLE_MAX_CHARS = 200
MAX_ERROR_CHARS = 400
_PUBLISHED_AT_MIN = datetime(1900, 1, 1, tzinfo=UTC)
_CHANNEL_RE = re.compile(r"^[A-Za-z0-9_]{3,64}$")

ALERT_EVENT_KIND = "collector.telegram.alert"
FLOOD_WAIT_EVENT_KIND = "collector.telegram.flood_wait"
VISITED_EVENT_KIND = "collect.telegram.visited"


def _sanitize_text(value: str) -> str:
    """Normalize UTF-8/NFC and strip NUL, control, and zero-width characters."""
    utf8_clean = value.encode("utf-8", "replace").decode("utf-8")
    return _parse_clean_text(utf8_clean)


def _sanitize_line(value: str | None) -> str | None:
    """Single-line variant of :func:`_sanitize_text`."""
    if not value:
        return None
    utf8_clean = value.encode("utf-8", "replace").decode("utf-8")
    return _parse_clean_line(utf8_clean)


def _driver_diagnostics(orig: BaseException) -> list[str]:
    """Class, SQLSTATE, and schema object names of a DB driver error; never its message."""
    parts = [f"{type(orig).__module__}.{type(orig).__name__}"]
    if sqlstate := (getattr(orig, "sqlstate", None) or getattr(orig, "pgcode", None)):
        parts.append(f"SQLSTATE {sqlstate}")
    diag = getattr(orig, "diag", None)
    for kind in ("table", "column", "constraint"):
        if value := getattr(diag, f"{kind}_name", None):
            parts.append(f"{kind} {value}")
    return parts


def telegram_error_detail(exc: BaseException) -> str:
    """Format ``exc`` without leaking SQL queries, bound parameters, or untrusted post text."""
    name = type(exc).__name__
    if isinstance(exc, StatementError):
        return f"{name} ({', '.join(_driver_diagnostics(exc.orig))})" if exc.orig else name
    if isinstance(exc, psycopg.Error):
        return f"{name} ({', '.join(_driver_diagnostics(exc))})"
    if isinstance(exc, DataRootError):
        return f"{name}: {exc}"
    if isinstance(exc, OSError) and exc.errno is not None:
        return f"{name}: [Errno {exc.errno}] {os.strerror(exc.errno)}"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"{name}: HTTP {exc.response.status_code}"
    if isinstance(exc, httpx.HTTPError):
        return name
    if any(
        cls.__name__
        in {
            "RPCError",
            "SecurityError",
            "TelegramAuthStopError",
            "TelegramBanStopError",
            "TelegramFloodWaitError",
        }
        for cls in type(exc).__mro__
    ):
        return f"{name}: {exc}"
    return name


def _clamp_cursor_below_failed_store(
    *,
    candidate_last_id: int | None,
    previous_last_id: int | None,
    processed_ids: list[int],
    min_failed_store_id: int | None,
) -> int | None:
    """Keep ``last_message_id`` below any failed ``_store_post`` ID so the next run retries it."""
    if min_failed_store_id is None:
        return candidate_last_id
    prev = int(previous_last_id) if previous_last_id is not None else None
    if prev is not None and min_failed_store_id <= prev:
        return prev
    below = [pid for pid in processed_ids if pid < min_failed_store_id]
    if prev is not None:
        below.append(prev)
    return max(below) if below else prev


def _post_needs_store(
    post: NormalizedTelegramPost,
    existing_sigs: Mapping[int, tuple[str, str | None]],
) -> bool:
    """True when ``post`` is new or its text/edit_date changed relative to ``existing_sigs``."""
    sig = existing_sigs.get(post.post_id)
    if sig is None:
        return True
    existing_text_sha, existing_edit_date = sig
    if sha256_text(post.clean_text) != existing_text_sha:
        return True
    incoming_edit = (
        post.edited_at.astimezone(UTC).isoformat() if post.edited_at is not None else None
    )
    return incoming_edit is not None and incoming_edit != existing_edit_date


@dataclass(frozen=True)
class TelegramAlert:
    """Alert emitted when a Telegram channel or session hits an auth or ban stop state."""

    source_id: uuid.UUID
    slug: str
    channel: str
    stop_state: str  # 'auth_error' | 'banned'
    reason: str
    account_wide: bool
    occurred_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "alert": True,
            "severity": "critical",
            "source_id": str(self.source_id),
            "slug": self.slug,
            "channel": self.channel,
            "stop_state": self.stop_state,
            "reason": self.reason,
            "account_wide": self.account_wide,
            "occurred_at": self.occurred_at.astimezone(UTC).isoformat(),
        }


AlertHook = Callable[[TelegramAlert], None]


@dataclass
class TelegramVisitStats:
    pages_fetched: int = 0
    not_modified: int = 0
    documents_seen: int = 0
    documents_new: int = 0
    documents_updated: int = 0
    documents_unchanged: int = 0
    documents_duplicate: int = 0
    skipped_empty: int = 0
    skipped_cutoff: int = 0
    page_jitter_seconds: list[float] = field(default_factory=list)
    last_message_id: int | None = None
    errors: list[str] = field(default_factory=list)
    secrets: tuple[str, ...] = field(default=(), repr=False)

    def error(self, message: str) -> None:
        cleaned = redact_telegram_secrets(message, self.secrets)
        log.warning("%s", cleaned)
        self.errors.append(cleaned[:MAX_ERROR_CHARS])


@dataclass(frozen=True)
class TelegramCollectResult:
    slug: str
    channel: str
    status: str  # 'ok' | 'partial' | 'flood_wait' | 'auth_error' | 'banned' | 'error'
    started_at: datetime
    finished_at: datetime
    stats: TelegramVisitStats
    error: str | None = None
    flood_wait_until: datetime | None = None
    stopped: bool = False
    alert: TelegramAlert | None = None

    def summary(self) -> dict[str, Any]:
        s = self.stats
        out: dict[str, Any] = {
            "slug": self.slug,
            "channel": self.channel,
            "status": self.status,
            "pages_fetched": s.pages_fetched,
            "not_modified": s.not_modified,
            "documents_seen": s.documents_seen,
            "documents_new": s.documents_new,
            "documents_updated": s.documents_updated,
            "documents_unchanged": s.documents_unchanged,
            "documents_duplicate": s.documents_duplicate,
            "skipped_empty": s.skipped_empty,
            "skipped_cutoff": s.skipped_cutoff,
            "last_message_id": s.last_message_id,
            "page_jitter_count": len(s.page_jitter_seconds),
            "errors": len(s.errors),
            "error": self.error,
            "stopped": self.stopped,
        }
        if self.flood_wait_until is not None:
            out["flood_wait_until"] = self.flood_wait_until.astimezone(UTC).isoformat()
        if self.alert is not None:
            out["alert"] = self.alert.to_dict()
        return out


@dataclass(frozen=True)
class TelegramConfig:
    channel: str
    access_mode: str = "telegram_mtproto"
    backfill_days: int = DEFAULT_BACKFILL_DAYS
    page_size: int = DEFAULT_PAGE_SIZE
    edit_lookback: int = DEFAULT_EDIT_LOOKBACK
    language: str | None = None
    authors: tuple[str, ...] = ()
    tme_s_fallback: bool = False


_RESERVED_TME_PATHS = frozenset(
    {
        "s",
        "joinchat",
        "addstickers",
        "addlist",
        "iv",
        "proxy",
        "socks",
        "share",
        "login",
        "confirmphone",
    }
)


def _parse_channel_from_url(url: str) -> str | None:
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host not in {"t.me", "telegram.me"}:
        return None
    path = parts.path.strip("/")
    if path.startswith("s/"):
        path = path[2:].strip("/")
    if not path or "/" in path or path.lower() in _RESERVED_TME_PATHS:
        return None
    if not _CHANNEL_RE.fullmatch(path):
        return None
    return path.lower()


def resolve_telegram_channel(
    source_or_url: Source | SourceRef | str | None,
    config: Mapping[str, Any] | None = None,
) -> str:
    """Resolve the Telegram channel handle from ``config['channel']`` and/or ``t.me`` ``url``."""
    if isinstance(source_or_url, Source | SourceRef):
        url = source_or_url.url
        cfg: Mapping[str, Any] = config if config is not None else (source_or_url.config or {})
    else:
        url = source_or_url
        cfg = config or {}
    raw_cfg_channel = cfg.get("channel")
    cfg_handle: str | None = None
    if raw_cfg_channel is not None:
        if not isinstance(raw_cfg_channel, str) or not raw_cfg_channel.strip():
            raise SourceConfigError("config.channel must be a non-empty string")
        cleaned = raw_cfg_channel.strip()
        if "://" in cleaned or cleaned.lower().startswith(("t.me/", "telegram.me/")):
            candidate_url = cleaned if "://" in cleaned else f"https://{cleaned}"
            cfg_handle = _parse_channel_from_url(candidate_url)
        else:
            cleaned = cleaned.removeprefix("@").strip()
            if _CHANNEL_RE.fullmatch(cleaned) and cleaned.lower() not in _RESERVED_TME_PATHS:
                cfg_handle = cleaned.lower()
        if not cfg_handle:
            raise SourceConfigError(f"invalid Telegram channel handle {raw_cfg_channel!r}")

    url_handle: str | None = None
    if url and url.strip():
        url_handle = _parse_channel_from_url(url)
        if url_handle is None and cfg_handle is None:
            raise SourceConfigError(
                f"source url {url!r} is not a https://t.me/s/<channel> or https://t.me/<channel> URL"
            )

    if cfg_handle and url_handle and cfg_handle.lower() != url_handle.lower():
        raise SourceConfigError(
            f"config.channel {cfg_handle!r} conflicts with url channel {url_handle!r}"
        )
    resolved = cfg_handle or url_handle
    if not resolved:
        raise SourceConfigError(
            "telegram source requires config.channel or a https://t.me/s/<channel> URL"
        )
    return resolved.lower()


def resolve_backfill_days(
    override: int | Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> int:
    """Resolve initial backfill window in days, capped at 365 days."""
    if isinstance(override, Mapping):
        config = override
        raw: Any = None
    else:
        raw = override
    if raw is None and config is not None:
        raw = config.get("backfill_days")
    if raw is None:
        env = os.environ if environ is None else environ
        env_val = env.get("MI_TELEGRAM_BACKFILL_DAYS", "").strip()
        if env_val:
            raw = env_val
    if raw is None:
        return DEFAULT_BACKFILL_DAYS
    if isinstance(raw, bool):
        raise SourceConfigError("backfill_days must be an integer between 1 and 365")
    try:
        days = int(raw)
    except (TypeError, ValueError) as exc:
        raise SourceConfigError(f"invalid backfill_days {raw!r}: must be an integer") from exc
    if days < 1:
        raise SourceConfigError("backfill_days must be between 1 and 365")
    return min(days, MAX_BACKFILL_DAYS)


def parse_telegram_config(
    source: SourceRef,
    *,
    backfill_days_override: int | None = None,
    page_size_override: int | None = None,
    edit_lookback_override: int | None = None,
) -> TelegramConfig:
    cfg = source.config or {}
    access_mode = str(cfg.get("access_mode") or "telegram_mtproto")
    if access_mode not in TELEGRAM_ACCESS_MODES:
        raise SourceConfigError(
            f"access_mode {access_mode!r} is not supported for telegram sources"
        )
    channel = resolve_telegram_channel(source.url, cfg)
    backfill_days = resolve_backfill_days(backfill_days_override, cfg)
    raw_page_size = page_size_override if page_size_override is not None else cfg.get("page_size")
    if raw_page_size is None:
        page_size = DEFAULT_PAGE_SIZE
    else:
        if isinstance(raw_page_size, bool):
            raise SourceConfigError(f"page_size must be an integer between 1 and {MAX_PAGE_SIZE}")
        try:
            page_size = int(raw_page_size)
        except (TypeError, ValueError) as exc:
            raise SourceConfigError(
                f"page_size must be an integer between 1 and {MAX_PAGE_SIZE}"
            ) from exc
        if page_size < 1 or page_size > MAX_PAGE_SIZE:
            raise SourceConfigError(f"page_size must be between 1 and {MAX_PAGE_SIZE}")
    raw_lookback = (
        edit_lookback_override if edit_lookback_override is not None else cfg.get("edit_lookback")
    )
    if raw_lookback is None:
        edit_lookback = DEFAULT_EDIT_LOOKBACK
    else:
        if isinstance(raw_lookback, bool):
            raise SourceConfigError("edit_lookback must be a non-negative integer")
        try:
            edit_lookback = int(raw_lookback)
        except (TypeError, ValueError) as exc:
            raise SourceConfigError("edit_lookback must be a non-negative integer") from exc
        if edit_lookback < 0:
            raise SourceConfigError("edit_lookback must be >= 0")
    authors_raw = cfg.get("authors") or []
    authors = (
        tuple(cleaned for a in authors_raw if a and (cleaned := _sanitize_line(str(a))))
        if isinstance(authors_raw, list | tuple)
        else ()
    )
    language = _sanitize_line(str(cfg["language"])) if cfg.get("language") else None
    tme_s_fallback = bool(cfg.get("tme_s_fallback", False) or access_mode == "public_http")
    return TelegramConfig(
        channel=channel,
        access_mode=access_mode,
        backfill_days=backfill_days,
        page_size=page_size,
        edit_lookback=edit_lookback,
        language=language,
        authors=authors,
        tme_s_fallback=tme_s_fallback,
    )


def telegram_collectable(row: Source) -> bool:
    """True when ``row`` is an enabled Telegram source with a valid channel and access mode."""
    if not row.enabled or row.source_type != TELEGRAM_SOURCE_TYPE:
        return False
    cfg = row.config or {}
    if cfg.get("collector_kind") == HISTORY_COLLECTOR_KIND:
        return False  # manual history walk only; ``--source`` still names it explicitly
    mode = str(cfg.get("access_mode") or "telegram_mtproto")
    if mode not in TELEGRAM_ACCESS_MODES:
        return False
    try:
        resolve_telegram_channel(row.url, cfg)
    except SourceConfigError:
        return False
    return True


def load_telegram_sources(session: Session, slugs: list[str] | None = None) -> list[Source]:
    """Enabled, collectable Telegram sources (all in slug order), or the named ones."""
    query = select(Source).order_by(Source.slug)
    if slugs:
        query = query.where(Source.slug.in_(slugs))
        rows = list(session.scalars(query))
        missing = sorted(set(slugs) - {r.slug for r in rows})
        if missing:
            raise SourceConfigError(f"unknown source(s): {', '.join(missing)}")
        non_tg = sorted(r.slug for r in rows if r.source_type != TELEGRAM_SOURCE_TYPE)
        if non_tg:
            raise SourceConfigError(f"source(s) are not telegram sources: {', '.join(non_tg)}")
        return rows
    return [
        r for r in session.scalars(query.where(Source.enabled.is_(True))) if telegram_collectable(r)
    ]


# --- Normalizing Telethon messages & t.me/s/ fallback HTML -----------------------------------


@dataclass(frozen=True)
class NormalizedTelegramPost:
    post_id: int
    published_at: datetime
    published_at_tz: str | None
    published_at_date_only: bool
    title: str
    clean_text: str
    body_html: str
    url: str
    views: int | None = None
    edited_at: datetime | None = None
    forward_origin_at: datetime | None = None
    forward_origin: dict[str, Any] | None = None


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_positive_msg_id(msg: Any) -> int | None:
    raw_id = _get_field(msg, "id")
    if raw_id is None or isinstance(raw_id, bool):
        return None
    try:
        val = int(raw_id)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def _extract_peer_id(peer: Any) -> int | str | None:
    if peer is None or isinstance(peer, bool):
        return None
    if isinstance(peer, int | str):
        return peer
    for attr in ("channel_id", "user_id", "chat_id", "id"):
        val = _get_field(peer, attr)
        if isinstance(val, int | str) and not isinstance(val, bool):
            return val
    return None


def _parse_ts(value: Any, default_tz: str | None) -> datetime | None:
    if value is None or isinstance(value, bool):
        return None
    parsed = parse_timestamp_with_provenance(value, default_tz=default_tz)
    if parsed is None or parsed.value < _PUBLISHED_AT_MIN:
        return None
    return parsed.value


def _extract_forward_info(
    msg: Any, default_tz: str | None
) -> tuple[datetime | None, dict[str, Any] | None]:
    """Extract ``(forward_origin_at, forward_origin_dict)`` from a Telethon message or dict."""
    fwd = (
        _get_field(msg, "fwd_from")
        or _get_field(msg, "forward")
        or _get_field(msg, "forward_origin")
        or _get_field(msg, "forward_from")
    )
    top_fwd_date = (
        _get_field(msg, "forward_origin_at")
        or _get_field(msg, "forward_date")
        or _get_field(msg, "forwarded_at")
    )
    if fwd is None and top_fwd_date is None:
        return None, None

    origin_at: datetime | None = _parse_ts(top_fwd_date, default_tz)
    info: dict[str, Any] = {}

    if fwd is not None:
        for date_key in ("date", "forward_origin_at", "forward_date", "published_at"):
            cand = _parse_ts(_get_field(fwd, date_key), default_tz)
            if cand is not None:
                origin_at = cand
                break
        from_id = _extract_peer_id(_get_field(fwd, "from_id"))
        if from_id is None:
            from_id = _extract_peer_id(_get_field(fwd, "chat_id")) or _extract_peer_id(
                _get_field(fwd, "channel_id")
            )
        if isinstance(from_id, str):
            from_id = _sanitize_line(from_id)
        if from_id is not None:
            info["from_id"] = from_id
        from_name = _get_field(fwd, "from_name") or _get_field(fwd, "sender_name")
        if isinstance(from_name, str) and (clean_from := _sanitize_line(from_name)):
            info["from_name"] = clean_from
        channel_post = _get_field(fwd, "channel_post")
        if isinstance(channel_post, int) and not isinstance(channel_post, bool):
            info["channel_post"] = channel_post
        post_author = _get_field(fwd, "post_author")
        if isinstance(post_author, str) and (clean_author := _sanitize_line(post_author)):
            info["post_author"] = clean_author

    if origin_at is not None:
        info["date"] = origin_at.astimezone(UTC).isoformat()

    return origin_at, (info if info else None)


def normalize_telethon_message(
    msg: Any,
    *,
    channel: str,
    default_tz: str | None = None,
) -> NormalizedTelegramPost | None:
    """Convert a Telethon ``Message`` (or dict) into a :class:`NormalizedTelegramPost`.

    Returns ``None`` when the message has no text (e.g. service message or media-only post).
    """
    raw_id = _get_field(msg, "id")
    if raw_id is None or isinstance(raw_id, bool):
        raise ValueError("Telegram message is missing an integer id")
    post_id = int(raw_id)
    if post_id <= 0:
        raise ValueError(f"Telegram message id must be positive, got {post_id}")

    raw_text = _get_field(msg, "message")
    if raw_text is None:
        raw_text = _get_field(msg, "text")
    text_str = _sanitize_text(str(raw_text or ""))
    if not text_str:
        return None

    lines = [line for line in text_str.splitlines() if line]
    if not lines:
        return None

    raw_date = _get_field(msg, "date")
    parsed_pub = parse_timestamp_with_provenance(raw_date, default_tz=default_tz)
    if parsed_pub is None:
        raise ValueError(f"Telegram message {post_id} has invalid date: {raw_date!r}")

    raw_edit = _get_field(msg, "edit_date") or _get_field(msg, "edited_at")
    edited_at = _parse_ts(raw_edit, default_tz)

    forward_origin_at, forward_origin = _extract_forward_info(msg, default_tz)

    raw_views = _get_field(msg, "views")
    views = (
        int(raw_views)
        if isinstance(raw_views, int | float) and not isinstance(raw_views, bool) and raw_views >= 0
        else None
    )

    clean = "\n".join(lines)
    title = lines[0][:TITLE_MAX_CHARS]
    body_html = "\n".join(f"<p>{html.escape(line)}</p>" for line in lines)
    return NormalizedTelegramPost(
        post_id=post_id,
        published_at=parsed_pub.value,
        published_at_tz=parsed_pub.tz_provenance,
        published_at_date_only=parsed_pub.date_only,
        title=title,
        clean_text=clean,
        body_html=body_html,
        url=f"https://t.me/{channel}/{post_id}",
        views=views,
        edited_at=edited_at,
        forward_origin_at=forward_origin_at,
        forward_origin=forward_origin,
    )


def render_telegram_html(post: NormalizedTelegramPost, language: str | None) -> bytes:
    """Deterministic HTML capture for ``BlobStore``, matching ``mi.importers.custom.render_html``."""
    lang = f' lang="{html.escape(language)}"' if language else ""
    return (
        f'<!DOCTYPE html>\n<html{lang}>\n<head>\n<meta charset="utf-8">\n'
        f"<title>{html.escape(post.title)}</title>\n</head>\n<body>\n<article>\n"
        f"{post.body_html}\n</article>\n</body>\n</html>\n"
    ).encode()


def parse_tme_s_html(html_text: str, channel: str) -> list[dict[str, Any]]:
    """Parse ``https://t.me/s/<channel>`` web preview HTML into Telethon-shaped message records.

    Reads the page with the shared preview parser (:mod:`mi.collectors.telegram.tme_preview`),
    so this fallback sees the same text as the public-preview collector: reply quotes are
    not part of a post's text. Posts without text or without a timestamp are left out.
    """
    records: list[dict[str, Any]] = []
    for message in parse_preview_messages(html_text, channel):
        if not message.text or not message.datetime_raw:
            continue
        record: dict[str, Any] = {
            "id": message.post_id,
            "date": message.datetime_raw,
            "text": message.text,
        }
        if message.views is not None:
            record["views"] = message.views
        if message.forward and message.forward.get("from_name"):
            record["fwd_from"] = {"from_name": message.forward["from_name"]}
        records.append(record)
    return sorted(records, key=lambda m: int(m["id"]), reverse=True)


# --- Collector -------------------------------------------------------------------------------


def default_page_jitter(rng: random.Random | None = None) -> float:
    """Return a uniform random jitter in ``[2.0, 5.0]`` seconds between Telethon pages."""
    generator = rng or random
    return float(generator.uniform(JITTER_MIN_SECONDS, JITTER_MAX_SECONDS))


class TelegramCollector:
    """Collect public Telegram channel posts for one ``sources`` row via Telethon."""

    def __init__(
        self,
        engine: Engine,
        source: SourceRef,
        blobs: BlobStore,
        *,
        client: Any | None = None,
        client_factory: TelethonClientFactory | None = None,
        fallback_http_get: Callable[[str], str] | None = None,
        now: Callable[[], datetime] | None = None,
        sleep: Callable[[float], None] | None = None,
        jitter: Callable[[], float] | None = None,
        progress: Callable[[], None] | None = None,
        alert_hook: AlertHook | None = None,
        backfill_days: int | None = None,
        page_size: int | None = None,
    ) -> None:
        self.engine = engine
        self.source = source
        self.blobs = blobs
        self._client = client
        self._client_factory = client_factory or default_telethon_client_factory
        self._fallback_http_get = fallback_http_get
        self._now = now or (lambda: datetime.now(UTC))
        self._sleep = sleep or time.sleep
        self._jitter = jitter or default_page_jitter
        self._progress = progress or (lambda: None)
        self._alert_hook = alert_hook
        self._backfill_days_override = backfill_days
        self._page_size_override = page_size
        self._sessions = session_factory(engine)
        self._stats = TelegramVisitStats()
        self._cfg: TelegramConfig | None = None

    @collector("telegram")
    def run(self) -> TelegramCollectResult:
        """Collect new/updated posts for ``self.source``, maintaining state and coverage."""
        started = self._now()
        channel = ""
        error: str | None = None
        status = STATUS_OK
        flood_wait_until: datetime | None = None
        stopped = False
        alert_emitted: TelegramAlert | None = None

        try:
            self._cfg = parse_telegram_config(
                self.source,
                backfill_days_override=self._backfill_days_override,
                page_size_override=self._page_size_override,
            )
            channel = self._cfg.channel
            state = self._load_or_init_state(channel)

            # Registry-imported t.me/s sources use the HTTP preview until a secondary
            # session is enrolled. Once enrolled, use MTProto for full history.
            use_telethon = (
                self._cfg.access_mode == "telegram_mtproto"
                or has_stored_telegram_session(self.blobs.data_root)
            )
            if not use_telethon:
                self._collect_via_tme_s_fallback(state, started)
                return self._finish(
                    channel=channel,
                    status=status,
                    started=started,
                    error=None,
                    flood_wait_until=None,
                    stopped=False,
                    alert=None,
                    record_cov=True,
                )

            # 1. Honor persistent stop states (never retry-loop auth_error or banned).
            stop_check = self._check_persisted_stop_state(state)
            if stop_check is not None:
                status, reason = stop_check
                if self._cfg.tme_s_fallback:
                    self._collect_via_tme_s_fallback(state, started)
                    return self._finish(
                        channel=channel,
                        status=STATUS_OK,
                        started=started,
                        error=None,
                        flood_wait_until=state.flood_wait_until,
                        stopped=False,
                        alert=None,
                        record_cov=True,
                    )
                stopped = True
                error = f"{status}: {reason}"
                return self._finish(
                    channel=channel,
                    status=status,
                    started=started,
                    error=error,
                    flood_wait_until=None,
                    stopped=True,
                    alert=None,
                    record_cov=False,
                )

            # 2. Honor persistent DB FloodWait deadlines (never retry before the deadline).
            active_deadline = self._check_persisted_flood_wait(state, started)
            if active_deadline is not None:
                if self._cfg.tme_s_fallback:
                    self._collect_via_tme_s_fallback(state, started)
                    return self._finish(
                        channel=channel,
                        status=STATUS_OK,
                        started=started,
                        error=None,
                        flood_wait_until=active_deadline,
                        stopped=False,
                        alert=None,
                        record_cov=True,
                    )
                status = FLOOD_WAIT_STATUS
                flood_wait_until = active_deadline
                error = f"flood_wait: deadline {active_deadline.astimezone(UTC).isoformat()} not reached"
                return self._finish(
                    channel=channel,
                    status=status,
                    started=started,
                    error=error,
                    flood_wait_until=active_deadline,
                    stopped=False,
                    alert=None,
                    record_cov=False,
                )

            self._collect_via_telethon(state, started)

        except LeaseLost:
            raise
        except SourceConfigError as exc:
            status = STATUS_ERROR
            error = self._redact(f"config: {exc}")
        except TelegramSessionLockError as exc:
            status = STATUS_ERROR
            error = self._redact(f"lock: {exc}")
        except TelegramSessionError as exc:
            status = STATUS_ERROR
            error = self._redact(f"session: {exc}")
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt | SystemExit | WindowExpired):
                raise
            wait_secs = flood_wait_seconds(exc)
            stop_info = classify_stop_error(exc)
            if wait_secs is not None:
                now_moment = self._now()
                flood_wait_until = now_moment + timedelta(seconds=wait_secs)
                status = FLOOD_WAIT_STATUS
                reason = self._redact(
                    f"FloodWait {wait_secs}s until {flood_wait_until.astimezone(UTC).isoformat()}"
                )
                error = f"flood_wait: {reason}"
                self._persist_flood_wait(channel, flood_wait_until, reason, wait_secs)
                if self._cfg is not None and self._cfg.tme_s_fallback:
                    try:
                        state = self._load_or_init_state(channel)
                        self._collect_via_tme_s_fallback(state, started)
                        status = STATUS_OK
                        error = None
                    except Exception as fallback_exc:
                        status = STATUS_ERROR
                        error = self._redact(telegram_error_detail(fallback_exc))[:MAX_ERROR_CHARS]
            elif stop_info is not None:
                stop_status, account_wide = stop_info
                now_moment = self._now()
                status = stop_status
                stopped = True
                reason = self._redact(telegram_error_detail(exc))[:MAX_ERROR_CHARS]
                error = f"{stop_status}: {reason}"
                alert_emitted = self._persist_stop_and_alert(
                    channel=channel,
                    stop_status=stop_status,
                    reason=reason,
                    account_wide=account_wide,
                    occurred_at=now_moment,
                )
                if self._cfg is not None and self._cfg.tme_s_fallback:
                    try:
                        state = self._load_or_init_state(channel)
                        self._collect_via_tme_s_fallback(state, started)
                        status = STATUS_OK
                        error = None
                        stopped = False
                    except Exception as fallback_exc:
                        status = STATUS_ERROR
                        error = self._redact(telegram_error_detail(fallback_exc))[:MAX_ERROR_CHARS]
            else:
                status = STATUS_ERROR
                error = self._redact(telegram_error_detail(exc))[:MAX_ERROR_CHARS]
                self._persist_error(channel, error)

        return self._finish(
            channel=channel,
            status=status,
            started=started,
            error=error,
            flood_wait_until=flood_wait_until,
            stopped=stopped,
            alert=alert_emitted,
            record_cov=True,
        )

    def _redact(self, message: str) -> str:
        return redact_telegram_secrets(message, self._stats.secrets)

    def _finish(
        self,
        *,
        channel: str,
        status: str,
        started: datetime,
        error: str | None,
        flood_wait_until: datetime | None,
        stopped: bool,
        alert: TelegramAlert | None,
        record_cov: bool,
    ) -> TelegramCollectResult:
        finished = self._now()
        stats = self._stats
        if error is None and stats.errors:
            status = (
                STATUS_ERROR
                if stats.documents_seen == 0 and stats.not_modified == 0
                else STATUS_PARTIAL
            )
            error = "; ".join(stats.errors[:5])
        cov_status = (
            STATUS_OK
            if status == STATUS_OK
            else (
                STATUS_PARTIAL
                if status == STATUS_PARTIAL
                or (status == FLOOD_WAIT_STATUS and stats.documents_new > 0)
                else STATUS_ERROR
            )
        )
        if record_cov:
            with self._sessions() as session:
                exists = session.get(Source, self.source.id) is not None
            if exists:
                record_visit(
                    self.engine,
                    self.source.id,
                    VisitOutcome(
                        status=cov_status,
                        started_at=started,
                        finished_at=finished,
                        pages_fetched=stats.pages_fetched,
                        not_modified=stats.not_modified,
                        documents_seen=stats.documents_seen,
                        documents_new=stats.documents_new,
                        error=error,
                    ),
                )
        return TelegramCollectResult(
            slug=self.source.slug,
            channel=channel,
            status=status,
            started_at=started,
            finished_at=finished,
            stats=stats,
            error=error,
            flood_wait_until=flood_wait_until,
            stopped=stopped,
            alert=alert,
        )

    # -- DB state management --------------------------------------------------------------

    def _load_or_init_state(self, channel: str) -> TelegramChannelState:
        with self._sessions() as session, session.begin():
            state = session.get(TelegramChannelState, self.source.id)
            if state is None:
                state = TelegramChannelState(
                    source_id=self.source.id,
                    channel=channel,
                    last_message_id=None,
                    backfill_floor_id=None,
                    backfill_completed_at=None,
                    flood_wait_until=None,
                    status="ok",
                    stop_reason=None,
                    stopped_at=None,
                )
                session.add(state)
                session.flush()
            elif state.channel != channel:
                state.channel = channel
                session.flush()
            session.expunge(state)
            return state

    def _check_persisted_stop_state(self, state: TelegramChannelState) -> tuple[str, str] | None:
        if state.status in (AUTH_STOP_STATUS, BAN_STOP_STATUS):
            return state.status, state.stop_reason or f"channel is stopped ({state.status})"
        # Check if another channel hit an account-wide auth/ban stop state on the shared session.
        with self._sessions() as session:
            acct_stopped = session.scalars(
                select(TelegramChannelState).where(
                    TelegramChannelState.status.in_((AUTH_STOP_STATUS, BAN_STOP_STATUS)),
                    TelegramChannelState.stop_reason.like("[account]%"),
                )
            ).first()
            if acct_stopped is not None:
                return (
                    acct_stopped.status,
                    acct_stopped.stop_reason or f"session is stopped ({acct_stopped.status})",
                )
        return None

    def _check_persisted_flood_wait(
        self, state: TelegramChannelState, now: datetime
    ) -> datetime | None:
        deadlines: list[datetime] = []
        if state.flood_wait_until is not None and state.flood_wait_until > now:
            deadlines.append(state.flood_wait_until)
        with self._sessions() as session:
            max_global = session.scalar(
                select(TelegramChannelState.flood_wait_until)
                .where(
                    TelegramChannelState.flood_wait_until.is_not(None),
                    TelegramChannelState.flood_wait_until > now,
                )
                .order_by(TelegramChannelState.flood_wait_until.desc())
                .limit(1)
            )
            if max_global is not None and max_global > now:
                deadlines.append(max_global)
        return max(deadlines) if deadlines else None

    def _persist_flood_wait(
        self,
        channel: str,
        deadline: datetime,
        reason: str,
        wait_seconds: int,
    ) -> None:
        if not channel:
            return
        with self._sessions() as session, session.begin():
            state = session.get(TelegramChannelState, self.source.id)
            if state is not None:
                if state.flood_wait_until is None or deadline > state.flood_wait_until:
                    state.flood_wait_until = deadline
                state.status = FLOOD_WAIT_STATUS
                state.stop_reason = reason
                state.updated_at = self._now()
            record_event(
                session,
                FLOOD_WAIT_EVENT_KIND,
                entity_type="source",
                entity_id=self.source.id,
                actor="collector.telegram",
                payload={
                    "slug": self.source.slug,
                    "channel": channel,
                    "wait_seconds": wait_seconds,
                    "flood_wait_until": deadline.astimezone(UTC).isoformat(),
                    "reason": reason,
                },
            )

    def _persist_stop_and_alert(
        self,
        *,
        channel: str,
        stop_status: str,
        reason: str,
        account_wide: bool,
        occurred_at: datetime,
    ) -> TelegramAlert:
        tagged_reason = f"[account] {reason}" if account_wide else reason
        alert = TelegramAlert(
            source_id=self.source.id,
            slug=self.source.slug,
            channel=channel,
            stop_state=stop_status,
            reason=reason,
            account_wide=account_wide,
            occurred_at=occurred_at,
        )
        log.critical(
            "TELEGRAM ALERT [%s] source=%s channel=%s: %s",
            stop_status,
            self.source.slug,
            channel,
            reason,
        )
        with self._sessions() as session, session.begin():
            state = session.get(TelegramChannelState, self.source.id)
            if state is not None:
                state.status = stop_status
                state.stop_reason = tagged_reason
                state.stopped_at = occurred_at
                state.flood_wait_until = None
                state.updated_at = occurred_at
            if account_wide:
                for other in session.scalars(
                    select(TelegramChannelState).where(
                        TelegramChannelState.source_id != self.source.id,
                        TelegramChannelState.status.not_in((AUTH_STOP_STATUS, BAN_STOP_STATUS)),
                    )
                ):
                    other.status = stop_status
                    other.stop_reason = tagged_reason
                    other.stopped_at = occurred_at
                    other.updated_at = occurred_at
            record_event(
                session,
                ALERT_EVENT_KIND,
                entity_type="source",
                entity_id=self.source.id,
                actor="collector.telegram",
                payload=alert.to_dict(),
            )
        if self._alert_hook is not None:
            self._alert_hook(alert)
        return alert

    def _persist_error(self, channel: str, error: str) -> None:
        if not channel:
            return
        with self._sessions() as session, session.begin():
            state = session.get(TelegramChannelState, self.source.id)
            if state is not None and state.status not in (
                AUTH_STOP_STATUS,
                BAN_STOP_STATUS,
                FLOOD_WAIT_STATUS,
            ):
                state.status = STATUS_ERROR
                state.stop_reason = error[:MAX_ERROR_CHARS]
                state.updated_at = self._now()

    def _persist_progress(
        self,
        *,
        last_message_id: int | None,
        backfill_floor_id: int | None,
        backfill_completed_at: datetime | None,
        preserve_stop_and_flood_state: bool = False,
    ) -> None:
        now_moment = self._now()
        with self._sessions() as session, session.begin():
            state = session.get(TelegramChannelState, self.source.id)
            if state is None:
                return
            if last_message_id is not None:
                state.last_message_id = max(state.last_message_id or 0, last_message_id)
            if backfill_floor_id is not None and (
                state.backfill_floor_id is None or backfill_floor_id < state.backfill_floor_id
            ):
                state.backfill_floor_id = backfill_floor_id
            if backfill_completed_at is not None and state.backfill_completed_at is None:
                state.backfill_completed_at = backfill_completed_at
            if not preserve_stop_and_flood_state:
                state.flood_wait_until = None
                if self._stats.errors:
                    state.status = STATUS_ERROR
                    state.stop_reason = "; ".join(self._stats.errors[:5])[:MAX_ERROR_CHARS]
                else:
                    state.status = "ok"
                    state.stop_reason = None
                state.stopped_at = None
            state.updated_at = now_moment
            self._stats.last_message_id = state.last_message_id

    # -- Telethon & fallback collection ---------------------------------------------------

    def _collect_via_telethon(
        self,
        state: TelegramChannelState,
        started: datetime,
    ) -> None:
        assert self._cfg is not None
        root = self.blobs.data_root
        with session_lock(root, now=started):
            session_info: TelegramSessionInfo = load_telegram_session(root, now=started.timestamp())
            self._stats.secrets = (session_info.api_hash, session_info.session_string)
            raw_client = (
                self._client
                if self._client is not None
                else self._client_factory(
                    session_info.session_string,
                    session_info.api_id,
                    session_info.api_hash,
                )
            )
            runner = SyncTelethonRunner(raw_client)
            try:
                runner.connect()
                if not runner.is_user_authorized():
                    raise TelegramAuthStopError(
                        "stored Telethon session is not authorized; run `mi collect telegram-login`"
                    )
                if hasattr(raw_client, "get_me"):
                    me = runner.get_me()
                    if me.is_bot:
                        raise TelegramSessionError(
                            "Telethon session belongs to a bot account; a dedicated secondary user "
                            "account is required"
                        )
                self._paginate_and_store(runner, state, started)
            finally:
                runner.disconnect()

    def _collect_via_tme_s_fallback(
        self,
        state: TelegramChannelState,
        started: datetime,
    ) -> None:
        assert self._cfg is not None
        channel = self._cfg.channel
        preview_url = f"https://t.me/s/{channel}"
        if self._fallback_http_get is not None:
            html_text = self._fallback_http_get(preview_url)
        else:
            with httpx.Client(timeout=30.0, follow_redirects=True) as client:
                resp = client.get(preview_url)
                resp.raise_for_status()
                html_text = resp.text
        self._stats.pages_fetched += 1
        self._progress()
        raw_messages = parse_tme_s_html(html_text, channel)
        is_initial = state.last_message_id is None and state.backfill_completed_at is None
        if is_initial:
            # HTTP-only visits leave MTProto checkpoints unset. Use stored posts
            # to keep later HTTP arrivals classified as incremental collection.
            with self._sessions() as session:
                is_initial = (
                    session.scalar(
                        select(Document.id).where(Document.source_id == self.source.id).limit(1)
                    )
                    is None
                )
        cutoff = started - timedelta(days=self._cfg.backfill_days)
        default_tz = resolve_publisher_timezone(self.source.slug, self.source.config)

        candidates: list[NormalizedTelegramPost] = []
        for raw_msg in raw_messages:
            msg_id_int = _extract_positive_msg_id(raw_msg)
            try:
                norm = normalize_telethon_message(raw_msg, channel=channel, default_tz=default_tz)
            except (LeaseLost, KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                msg_label = msg_id_int if msg_id_int is not None else "?"
                self._stats.error(f"message {msg_label}: {telegram_error_detail(exc)}")
                continue
            if norm is None:
                self._stats.skipped_empty += 1
                continue
            if norm.published_at < cutoff:
                self._stats.skipped_cutoff += 1
                continue
            candidates.append(norm)

        existing_sigs = self._load_existing_post_signatures([p.post_id for p in candidates])
        eligible = [p for p in candidates if _post_needs_store(p, existing_sigs)]

        eligible.sort(key=lambda p: p.post_id)
        for post in eligible:
            try:
                self._store_post(post, is_backfill=is_initial and allowed())
            except (LeaseLost, KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                self._stats.error(f"message {post.post_id}: {telegram_error_detail(exc)}")
                continue

        self._persist_progress(
            # A capped preview proves neither forward nor historical MTProto
            # traversal. Keep all traversal checkpoints unchanged so recovery
            # fetches unseen posts across preview gaps and unfinished backfills.
            last_message_id=None,
            backfill_floor_id=None,
            backfill_completed_at=None,
            preserve_stop_and_flood_state=(
                state.status in (AUTH_STOP_STATUS, BAN_STOP_STATUS)
                or (state.flood_wait_until is not None and state.flood_wait_until > started)
            ),
        )

    def _sleep_page_jitter(self) -> None:
        if self._stats.pages_fetched > 0:
            delay = float(self._jitter())
            delay = max(JITTER_MIN_SECONDS, min(JITTER_MAX_SECONDS, delay))
            self._stats.page_jitter_seconds.append(delay)
            self._sleep(delay)

    def _load_existing_post_signatures(
        self, post_ids: list[int]
    ) -> dict[int, tuple[str, str | None]]:
        """Return ``{post_id: (text_sha256, meta_edit_date)}`` for already-stored posts."""
        if not post_ids:
            return {}
        ext_ids = [str(pid) for pid in post_ids]
        with self._sessions() as session:
            rows = session.execute(
                select(
                    Document.meta["external_id"].astext,
                    Document.text_sha256,
                    Document.meta["edit_date"].astext,
                ).where(
                    Document.source_id == self.source.id,
                    Document.meta["external_id"].astext.in_(ext_ids),
                )
            ).all()
        out: dict[int, tuple[str, str | None]] = {}
        for ext_id, text_sha, edit_date in rows:
            if ext_id and ext_id.isdigit():
                out[int(ext_id)] = (text_sha, edit_date)
        return out

    def _paginate_and_store(
        self,
        runner: SyncTelethonRunner,
        state: TelegramChannelState,
        started: datetime,
    ) -> None:
        assert self._cfg is not None
        cutoff = started - timedelta(days=self._cfg.backfill_days)
        default_tz = resolve_publisher_timezone(self.source.slug, self.source.config)

        if not allowed():
            # One current page is a light poll, never a history/backfill traversal. Do
            # not advance either frontier: the night pass fills gaps and deduplicates
            # these captures, retaining their original first_seen timestamps.
            raw_page = runner.get_messages(
                self._cfg.channel, limit=self._cfg.page_size, offset_id=0, min_id=0
            )
            self._stats.pages_fetched += 1
            for message in reversed(raw_page):
                post = normalize_telethon_message(
                    message, channel=self._cfg.channel, default_tz=default_tz
                )
                if post is not None:
                    self._store_post(post, is_backfill=False)
            return

        if state.backfill_completed_at is None:
            resumed_from_floor = (
                state.backfill_floor_id is not None and int(state.backfill_floor_id) > 0
            )
            current_last_id, completed = self._run_backfill_pass(
                runner, state, started, cutoff=cutoff, default_tz=default_tz
            )
            if completed and resumed_from_floor:
                self._run_incremental_pass(
                    runner,
                    current_last_id=current_last_id,
                    backfill_completed_at=started,
                    cutoff=cutoff,
                    default_tz=default_tz,
                )
            return

        self._run_incremental_pass(
            runner,
            current_last_id=state.last_message_id,
            backfill_completed_at=state.backfill_completed_at,
            cutoff=cutoff,
            default_tz=default_tz,
        )

    def _run_backfill_pass(
        self,
        runner: SyncTelethonRunner,
        state: TelegramChannelState,
        started: datetime,
        *,
        cutoff: datetime,
        default_tz: str | None,
    ) -> tuple[int | None, bool]:
        assert self._cfg is not None
        channel = self._cfg.channel
        page_size = self._cfg.page_size
        offset_id = int(state.backfill_floor_id) if state.backfill_floor_id is not None else 0
        highest_seen_id: int | None = state.last_message_id
        lowest_seen_id: int | None = state.backfill_floor_id
        all_processed_ids: list[int] = []
        min_failed_store_id: int | None = None
        max_failed_store_id: int | None = None

        while True:
            self._sleep_page_jitter()
            raw_page = runner.get_messages(
                channel,
                limit=page_size,
                offset_id=offset_id,
                min_id=0,
            )
            self._stats.pages_fetched += 1
            self._progress()

            if not raw_page:
                break

            page_ids: list[int] = []
            non_cutoff_ids: list[int] = []
            candidates: list[NormalizedTelegramPost] = []
            hit_cutoff = False

            for raw_msg in raw_page:
                msg_id_int = _extract_positive_msg_id(raw_msg)
                if msg_id_int is not None:
                    page_ids.append(msg_id_int)
                    all_processed_ids.append(msg_id_int)
                try:
                    norm = normalize_telethon_message(
                        raw_msg, channel=channel, default_tz=default_tz
                    )
                except (LeaseLost, KeyboardInterrupt, SystemExit):
                    raise
                except Exception as exc:
                    msg_label = msg_id_int if msg_id_int is not None else "?"
                    self._stats.error(f"message {msg_label}: {telegram_error_detail(exc)}")
                    if msg_id_int is not None:
                        non_cutoff_ids.append(msg_id_int)
                    continue
                if norm is None:
                    self._stats.skipped_empty += 1
                    if msg_id_int is not None:
                        non_cutoff_ids.append(msg_id_int)
                    continue
                if norm.published_at < cutoff:
                    self._stats.skipped_cutoff += 1
                    hit_cutoff = True
                    continue
                non_cutoff_ids.append(norm.post_id)
                candidates.append(norm)

            existing_sigs = (
                self._load_existing_post_signatures([p.post_id for p in candidates])
                if state.last_message_id is not None
                else {}
            )
            page_posts = [p for p in candidates if _post_needs_store(p, existing_sigs)]
            page_posts.sort(key=lambda p: p.post_id)
            for post in page_posts:
                try:
                    self._store_post(post, is_backfill=True)
                except (LeaseLost, KeyboardInterrupt, SystemExit):
                    raise
                except Exception as exc:
                    self._stats.error(f"message {post.post_id}: {telegram_error_detail(exc)}")
                    if min_failed_store_id is None or post.post_id < min_failed_store_id:
                        min_failed_store_id = post.post_id
                    if max_failed_store_id is None or post.post_id > max_failed_store_id:
                        max_failed_store_id = post.post_id
                    continue
                highest_seen_id = max(highest_seen_id or 0, post.post_id)

            if not page_ids:
                break
            min_page_id = min(page_ids)
            max_page_id = max(page_ids)
            if highest_seen_id is None or max_page_id > highest_seen_id:
                highest_seen_id = max_page_id

            page_floor: int | None = None
            if not hit_cutoff:
                page_floor = min_page_id
            elif non_cutoff_ids:
                page_floor = min(non_cutoff_ids)
            if page_floor is not None:
                lowest_seen_id = (
                    page_floor if lowest_seen_id is None else min(lowest_seen_id, page_floor)
                )

            safe_last_id = _clamp_cursor_below_failed_store(
                candidate_last_id=highest_seen_id,
                previous_last_id=state.last_message_id,
                processed_ids=all_processed_ids,
                min_failed_store_id=min_failed_store_id,
            )
            safe_floor_id = lowest_seen_id
            if max_failed_store_id is not None and safe_floor_id is not None:
                safe_floor_id = max(safe_floor_id, max_failed_store_id + 1)

            # Checkpoint cursor and backfill_floor_id after every page so FloodWait or lease
            # interruptions resume from backfill_floor_id rather than restarting at offset_id=0.
            self._persist_progress(
                last_message_id=safe_last_id,
                backfill_floor_id=safe_floor_id,
                backfill_completed_at=None,
            )

            if hit_cutoff:
                break
            if len(raw_page) < page_size:
                break
            if min_page_id <= 1:
                break
            if offset_id != 0 and min_page_id >= offset_id:
                break

            offset_id = min_page_id

        safe_last_id = _clamp_cursor_below_failed_store(
            candidate_last_id=highest_seen_id,
            previous_last_id=state.last_message_id,
            processed_ids=all_processed_ids,
            min_failed_store_id=min_failed_store_id,
        )
        safe_floor_id = lowest_seen_id
        if max_failed_store_id is not None and safe_floor_id is not None:
            safe_floor_id = max(safe_floor_id, max_failed_store_id + 1)
        completed = min_failed_store_id is None
        if completed:
            self._persist_progress(
                last_message_id=safe_last_id,
                backfill_floor_id=safe_floor_id,
                backfill_completed_at=started,
            )
        return safe_last_id, completed

    def _run_incremental_pass(
        self,
        runner: SyncTelethonRunner,
        *,
        current_last_id: int | None,
        backfill_completed_at: datetime | None,
        cutoff: datetime,
        default_tz: str | None,
    ) -> None:
        assert self._cfg is not None
        channel = self._cfg.channel
        page_size = self._cfg.page_size
        cursor = int(current_last_id or 0)
        effective_min_id = max(0, cursor - self._cfg.edit_lookback) if cursor > 0 else 0

        offset_id = 0
        highest_seen_id: int | None = current_last_id
        all_processed_ids: list[int] = []
        min_failed_store_id: int | None = None

        while True:
            self._sleep_page_jitter()
            raw_page = runner.get_messages(
                channel,
                limit=page_size,
                offset_id=offset_id,
                min_id=effective_min_id,
            )
            self._stats.pages_fetched += 1
            self._progress()

            if not raw_page:
                break

            page_ids: list[int] = []
            candidates: list[NormalizedTelegramPost] = []
            hit_cutoff = False

            for raw_msg in raw_page:
                msg_id_int = _extract_positive_msg_id(raw_msg)
                if msg_id_int is not None:
                    page_ids.append(msg_id_int)
                    all_processed_ids.append(msg_id_int)
                try:
                    norm = normalize_telethon_message(
                        raw_msg, channel=channel, default_tz=default_tz
                    )
                except (LeaseLost, KeyboardInterrupt, SystemExit):
                    raise
                except Exception as exc:
                    msg_label = msg_id_int if msg_id_int is not None else "?"
                    self._stats.error(f"message {msg_label}: {telegram_error_detail(exc)}")
                    continue
                if norm is None:
                    self._stats.skipped_empty += 1
                    continue
                if norm.published_at < cutoff:
                    self._stats.skipped_cutoff += 1
                    hit_cutoff = True
                    continue
                candidates.append(norm)

            existing_sigs = (
                self._load_existing_post_signatures(
                    [p.post_id for p in candidates if p.post_id <= cursor]
                )
                if cursor > 0
                else {}
            )
            page_posts = [
                p
                for p in candidates
                if cursor <= 0 or p.post_id > cursor or _post_needs_store(p, existing_sigs)
            ]

            # Store posts in chronological (ascending post_id) order within the page.
            page_posts.sort(key=lambda p: p.post_id)
            for post in page_posts:
                try:
                    self._store_post(post, is_backfill=False)
                except (LeaseLost, KeyboardInterrupt, SystemExit):
                    raise
                except Exception as exc:
                    self._stats.error(f"message {post.post_id}: {telegram_error_detail(exc)}")
                    if min_failed_store_id is None or post.post_id < min_failed_store_id:
                        min_failed_store_id = post.post_id
                    continue
                highest_seen_id = max(highest_seen_id or 0, post.post_id)

            if not page_ids:
                break
            min_page_id = min(page_ids)
            max_page_id = max(page_ids)
            if highest_seen_id is None or max_page_id > highest_seen_id:
                highest_seen_id = max_page_id

            if hit_cutoff:
                break
            if len(raw_page) < page_size:
                break
            if min_page_id <= max(1, effective_min_id + 1):
                break
            if offset_id != 0 and min_page_id >= offset_id:
                break

            offset_id = min_page_id

        safe_last_id = _clamp_cursor_below_failed_store(
            candidate_last_id=highest_seen_id,
            previous_last_id=current_last_id,
            processed_ids=all_processed_ids,
            min_failed_store_id=min_failed_store_id,
        )
        self._persist_progress(
            last_message_id=safe_last_id,
            backfill_floor_id=None,
            backfill_completed_at=backfill_completed_at,
        )

    def _store_post(self, post: NormalizedTelegramPost, *, is_backfill: bool) -> None:
        assert self._cfg is not None
        outcome = store_telegram_post(
            self.engine,
            self.source,
            self.blobs,
            self._cfg,
            post,
            now=self._now(),
            is_backfill=is_backfill,
        )

        stats = self._stats
        stats.documents_seen += 1
        if outcome == "new":
            stats.documents_new += 1
        elif outcome == "updated":
            stats.documents_updated += 1
        else:
            stats.documents_unchanged += 1


def reset_telegram_stop_states(
    engine: Engine,
    *,
    reset_banned: bool = False,
    previous_user_id: int | None = None,
    current_user_id: int | None = None,
    now: datetime | None = None,
) -> int:
    """Clear recoverable Telegram stops after login and release their blocked queue jobs.

    Account-wide bans are cleared automatically when the enrolled secondary account changes.
    Channel bans require the explicit ``reset_banned`` operator option.
    """
    account_changed = (
        previous_user_id is not None
        and current_user_id is not None
        and previous_user_id != current_user_id
    )
    with session_factory(engine)() as session, session.begin():
        rows = []
        for row in session.scalars(
            select(TelegramChannelState).where(
                TelegramChannelState.status.in_((AUTH_STOP_STATUS, BAN_STOP_STATUS))
            )
        ):
            account_ban = (
                row.status == BAN_STOP_STATUS
                and (row.stop_reason or "").startswith("[account]")
                and account_changed
            )
            channel_ban = row.status == BAN_STOP_STATUS and reset_banned
            auth_stop = row.status == AUTH_STOP_STATUS
            if account_ban or channel_ban or auth_stop:
                rows.append(row)
        now_ts = now or datetime.now(UTC)
        source_ids = [row.source_id for row in rows]
        for row in rows:
            row.status = "ok"
            row.stop_reason = None
            row.stopped_at = None
            row.updated_at = now_ts
        if source_ids:
            for job in session.scalars(
                select(Job).where(
                    Job.kind == "collect.telegram",
                    Job.state == JobState.BLOCKED,
                    Job.payload["source_id"].astext.in_(
                        [str(source_id) for source_id in source_ids]
                    ),
                )
            ):
                job.state = JobState.QUEUED
                job.run_after = now_ts
                job.finished_at = None
                job.last_error = None
                job.attempts = 0
        return len(rows)


def collect_telegram_now(
    engine: Engine,
    slugs: list[str] | None = None,
    *,
    settings: Settings | None = None,
    client_factory: TelethonClientFactory | None = None,
    client_for_source: Callable[[SourceRef], Any] | None = None,
    fallback_http_get: Callable[[str], str] | None = None,
    now: Callable[[], datetime] | None = None,
    sleep: Callable[[float], None] | None = None,
    jitter: Callable[[], float] | None = None,
    alert_hook: AlertHook | None = None,
    backfill_days: int | None = None,
    page_size: int | None = None,
) -> list[TelegramCollectResult]:
    """Collect the named Telegram sources (default: every enabled collectable Telegram source)."""
    blobs = BlobStore(settings)
    with session_factory(engine)() as session:
        refs = [SourceRef.from_row(r) for r in load_telegram_sources(session, slugs)]
    return [
        TelegramCollector(
            engine,
            ref,
            blobs,
            client=client_for_source(ref) if client_for_source else None,
            client_factory=client_factory,
            fallback_http_get=fallback_http_get,
            now=now,
            sleep=sleep,
            jitter=jitter,
            alert_hook=alert_hook,
            backfill_days=backfill_days,
            page_size=page_size,
        ).run()
        for ref in refs
    ]
