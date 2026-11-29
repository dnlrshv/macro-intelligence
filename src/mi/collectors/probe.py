"""Premium session health probe and expiry/failure alerting.

Fetches one configured known paywalled article per stored premium session (configured under
``<MI_DATA_ROOT>/config/session_probes.yaml`` or passed via ``--url``), rejects paywall stubs by
requiring both a minimum extracted body length and the absence of paywall markers, and delivers
owner alerts through the existing Telegram alert path when any auth cookie has ``<= 3`` days
remaining or a probe fails (including when no probe URL is configured).
"""

from __future__ import annotations

import errno
import html as html_lib
import os
import re
import stat
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import yaml

from mi.collectors.browser import BrowserClient, BrowserSettings, BrowserUnavailableError
from mi.collectors.challenge import BotChallengeError
from mi.collectors.http import Fetcher
from mi.collectors.parse import clean_text, parse_html
from mi.collectors.redact import redact_text, redact_url
from mi.collectors.safepaths import UnsafePathError, check_not_escaping, open_dir_nofollow
from mi.collectors.sessions import (
    AUTH_COOKIES,
    SessionError,
    SessionInfo,
    load_session,
    premium_source_for_url,
)
from mi.core.settings import Settings, get_settings
from mi.ops.window import heavy

EXPIRY_WARNING_DAYS = 3.0
MIN_PROBE_BODY_CHARS = 800
PROBE_CONFIG_RELPATH = ("config", "session_probes.yaml")
_SESSION_LOOKUP_URLS: dict[str, str] = {
    "wsj": "https://www.wsj.com/",
    "barrons": "https://www.barrons.com/",
    "ft": "https://www.ft.com/",
    "sponsr": "https://sponsr.ru/",
}

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

_PAYWALL_DOM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("paywall-barrier", re.compile(r"\bpaywall[-_]barrier\b", re.IGNORECASE)),
    ("subscription-barrier", re.compile(r"\bsubscription[-_]barrier\b", re.IGNORECASE)),
    ("barrier-page", re.compile(r"\bbarrier[-_]page\b", re.IGNORECASE)),
    ("wsj-snippet-login", re.compile(r"\bwsj[-_]snippet[-_]login\b", re.IGNORECASE)),
    ("snippet-promotion", re.compile(r"\bsnippet[-_]promotion\b", re.IGNORECASE)),
    ("sponsr-paywall", re.compile(r"\bsponsr[-_]paywall\b", re.IGNORECASE)),
    ("data-paywall", re.compile(r"""\bdata-(?:testid|paywall)=["']paywall""", re.IGNORECASE)),
)

_PAYWALL_TEXT_PHRASES: tuple[str, ...] = (
    "subscribe to read",
    "subscribe to continue",
    "subscribe to unlock",
    "continue reading your article with",
    "already a subscriber? sign in",
    "this article is for subscribers only",
    "unlock this article",
    "try full digital access",
    "sign in to read",
    "оформите подписку",
    "доступно по подписке",
    "подпишитесь, чтобы читать",
    "продолжение доступно подписчикам",
    "только для подписчиков",
)


def _default_now() -> float:
    return time.time()


def _visible_html_text(raw_html: str) -> str:
    without_code = _SCRIPT_STYLE_RE.sub(" ", raw_html)
    stripped = _TAG_RE.sub(" ", without_code)
    return _WS_RE.sub(" ", html_lib.unescape(stripped)).strip()


def detect_paywall_stub(raw_html: str, extracted_body: str) -> str | None:
    """Return the matched paywall marker name/phrase if ``raw_html`` or ``extracted_body``
    shows a paywall wall or teaser prompt; otherwise ``None``."""
    for label, pattern in _PAYWALL_DOM_PATTERNS:
        if pattern.search(raw_html):
            return label
    haystack = f"{extracted_body}\n{_visible_html_text(raw_html)}".lower()
    for phrase in _PAYWALL_TEXT_PHRASES:
        if phrase in haystack:
            return phrase
    return None


def _cookie_values(state: Mapping[str, Any]) -> tuple[str, ...]:
    cookies = state.get("cookies")
    if not isinstance(cookies, list):
        return ()
    return tuple(
        str(c["value"])
        for c in cookies
        if isinstance(c, dict) and isinstance(c.get("value"), str) and c["value"]
    )


def _validate_probe_url(source: str, raw_url: object) -> str:
    if source not in AUTH_COOKIES:
        raise SessionError(f"unknown premium source {source!r}")
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise SessionError(f"probe URL for {source!r} must be a non-empty URL string")
    cleaned = raw_url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise SessionError(
            f"probe URL for {source!r} must use http or https ({redact_url(cleaned)})"
        )
    matched = premium_source_for_url(cleaned)
    if matched != source:
        raise SessionError(
            f"probe URL for {source!r} must belong to {source!r} host, got {redact_url(cleaned)}"
        )
    if not parsed.path.strip("/"):
        raise SessionError(
            f"probe URL for {source!r} must point to an article path, not site root ({redact_url(cleaned)})"
        )
    return cleaned


def _read_probe_config_text(data_root: Path) -> str | None:
    try:
        cfg_path = check_not_escaping(data_root, *PROBE_CONFIG_RELPATH)
    except UnsafePathError as exc:
        raise SessionError(f"session probe config path is unsafe: {exc}") from exc
    try:
        dir_fd = open_dir_nofollow(cfg_path.parent)
        try:
            fd = os.open(cfg_path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
        finally:
            os.close(dir_fd)
    except FileNotFoundError:
        return None
    except (OSError, UnsafePathError) as exc:
        if isinstance(exc, OSError) and exc.errno in {errno.ELOOP, errno.ENOTDIR, errno.EMLINK}:
            reason = "a path component is a symlink or not a directory"
        else:
            reason = str(exc) if isinstance(exc, UnsafePathError) else type(exc).__name__
        raise SessionError(f"session_probes.yaml is unreadable: {reason}") from exc

    try:
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise SessionError("session_probes.yaml is not a regular file")
            return handle.read()
    except OSError as exc:
        raise SessionError(f"session_probes.yaml is unreadable: {type(exc).__name__}") from exc


def load_configured_probe_urls(data_root: Path) -> dict[str, str]:
    """Read per-source paywalled probe article URLs from ``<MI_DATA_ROOT>/config/session_probes.yaml``."""
    raw_text = _read_probe_config_text(data_root)
    if raw_text is None:
        return {}
    try:
        raw = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise SessionError("session_probes.yaml is invalid YAML") from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SessionError("session_probes.yaml must be a mapping of source -> article URL")
    urls: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or key not in AUTH_COOKIES:
            raise SessionError(f"unknown premium source {key!r} in session_probes.yaml")
        urls[key] = _validate_probe_url(key, value)
    return urls


@dataclass(frozen=True)
class SessionProbeResult:
    source: str
    url: str
    ok: bool
    alert_required: bool
    days_remaining: float | None = None
    age_days: float | None = None
    stale: bool = False
    body_chars: int = 0
    paywall_marker: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "url": self.url,
            "ok": self.ok,
            "alert_required": self.alert_required,
            "days_remaining": round(self.days_remaining, 3)
            if self.days_remaining is not None
            else None,
            "age_days": round(self.age_days, 3) if self.age_days is not None else None,
            "stale": self.stale,
            "body_chars": self.body_chars,
            "paywall_marker": self.paywall_marker,
            "reason": self.reason,
        }

    def alert_line(self) -> str | None:
        if not self.alert_required:
            return None
        state_label = "EXPIRING" if self.ok else "FAILED"
        expiry_note = (
            f", {self.days_remaining:.1f}d remaining" if self.days_remaining is not None else ""
        )
        detail = f": {self.reason}" if self.reason else ""
        return redact_text(f"[{state_label}] {self.source}{expiry_note}{detail}")


@dataclass(frozen=True)
class ProbeReport:
    checked_at: datetime
    results: tuple[SessionProbeResult, ...]

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.results)

    @property
    def alerting(self) -> list[SessionProbeResult]:
        return [r for r in self.results if r.alert_required]

    def messages(self) -> list[str]:
        lines = [line for r in self.results if (line := r.alert_line()) is not None]
        if not lines:
            return []
        return ["Premium session health alert:", *lines]

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked_at": self.checked_at.isoformat(),
            "ok": self.ok,
            "results": [r.to_dict() for r in self.results],
            "alerting": [r.to_dict() for r in self.alerting],
        }


def _failed_without_fetch(
    data_root: Path,
    source: str,
    *,
    now_ts: float,
    reason: str,
    url: str = "",
) -> SessionProbeResult:
    days_remaining: float | None = None
    age_days: float | None = None
    stale = False
    lookup_url = _SESSION_LOOKUP_URLS.get(source)
    if lookup_url is not None:
        try:
            info_unconf = load_session(data_root, lookup_url, now=now_ts)
            days_remaining = info_unconf.days_remaining
            age_days = info_unconf.age_days
            stale = info_unconf.stale
        except SessionError:
            pass
    return SessionProbeResult(
        source=source,
        url=redact_url(url) if url else "",
        ok=False,
        alert_required=True,
        days_remaining=days_remaining,
        age_days=age_days,
        stale=stale,
        reason=redact_text(reason),
    )


@heavy
def probe_session(
    data_root: Path,
    source: str,
    *,
    url: str | None = None,
    min_body_chars: int = MIN_PROBE_BODY_CHARS,
    expiry_warning_days: float = EXPIRY_WARNING_DAYS,
    now: float | None = None,
    client_factory: Callable[[SessionInfo, str], Fetcher] | None = None,
    playwright_factory: Callable[[], AbstractContextManager[Any]] | None = None,
) -> SessionProbeResult:
    """Fetch one configured paywalled article for ``source`` and verify full-body access and cookie life."""
    if source not in AUTH_COOKIES:
        raise SessionError(f"unknown premium source {source!r}")
    now_ts = _default_now() if now is None else now
    try:
        target_url = (
            _validate_probe_url(source, url)
            if url is not None
            else load_configured_probe_urls(data_root).get(source)
        )
    except SessionError as exc:
        return _failed_without_fetch(
            data_root,
            source,
            now_ts=now_ts,
            reason=str(exc),
            url=url if isinstance(url, str) else "",
        )
    if target_url is None:
        return _failed_without_fetch(
            data_root,
            source,
            now_ts=now_ts,
            reason=(
                f"no probe URL configured for {source!r} "
                "(set in config/session_probes.yaml or pass --url)"
            ),
        )

    safe_url = redact_url(target_url)

    try:
        info = load_session(data_root, target_url, now=now_ts)
    except SessionError as exc:
        return SessionProbeResult(
            source=source,
            url=safe_url,
            ok=False,
            alert_required=True,
            reason=redact_text(str(exc)),
        )

    secrets = _cookie_values(info.state)
    client: Fetcher | None = None
    try:
        if client_factory is not None:
            client = client_factory(info, target_url)
        else:
            client = BrowserClient(
                BrowserSettings(
                    data_root=data_root,
                    headed=True,
                    source_url=target_url,
                    delay_seconds=0.0,
                    storage_state=info.state,
                ),
                playwright_factory=playwright_factory,
            )
        response = client.get(target_url)
    except (BotChallengeError, BrowserUnavailableError, httpx.HTTPError, UnicodeError) as exc:
        return SessionProbeResult(
            source=source,
            url=safe_url,
            ok=False,
            alert_required=True,
            days_remaining=info.days_remaining,
            age_days=info.age_days,
            stale=info.stale,
            reason=redact_text(str(exc), secrets),
        )
    finally:
        if client is not None:
            client.close()

    parsed = parse_html(
        response.content,
        url=response.final_url,
        now=datetime.fromtimestamp(now_ts, tz=UTC),
    )
    body = clean_text(parsed.text) if parsed.text else ""
    body_chars = len(body)
    marker = detect_paywall_stub(response.text, body)

    reasons: list[str] = []
    if marker is not None:
        reasons.append(f"paywall marker ({marker})")
    if body_chars < min_body_chars:
        reasons.append(f"article body too short ({body_chars} < {min_body_chars} chars)")
    ok = not reasons

    expiring = info.days_remaining is not None and info.days_remaining <= expiry_warning_days
    if ok and expiring:
        reasons.append(
            f"auth cookie expires in {info.days_remaining:.1f}d (<= {expiry_warning_days:g}d)"
        )

    return SessionProbeResult(
        source=source,
        url=safe_url,
        ok=ok,
        alert_required=(not ok) or expiring,
        days_remaining=info.days_remaining,
        age_days=info.age_days,
        stale=info.stale,
        body_chars=body_chars,
        paywall_marker=marker,
        reason=redact_text("; ".join(reasons), secrets) if reasons else None,
    )


@heavy
def probe_sessions(
    data_root: Path,
    sources: Sequence[str] | None = None,
    *,
    probe_urls: Mapping[str, str] | None = None,
    min_body_chars: int = MIN_PROBE_BODY_CHARS,
    expiry_warning_days: float = EXPIRY_WARNING_DAYS,
    now: float | None = None,
    client_factory: Callable[[SessionInfo, str], Fetcher] | None = None,
    playwright_factory: Callable[[], AbstractContextManager[Any]] | None = None,
) -> ProbeReport:
    """Probe each named premium session (default: all configured ``AUTH_COOKIES`` sources)."""
    now_ts = _default_now() if now is None else now
    selected = tuple(sources) if sources is not None else tuple(AUTH_COOKIES)
    for src in selected:
        if src not in AUTH_COOKIES:
            raise SessionError(f"unknown premium source {src!r}")
    if probe_urls:
        for src in probe_urls:
            if src not in AUTH_COOKIES:
                raise SessionError(f"unknown premium source {src!r}")

    config_error: str | None = None
    configured_urls: dict[str, str] = {}
    try:
        configured_urls = load_configured_probe_urls(data_root)
    except SessionError as exc:
        config_error = str(exc)

    results: list[SessionProbeResult] = []
    for src in selected:
        if probe_urls and src in probe_urls:
            results.append(
                probe_session(
                    data_root,
                    src,
                    url=probe_urls[src],
                    min_body_chars=min_body_chars,
                    expiry_warning_days=expiry_warning_days,
                    now=now_ts,
                    client_factory=client_factory,
                    playwright_factory=playwright_factory,
                )
            )
        elif config_error is not None:
            results.append(
                _failed_without_fetch(data_root, src, now_ts=now_ts, reason=config_error)
            )
        else:
            results.append(
                probe_session(
                    data_root,
                    src,
                    url=configured_urls.get(src),
                    min_body_chars=min_body_chars,
                    expiry_warning_days=expiry_warning_days,
                    now=now_ts,
                    client_factory=client_factory,
                    playwright_factory=playwright_factory,
                )
            )
    return ProbeReport(checked_at=datetime.fromtimestamp(now_ts, tz=UTC), results=tuple(results))


def deliver_session_alerts(
    report: ProbeReport,
    *,
    settings: Settings | None = None,
) -> int:
    """Deliver ``report`` alerts through the existing owner Telegram alert path.

    Returns the number of owner chats notified (``0`` when no session needs an alert).
    """
    messages = report.messages()
    if not messages:
        return 0
    from mi.telegram.api import BotAPI
    from mi.telegram.config import TelegramSettings, load_token

    resolved_settings = settings or get_settings()
    config = TelegramSettings()
    token = load_token(config, resolved_settings)
    text = "\n".join(messages)
    sent = 0
    with BotAPI(token) as api:
        for chat_id in sorted(config.allowed_chat_ids):
            api.send_text(chat_id, text)
            sent += 1
    return sent
