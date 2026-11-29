"""Native RSS/Atom/RDF collector: owner feed config, polite polling, optional full-text fetch.

Reuses MI's shared collector and Q1a primitives:
- :class:`~mi.collectors.http.PoliteClient` (per-host minimum interval, jitter, ETag/Last-Modified)
- :class:`~mi.db.models.FetchState` & :func:`~mi.collectors.coverage.record_visit`
- :class:`~mi.collectors.blobs.BlobStore` (content-addressed raw blobs under guarded ``MI_DATA_ROOT``)
- :func:`~mi.collectors.parse.parse_html` (optional full-text readability extraction)
- :mod:`mi.core.doc_time`, :mod:`mi.core.clusters`, and :mod:`mi.core.chunking`
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import os
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
import yaml
from bs4 import BeautifulSoup
from lxml import etree
from sqlalchemy import Engine, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.browser_guard import (
    BrowserBusyError,
    BrowserMemoryPressureError,
    BrowserRunDeadlineError,
    BrowserUnavailableError,
)
from mi.collectors.cffi import CffiClient
from mi.collectors.challenge import BotChallengeError, detect_bot_challenge
from mi.collectors.coverage import (
    STATUS_ERROR,
    STATUS_OK,
    STATUS_PARTIAL,
    VisitOutcome,
    record_visit,
)
from mi.collectors.destinations import resolve_public_addresses
from mi.collectors.document_identity import DocumentUrlIndex
from mi.collectors.http import (
    DEFAULT_TIMEOUT_SECONDS,
    Fetcher,
    HttpResponse,
    PoliteClient,
    Validators,
)
from mi.collectors.links import is_fetchable_page_url
from mi.collectors.parse import clean_line, clean_text, parse_html
from mi.collectors.premium import (
    MAX_PREMIUM_ATTEMPTS,
    PREMIUM_ITEM_KEY,
    SKIP_TIME_BUDGET,
    STATUS_SKIPPED,
    PremiumBudget,
    PremiumPolicy,
    SessionGate,
    premium_article_link,
    premium_browser,
    session_gate,
    session_key,
)
from mi.collectors.probe import detect_paywall_stub
from mi.collectors.redact import failure_detail, redact_text, redact_url, traceback_frames
from mi.collectors.rss_sources import spec_for_source_name
from mi.collectors.sources import (
    RSS_SUPPORTED_ACCESS_MODES,
    WEB_SOURCE_TYPES,
    CrawlConfig,
    SourceConfigError,
    SourceRef,
)
from mi.collectors.tls import TlsTrustError, bundle_dir, scoped_transport
from mi.collectors.urls import UrlFilter, UrlFilterError, canonical_url
from mi.core.chunking import sync_document_chunks
from mi.core.clusters import assign_story_cluster
from mi.core.doc_time import (
    MAX_REVISIONS,
    MIN_PUBLISHED_AT,
    PUBLISHED_AT_FUTURE_SLACK,
    append_revision,
    build_revision_entry,
    parse_timestamp_with_provenance,
    resolve_publisher_timezone,
)
from mi.core.ids import sha256_bytes, sha256_text
from mi.core.redistribution import (
    is_premium_body,
    keep_premium_provenance,
    not_premium_body,
    premium_body_meta,
)
from mi.core.settings import Settings
from mi.db.engine import session_factory
from mi.db.models import Document, FetchState, LicenseClass, PublishedAtConfidence, Source
from mi.db.queue import LeaseLost
from mi.ops.window import (
    WindowClosed,
    allowed,
    collector,
    heavy,
    require_light_access,
    runtime_window,
    utc_now,
)

from .web import MAX_ERROR_CHARS, CollectResult, VisitStats

log = logging.getLogger(__name__)

DEFAULT_RSS_MIN_HOST_INTERVAL_SECONDS = 2.0
DEFAULT_RSS_JITTER_SECONDS = 1.0
DEFAULT_FULL_TEXT_MAX_CHARS = 20_000
DEFAULT_RSS_CONFIG_RELPATH = Path("etc") / "rss-feeds.yaml"
RSS_CONFIG_ENV = "MI_RSS_FEEDS_CONFIG"
# meta key: the feed entry of an item still owed a premium fetch (see RssCollector._poll_feed)
# A premium article answered with a bot challenge: a failed attempt of that article, and no
# further session request in the run (see RssCollector._process_item_inner).
PREMIUM_CHALLENGE = "premium_challenge"

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_XML_ENCODING_RE = re.compile(rb'<\?xml[^>]*encoding=["\']([^"\']+)["\']', re.IGNORECASE)
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")

_TOP_LEVEL_KEYS = frozenset({"defaults", "feeds"})
_DEFAULTS_KEYS = frozenset(
    {
        "min_host_interval_seconds",
        "jitter_seconds",
        "timeout_seconds",
        "fetch_full_text",
        "full_text_max_chars",
        "user_agent",
        "verify_tls",
    }
)
_FEED_KEYS = frozenset(
    {
        "slug",
        "name",
        "url",
        "enabled",
        "language",
        "tier",
        "region_tags",
        "asset_tags",
        "type_tags",
        "license_class",
        "timezone",
        "min_host_interval_seconds",
        "jitter_seconds",
        "timeout_seconds",
        "fetch_full_text",
        "full_text_max_chars",
        "user_agent",
        "headers",
        "verify_tls",
        "tls_trust",
        "link_allow",
        "link_deny",
        "access_mode",
        "impersonate",
        "premium_full_text",
    }
)

# Stub/wall phrases indicating that an article HTTP fetch hit a JS, cookie, bot, or paywall gate.
_JUNK_BODY_MARKERS: tuple[str, ...] = (
    "enable javascript",
    "javascript is disabled",
    "please turn on javascript",
    "subscribe to continue",
    "subscribe to read",
    "sign in to read",
    "just a moment",
    "checking your browser",
    "access denied",
    "вы не робот",
    "подтвердите, что вы не робот",
)
_MIN_FULL_TEXT_CHARS = 120


class RssConfigError(ValueError):
    """Raised when an owner RSS feed YAML file is missing or malformed."""


class FeedParseError(ValueError):
    """Raised when an HTTP response body is not a valid RSS 2.0, Atom 1.0, or RDF feed."""


def _feed_challenge(exc: BaseException) -> BotChallengeError | None:
    """The bot challenge a failed feed request was answered with, if any: one the client
    recognised, or a refusal (4xx/5xx) whose page or headers are one (a client does not inspect
    the body at a document-like URL, e.g. a feed's ``.xml``)."""
    if isinstance(exc, BotChallengeError):
        return exc
    if not isinstance(exc, httpx.HTTPStatusError):
        return None
    failed = exc.response
    try:
        body = failed.text
    except Exception:  # a body never read
        body = ""
    vendor = detect_bot_challenge(failed.status_code, body, failed.headers)
    return BotChallengeError(vendor, str(failed.url), failed.status_code) if vendor else None


class _FeedFailed(Exception):
    """Internal marker for a feed-level fetch or parse failure."""


class _NonHtmlArticle(ValueError):
    """An article URL returned a binary response, so RSS summary fallback is expected."""


# ---------------------------------------------------------------------------
# Owner RSS config model, loader, and source-registry sync
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RssDefaults:
    min_host_interval_seconds: float = DEFAULT_RSS_MIN_HOST_INTERVAL_SECONDS
    jitter_seconds: float = DEFAULT_RSS_JITTER_SECONDS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    fetch_full_text: bool = False
    full_text_max_chars: int = DEFAULT_FULL_TEXT_MAX_CHARS
    user_agent: str | None = None
    verify_tls: bool = True


_OWNER_OPTIONAL_CONFIG_KEYS = frozenset(
    {
        "stub",
        "timezone",
        "user_agent",
        "request_headers",
        "tls_trust",
        "impersonate",
        "extract",
        "premium_full_text",
    }
)


@dataclass(frozen=True)
class RssFeedEntry:
    slug: str
    name: str
    url: str
    enabled: bool = True
    language: str = "ru"
    tier: int = 3
    region_tags: tuple[str, ...] = ()
    asset_tags: tuple[str, ...] = ()
    type_tags: tuple[str, ...] = ("news", "rss")
    license_class: LicenseClass = LicenseClass.PUBLIC
    timezone: str | None = None
    min_host_interval_seconds: float = DEFAULT_RSS_MIN_HOST_INTERVAL_SECONDS
    jitter_seconds: float = DEFAULT_RSS_JITTER_SECONDS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    fetch_full_text: bool = False
    full_text_max_chars: int = DEFAULT_FULL_TEXT_MAX_CHARS
    user_agent: str | None = None
    headers: Mapping[str, str] = field(default_factory=dict)
    verify_tls: bool = True
    tls_trust: Mapping[str, Any] | None = None
    link_allow: tuple[str, ...] = ()
    link_deny: tuple[str, ...] = ()
    access_mode: str = "public_http"
    impersonate: str | None = None
    # premium sources only: full text through the stored session (mi.collectors.premium)
    premium_full_text: Mapping[str, Any] | None = None

    def to_source_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "feed_url": self.url,
            "language": self.language,
            "news_unified_source": self.name,
            "min_host_interval_seconds": self.min_host_interval_seconds,
            "request_delay_seconds": self.min_host_interval_seconds,
            "jitter_seconds": self.jitter_seconds,
            "request_timeout_seconds": self.timeout_seconds,
            "fetch_full_text": self.fetch_full_text,
            "full_text_max_chars": self.full_text_max_chars,
            "verify_tls": self.verify_tls,
            "access_mode": self.access_mode,
        }
        if self.timezone:
            cfg["timezone"] = self.timezone
        if self.user_agent:
            cfg["user_agent"] = self.user_agent
        if self.headers:
            cfg["request_headers"] = dict(self.headers)
        if self.tls_trust:
            cfg["tls_trust"] = dict(self.tls_trust)
        if self.impersonate:
            cfg["impersonate"] = self.impersonate
        if self.link_allow or self.link_deny:
            cfg["extract"] = {
                "link_allow": list(self.link_allow),
                "link_deny": list(self.link_deny),
            }
        if self.premium_full_text is not None:
            cfg["premium_full_text"] = dict(self.premium_full_text)
        return cfg


@dataclass(frozen=True)
class RssConfig:
    defaults: RssDefaults
    feeds: Mapping[str, RssFeedEntry]

    def match_source(self, slug: str, name: str | None = None) -> RssFeedEntry | None:
        if slug in self.feeds:
            return self.feeds[slug]
        if name:
            low = name.strip().lower()
            for entry in self.feeds.values():
                if entry.name.lower() == low:
                    return entry
        return None


@dataclass
class RssSyncResult:
    created: int = 0
    updated: int = 0
    protected: int = 0
    slugs: list[str] = field(default_factory=list)


def _validate_http_url(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RssConfigError(f"{where}: url must be a non-empty string")
    cleaned = value.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise RssConfigError(f"{where}: url must be an http:// or https:// URL, got {value!r}")
    return cleaned


def _str_tuple(value: Any, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise RssConfigError(f"{where} must be a list of strings")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise RssConfigError(f"{where} entries must be non-empty strings")
        out.append(item.strip())
    return tuple(out)


def parse_rss_config(data: Any) -> RssConfig:
    if not isinstance(data, Mapping):
        raise RssConfigError("RSS config must be a YAML mapping")
    unknown_top = set(data) - _TOP_LEVEL_KEYS
    if unknown_top:
        raise RssConfigError(f"unknown top-level keys: {sorted(map(str, unknown_top))}")

    raw_defaults = data.get("defaults") or {}
    if not isinstance(raw_defaults, Mapping):
        raise RssConfigError("'defaults' must be a mapping")
    unknown_def = set(raw_defaults) - _DEFAULTS_KEYS
    if unknown_def:
        raise RssConfigError(f"defaults: unknown keys {sorted(map(str, unknown_def))}")

    try:
        defaults = RssDefaults(
            min_host_interval_seconds=max(
                0.0,
                float(
                    raw_defaults.get(
                        "min_host_interval_seconds", DEFAULT_RSS_MIN_HOST_INTERVAL_SECONDS
                    )
                ),
            ),
            jitter_seconds=max(
                0.0, float(raw_defaults.get("jitter_seconds", DEFAULT_RSS_JITTER_SECONDS))
            ),
            timeout_seconds=max(
                1.0, float(raw_defaults.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS))
            ),
            fetch_full_text=bool(raw_defaults.get("fetch_full_text", False)),
            full_text_max_chars=max(
                500, int(raw_defaults.get("full_text_max_chars", DEFAULT_FULL_TEXT_MAX_CHARS))
            ),
            user_agent=(
                str(raw_defaults["user_agent"]).strip() if raw_defaults.get("user_agent") else None
            ),
            verify_tls=bool(raw_defaults.get("verify_tls", True)),
        )
    except (TypeError, ValueError) as exc:
        raise RssConfigError(f"defaults: invalid value: {exc}") from exc

    raw_feeds = data.get("feeds")
    if not isinstance(raw_feeds, list) or not raw_feeds:
        raise RssConfigError("'feeds' must be a non-empty list")

    feeds: dict[str, RssFeedEntry] = {}
    for idx, raw in enumerate(raw_feeds):
        where = f"feeds[{idx}]"
        if not isinstance(raw, Mapping):
            raise RssConfigError(f"{where}: expected a mapping")
        unknown = set(raw) - _FEED_KEYS
        if unknown:
            raise RssConfigError(f"{where}: unknown keys {sorted(map(str, unknown))}")

        slug_raw = raw.get("slug")
        if not isinstance(slug_raw, str) or not _SLUG_RE.match(slug_raw.strip()):
            raise RssConfigError(f"{where}: 'slug' must be a lowercase slug")
        slug = slug_raw.strip()
        if slug in feeds:
            raise RssConfigError(f"duplicate feed slug {slug!r}")

        name_raw = raw.get("name")
        if not isinstance(name_raw, str) or not name_raw.strip():
            raise RssConfigError(f"feed {slug!r}: 'name' must be a non-empty string")
        name = name_raw.strip()
        url = _validate_http_url(raw.get("url"), f"feed {slug!r}")

        known_spec = spec_for_source_name(name)
        try:
            tier = int(raw.get("tier", known_spec.tier))
        except (TypeError, ValueError) as exc:
            raise RssConfigError(f"feed {slug!r}: invalid tier") from exc
        if not 1 <= tier <= 5:
            raise RssConfigError(f"feed {slug!r}: tier must be between 1 and 5")

        try:
            license_class = LicenseClass(
                str(raw.get("license_class", known_spec.license_class.value))
            )
        except ValueError as exc:
            raise RssConfigError(f"feed {slug!r}: invalid license_class") from exc

        allow = _str_tuple(raw.get("link_allow"), f"feed {slug!r}.link_allow")
        deny = _str_tuple(raw.get("link_deny"), f"feed {slug!r}.link_deny")
        try:
            UrlFilter(allow, deny)
        except UrlFilterError as exc:
            raise RssConfigError(f"feed {slug!r}: {exc}") from exc

        access_mode = str(raw.get("access_mode") or "public_http")
        if access_mode not in RSS_SUPPORTED_ACCESS_MODES:
            raise RssConfigError(f"feed {slug!r}: unsupported access_mode {access_mode!r}")

        headers_raw = raw.get("headers") or {}
        if not isinstance(headers_raw, Mapping):
            raise RssConfigError(f"feed {slug!r}: headers must be a mapping")

        try:
            min_interval = max(
                0.0,
                float(raw.get("min_host_interval_seconds", defaults.min_host_interval_seconds)),
            )
            jitter = max(0.0, float(raw.get("jitter_seconds", defaults.jitter_seconds)))
            timeout = max(1.0, float(raw.get("timeout_seconds", defaults.timeout_seconds)))
            max_chars = max(500, int(raw.get("full_text_max_chars", defaults.full_text_max_chars)))
        except (TypeError, ValueError) as exc:
            raise RssConfigError(f"feed {slug!r}: invalid numeric setting: {exc}") from exc

        region_tags = (
            _str_tuple(raw["region_tags"], f"feed {slug!r}.region_tags")
            if "region_tags" in raw
            else known_spec.region_tags
        )
        asset_tags = (
            _str_tuple(raw["asset_tags"], f"feed {slug!r}.asset_tags")
            if "asset_tags" in raw
            else known_spec.asset_tags
        )
        type_tags = (
            _str_tuple(raw["type_tags"], f"feed {slug!r}.type_tags")
            if "type_tags" in raw
            else known_spec.type_tags
        )
        tz_val = raw.get("timezone", known_spec.timezone)
        timezone_str = str(tz_val).strip() if tz_val else None

        premium_raw = raw.get("premium_full_text")
        try:
            premium_policy = PremiumPolicy.from_config(premium_raw, "premium_full_text")
        except SourceConfigError as exc:
            raise RssConfigError(f"feed {slug!r}: {exc}") from exc
        if premium_policy.enabled and license_class is not LicenseClass.PREMIUM:
            raise RssConfigError(f"feed {slug!r}: premium_full_text requires license_class premium")

        entry = RssFeedEntry(
            slug=slug,
            name=name,
            url=url,
            enabled=bool(raw.get("enabled", True)),
            language=str(raw.get("language") or known_spec.language),
            tier=tier,
            region_tags=region_tags,
            asset_tags=asset_tags,
            type_tags=type_tags,
            license_class=license_class,
            timezone=timezone_str,
            min_host_interval_seconds=min_interval,
            jitter_seconds=jitter,
            timeout_seconds=timeout,
            fetch_full_text=bool(raw.get("fetch_full_text", defaults.fetch_full_text)),
            full_text_max_chars=max_chars,
            user_agent=(
                str(raw["user_agent"]).strip()
                if raw.get("user_agent")
                else (defaults.user_agent or known_spec.user_agent)
            ),
            headers={str(k): str(v) for k, v in headers_raw.items()},
            verify_tls=bool(raw.get("verify_tls", defaults.verify_tls)),
            tls_trust=dict(raw["tls_trust"]) if isinstance(raw.get("tls_trust"), Mapping) else None,
            link_allow=allow,
            link_deny=deny,
            access_mode=access_mode,
            impersonate=str(raw["impersonate"]) if raw.get("impersonate") else None,
            premium_full_text=premium_policy.to_config() if premium_raw is not None else None,
        )
        # Validate TLS trust / crawl config eagerly
        try:
            CrawlConfig.from_config(entry.to_source_config(), entry.url)
        except SourceConfigError as exc:
            raise RssConfigError(f"feed {slug!r}: {exc}") from exc

        feeds[slug] = entry

    return RssConfig(defaults=defaults, feeds=feeds)


def load_rss_config(path: str | Path) -> RssConfig:
    try:
        raw_text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise RssConfigError(f"cannot read RSS config {str(path)!r}: {exc}") from exc
    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise RssConfigError(f"RSS config {str(path)!r} is not valid YAML: {exc}") from exc
    return parse_rss_config(data)


def resolve_rss_config_path(
    settings: Settings | None = None, explicit_path: str | Path | None = None
) -> Path | None:
    """Resolve owner RSS config path: explicit flag -> ``MI_RSS_FEEDS_CONFIG`` -> ``$MI_DATA_ROOT/etc/rss-feeds.yaml``."""
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.is_file():
            raise RssConfigError(f"RSS config file not found: {str(p)!r}")
        return p
    env_val = os.environ.get(RSS_CONFIG_ENV, "").strip()
    if env_val:
        p = Path(env_val)
        if not p.is_file():
            raise RssConfigError(f"{RSS_CONFIG_ENV} points to missing file: {str(p)!r}")
        return p
    if settings is not None:
        default_candidate = settings.data_root / DEFAULT_RSS_CONFIG_RELPATH
        if default_candidate.is_file():
            return default_candidate
    return None


def sync_rss_sources(engine: Engine, cfg: RssConfig) -> RssSyncResult:
    """Upsert owner-configured RSS feeds into ``sources`` (promoting ``tier-*`` stubs and preserving ``my_pick``)."""
    result = RssSyncResult()
    with session_factory(engine)() as session, session.begin():
        for entry in cfg.feeds.values():
            existing = session.scalar(select(Source).where(Source.slug == entry.slug))
            if existing is None:
                # Promote a matching tier-* stub if present
                by_name = session.scalar(
                    select(Source).where(func.lower(Source.name) == entry.name.lower())
                )
                if by_name is not None and (
                    (by_name.config or {}).get("stub") is True or by_name.source_type == "rss"
                ):
                    existing = by_name

            if existing is not None and existing.source_type in WEB_SOURCE_TYPES:
                # An RSS slug may overlap a web/pdf source (authenticated, public or flagged
                # ``stub``). Sync must never rewrite its type, URL or crawl config: the web
                # collector owns it. The feed needs an explicit distinct slug (e.g. ``_rss``).
                # Tier-only stubs are ``news`` rows (see the registry), which still promote.
                result.protected += 1
                continue

            new_cfg = entry.to_source_config()
            if existing is None:
                row = Source(
                    slug=entry.slug,
                    name=entry.name,
                    url=entry.url,
                    source_type="rss",
                    license_class=entry.license_class,
                    region_tags=list(entry.region_tags),
                    asset_tags=list(entry.asset_tags),
                    type_tags=list(entry.type_tags),
                    tier=entry.tier,
                    enabled=entry.enabled,
                    config=new_cfg,
                )
                session.add(row)
                session.flush()
                result.created += 1
            else:
                if (
                    existing.slug != entry.slug
                    and session.scalar(
                        select(Source.id).where(Source.slug == entry.slug, Source.id != existing.id)
                    )
                    is None
                ):
                    existing.slug = entry.slug
                existing.name = entry.name
                existing.url = entry.url
                existing.source_type = "rss"
                existing.license_class = entry.license_class
                existing.region_tags = list(entry.region_tags)
                existing.asset_tags = list(entry.asset_tags)
                existing.type_tags = list(entry.type_tags)
                existing.tier = entry.tier
                existing.enabled = entry.enabled
                preserved = {
                    k: v
                    for k, v in (existing.config or {}).items()
                    if k not in _OWNER_OPTIONAL_CONFIG_KEYS and k not in new_cfg
                }
                existing.config = {**preserved, **new_cfg}
                session.flush()
                result.updated += 1
            result.slugs.append(entry.slug)
    return result


# ---------------------------------------------------------------------------
# Feed XML parsing (RSS 2.0, Atom 1.0, RSS 1.0 / RDF) — XXE-safe via lxml
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedFeedItem:
    external_id: str
    title: str
    link: str | None
    summary_text: str
    raw_summary_html: str
    published_raw: str | None
    updated_raw: str | None
    authors: tuple[str, ...] = ()


def _localname(tag: object) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _child_text(elem: etree._Element, *local_names: str) -> str | None:
    targets = set(local_names)
    for child in elem:
        if _localname(child.tag) in targets:
            txt = "".join(child.itertext()).strip()
            if txt:
                return txt
    return None


def _strip_html_fragment(raw: str) -> str:
    if not raw:
        return ""
    unescaped = html.unescape(raw)
    if "<" in unescaped and ">" in unescaped:
        soup = BeautifulSoup(unescaped, "lxml")
        for bad in soup(["script", "style"]):
            bad.decompose()
        unescaped = soup.get_text("\n")
    return clean_text(unescaped)


def _decode_for_xml(content: bytes, header_charset: str | None) -> bytes:
    """Prepare XML bytes for ``lxml.etree.fromstring`` while honoring XML prolog or HTTP charset."""
    stripped = content.lstrip()
    if not stripped:
        raise FeedParseError("empty feed response")
    # If the XML prolog declares an encoding (e.g. windows-1251), lxml handles raw bytes natively.
    if _XML_ENCODING_RE.match(stripped[:200]):
        return stripped
    if header_charset:
        try:
            decoded = stripped.decode(header_charset)
            return decoded.encode("utf-8")
        except (LookupError, UnicodeDecodeError):
            pass
    try:
        stripped.decode("utf-8")
        return stripped
    except UnicodeDecodeError:
        return stripped.decode("windows-1251", errors="replace").encode("utf-8")


def parse_feed_xml(
    content: bytes,
    *,
    feed_url: str,
    header_charset: str | None = None,
) -> list[ParsedFeedItem]:
    """Parse RSS 2.0, Atom 1.0, or RSS 1.0/RDF XML bytes into :class:`ParsedFeedItem` entries."""
    prepared = _decode_for_xml(content, header_charset)
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
    try:
        root = etree.fromstring(prepared, parser=parser)
    except etree.XMLSyntaxError as exc:
        raise FeedParseError(f"XML syntax error: {exc}") from exc
    if root is None or not isinstance(root.tag, str):
        raise FeedParseError("empty or malformed XML document")

    root_name = _localname(root.tag).lower()
    if root_name == "rss":
        return _parse_rss_items(root, feed_url)
    if root_name == "feed":
        return _parse_atom_entries(root, feed_url)
    if root_name == "rdf":
        return _parse_rdf_items(root, feed_url)
    raise FeedParseError(f"response is not an RSS/Atom feed (root <{_localname(root.tag)}>)")


def _parse_rss_items(root: etree._Element, feed_url: str) -> list[ParsedFeedItem]:
    items: list[ParsedFeedItem] = []
    for elem in root.iter():
        if _localname(elem.tag) != "item":
            continue
        guid = _child_text(elem, "guid")
        link_raw = _child_text(elem, "link")
        link = _safe_feed_link(feed_url, link_raw)
        title = clean_line(_strip_html_fragment(_child_text(elem, "title") or "")) or ""
        encoded_body = _child_text(elem, "encoded")  # content:encoded
        desc = _child_text(elem, "description") or ""
        raw_html = encoded_body or desc
        summary_text = _strip_html_fragment(raw_html)
        pub_raw = _child_text(elem, "pubDate", "date", "published")
        updated_raw = _child_text(elem, "updated")
        author_raw = _child_text(elem, "creator", "author")
        authors = (clean_line(author_raw),) if author_raw and clean_line(author_raw) else ()
        ext_id = (
            guid
            or (canonical_url(link) if link else None)
            or sha256_text(f"{title}|{pub_raw or ''}|{summary_text[:120]}")[:16]
        )
        if not title and not summary_text:
            continue
        items.append(
            ParsedFeedItem(
                external_id=ext_id,
                title=title,
                link=link,
                summary_text=summary_text,
                raw_summary_html=raw_html,
                published_raw=pub_raw,
                updated_raw=updated_raw,
                authors=authors,
            )
        )
    return items


def _parse_atom_entries(root: etree._Element, feed_url: str) -> list[ParsedFeedItem]:
    entries: list[ParsedFeedItem] = []
    for elem in root:
        if _localname(elem.tag) != "entry":
            continue
        entry_id = _child_text(elem, "id")
        link: str | None = None
        fallback_link: str | None = None
        for child in elem:
            if _localname(child.tag) == "link":
                href = (child.get("href") or "").strip()
                if not href:
                    continue
                rel = (child.get("rel") or "alternate").strip().lower()
                resolved = _safe_feed_link(feed_url, href)
                if resolved is None:
                    continue
                if rel == "alternate":
                    link = resolved
                    break
                if fallback_link is None:
                    fallback_link = resolved
        if link is None:
            link = fallback_link

        title = clean_line(_strip_html_fragment(_child_text(elem, "title") or "")) or ""
        content_raw = _child_text(elem, "content")
        summary_raw = _child_text(elem, "summary") or ""
        raw_html = content_raw or summary_raw
        summary_text = _strip_html_fragment(raw_html)
        published_raw = _child_text(elem, "published")
        updated_raw = _child_text(elem, "updated")
        pub_primary = published_raw or updated_raw

        authors_list: list[str] = []
        for child in elem:
            if _localname(child.tag) == "author":
                name = _child_text(child, "name") or "".join(child.itertext()).strip()
                cleaned = clean_line(name)
                if cleaned and cleaned not in authors_list:
                    authors_list.append(cleaned)

        ext_id = (
            entry_id
            or (canonical_url(link) if link else None)
            or sha256_text(f"{title}|{pub_primary or ''}|{summary_text[:120]}")[:16]
        )
        if not title and not summary_text:
            continue
        entries.append(
            ParsedFeedItem(
                external_id=ext_id,
                title=title,
                link=link,
                summary_text=summary_text,
                raw_summary_html=raw_html,
                published_raw=pub_primary,
                updated_raw=updated_raw if published_raw else None,
                authors=tuple(authors_list),
            )
        )
    return entries


def _parse_rdf_items(root: etree._Element, feed_url: str) -> list[ParsedFeedItem]:
    items: list[ParsedFeedItem] = []
    for elem in root:
        if _localname(elem.tag) != "item":
            continue
        about = None
        for attr_k, attr_v in elem.attrib.items():
            if _localname(attr_k) == "about" and attr_v.strip():
                about = attr_v.strip()
                break
        link_raw = _child_text(elem, "link")
        link = _safe_feed_link(feed_url, link_raw)
        title = clean_line(_strip_html_fragment(_child_text(elem, "title") or "")) or ""
        encoded_body = _child_text(elem, "encoded")
        desc = _child_text(elem, "description") or ""
        raw_html = encoded_body or desc
        summary_text = _strip_html_fragment(raw_html)
        pub_raw = _child_text(elem, "date", "pubDate")
        author_raw = _child_text(elem, "creator")
        authors = (clean_line(author_raw),) if author_raw and clean_line(author_raw) else ()
        ext_id = (
            about
            or (canonical_url(link) if link else None)
            or sha256_text(f"{title}|{pub_raw or ''}|{summary_text[:120]}")[:16]
        )
        if not title and not summary_text:
            continue
        items.append(
            ParsedFeedItem(
                external_id=ext_id,
                title=title,
                link=link,
                summary_text=summary_text,
                raw_summary_html=raw_html,
                published_raw=pub_raw,
                updated_raw=None,
                authors=authors,
            )
        )
    return items


def _safe_feed_link(feed_url: str, raw_link: str | None) -> str | None:
    """Resolve an untrusted feed link, retaining only syntactically valid HTTP(S) URLs."""
    if not raw_link:
        return None
    try:
        resolved = urljoin(feed_url, raw_link.strip())
        parsed = urlparse(resolved)
    except ValueError:
        return None
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return None
    return resolved


# ---------------------------------------------------------------------------
# Full-text eligibility & junk-body checks
# ---------------------------------------------------------------------------


def _is_junk_article_body(text_val: str | None) -> bool:
    if not text_val:
        return True
    stripped = text_val.strip()
    if len(stripped) < _MIN_FULL_TEXT_CHARS:
        return True
    low = stripped.lower()
    return any(marker in low for marker in _JUNK_BODY_MARKERS)


def _full_text_allowed(
    source: SourceRef,
    item_url: str | None,
    *,
    fetch_full_text: bool,
    url_filter: UrlFilter,
) -> tuple[bool, str | None]:
    if not fetch_full_text:
        return False, None
    if source.license_class not in (LicenseClass.PUBLIC, LicenseClass.FREE_REGISTRATION):
        return False, f"license_{source.license_class.value}"
    if not item_url:
        return False, "missing_url"
    parsed = urlparse(item_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False, "invalid_scheme"
    host = parsed.hostname.lower()
    if "news.google." in host:
        return False, "aggregator_redirect"
    if not is_fetchable_page_url(item_url):
        return False, "not_fetchable_page"
    if not url_filter.allowed(item_url):
        return False, "url_filtered"
    return True, None


def _validate_article_destination(url: str) -> None:
    """Reject article and redirect destinations that resolve to non-public addresses."""
    parsed = urlparse(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError("article URL is not a valid HTTP(S) destination")
    resolve_public_addresses(
        parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)
    )


def _check_within(url: str, seconds: float) -> None:
    """:func:`_validate_article_destination` for at most ``seconds`` (a premium run's time
    left): its blocking DNS lookup runs on a helper thread and is abandoned once that time is up
    (:class:`BrowserRunDeadlineError`), so a slow resolver cannot hold the run past its end. The
    check only resolves and compares addresses; nothing of the collector runs on that thread."""
    if seconds <= 0:
        raise BrowserRunDeadlineError("run deadline reached before the destination check")
    outcome: list[BaseException | None] = []
    done = threading.Event()

    def check() -> None:
        try:
            _validate_article_destination(url)
            outcome.append(None)
        except BaseException as exc:  # handed to the waiting caller
            outcome.append(exc)
        finally:
            done.set()

    threading.Thread(target=check, name="mi-article-destination", daemon=True).start()
    if not done.wait(seconds):
        raise BrowserRunDeadlineError("run deadline reached during the destination check (DNS)")
    if outcome[0] is not None:
        raise outcome[0]


def _render_feed_entry_blob(
    *,
    source_slug: str,
    feed_url: str,
    item: ParsedFeedItem,
    body_text: str,
    lang: str | None,
) -> bytes:
    esc = html.escape
    lang_attr = f' lang="{esc(lang, quote=True)}"' if lang else ""
    link_attr = f' data-url="{esc(item.link, quote=True)}"' if item.link else ""
    lines = [
        "<!doctype html>",
        f'<html{lang_attr}><head><meta charset="utf-8"><title>{esc(item.title)}</title></head>',
        "<body>",
        (
            f'<article data-format="rss" data-source="{esc(source_slug, quote=True)}" '
            f'data-feed-url="{esc(feed_url, quote=True)}" '
            f'data-external-id="{esc(item.external_id, quote=True)}"{link_attr}>'
        ),
    ]
    if item.title:
        lines.append(f"<h1>{esc(item.title)}</h1>")
    for para in body_text.splitlines():
        if para.strip():
            lines.append(f"<p>{esc(para)}</p>")
    lines.append("</article></body></html>\n")
    return "\n".join(lines).encode("utf-8")


def _entry_sha(item: ParsedFeedItem) -> str:
    """The feed entry's fingerprint (``meta.feed_entry_sha``)."""
    return sha256_text(
        f"{item.external_id}|{item.title}|{item.link or ''}|"
        f"{item.summary_text}|{item.published_raw or ''}|{item.updated_raw or ''}"
    )


def _item_payload(item: ParsedFeedItem) -> dict[str, Any]:
    """A feed entry as stored JSON (``meta.premium_feed_item``; the feed's own text only)."""
    return {**asdict(item), "authors": list(item.authors)}


def _item_from_payload(payload: Any) -> ParsedFeedItem | None:
    if not isinstance(payload, Mapping):
        return None
    try:
        return ParsedFeedItem(**{**payload, "authors": tuple(payload.get("authors") or ())})
    except (TypeError, ValueError):
        return None


def _premium_attempts_exhausted(meta: Mapping[str, Any]) -> bool:
    return int(meta.get("premium_full_text_attempts") or 0) >= MAX_PREMIUM_ATTEMPTS


# ---------------------------------------------------------------------------
# RssCollector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RssRuntimeConfig:
    feed_url: str
    crawl: CrawlConfig
    min_host_interval_seconds: float
    jitter_seconds: float
    fetch_full_text: bool
    full_text_max_chars: int
    effective_config: Mapping[str, Any]
    item_link_allow: tuple[str, ...] = ()
    item_link_deny: tuple[str, ...] = ()
    premium: PremiumPolicy = field(default_factory=PremiumPolicy)

    def fingerprint(self) -> str:
        payload = {
            "feed_url": self.feed_url,
            "crawl": self.crawl.fingerprint(self.feed_url),
            "fetch_full_text": self.fetch_full_text,
            "full_text_max_chars": self.full_text_max_chars,
        }
        if self.item_link_allow or self.item_link_deny:
            payload["item_link_allow"] = self.item_link_allow
            payload["item_link_deny"] = self.item_link_deny
        if self.premium.enabled:
            # enabling it must re-read the feed (a 304 would never revisit owed items)
            payload["premium_full_text"] = self.premium.to_config()
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class RssCollector:
    """Poll one ``rss`` source politely, parse entries, optionally fetch full text, and store docs."""

    def __init__(
        self,
        engine: Engine,
        source: SourceRef,
        blobs: BlobStore,
        *,
        client: Fetcher | None = None,
        owner_config: RssConfig | None = None,
        now: Callable[[], datetime] | None = None,
        progress: Callable[[], None] | None = None,
        backfill: bool = False,
        premium_budget: PremiumBudget | None = None,
        playwright_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.engine = engine
        self.source = source
        self.blobs = blobs
        self._client = client
        # Premium full text: one session browser at a time, one budget per run (a worker may
        # share one budget across the deferred jobs of a source: see scheduler.work).
        self._premium_budget = premium_budget
        self._playwright_factory = playwright_factory
        self._premium_client: Fetcher | None = None
        self._premium_client_key: str | None = None
        self._premium_gates: dict[str, SessionGate] = {}
        self._premium_stopped: str | None = None
        self._premium_failure: str | None = None
        # An item still owed a premium fetch after this run (skipped or failed, retries left);
        # the run must then not acknowledge the feed (validators) or complete its job.
        self._premium_pending: str | None = None
        self._premium_owed: str | None = None
        # ... owed only because it was skipped (budget, session, browser, window): no attempt of
        # the article was made, so a deferred job is postponed, not failed (see scheduler.work).
        self._premium_skipped: str | None = None
        self._owner_config = owner_config
        self._now = now or (lambda: datetime.now(UTC))
        self._progress = progress or (lambda: None)
        self._backfill = backfill
        self._sessions = session_factory(engine)
        self._stats = VisitStats()
        self._url_filter = UrlFilter()
        self._url_index: DocumentUrlIndex | None = None

    @property
    def premium_budget(self) -> PremiumBudget | None:
        """This run's premium allowance (shared with later deferred jobs of the same worker)."""
        return self._premium_budget

    def _build_runtime_config(self) -> _RssRuntimeConfig:
        merged_cfg: dict[str, Any] = dict(self.source.config or {})
        override = (
            self._owner_config.match_source(self.source.slug, self.source.name)
            if self._owner_config is not None
            else None
        )
        if override is not None:
            merged_cfg = {
                k: v for k, v in merged_cfg.items() if k not in _OWNER_OPTIONAL_CONFIG_KEYS
            }
            merged_cfg.update(override.to_source_config())
            feed_url = override.url
        else:
            feed_url = str(merged_cfg.get("feed_url") or self.source.url or "").strip()

        if not feed_url:
            raise SourceConfigError("rss source has no feed url")
        parsed = urlparse(feed_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise SourceConfigError(f"invalid rss feed url {feed_url!r}")

        access_mode = str(merged_cfg.get("access_mode") or "public_http")
        if access_mode not in RSS_SUPPORTED_ACCESS_MODES:
            raise SourceConfigError(f"rss collector does not support access_mode {access_mode!r}")

        crawl = CrawlConfig.from_config(merged_cfg, feed_url)
        extract = merged_cfg.get("extract") or {}
        item_allow = tuple(extract.get("item_link_allow") or ())
        item_deny = tuple(extract.get("item_link_deny") or ())
        try:
            UrlFilter(item_allow, item_deny)
        except ValueError as exc:
            raise SourceConfigError(f"invalid feed item scope: {exc}") from exc

        raw_min = merged_cfg.get(
            "min_host_interval_seconds",
            merged_cfg.get("request_delay_seconds", DEFAULT_RSS_MIN_HOST_INTERVAL_SECONDS),
        )
        raw_jitter = merged_cfg.get("jitter_seconds", DEFAULT_RSS_JITTER_SECONDS)
        raw_max_chars = merged_cfg.get("full_text_max_chars", DEFAULT_FULL_TEXT_MAX_CHARS)
        try:
            min_interval = max(0.0, float(raw_min))
            # Default jitter applies when delay > 0 unless explicitly set to 0 in config
            if "jitter_seconds" not in merged_cfg and min_interval == 0.0:
                jitter = 0.0
            else:
                jitter = max(0.0, float(raw_jitter))
            max_chars = max(500, int(raw_max_chars))
        except (TypeError, ValueError) as exc:
            raise SourceConfigError(f"invalid rss timing config: {exc}") from exc

        premium = PremiumPolicy.from_config(
            merged_cfg.get("premium_full_text"), "premium_full_text"
        )
        return _RssRuntimeConfig(
            feed_url=feed_url,
            crawl=crawl,
            min_host_interval_seconds=min_interval,
            jitter_seconds=jitter,
            fetch_full_text=bool(merged_cfg.get("fetch_full_text", False)),
            full_text_max_chars=max_chars,
            effective_config=merged_cfg,
            item_link_allow=item_allow,
            item_link_deny=item_deny,
            premium=premium,
        )

    def _make_client(self, rt: _RssRuntimeConfig) -> Fetcher:
        cfg = rt.crawl
        try:
            if cfg.access_mode == "public_cffi":
                return CffiClient(
                    impersonate=cfg.impersonate,
                    user_agent=cfg.user_agent,
                    headers=cfg.headers,
                    header_origin=rt.feed_url,
                    delay_seconds=rt.min_host_interval_seconds,
                    jitter_seconds=rt.jitter_seconds,
                    timeout_seconds=cfg.timeout_seconds,
                    verify=cfg.verify_tls,
                    tls_trust=cfg.tls_trust,
                    data_root=self.blobs.data_root,
                )
            return PoliteClient(
                user_agent=cfg.user_agent,
                headers=cfg.headers,
                header_origin=rt.feed_url,
                delay_seconds=rt.min_host_interval_seconds,
                jitter_seconds=rt.jitter_seconds,
                timeout_seconds=cfg.timeout_seconds,
                verify=cfg.verify_tls,
                transport=scoped_transport(cfg.tls_trust, bundle_dir(self.blobs.data_root)),
            )
        except TlsTrustError as exc:
            raise SourceConfigError(f"tls_trust: {exc}") from exc

    @heavy
    def run_full_text(
        self,
        payload: dict,
        *,
        entry_sha: str | None = None,
        document_id: str | None = None,
        content_version: int | None = None,
    ) -> CollectResult:
        """Process a durable feed item without refetching the feed or its validators."""
        item = ParsedFeedItem(**payload)
        self._force_full_text = True
        self._annotation_refetch = (document_id, content_version) if document_id else None
        started = self._now()
        rt = self._build_runtime_config()
        self._url_filter = UrlFilter(rt.crawl.link_allow, rt.crawl.link_deny)
        if rt.premium.enabled and self._premium_budget is None:
            self._premium_budget = PremiumBudget(rt.premium)
        owns_client = self._client is None
        try:
            if owns_client:
                self._client = self._make_client(rt)
            # Superseded feed items must never replace the latest document revision.
            with self._sessions() as session:
                current = self._find_existing(session, item)
                signature = entry_sha or _entry_sha(item)
                stale = current is None or current.meta.get("feed_entry_sha") != signature
                if current is not None and self._annotation_refetch is not None:
                    stale = stale or self._annotation_refetch != (
                        str(current.id),
                        current.content_version,
                    )
            if not stale:
                stale = not self._process_item(item, rt=rt, expected_entry_sha=signature)
            error = "; ".join(self._stats.errors[:5]) or None
            # Skipped (budget, session, browser, window) or failed with retries left: the job is
            # not done, whatever fetch_full_text says. A skip made no attempt of the article: it
            # is postponed to the next run, never counted against the job's retries. So is a job
            # whose article was challenged: the challenge halts the source for this run (the
            # article's own attempt is counted on its document, see _process_item).
            postponed = not stale and (
                self._premium_skipped is not None or self._premium_stopped == PREMIUM_CHALLENGE
            )
            if not stale and self._premium_owed is not None:
                error = error or (
                    f"premium full text owed ({self._premium_owed}); retry at next due attempt"
                )
            requires_body = rt.fetch_full_text or self._annotation_refetch is not None
            if not stale and (requires_body or self._premium_failure is not None):
                with self._sessions() as session:
                    stored = self._find_existing(session, item)
                    if (
                        stored is not None
                        and _premium_attempts_exhausted(stored.meta)
                        and self._premium_candidate(item, rt)
                    ):
                        # A final challenge still halts this source and defers the job.
                        # At its next due slot, the spent article budget completes it.
                        if not postponed:
                            error = None
                    elif requires_body and (
                        stored is None or not stored.meta.get("full_text_fetched")
                    ):
                        error = error or "full-text body unavailable; retry at next due attempt"
            return CollectResult(
                self.source.slug,
                STATUS_SKIPPED if postponed else STATUS_ERROR if error else STATUS_OK,
                started,
                self._now(),
                self._stats,
                error,
            )
        except (LeaseLost, WindowClosed, SourceConfigError):
            raise
        except Exception as exc:
            # An error result (the job is failed and retried), never the exception itself: its
            # text, which the worker's caller would print, quotes the document a write failed on.
            error = self._log_failure("rss full-text job", exc)
            return CollectResult(
                self.source.slug, STATUS_ERROR, started, self._now(), self._stats, error
            )
        finally:
            try:
                self._close_premium_client()
            finally:
                if owns_client and self._client is not None:
                    self._client.close()
                    self._client = None

    def _apply_host_policy(
        self, url: str, rt: _RssRuntimeConfig, *, validated: bool = False
    ) -> None:
        if not validated:
            _validate_article_destination(url)
        if isinstance(self._client, (PoliteClient, CffiClient)):
            host = urlparse(url).hostname or ""
            self._client.ensure_host_policy(host, rt.min_host_interval_seconds, rt.jitter_seconds)

    @collector("rss")
    def run(self) -> CollectResult:
        started = self._now()
        self._url_index = None
        error: str | None = None
        owns_client = self._client is None
        try:
            rt = self._build_runtime_config()
            if not allowed():
                require_light_access(
                    "rss", self.source, mode=rt.crawl.access_mode, headers=rt.crawl.headers
                )
            self._stats.secrets = tuple(v for v in rt.crawl.headers.values() if v)
            self._url_filter = UrlFilter(rt.crawl.link_allow, rt.crawl.link_deny)
            if rt.premium.enabled and self._premium_budget is None:
                self._premium_budget = PremiumBudget(rt.premium)
            if self._client is None:
                self._client = self._make_client(rt)
            if hasattr(self._client, "set_user_agent"):
                self._client.set_user_agent(rt.crawl.user_agent)
            self._poll_feed(rt)
        except (LeaseLost, WindowClosed):
            raise
        except SourceConfigError as exc:
            error = self._redact(f"config: {exc}")
        except _FeedFailed as exc:
            error = self._redact(str(exc))[:MAX_ERROR_CHARS]
        except Exception as exc:
            error = self._log_failure("rss poll", exc)
        finally:
            try:
                self._close_premium_client()
            finally:
                if owns_client and self._client is not None:
                    self._client.close()

        finished = self._now()
        stats = self._stats
        if error is not None:
            status = STATUS_ERROR
        elif stats.errors:
            status = (
                STATUS_ERROR
                if stats.documents_seen == 0 and stats.not_modified == 0
                else STATUS_PARTIAL
            )
            error = "; ".join(stats.errors[:5]) + (
                f"; +{len(stats.errors) - 5} more" if len(stats.errors) > 5 else ""
            )
        else:
            status = STATUS_OK

        record_visit(
            self.engine,
            self.source.id,
            VisitOutcome(
                status=status,
                started_at=started,
                finished_at=finished,
                pages_fetched=stats.pages_fetched,
                not_modified=stats.not_modified,
                documents_seen=stats.documents_seen,
                documents_new=stats.documents_new,
                error=error,
            ),
        )
        return CollectResult(self.source.slug, status, started, finished, stats, error)

    def _redact(self, value: str) -> str:
        return redact_text(value, self._stats.secrets)

    def _log_failure(self, what: str, exc: Exception) -> str:
        """Log a failed run and return its error text. Neither carries a database error's text:
        a failed write quotes the document (SQLAlchemy lists the statement's parameters,
        Postgres the failing row), a premium article's text included (``failure_detail``);
        the stack is logged as frames only."""
        detail = self._redact(failure_detail(exc, self._stats.secrets))
        log.error("%s of %s failed: %s\n%s", what, self.source.slug, detail, traceback_frames(exc))
        return detail[:MAX_ERROR_CHARS]

    def _poll_feed(self, rt: _RssRuntimeConfig) -> None:
        assert self._client is not None
        feed_key = canonical_url(rt.feed_url)
        cfg_sha = rt.fingerprint()
        validators: Validators | None = None
        with self._sessions() as session:
            known = session.get(FetchState, (self.source.id, feed_key))
            if known is not None and known.config_sha == cfg_sha:
                validators = Validators(known.etag, known.last_modified)

        item_filter = UrlFilter(rt.item_link_allow, rt.item_link_deny)
        self._progress()
        try:
            response = self._client.get(
                rt.feed_url,
                validators if validators else None,
                validate_url=lambda url: self._apply_host_policy(url, rt),
            )
        except (httpx.HTTPError, UnicodeError, ValueError) as exc:
            challenge = _feed_challenge(exc)
            if challenge is not None:
                # The publisher challenged the feed request itself: no session request for this
                # source in this run (nor in a later job of the same worker), owed items included.
                self._halt_premium(PREMIUM_CHALLENGE)
            # Owed premium items do not depend on the feed (their articles are elsewhere).
            self._process_owed_premium(rt, {}, item_filter)
            raise _FeedFailed(f"feed {rt.feed_url}: {challenge or exc}") from exc

        now = self._now()
        if response.not_modified:
            self._stats.not_modified += 1
            # Owed premium items are retried from storage: an unchanged feed does not skip them.
            self._process_owed_premium(rt, {}, item_filter)
            missing_blobs = self._find_missing_source_blobs()
            if missing_blobs:
                self._stats.errors.append(
                    f"{missing_blobs} archived RSS blob(s) are missing; forcing a full feed fetch"
                )
            self._save_feed_state(
                feed_key,
                response,
                cfg_sha=cfg_sha,
                fetched_at=now,
                preserve_validators=None if missing_blobs else validators,
                clear_validators=bool(missing_blobs) or self._premium_owed is not None,
            )
            return

        self._stats.pages_fetched += 1
        charset = None
        ctype = response.headers.get("content-type", "")
        if "charset=" in ctype:
            charset = ctype.split("charset=", 1)[1].split(";")[0].strip(' "')
        try:
            items = parse_feed_xml(
                response.content, feed_url=response.final_url, header_charset=charset
            )
        except FeedParseError as exc:
            # Not a feed: possibly a challenge page answered with 200, a challenge all the same.
            vendor = detect_bot_challenge(response.status_code, response.text, response.headers)
            challenge = (
                BotChallengeError(vendor, response.final_url, response.status_code)
                if vendor
                else None
            )
            if challenge is not None:
                self._halt_premium(PREMIUM_CHALLENGE)
            self._process_owed_premium(rt, {}, item_filter)
            raise _FeedFailed(f"feed {rt.feed_url}: {challenge or exc}") from exc

        listed = [item for item in items if self._in_item_scope(item, rt, item_filter)]
        # Owed premium items first (oldest first, so new items cannot starve them), then the
        # rest of the feed in its own order.
        retried = self._process_owed_premium(
            rt, {item.external_id: item for item in listed}, item_filter
        )
        for item in listed:
            if item.external_id in retried:
                continue
            self._progress()
            self._process_item(item, rt=rt)

        if self._premium_owed is not None:
            # A 304 would never revisit the items still owed a premium fetch (budget, session,
            # browser): the next run re-reads the feed instead of acknowledging it.
            log.info(
                "%s: premium full text still owed (%s); feed validators not kept",
                self.source.slug,
                self._premium_owed,
            )
        self._save_feed_state(
            feed_key,
            response,
            cfg_sha=cfg_sha,
            fetched_at=self._now(),
            preserve_validators=None,
            clear_validators=self._premium_owed is not None,
        )

    @staticmethod
    def _in_item_scope(item: ParsedFeedItem, rt: _RssRuntimeConfig, item_filter: UrlFilter) -> bool:
        return not (
            (rt.item_link_allow and not item.link)
            or (item.link and not item_filter.allowed(item.link))
        )

    def _process_owed_premium(
        self,
        rt: _RssRuntimeConfig,
        listed: Mapping[str, ParsedFeedItem],
        item_filter: UrlFilter,
    ) -> set[str]:
        """Retry the items still owed a premium fetch, oldest first. Returns their external ids.

        Owed work lives on the stored document (its feed entry, ``meta.premium_feed_item``), not
        in the feed: an item the feed has rotated out, a 304 or a failing feed never strands it.
        An item the feed still lists is processed from its current entry; any other from the
        stored one, fenced on that entry's fingerprint. Once nothing more can be fetched in this
        run (budget, browser, challenge, window), the rest stays owed for the next run."""
        retried: set[str] = set()
        if not rt.premium.enabled or self.source.license_class is not LicenseClass.PREMIUM:
            return retried
        for stored in self._owed_premium_items(rt):
            stop = self._premium_stopped or (
                self._premium_budget.exhausted() if self._premium_budget is not None else None
            )
            if stop is None and not allowed():
                stop = "night_window"
            if stop is not None:
                self._premium_owed = self._premium_owed or stop
                self._premium_skipped = self._premium_skipped or stop
                break
            item = listed.get(stored.external_id)
            if item is None and not self._in_item_scope(stored, rt, item_filter):
                continue
            self._progress()
            if item is None:
                self._process_item(stored, rt=rt, expected_entry_sha=_entry_sha(stored))
            else:
                self._process_item(item, rt=rt)
            retried.add(stored.external_id)
        return retried

    def _owed_premium_items(self, rt: _RssRuntimeConfig) -> list[ParsedFeedItem]:
        """The stored feed entries still owed a premium fetch, oldest document first."""
        with self._sessions() as session:
            rows = session.execute(
                select(
                    Document.meta[PREMIUM_ITEM_KEY],
                    Document.meta["feed_entry_sha"].astext,
                    Document.meta["premium_full_text_attempts"].astext,
                )
                .where(
                    Document.source_id == self.source.id,
                    Document.meta.has_key(PREMIUM_ITEM_KEY),
                    not_premium_body(Document.meta),
                )
                .order_by(Document.first_seen_at, Document.id)
            ).all()
        owed: list[ParsedFeedItem] = []
        for payload, entry_sha, attempts in rows:
            try:
                if int(attempts or 0) >= MAX_PREMIUM_ATTEMPTS:
                    continue
            except ValueError:
                continue
            item = _item_from_payload(payload)
            # A later write of the document from another entry supersedes this one's debt.
            if item is None or _entry_sha(item) != entry_sha:
                continue
            if self._premium_candidate(item, rt):
                owed.append(item)
        return owed

    def _save_feed_state(
        self,
        url_key: str,
        response: HttpResponse,
        *,
        cfg_sha: str,
        fetched_at: datetime,
        preserve_validators: Validators | None,
        clear_validators: bool = False,
    ) -> None:
        etag = (
            None
            if clear_validators
            else response.validators.etag
            or (preserve_validators.etag if preserve_validators else None)
        )
        last_mod = (
            None
            if clear_validators
            else response.validators.last_modified
            or (preserve_validators.last_modified if preserve_validators else None)
        )
        content_sha = None if response.not_modified else sha256_bytes(response.content)
        with self._sessions() as session, session.begin():
            values: dict[str, Any] = {
                "source_id": self.source.id,
                "url_key": url_key,
                "etag": etag,
                "last_modified": last_mod,
                "content_sha256": content_sha,
                "config_sha": cfg_sha,
                "last_status_code": response.status_code,
                "last_fetched_at": fetched_at,
            }
            update_set: dict[str, Any] = {
                "etag": etag,
                "last_modified": last_mod,
                "config_sha": cfg_sha,
                "last_status_code": response.status_code,
                "last_fetched_at": fetched_at,
                "updated_at": fetched_at,
            }
            if content_sha is not None:
                update_set["content_sha256"] = content_sha
            session.execute(
                pg_insert(FetchState)
                .values(**values)
                .on_conflict_do_update(
                    index_elements=["source_id", "url_key"],
                    set_=update_set,
                )
            )

    def _process_item(
        self, item: ParsedFeedItem, *, rt: _RssRuntimeConfig, expected_entry_sha: str | None = None
    ) -> bool:
        """Return false when a queued revision was superseded before its write."""
        self._premium_failure = None
        self._premium_pending = None
        try:
            return self._process_item_inner(item, rt=rt, expected_entry_sha=expected_entry_sha)
        finally:
            attempts = None
            if self._premium_failure is not None:
                attempts = self._record_premium_attempt(item, self._premium_failure)
            if self._premium_pending is not None and (
                attempts is None or attempts < MAX_PREMIUM_ATTEMPTS
            ):
                self._premium_owed = self._premium_owed or self._premium_pending
                if self._premium_failure is None:  # skipped: no attempt of the article made
                    self._premium_skipped = self._premium_skipped or self._premium_pending

    def _process_item_inner(
        self, item: ParsedFeedItem, *, rt: _RssRuntimeConfig, expected_entry_sha: str | None = None
    ) -> bool:
        now = self._now()
        annotation_refetch = getattr(self, "_annotation_refetch", None)
        entry_sha = expected_entry_sha if annotation_refetch else _entry_sha(item)
        ft_allowed, ft_skip_reason = _full_text_allowed(
            self.source,
            item.link,
            fetch_full_text=rt.fetch_full_text,
            url_filter=self._url_filter,
        )
        premium = self._premium_candidate(item, rt)
        if premium:
            ft_allowed, ft_skip_reason = True, None
            if not allowed():
                # Owed items are retried by a night worker inside its shared source budget.
                ft_allowed, ft_skip_reason = False, "night_window"

        defer_full_text = ft_allowed and not allowed()
        if defer_full_text:
            ft_allowed, ft_skip_reason = False, "night_window"

        # Fast-path check: if this item was already stored with identical feed payload and
        # we don't owe a newly-enabled full-text attempt, skip without touching disk or network.
        with self._sessions() as session:
            existing_probe = self._find_existing(session, item)
            if premium and ft_allowed:
                ft_allowed, ft_skip_reason = self._premium_gate(item, rt, existing_probe)
            premium_owed = premium and not (
                existing_probe is not None
                and (
                    is_premium_body(existing_probe.meta)
                    or _premium_attempts_exhausted(existing_probe.meta)
                )
            )
            if premium_owed and not ft_allowed:
                # Budget, session, browser or window: still owed, before any early return.
                self._premium_pending = ft_skip_reason or "premium_skipped"
            # An owed item keeps its feed entry on the document (written with feed_entry_sha), so
            # later runs retry it from storage even once the feed no longer lists it.
            owed_meta = {PREMIUM_ITEM_KEY: _item_payload(item)} if premium_owed else {}
            if (
                not defer_full_text
                and existing_probe is not None
                and existing_probe.meta.get("feed_entry_sha") == entry_sha
                and existing_probe.blob_sha
                and self.blobs.path_for(existing_probe.blob_sha).is_file()
                and all(existing_probe.meta.get(k) == v for k, v in owed_meta.items())
            ):
                already_tried_ft = bool(
                    existing_probe.meta.get("full_text_attempted")
                ) and not getattr(self, "_force_full_text", False)
                if not ft_allowed or already_tried_ft:
                    self._stats.documents_seen += 1
                    self._stats.documents_unchanged += 1
                    return True

        default_tz = resolve_publisher_timezone(self.source.slug, rt.effective_config)
        cfg_lang = rt.crawl.language

        full_text_fetched = False
        full_text_fallback = ft_skip_reason
        article_bytes: bytes | None = None
        article_mime: str | None = None
        article_final_url: str | None = None
        extracted_body: str | None = None
        html_authors: list[str] = []

        if ft_allowed and item.link:
            assert self._client is not None
            try:
                fetcher = self._client
                if premium:
                    assert self._premium_budget is not None
                    self._premium_budget.start()
                    fetcher = self._premium_fetcher(item.link, rt)
                    self._premium_budget.spend()
                budget = self._premium_budget if premium else None
                art_resp = fetcher.get(
                    item.link,
                    validate_url=lambda url: self._validate_article_hop(url, rt, budget=budget),
                )
                if art_resp.content_type not in {"text/html", "application/xhtml+xml"}:
                    full_text_fallback = "non_html_content"
                    art_resp = None
                if art_resp is None:
                    raise _NonHtmlArticle("article response is not HTML")
                vendor = detect_bot_challenge(art_resp.status_code, art_resp.text, art_resp.headers)
                if vendor:
                    raise BotChallengeError(vendor, art_resp.final_url, art_resp.status_code)
                self._stats.pages_fetched += 1
                art_charset = None
                art_ctype = art_resp.headers.get("content-type", "")
                if "charset=" in art_ctype:
                    art_charset = art_ctype.split("charset=", 1)[1].split(";")[0].strip(' "')
                parsed_html = parse_html(
                    art_resp.content,
                    url=art_resp.final_url,
                    now=now,
                    header_charset=art_charset,
                    fallback_title=item.title or None,
                    default_lang=cfg_lang,
                    default_tz=default_tz,
                )
                candidate_text = clean_text(parsed_html.text) if parsed_html.text else None
                stub = (
                    detect_paywall_stub(art_resp.text, candidate_text or "")
                    if premium and candidate_text
                    else None
                )
                if stub is not None:
                    full_text_fallback = "premium_paywall_stub"
                    self._premium_failure = f"paywall marker ({stub})"
                elif candidate_text and not _is_junk_article_body(candidate_text):
                    extracted_body = candidate_text[: rt.full_text_max_chars]
                    article_bytes = art_resp.content
                    article_mime = art_resp.content_type or "text/html"
                    article_final_url = art_resp.final_url
                    html_authors = list(parsed_html.authors)
                    full_text_fetched = True
                    full_text_fallback = None
                else:
                    full_text_fallback = "junk_or_empty_body"
                    if premium:
                        self._premium_failure = full_text_fallback
            except BotChallengeError as exc:
                message = self._redact(str(exc))
                self._stats.errors.append(message)
                log.warning("full-text challenge for %s: %s", redact_url(item.link), message)
                if not premium:
                    raise
                # The feed's summaries are still stored; no further session request this run
                # (nor in a later job of the same worker: the halt is on the shared budget).
                self._halt_premium(PREMIUM_CHALLENGE)
                full_text_fallback = PREMIUM_CHALLENGE
                # The article was requested and refused: a failed attempt of it, so its retries
                # stay bounded. Owed items are retried oldest first; uncounted, an article the
                # publisher keeps challenging would take the first fetch of every run for ever.
                self._premium_failure = PREMIUM_CHALLENGE
            except _NonHtmlArticle:
                pass
            except BrowserRunDeadlineError:
                # max_seconds ran out during pacing, the slot wait, launch or navigation:
                # nothing of this item is kept and the run takes no further premium fetch.
                self._premium_stopped = SKIP_TIME_BUDGET
                full_text_fallback = SKIP_TIME_BUDGET
            except BrowserUnavailableError as exc:
                # Memory pressure, a busy browser cap, a missing Chromium: no premium fetch for
                # the rest of this run. Transient refusals are not source errors.
                self._premium_stopped = "premium_browser_unavailable"
                full_text_fallback = "premium_browser_unavailable"
                message = self._redact(str(exc))
                if isinstance(exc, (BrowserMemoryPressureError, BrowserBusyError)):
                    log.warning("premium full text skipped for this run: %s", message)
                else:
                    self._stats.errors.append(message)
            except Exception as exc:
                message = self._redact(f"{type(exc).__name__}: {exc}")
                self._stats.errors.append(message)
                log.info(
                    "full-text fallback to RSS summary for %s: %s",
                    redact_url(item.link),
                    message,
                )
                full_text_fallback = "fetch_error"
                if premium:
                    self._premium_failure = full_text_fallback

        if premium_owed and ft_allowed and not full_text_fetched and full_text_fallback:
            self._premium_pending = full_text_fallback  # failed now; retried while attempts last

        # Compose clean_text (prefer extracted full-text body, fall back to RSS summary + title)
        chosen_body = extracted_body or item.summary_text
        if chosen_body:
            if item.title and not chosen_body.lower().startswith(item.title.lower()):
                final_text = clean_text(f"{item.title}\n\n{chosen_body}")
            else:
                final_text = clean_text(chosen_body)
        else:
            final_text = clean_text(item.title)
        if not final_text:
            return True

        lang = cfg_lang
        if not lang:
            lang = "ru" if _CYRILLIC_RE.search(final_text) else "en"

        if article_bytes is not None:
            blob_bytes = article_bytes
            blob_mime = article_mime or "text/html"
        else:
            blob_bytes = _render_feed_entry_blob(
                source_slug=self.source.slug,
                feed_url=rt.feed_url,
                item=item,
                body_text=final_text,
                lang=lang,
            )
            blob_mime = "text/html"

        doc_url = article_final_url or item.link
        authors = list(item.authors) or html_authors

        with self._sessions() as session, session.begin():
            # Serialize RSS persistence for this source, including first capture and URL
            # aliases. Never hold the lock during article I/O. Every feed/full-text writer
            # takes it, so the fingerprint comparison fences the subsequent write.
            session.execute(select(Source.id).where(Source.id == self.source.id).with_for_update())
            existing = self._find_existing(session, item)
            if expected_entry_sha is not None and (
                existing is None or existing.meta.get("feed_entry_sha") != expected_entry_sha
            ):
                return False
            if annotation_refetch is not None:
                if existing is None or annotation_refetch != (
                    str(existing.id),
                    existing.content_version,
                ):
                    return False
                if not full_text_fetched:
                    return True  # keep the existing teaser and retry the queued request
            if defer_full_text:
                from mi.db import queue

                # Capture and its full-text obligation commit or roll back together, even
                # on metadata-only/unchanged paths below. A 304 cannot strand owed work.
                queue.enqueue(
                    session,
                    "collect.rss-fulltext",
                    {
                        "source_id": str(self.source.id),
                        "slug": self.source.slug,
                        "item": asdict(item),
                    },
                    idempotency_key=f"rss-fulltext:{self.source.id}:{entry_sha}",
                    run_after=runtime_window().next_start(utc_now()),
                    window_deferred=True,
                    max_attempts=200,
                )

            prior = existing
            preserve_full_text = bool(
                prior is not None
                and (prior.meta.get("full_text_fetched") or prior.meta.get("has_article_body"))
                and not full_text_fetched
            )
            premium_body = premium and full_text_fetched  # read through the stored session
            if preserve_full_text:
                final_text = prior.clean_text
                text_hash = prior.text_sha256
                blob_exists = bool(prior.blob_sha and self.blobs.path_for(prior.blob_sha).is_file())
                blob_sha = prior.blob_sha if blob_exists else None
                doc_url = prior.url or doc_url
                if blob_exists:
                    blob_bytes = None
                    blob_mime = None
                else:
                    blob_bytes = _render_feed_entry_blob(
                        source_slug=self.source.slug,
                        feed_url=rt.feed_url,
                        item=item,
                        body_text=final_text,
                        lang=lang,
                    )
                    blob_mime = "text/html"
            else:
                text_hash = sha256_text(final_text)
                blob_sha = None

            first_seen_at = existing.first_seen_at if existing is not None else now
            published_at, confidence, pub_tz, date_only = self._resolve_item_published(
                item.published_raw,
                default_tz=default_tz,
                first_seen_at=first_seen_at,
                now=now,
            )
            edited_from_feed = self._resolve_item_updated(
                item.updated_raw,
                published_at=published_at,
                default_tz=default_tz,
                first_seen_at=first_seen_at,
                now=now,
            )

            if annotation_refetch is not None and existing is not None:
                published_at = existing.published_at
                confidence = existing.published_at_confidence
                pub_tz = existing.published_at_tz
                date_only = existing.meta.get("published_at_date_only", False)

            if (
                preserve_full_text
                and existing is not None
                and blob_sha
                and self.blobs.path_for(blob_sha).is_file()
            ):
                # Keep the old payload fingerprint after a failed enabled fetch so the
                # next poll retries it. A disabled fetch can safely acknowledge metadata.
                # An owed premium entry is stored with its fingerprint (retried from storage).
                if not ft_allowed or owed_meta:
                    existing.meta = {**existing.meta, "feed_entry_sha": entry_sha, **owed_meta}
                self._stats.documents_seen += 1
                self._stats.documents_unchanged += 1
                return True

            if (
                existing is not None
                and existing.text_sha256 == text_hash
                and existing.blob_sha
                and self.blobs.path_for(existing.blob_sha).is_file()
            ):
                existing.meta = {
                    **existing.meta,
                    "feed_entry_sha": entry_sha,
                    **owed_meta,
                    **(
                        {"full_text_fetched": True, "full_text_attempted": True}
                        if full_text_fetched
                        else {}
                    ),
                    **(premium_body_meta() if premium_body else {}),
                }
                self._stats.documents_seen += 1
                self._stats.documents_unchanged += 1
                return True

            if blob_sha is None:
                blob_sha = self.blobs.put(session, blob_bytes, blob_mime)
            if existing is not None and existing.text_sha256 == text_hash:
                existing.blob_sha = blob_sha
                existing.meta = {**existing.meta, "feed_entry_sha": entry_sha, **owed_meta}
                self._stats.documents_seen += 1
                self._stats.documents_unchanged += 1
                return True
            if existing is not None and existing.blob_sha == blob_sha:
                if existing.meta.get("feed_entry_sha") != entry_sha or any(
                    existing.meta.get(k) != v for k, v in owed_meta.items()
                ):
                    existing.meta = {**existing.meta, "feed_entry_sha": entry_sha, **owed_meta}
                self._stats.documents_seen += 1
                self._stats.documents_unchanged += 1
                return True

            cluster_id = assign_story_cluster(
                session,
                title=item.title or None,
                clean_text=final_text,
                published_at=published_at,
                first_seen_at=first_seen_at,
                ingested_at=now,
                blob_sha=blob_sha,
                exclude_doc_id=existing.id if existing is not None else None,
            )

            meta: dict[str, Any] = {
                "collector": "rss",
                "external_id": item.external_id,
                "feed_url": rt.feed_url,
                "feed_entry_sha": entry_sha,
                "untrusted_content": True,
                "license_class": self.source.license_class.value,
                "full_text_fetched": full_text_fetched,
                "full_text_attempted": full_text_fetched,
            }
            if full_text_fallback:
                meta["full_text_fallback_reason"] = full_text_fallback
            meta.update(owed_meta)
            if premium_body:
                meta.update(premium_body_meta())
            if doc_url:
                try:
                    meta["canonical_url"] = canonical_url(doc_url)
                except Exception:
                    meta["canonical_url"] = doc_url
            if item.link:
                try:
                    meta["feed_link"] = canonical_url(item.link)
                except Exception:
                    meta["feed_link"] = item.link
            if item.published_raw:
                meta["published_at_raw"] = item.published_raw
            if date_only:
                meta["published_at_date_only"] = True
            if pub_tz:
                meta["published_at_tz"] = pub_tz
            if self._backfill:
                meta["backfill"] = True

            text_hash = sha256_text(final_text)

            if existing is None:
                doc = Document(
                    source_id=self.source.id,
                    blob_sha=blob_sha,
                    url=doc_url,
                    title=item.title or None,
                    lang=lang,
                    authors=authors,
                    doc_type="news",
                    published_at=published_at,
                    published_at_confidence=confidence,
                    published_at_tz=pub_tz,
                    first_seen_at=first_seen_at,
                    ingested_at=now,
                    available_at=now,
                    edited_at=edited_from_feed,
                    content_version=1,
                    story_cluster_id=cluster_id,
                    text_sha256=text_hash,
                    clean_text=final_text,
                    backfill=self._backfill,
                    meta=meta,
                )
                session.add(doc)
                session.flush()
                sync_document_chunks(session, doc.id, final_text)
                outcome = "new"
            else:
                prev_version = int(existing.content_version or 1)
                revisions = append_revision(
                    existing.meta.get("revisions"),
                    build_revision_entry(
                        version=prev_version,
                        blob_sha=existing.blob_sha,
                        text_sha256=existing.text_sha256,
                        superseded_at=now,
                        published_at=existing.published_at,
                        edited_at=existing.edited_at,
                        ingested_at=existing.ingested_at,
                    ),
                    max_revisions=MAX_REVISIONS,
                )
                previous_shas = [
                    *existing.meta.get("previous_blob_shas", []),
                    *([existing.blob_sha] if existing.blob_sha else []),
                ]
                existing.blob_sha = blob_sha
                existing.url = doc_url or existing.url
                existing.title = item.title or existing.title
                existing.lang = lang or existing.lang
                existing.authors = authors or existing.authors
                if published_at is not None:
                    existing.published_at = published_at
                    existing.published_at_confidence = confidence
                    existing.published_at_tz = pub_tz
                existing.edited_at = edited_from_feed or now
                existing.ingested_at = now
                existing.available_at = max(existing.available_at, now)
                existing.content_version = prev_version + 1
                existing.story_cluster_id = cluster_id
                existing.text_sha256 = text_hash
                existing.clean_text = final_text
                existing.backfill = existing.backfill or self._backfill
                existing.meta = keep_premium_provenance(
                    existing.meta,
                    {
                        **existing.meta,
                        **meta,
                        "previous_blob_shas": previous_shas,
                        "revisions": revisions,
                    },
                )
                session.flush()
                sync_document_chunks(session, existing.id, final_text)
                outcome = "updated"

            stored = doc if outcome == "new" else existing
            if self._url_index is not None:
                self._url_index.add(stored.id, stored.url, item.link)

        self._stats.documents_seen += 1
        if outcome == "new":
            self._stats.documents_new += 1
        else:
            self._stats.documents_updated += 1
        return True

    # -- premium full text (mi.collectors.premium) ---------------------------------------------

    def _premium_candidate(self, item: ParsedFeedItem, rt: _RssRuntimeConfig) -> bool:
        """A premium source's item whose link is on a stored-session host, when enabled."""
        return (
            rt.premium.enabled
            and self.source.license_class is LicenseClass.PREMIUM
            and premium_article_link(item.link, self._url_filter)
        )

    def _premium_gate(
        self, item: ParsedFeedItem, rt: _RssRuntimeConfig, existing: Document | None
    ) -> tuple[bool, str | None]:
        """Whether this run may spend a premium fetch on ``item`` now (no side effects)."""
        if self._premium_stopped is not None:
            return False, self._premium_stopped
        if existing is not None and is_premium_body(existing.meta):
            # Stored once: a feed edit or a forced deferred job never spends budget re-reading
            # it (the stored body is preserved when the entry's metadata changes).
            return False, None
        if existing is not None and _premium_attempts_exhausted(existing.meta):
            return False, "premium_attempts_exhausted"
        assert self._premium_budget is not None
        spent = self._premium_budget.exhausted()
        if spent is not None:
            return False, spent
        key = session_key(item.link)
        assert key is not None and item.link is not None
        gate = self._premium_gates.get(key)
        if gate is None:
            gate = session_gate(self.blobs.data_root, item.link, rt.premium)
            self._premium_gates[key] = gate
            if not gate.usable:
                # Skipped cleanly: no browser, no error; the summary is stored and the item
                # stays owed for a later run.
                log.info(
                    "premium full text for %s skipped this run: %s (%s)",
                    self.source.slug,
                    gate.skip_reason,
                    gate.detail,
                )
        if not gate.usable:
            return False, gate.skip_reason
        return True, None

    def _halt_premium(self, reason: str) -> None:
        """No further session request for this source in this run. The halt is kept on the
        premium budget, which a worker shares across all its jobs of the source (feed poll and
        deferred jobs, see :func:`mi.collectors.scheduler.work`), so none of them makes one
        either."""
        self._premium_stopped = reason
        if self._premium_budget is not None:
            self._premium_budget.halt(reason)

    def _premium_fetcher(self, url: str, rt: _RssRuntimeConfig) -> Fetcher:
        """The session browser for ``url``'s host; at most one is open at a time."""
        key = session_key(url)
        if self._premium_client is not None and self._premium_client_key == key:
            return self._premium_client
        self._close_premium_client()
        gate = self._premium_gates[str(key)]
        assert gate.info is not None
        self._premium_client = premium_browser(
            self.blobs.data_root,
            url,
            gate.info,
            timeout_seconds=rt.crawl.timeout_seconds,
            delay_seconds=rt.min_host_interval_seconds,
            user_agent=None,  # the browser's own UA: the session was captured with it
            playwright_factory=self._playwright_factory,
            budget=self._premium_budget,  # max_seconds also ends a fetch in progress
        )
        self._premium_client_key = key
        return self._premium_client

    def _close_premium_client(self) -> None:
        client, self._premium_client, self._premium_client_key = self._premium_client, None, None
        if client is not None:
            client.close()

    def _record_premium_attempt(self, item: ParsedFeedItem, reason: str) -> int | None:
        """Count a failed premium fetch on the stored item (bounded retries across runs)."""
        with self._sessions() as session, session.begin():
            session.execute(select(Source.id).where(Source.id == self.source.id).with_for_update())
            doc = self._find_existing(session, item)
            if doc is None:
                return None
            attempts = int(doc.meta.get("premium_full_text_attempts") or 0) + 1
            doc.meta = {
                **doc.meta,
                "premium_full_text_attempts": attempts,
                "premium_full_text_last_failure": reason[:200],
            }
        log.info(
            "premium full text for %s failed (%s); attempt %d/%d",
            redact_url(item.link or ""),
            reason,
            attempts,
            MAX_PREMIUM_ATTEMPTS,
        )
        return attempts

    def _find_existing(self, session: Session, item: ParsedFeedItem) -> Document | None:
        doc = session.scalars(
            select(Document).where(
                Document.source_id == self.source.id,
                Document.meta["external_id"].astext == item.external_id,
            )
        ).first()
        if doc is None and item.link:
            if self._url_index is None:
                self._url_index = DocumentUrlIndex(session, self.source.id)
            doc = self._url_index.find(session, item.link)
        return doc

    def _find_missing_source_blobs(self) -> int:
        with self._sessions() as session:
            shas = session.scalars(
                select(Document.blob_sha).where(
                    Document.source_id == self.source.id,
                    Document.blob_sha.is_not(None),
                )
            )
            return sum(not self.blobs.path_for(sha).is_file() for sha in shas)

    def _validate_article_hop(
        self, url: str, rt: _RssRuntimeConfig, *, budget: PremiumBudget | None = None
    ) -> None:
        """Check an article URL or a redirect hop before it is contacted. A premium fetch's
        check (its DNS lookup included) ends with the run's ``max_seconds`` (``budget``)."""
        if budget is not None:
            _check_within(url, budget.remaining_seconds())
            self._apply_host_policy(url, rt, validated=True)
        else:
            self._apply_host_policy(url, rt)
        if not self._url_filter.allowed(url):
            raise ValueError("article redirect destination is outside the feed URL policy")

    @staticmethod
    def _resolve_item_published(
        raw: str | None,
        *,
        default_tz: str | None,
        first_seen_at: datetime,
        now: datetime,
    ) -> tuple[datetime | None, PublishedAtConfidence, str | None, bool]:
        if not raw or not raw.strip():
            return None, PublishedAtConfidence.UNKNOWN, None, False
        parsed = parse_timestamp_with_provenance(raw, default_tz=default_tz)
        if parsed is None:
            return None, PublishedAtConfidence.UNKNOWN, None, False
        upper = min(now, first_seen_at) + PUBLISHED_AT_FUTURE_SLACK
        if not (MIN_PUBLISHED_AT <= parsed.value <= upper):
            return None, PublishedAtConfidence.UNKNOWN, None, False
        confidence = (
            PublishedAtConfidence.MEDIUM if parsed.date_only else PublishedAtConfidence.HIGH
        )
        return parsed.value, confidence, parsed.tz_provenance, parsed.date_only

    @staticmethod
    def _resolve_item_updated(
        raw: str | None,
        *,
        published_at: datetime | None,
        default_tz: str | None,
        first_seen_at: datetime,
        now: datetime,
    ) -> datetime | None:
        if not raw or not raw.strip():
            return None
        parsed = parse_timestamp_with_provenance(raw, default_tz=default_tz)
        if parsed is None:
            return None
        upper = min(now, first_seen_at) + PUBLISHED_AT_FUTURE_SLACK
        if not (MIN_PUBLISHED_AT <= parsed.value <= upper):
            return None
        if published_at is not None and parsed.value <= published_at:
            return None
        return parsed.value
