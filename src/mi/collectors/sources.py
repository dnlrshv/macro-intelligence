"""A source as the collector sees it: the ``sources`` row plus its parsed crawl config.

``sources.config`` layout (written by :mod:`mi.collectors.registry`)::

    {"access_mode": "public_http",   # | public_cffi | public_browser | authenticated_manual
     "extract": {"link_allow": [...], "link_deny": [...], "capture_articles": true,
                 "reverse_link_order": false, "discover_xhr": false, "disable_http2": false},
     "request_delay_seconds": 1.0, "request_timeout_seconds": 30, "user_agent": "...",
     "request_headers": {...}, "verify_tls": true, "language": "en",
     "impersonate": "chrome",        # public_cffi only
     "tls_trust": {"ca_bundle": ..., "domains": [...], "fingerprints_sha256": [...], ...},
     "metadata": {"storage_state_path": "..."}}  # authenticated_manual session override

Legacy ``max_documents_per_run`` / ``refresh_interval_hours`` are kept under ``legacy`` for
reference only: collection is uncapped and every enabled source is visited daily.
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from pydantic import ValidationError
from soupsieve import SelectorSyntaxError
from soupsieve import compile as compile_selector
from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.collectors.cffi import DEFAULT_IMPERSONATE
from mi.collectors.http import DEFAULT_DELAY_SECONDS, DEFAULT_TIMEOUT_SECONDS
from mi.collectors.sessions import premium_source_for_url
from mi.collectors.tls import TlsTrust
from mi.collectors.urls import UrlFilter, UrlFilterError
from mi.db.models import LicenseClass, Source

BROWSER_ACCESS_MODES = frozenset({"public_browser", "authenticated_manual"})
SUPPORTED_ACCESS_MODES = frozenset({"public_http", "public_cffi"}) | BROWSER_ACCESS_MODES
RSS_SUPPORTED_ACCESS_MODES = frozenset({"public_http", "public_cffi"})
WEB_SOURCE_TYPES = ("web", "pdf")
RSS_SOURCE_TYPES = ("rss",)


class SourceConfigError(ValueError):
    """The source cannot be collected by this collector (bad or unsupported configuration)."""


@dataclass(frozen=True)
class CrawlConfig:
    access_mode: str = "public_http"
    link_allow: tuple[str, ...] = ()
    link_deny: tuple[str, ...] = ()
    capture_articles: bool = False
    reverse_link_order: bool = False
    delay_seconds: float = DEFAULT_DELAY_SECONDS
    # plain HTTP only: each wait between requests to a host adds uniform [0, jitter] seconds
    jitter_seconds: float = 0.0
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    user_agent: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    verify_tls: bool = True
    language: str | None = None
    impersonate: str = DEFAULT_IMPERSONATE  # public_cffi
    tls_trust: TlsTrust | None = None
    discover_xhr: bool = False  # browser modes: mine XHR/JSON responses of the catalog for links
    disable_http2: bool = False  # browser modes: launch Chromium with --disable-http2
    storage_state_path: str | None = None  # authenticated_manual: session file override
    crawl_budget_seconds: float | None = None
    max_catalog_pages: int | None = None
    catalog_link_selector: str | None = None
    pagination_selector: str | None = None
    sitemap_allow: tuple[str, ...] = ()
    # Q11a: links to legal boilerplate (privacy/consent/cookie/terms/disclaimer) are skipped
    # unless a source opts in (``extract.follow_legal_pages: true``).
    follow_legal_pages: bool = False

    @property
    def uses_browser(self) -> bool:
        return self.access_mode in BROWSER_ACCESS_MODES

    @classmethod
    def from_config(cls, config: dict[str, Any], url: str | None = None) -> CrawlConfig:
        access_mode = str(config.get("access_mode") or "public_http")
        if access_mode not in SUPPORTED_ACCESS_MODES:
            raise SourceConfigError(f"access_mode {access_mode!r} is not supported")
        if config.get("impersonate") and access_mode != "public_cffi":
            raise SourceConfigError("impersonate is only valid for access_mode public_cffi")
        verify_tls = bool(config.get("verify_tls", True))
        tls_trust = cls._tls_trust(config, verify_tls, url)
        metadata = config.get("metadata") or {}
        storage_state_path = (
            metadata.get("storage_state_path") if isinstance(metadata, dict) else None
        )
        if access_mode == "authenticated_manual" and not (
            storage_state_path or premium_source_for_url(url)
        ):
            raise SourceConfigError(
                f"authenticated_manual: no known premium host for {urlparse(url or '').hostname!r} "
                "and no metadata.storage_state_path"
            )
        extract = config.get("extract") or {}
        if not isinstance(extract, dict):
            raise SourceConfigError("config.extract must be an object")
        allow, deny = extract.get("link_allow") or [], extract.get("link_deny") or []
        try:
            UrlFilter(allow, deny)  # fail closed on a bad pattern
            UrlFilter(extract.get("sitemap_allow") or ())
        except UrlFilterError as exc:
            raise SourceConfigError(str(exc)) from exc
        try:
            budget = config.get("crawl_budget_seconds")
            budget = float(budget) if budget is not None else None
            jitter = float(config.get("request_jitter_seconds") or 0.0)
            if not math.isfinite(jitter) or jitter < 0:
                raise ValueError("request_jitter_seconds must be finite and nonnegative")
            pages = extract.get("max_catalog_pages")
            pages = int(pages) if pages is not None else None
            if budget is not None and (not math.isfinite(budget) or budget <= 0):
                raise ValueError("crawl_budget_seconds must be finite and positive")
            if pages is not None and (pages <= 0 or budget is None):
                raise ValueError(
                    "max_catalog_pages requires a positive crawl_budget_seconds and page count"
                )
            for key in ("catalog_link_selector", "pagination_selector"):
                if extract.get(key):
                    compile_selector(extract[key])
            if extract.get("pagination_selector") and budget is None:
                raise ValueError("pagination_selector requires crawl_budget_seconds")
            return cls(
                access_mode=access_mode,
                link_allow=tuple(allow),
                link_deny=tuple(deny),
                capture_articles=bool(extract.get("capture_articles", False)),
                follow_legal_pages=bool(extract.get("follow_legal_pages", False)),
                reverse_link_order=bool(extract.get("reverse_link_order", False)),
                delay_seconds=float(
                    config.get("request_delay_seconds", DEFAULT_DELAY_SECONDS)
                    if config.get("request_delay_seconds") is not None
                    else DEFAULT_DELAY_SECONDS
                ),
                jitter_seconds=jitter,
                timeout_seconds=float(
                    config.get("request_timeout_seconds") or DEFAULT_TIMEOUT_SECONDS
                ),
                user_agent=config.get("user_agent") or None,
                headers={str(k): str(v) for k, v in (config.get("request_headers") or {}).items()},
                verify_tls=verify_tls,
                language=config.get("language") or None,
                impersonate=str(config.get("impersonate") or DEFAULT_IMPERSONATE),
                tls_trust=tls_trust,
                discover_xhr=bool(extract.get("discover_xhr", False)),
                disable_http2=bool(extract.get("disable_http2", False)),
                storage_state_path=str(storage_state_path) if storage_state_path else None,
                crawl_budget_seconds=budget,
                max_catalog_pages=pages,
                catalog_link_selector=extract.get("catalog_link_selector") or None,
                pagination_selector=extract.get("pagination_selector") or None,
                sitemap_allow=tuple(extract.get("sitemap_allow") or ()),
            )
        except (TypeError, ValueError, AttributeError, SelectorSyntaxError) as exc:
            raise SourceConfigError(f"invalid crawl config: {exc}") from exc

    @staticmethod
    def _tls_trust(config: dict[str, Any], verify_tls: bool, url: str | None) -> TlsTrust | None:
        raw = config.get("tls_trust")
        if not raw:
            return None
        if not isinstance(raw, dict):
            raise SourceConfigError("tls_trust must be an object")
        try:
            trust = TlsTrust.model_validate(raw)
        except ValidationError as exc:
            raise SourceConfigError(f"invalid tls_trust: {exc}") from exc
        if not verify_tls:
            raise SourceConfigError(
                "tls_trust requires verify_tls: true (a pinned CA is meaningless without "
                "certificate verification)"
            )
        host = urlparse(url or "").hostname or ""
        if not trust.covers_host(host):
            raise SourceConfigError(f"tls_trust.domains does not cover the source host {host!r}")
        return trust

    def fingerprint(self, url: str | None) -> str:
        """Hash of what decides which URLs get fetched and stored; stale validators are
        ignored when it changes."""
        payload = {
            "url": url,
            "allow": self.link_allow,
            "deny": self.link_deny,
            "capture": self.capture_articles,
            "reverse": self.reverse_link_order,
        }
        # added only when non-default, so existing public_http fingerprints are unchanged
        if self.access_mode != "public_http":
            payload["access_mode"] = self.access_mode
        if self.discover_xhr:
            payload["discover_xhr"] = True
        if self.catalog_link_selector or self.pagination_selector:
            payload["catalog_link_selector"] = self.catalog_link_selector
            payload["pagination_selector"] = self.pagination_selector
        if self.crawl_budget_seconds is not None:
            payload["bounded_frontier"] = True
        if self.sitemap_allow:
            payload["sitemap_allow"] = self.sitemap_allow
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class SourceRef:
    """Detached copy of a ``sources`` row (safe to use after the session closes)."""

    id: uuid.UUID
    slug: str
    name: str
    url: str | None
    license_class: LicenseClass
    config: dict[str, Any]
    source_type: str = "web"

    @classmethod
    def from_row(cls, row: Source) -> SourceRef:
        return cls(
            row.id,
            row.slug,
            row.name,
            row.url,
            row.license_class,
            dict(row.config or {}),
            row.source_type,
        )

    def crawl_config(self) -> CrawlConfig:
        if not self.url:
            raise SourceConfigError("source has no url")
        return CrawlConfig.from_config(self.config, self.url)


def collector_job_kind(row: Source) -> str | None:
    """Return the scheduler job kind for ``row`` if collectable, else ``None``."""
    if not (row.enabled and row.url):
        return None
    if (row.config or {}).get("backfill_only"):
        return None
    mode = (row.config or {}).get("access_mode") or "public_http"
    if row.source_type in WEB_SOURCE_TYPES and mode in SUPPORTED_ACCESS_MODES:
        return "collect.web"
    if row.source_type in RSS_SOURCE_TYPES and mode in RSS_SUPPORTED_ACCESS_MODES:
        return "collect.rss"
    return None


def collectable(row: Source) -> bool:
    """True when a scheduled collector can visit the source (enabled, web/pdf or rss, supported mode)."""
    return collector_job_kind(row) is not None


def load_sources(
    session: Session,
    slugs: list[str] | None = None,
    *,
    source_types: tuple[str, ...] | None = None,
) -> list[Source]:
    """Enabled, collectable sources (all of them, in slug order), or the named ones."""
    query = select(Source).order_by(Source.slug)
    if slugs:
        query = query.where(Source.slug.in_(slugs))
        rows = list(session.scalars(query))
        missing = sorted(set(slugs) - {r.slug for r in rows})
        if missing:
            raise SourceConfigError(f"unknown source(s): {', '.join(missing)}")
        archive_only = [row.slug for row in rows if (row.config or {}).get("backfill_only")]
        if archive_only:
            raise SourceConfigError(
                f"archive-only source(s), use mi backfill: {', '.join(archive_only)}"
            )
        if source_types is not None:
            wrong = sorted(r.slug for r in rows if r.source_type not in source_types)
            if wrong:
                raise SourceConfigError(
                    f"source(s) {', '.join(wrong)} do not match expected type(s) {source_types}"
                )
        return rows
    if source_types is not None:
        query = query.where(Source.source_type.in_(source_types))
    return [r for r in session.scalars(query.where(Source.enabled.is_(True))) if collectable(r)]
