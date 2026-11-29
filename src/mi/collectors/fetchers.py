"""Build the client a source's access mode calls for."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import httpx

from mi.collectors.browser import (
    AUTHENTICATED_JITTER_SECONDS,
    BrowserClient,
    BrowserSettings,
)
from mi.collectors.cffi import CffiClient
from mi.collectors.http import DEFAULT_RETRIES, Fetcher, PoliteClient
from mi.collectors.sessions import SessionError, load_session
from mi.collectors.sources import CrawlConfig, SourceConfigError, SourceRef
from mi.collectors.tls import TlsTrustError, bundle_dir, scoped_transport


def build_fetcher(
    cfg: CrawlConfig,
    source: SourceRef,
    data_root: Path,
    *,
    playwright_factory: Callable[[], AbstractContextManager[Any]] | None = None,
    run_deadline: float | None = None,
    monotonic: Callable[[], float] | None = None,
) -> Fetcher:
    """The client for ``cfg.access_mode``. Everything it needs from disk (pinned CA bundle,
    stored session) is read and checked here, so a problem surfaces as a
    :class:`SourceConfigError` before the first request.

    ``run_deadline`` (on ``monotonic``) bounds every phase of a browser fetch (see
    :class:`~mi.collectors.browser.BrowserSettings`); plain HTTP clients ignore it."""
    try:
        return _build(cfg, source, data_root, playwright_factory, run_deadline, monotonic)
    except TlsTrustError as exc:
        raise SourceConfigError(f"tls_trust: {exc}") from exc
    except SessionError as exc:
        raise SourceConfigError(f"session: {exc}") from exc


def http_fetcher(
    cfg: CrawlConfig,
    source: SourceRef,
    data_root: Path,
    *,
    retries: int,
    transport: httpx.BaseTransport | None = None,
) -> PoliteClient:
    """A plain HTTP client for ``source`` whose caller owns retrying (``retries`` per request).

    ``transport`` replaces the pinned-CA/validated transport (tests only)."""
    try:
        return _http_client(cfg, source, data_root, retries=retries, transport=transport)
    except TlsTrustError as exc:
        raise SourceConfigError(f"tls_trust: {exc}") from exc


def _http_client(
    cfg: CrawlConfig,
    source: SourceRef,
    data_root: Path,
    *,
    retries: int | None = None,
    transport: httpx.BaseTransport | None = None,
) -> PoliteClient:
    default_retries = 0 if cfg.crawl_budget_seconds is not None else DEFAULT_RETRIES
    return PoliteClient(
        user_agent=cfg.user_agent,
        headers=cfg.headers,
        header_origin=source.url,  # configured headers go to the source origin only
        delay_seconds=cfg.delay_seconds,
        jitter_seconds=cfg.jitter_seconds,
        timeout_seconds=cfg.timeout_seconds,
        retries=default_retries if retries is None else retries,
        verify=cfg.verify_tls,
        transport=transport or scoped_transport(cfg.tls_trust, bundle_dir(data_root)),
    )


def _build(
    cfg: CrawlConfig,
    source: SourceRef,
    data_root: Path,
    playwright_factory: Callable[[], AbstractContextManager[Any]] | None,
    run_deadline: float | None = None,
    monotonic: Callable[[], float] | None = None,
) -> Fetcher:
    if cfg.access_mode == "public_http":
        return _http_client(cfg, source, data_root)
    if cfg.access_mode == "public_cffi":
        return CffiClient(
            impersonate=cfg.impersonate,
            user_agent=cfg.user_agent,
            headers=cfg.headers,
            header_origin=source.url,
            delay_seconds=cfg.delay_seconds,
            timeout_seconds=cfg.timeout_seconds,
            retries=0 if cfg.crawl_budget_seconds is not None else DEFAULT_RETRIES,
            verify=cfg.verify_tls,
            tls_trust=cfg.tls_trust,
            data_root=data_root,
        )
    authenticated = cfg.access_mode == "authenticated_manual"
    # read once, safely; handed to the browser as data, never as a path it would re-read
    storage_state = (
        load_session(data_root, source.url, override=cfg.storage_state_path).state
        if authenticated
        else None
    )
    documents = None if authenticated else _http_client(cfg, source, data_root)
    try:
        return BrowserClient(
            BrowserSettings(
                data_root=data_root,
                headed=authenticated,  # DataDome answers headless Chromium with 401
                user_agent=cfg.user_agent,
                headers=cfg.headers,
                source_url=source.url,
                timeout_seconds=cfg.timeout_seconds,
                delay_seconds=cfg.delay_seconds,
                jitter_seconds=(
                    AUTHENTICATED_JITTER_SECONDS
                    if authenticated and cfg.delay_seconds > 0
                    else None
                ),
                storage_state=storage_state,
                tls_trust=cfg.tls_trust,
                disable_http2=cfg.disable_http2,
                capture_xhr=cfg.discover_xhr,
                run_deadline=run_deadline,
            ),
            documents=documents,
            playwright_factory=playwright_factory,
            monotonic=monotonic,
        )
    except BaseException:
        if documents is not None:
            documents.close()
        raise
