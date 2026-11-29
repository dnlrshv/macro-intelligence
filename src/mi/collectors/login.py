"""Guided operator login that seeds a stored session (ported from ``premium_session``).

Opens a visible Chromium at the login page; the operator logs in by hand (captcha, 2FA, SSO) and
confirms in the terminal, and the browser's ``storage_state`` is saved under the data root. It
needs no form selectors, which drift, so it is the reliable way to seed a session. The automated
credential login of the legacy module is not ported.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mi.collectors import browser as browser_module
from mi.collectors.browser import (
    STEALTH_ARGS,
    BrowserUnavailableError,
    RunScratch,
    pinned_environment,
    use_run_scratch,
)
from mi.collectors.redact import describe_error
from mi.collectors.safepaths import UnsafePathError
from mi.collectors.sessions import LOGIN_URLS, SessionError, logged_in_signal, save_session

NAV_TIMEOUT_MS = 30_000


@dataclass(frozen=True)
class LoginResult:
    source: str
    path: Path
    logged_in_signal: bool  # a known auth cookie is present (positive-only hint)


def guided_login(
    data_root: Path,
    source: str,
    *,
    url: str | None = None,
    confirm: Callable[[], bool],
    playwright_factory: Callable[[], AbstractContextManager[Any]] | None = None,
) -> LoginResult:
    """Open the login page and save the session once ``confirm()`` returns True.

    Raises :class:`SessionError` if the operator declines or the source is unknown."""
    if source not in LOGIN_URLS:
        raise SessionError(f"unknown premium source {source!r} (known: {', '.join(LOGIN_URLS)})")
    with pinned_environment(data_root) as scratch:
        # A run directory of its own, as every browser run has (browser.RunScratch): the profile
        # and Chromium's singleton socket land in it, the one layout in which the browser
        # services' start check lets Chromium's singleton links dangle, and it goes afterwards.
        try:
            run = RunScratch(scratch)
        except UnsafePathError as exc:
            raise BrowserUnavailableError(f"unsafe browser scratch path: {exc}") from exc
        try:
            use_run_scratch(run)
            state = _login_state(playwright_factory, source, url, confirm)
        finally:
            run.remove()
    path = save_session(data_root, source, state)
    return LoginResult(source, path, logged_in_signal(state, source))


def _login_state(
    playwright_factory: Callable[[], AbstractContextManager[Any]] | None,
    source: str,
    url: str | None,
    confirm: Callable[[], bool],
) -> Any:
    cm = (playwright_factory or browser_module.default_playwright)()
    try:
        playwright = cm.__enter__()
    except BrowserUnavailableError:
        raise
    except Exception as exc:
        raise BrowserUnavailableError(f"playwright failed to start: {describe_error(exc)}") from exc
    try:
        try:
            browser = playwright.chromium.launch(headless=False, args=list(STEALTH_ARGS))
        except Exception as exc:
            raise BrowserUnavailableError(
                f"playwright chromium launch failed: {describe_error(exc)}"
            ) from exc
        try:
            context = browser.new_context()
            page = context.new_page()
            try:
                page.goto(
                    url or LOGIN_URLS[source],
                    wait_until="domcontentloaded",
                    timeout=NAV_TIMEOUT_MS,
                )
            except Exception as exc:
                raise SessionError(
                    f"could not open the login page: {describe_error(exc)}"
                ) from None
            if not confirm():
                raise SessionError("login not confirmed; no session saved")
            return context.storage_state()
        finally:
            with contextlib.suppress(Exception):
                browser.close()
    finally:
        with contextlib.suppress(Exception):
            cm.__exit__(None, None, None)
