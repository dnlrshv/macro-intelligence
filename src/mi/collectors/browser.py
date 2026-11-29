"""``public_browser`` / ``authenticated_manual``: pages rendered by Playwright's Chromium.

* HTML pages are rendered (``domcontentloaded`` plus a settle delay) and handed back as a
  synthetic 200 response. Rendered pages have no validators, so they are always re-fetched; the
  content-addressed blob store makes an unchanged page a no-op.
* Bot challenges (see :mod:`mi.collectors.challenge`) get a short grace period to clear on their
  own (Cloudflare's JS check does), then raise :class:`BotChallengeError`. A stub is never stored.
  Detection always uses the status and headers of the main document currently shown. The grace
  ends at the fetch's deadlines too; once the page has shown a challenge, time running out never
  passes for anything else: a poll that a deadline cuts, a reload of the page refused because the
  run's time is up, and a run deadline reached during the grace or the teardown after it all
  leave the challenge standing (``BotChallengeError``, never a timeout or
  :class:`BrowserRunDeadlineError`), and no destination check runs for the page it never returns.
  A poll that answers in time is judged at once, the grace's first included, so a page it finds
  cleared is returned even when no time is left for another poll.
* ``extract.discover_xhr`` captures the JSON/XHR bodies the catalog fetches while rendering, so
  SPA indexes whose report list is loaded client-side can be mined for links.
* ``authenticated_manual`` replays a stored ``storage_state`` (handed over as data, never as a
  path) in a headed, off-screen browser (these hosts' DataDome answers headless Chromium with
  401 even with valid cookies).
* Direct document links (PDF, ...) are not renderable: ``public_browser`` downloads them with a
  plain HTTP client that shares the source's TLS trust and header scope; ``authenticated_manual``
  downloads them hop by hop with the browser context's cookies (see "Downloads").
* Everything the browser writes is pinned under the data root: each run's own directory in
  ``browser-tmp`` (the driver's and Chromium's temporary directory, ``TMPDIR`` and, on macOS,
  ``MAC_CHROMIUM_TMPDIR``: profile, artifacts and Chromium's singleton socket), downloads, and the
  Playwright browsers path (unless already set). A symlinked directory there is refused.
* Lifecycle bounds (:mod:`mi.collectors.browser_guard`): no launch under memory pressure, one
  browser per process, a global cap of concurrent browsers (an ``flock`` slot under the data
  root), and the whole process tree (driver plus Chromium's own process groups) is killed after a
  launch timeout, a timed-out call, a close that left anything running, SIGTERM or exit (on
  SIGTERM the driver is first asked to close its Chromium and delete its profile, briefly).
  A launch circuit breaker stops a failing start from being retried by every visit of a process
  (``MI_BROWSER_START_FAILURES`` consecutive failures suspend launching for
  ``MI_BROWSER_START_COOLDOWN_SECONDS``).
* A fetch's budget (``timeout_seconds``) starts once its page exists: creating the page (a new
  window in headed mode, slow under memory pressure) has its own allowance, so it cannot eat the
  navigation's time. A deadline error names the phase that ran out and the time each phase took.
* A caller's run deadline (``BrowserSettings.run_deadline``, an absolute time on the client's
  clock; e.g. a premium run's ``max_seconds``) caps every phase of a fetch: host pacing (never
  slept past it), the slot wait, launch (the Playwright driver's own start and handshake
  included: its watchdog kills the driver when the run's time is up), page creation, navigation,
  settle, content, challenge and download hops; no destination check (``validate_url``) starts
  once it is reached. Reaching it raises :class:`BrowserRunDeadlineError` and returns nothing (a
  challenge the page or a download hop already answered with is raised as that challenge, see
  above); only teardown gets a short allowance past it: the page close, then the context close,
  the browser close and the driver stop together (a close that does not answer within it marks
  the browser wedged: its tree is killed instead), then the process-tree kill.
* A caller's response deadline (:func:`mi.collectors.http.response_deadline`: a web visit's
  remaining budget) bounds pacing and startup the same way: the slot wait, the driver start and
  executable lookup, each launch attempt, confirming a failed attempt gone before a retry, the
  pause before it, the context, and the fetch's own timeout; reaching it during startup ends the
  fetch with ``httpx.TimeoutException``. With a run deadline too, the earlier one ends them.
* ``get(url, validate_url=...)``: every hop of the page's own navigation (each main-frame
  document request, redirects included) is checked before Chromium sends it, through a DevTools
  ``Fetch`` pause (see "Scoped requests"); a rejected hop is never contacted and fails the
  fetch. Document downloads check each redirect hop before it is sent, and the final URL is
  checked again once the page is read.

Scoped requests
---------------
Chromium keeps its default certificate trust (never a certificate-error bypass) and gets no
context-wide extra headers: both would apply to every host a page touches. When a source pins a
CA or configures request headers, each page's requests are intercepted with a DevTools ``Fetch``
session of our own. Playwright's ``route`` is never used: with any route installed, the
Playwright driver answers every CORS preflight itself with a blanket grant, adds
``Access-Control-Allow-Origin`` (plus credentials) to fulfilled cross-origin responses, and never
shows its handler a redirect hop. Every request of the page is paused and handled on its own:

* an HTTPS request to a host in ``tls_trust.domains`` is sent by httpx, one hop, through
  :func:`mi.collectors.tls.scoped_transport`, and its response (a redirect included) is handed
  back unchanged (``Fetch.fulfillRequest``). Chromium follows a redirect itself, so a document is
  committed at its real URL and origin, the next hop is paused and scoped on its own, CORS is
  judged on the server's real headers, and a preflight is forwarded to the server like any
  request;
* a document/XHR/fetch request to the source's own origin, when ``request_headers`` are
  configured, is continued by Chromium itself with the headers added (``Fetch.continueRequest``),
  so its TLS, cookies, redirects and CORS stay Chromium's;
* everything else is continued untouched.

Configured headers only go to *first-party* requests: the page's own navigation and its
redirects while they stay on one origin, or a request from a document whose origin (and every
ancestor frame's) is the request's own origin. A request initiated from any other origin gets
none of the configured headers; a CORS request with another (or a ``null``) ``Origin`` is never
first-party. Pinned hops preserve Chromium's native ``Cookie`` header (including its absence):
Chromium has already applied credentials mode, SameSite and its cookie policy before pausing.
Frame origin and ``Network.Request.isSameSite`` cannot determine credentials mode. Chromium
stores the ``Set-Cookie`` answers of fulfilled hops itself. Requests made outside the page's own
target (cross-site frames in another process, workers, popups) are not paused: Chromium fetches
them with its default trust and without the configured headers.

Downloads
---------
``authenticated_manual`` documents are fetched by httpx, hop by hop, like a top-level navigation:
each hop gets the context's cookies for that URL (``SameSite=Strict`` ones only until the chain
leaves the first hop's origin), the configured headers per :mod:`mi.collectors.scope`, and the
pinned CA only for the listed domains. Each hop's ``Set-Cookie`` is stored in the context (by
name, domain and path; :mod:`mi.collectors.cookies`) before the next hop; failing to store it
fails the download.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import logging
import os
import random
import secrets
import shlex
import shutil
import stat
import subprocess
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from mi.collectors.browser_guard import (
    BROWSER_ROOT_DIRNAME,
    KILL_WAIT_SECONDS,
    BrowserBusyError,
    BrowserLaunchSuspendedError,
    BrowserLimits,
    BrowserMemoryPressureError,
    BrowserProcesses,
    BrowserRunDeadlineError,
    BrowserSlot,
    BrowserUnavailableError,
    abandon,
    check_memory,
    claim_process_browser,
    driver_starting,
    launch_breaker,
    new_launch_marker,
    quarantine,
    release_process_browser,
    starting,
)
from mi.collectors.challenge import REFUSAL_STATUSES, BotChallengeError, detect_bot_challenge
from mi.collectors.cookies import (
    ALL_SAME_SITE,
    CROSS_SITE_NAVIGATION,
    cookie_header,
    set_cookies,
)
from mi.collectors.http import (
    DEFAULT_DELAY_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    Fetcher,
    HttpResponse,
    ValidatedHTTPTransport,
    Validators,
    deadline_left,
    deadline_spent,
    limit_to_deadline,
    pause_within_deadline,
    response_deadline,
    send_with_deadline,
)
from mi.collectors.links import is_document_url
from mi.collectors.redact import describe_error, redact_url
from mi.collectors.safepaths import (
    UnsafePathError,
    check_not_escaping,
    open_dir_nofollow,
    private_dir,
)
from mi.collectors.scope import HeaderScope, Origin, origin_of, redirect_target
from mi.collectors.tls import TlsTrust, bundle_dir, scoped_transport

log = logging.getLogger(__name__)

__all__ = [
    "BrowserBusyError",
    "BrowserClient",
    "BrowserLimits",
    "BrowserMemoryPressureError",
    "BrowserRunDeadlineError",
    "BrowserSettings",
    "BrowserUnavailableError",
]


async def _bounded_rpc(coro: Any, seconds: float) -> Any:
    """Race on Playwright's own loop; cancellation acknowledgement can itself stall."""
    task = asyncio.ensure_future(coro)

    # Do not await cancellation: Playwright waits for the driver's __abort__ reply.
    # Retrieve a late exception, and let normal driver teardown release pending RPCs.
    def consume(future: Any) -> None:
        if not future.cancelled():
            future.exception()

    try:
        done, _ = await asyncio.wait({task}, timeout=seconds)
        if task in done:
            return task.result()
        raise TimeoutError("browser fetch deadline exceeded")
    finally:
        if not task.done():
            task.cancel()
            task.add_done_callback(consume)


def _browser_call(target: Any, method: str, seconds: float, *args: Any, **kwargs: Any) -> Any:
    """Bound even APIs without a timeout, preserving sync mapping and thread ownership.

    The installed sync API funnels RPCs through _sync. Patch only this object for this call,
    never a class/global, and restore it even on error. No Playwright objects cross threads.
    """
    if seconds <= 0:
        raise TimeoutError("browser fetch deadline exceeded")
    sync = target._sync
    had_override = "_sync" in target.__dict__
    target._sync = lambda coro: sync(_bounded_rpc(coro, seconds))
    try:
        return getattr(target, method)(*args, **kwargs)
    finally:
        if had_override:
            target._sync = sync
        else:
            del target._sync


STEALTH_ARGS = (
    "--disable-blink-features=AutomationControlled",
    "--no-sandbox",
    "--disable-dev-shm-usage",
)
HEADED_WINDOW_ARGS = ("--window-position=-3000,-3000", "--window-size=1280,900")
MAX_CAPTURED_JSON_BYTES = 4_000_000
SETTLE_MS = 1000
SETTLE_MS_DISCOVER = 3000  # SPA feeds load after DOMContentLoaded
LOAD_SETTLE_MS = 1000
CONTENT_ATTEMPTS = 3
CONTENT_RETRY_MS = 100
AUTHENTICATED_JITTER_SECONDS: tuple[float, float] = (1.5, 4.5)
CHALLENGE_GRACE_SECONDS = 10.0
CHALLENGE_POLL_SECONDS = 2.0
LAUNCH_ATTEMPTS = 3
# Teardown allowance once a run deadline has (nearly) passed: for closing a page, and shared by
# the context close, browser close and driver stop. A close that does not answer within it marks
# the browser wedged, and the whole tree is killed instead.
RUN_DEADLINE_CLEANUP_SECONDS = 2.0
BROWSERS_PATH_DIRNAME = "playwright-browsers"
MAX_HOP_REDIRECTS = 10
# DevTools resource types that carry configured request_headers (to the source origin only).
HEADER_RESOURCE_TYPES = frozenset({"Document", "XHR", "Fetch"})
# Every request of an intercepted page is paused, so each redirect hop is seen.
FETCH_PATTERNS = ({"urlPattern": "*", "requestStage": "Request"},)
# Only validating the navigation (no scoped TLS or headers): document requests are enough.
DOCUMENT_PATTERNS = ({"urlPattern": "*", "resourceType": "Document", "requestStage": "Request"},)
# How often the driver watchdog looks for a driver process that is still being spawned.
DRIVER_WATCHDOG_POLL_SECONDS = 0.05
# Chromium's transport headers not replayed on a pinned hop (httpx sets its own).
_HOP_REQUEST_DROP = frozenset(
    {
        "accept-encoding",
        "connection",
        "content-length",
        "host",
        "keep-alive",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
# httpx has already decoded and de-chunked the body it hands back to Chromium.
_FULFILL_DROP = frozenset(
    {"connection", "content-encoding", "content-length", "keep-alive", "transfer-encoding"}
)
_HOP_ACCEPT_ENCODING = "gzip, deflate"


class CookieSyncError(httpx.TransportError):
    """The browser context's cookies could not be read, or a hop's Set-Cookie not stored."""


class JsonCapture:
    """Collect JSON/XHR response bodies during a render, up to a byte budget."""

    def __init__(
        self, budget: int = MAX_CAPTURED_JSON_BYTES, *, read: Callable[[Any], str] | None = None
    ) -> None:
        self.bodies: list[str] = []
        self._read = read or (
            lambda response: _browser_call(response, "text", DEFAULT_TIMEOUT_SECONDS)
        )
        self._budget = budget
        self._bytes = 0

    def on_response(self, response: Any) -> None:
        if self._bytes >= self._budget:
            return
        try:
            if "json" not in (response.headers or {}).get("content-type", "").lower():
                return
            body = self._read(response)
        except Exception:  # best-effort: skip unreadable bodies
            return
        self.bodies.append(body)
        self._bytes += len(body)


def launch_args(*, headed: bool, disable_http2: bool) -> list[str]:
    """Chromium's launch args. There is deliberately no TLS argument: pinned CAs are applied per
    host on scoped hops, never process-wide."""
    args = list(STEALTH_ARGS)
    if disable_http2:
        args.append("--disable-http2")
    if headed:
        args.extend(HEADED_WINDOW_ARGS)
    return args


# Chromium's temporary directory on macOS (base::GetTempDir): it does not follow TMPDIR there
# (NSTemporaryDirectory() is the per-user /var/folders/.../T/ on the internal disk), only this.
MAC_CHROMIUM_TMPDIR = "MAC_CHROMIUM_TMPDIR"
_PINNED_VARIABLES = ("TMPDIR", MAC_CHROMIUM_TMPDIR, "PLAYWRIGHT_BROWSERS_PATH")


@contextlib.contextmanager
def pinned_environment(data_root: Path) -> Iterator[Path]:
    """Point the Playwright driver's scratch space at the data root while it starts.

    The driver (and the Chromium it spawns) inherits ``TMPDIR`` and ``MAC_CHROMIUM_TMPDIR`` at
    spawn: the driver makes the throwaway browser profile in the first, Chromium makes its own
    temporary files in either (Linux: ``TMPDIR``; macOS: ``MAC_CHROMIUM_TMPDIR``, else the
    internal disk's per-user temporary directory). Both point at the browser scratch root,
    ``<data_root>/browser-tmp``, yielded here; a browser run points them at its own directory in
    it (:func:`use_run_scratch`). ``PLAYWRIGHT_BROWSERS_PATH`` defaults to a data-root directory
    instead of ``~/Library/Caches``. A symlinked directory on either path is refused before
    anything is created or launched. The environment is restored on exit.
    """
    try:
        scratch = private_dir(data_root, BROWSER_ROOT_DIRNAME)
        browsers = check_not_escaping(data_root, BROWSERS_PATH_DIRNAME)
    except UnsafePathError as exc:
        raise BrowserUnavailableError(f"unsafe browser path under the data root: {exc}") from exc
    saved = {k: os.environ.get(k) for k in _PINNED_VARIABLES}
    os.environ["TMPDIR"] = os.environ[MAC_CHROMIUM_TMPDIR] = str(scratch)
    if not saved["PLAYWRIGHT_BROWSERS_PATH"]:
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(browsers)
    try:
        yield scratch
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


# The start sweep (ops/lib/browser-tmp.sh) removes only stale playwright_chromiumdev_profile-*
# and playwright-artifacts-* directories directly in browser-tmp. A run directory is named as the
# latter, so what a hard-killed client leaves behind is covered without a third pattern.
RUN_DIR_PREFIX = "playwright-artifacts-mi-"


class RunScratch:
    """One browser run's private scratch directory,
    ``browser-tmp/playwright-artifacts-mi-<pid>-<random>``.

    It is the temporary directory of the Playwright driver and of its Chromium
    (:func:`use_run_scratch`), and so of everything they make there: the throwaway profile
    ``playwright_chromiumdev_profile-*`` (which Playwright deletes on a clean close only; after a
    crash, a kill or a lost driver it stays, with Chromium's dangling ``Singleton*`` links),
    ``playwright-artifacts-*`` and Chromium's process-singleton socket directory (the profile's
    ``SingletonSocket`` link points into it; without ``MAC_CHROMIUM_TMPDIR`` macOS Chromium would
    make it on the internal disk). This is the one layout the browser services' start check
    (``mi_contained_browser_tmp`` in ops/lib/volume-guard.sh) lets those links dangle in. Because
    the directory exists before the driver does and nothing else shares it, :meth:`remove` finds
    whatever was made, also when the driver dies before it spawned Chromium, and can never touch
    another browser's files.

    It is named as a Playwright artifacts directory (``playwright-artifacts-*``, see
    :data:`RUN_DIR_PREFIX`). When this process is killed outright (SIGKILL, power loss), none of
    its cleanup runs. A later service start's sweep then removes the directory with everything
    in it, once it is past the grace period and nothing uses it, as for any stale
    ``playwright-artifacts-*`` directory.

    The parent (``browser-tmp``) is held open by a directory descriptor from the moment the
    directory is made, and removal goes through that descriptor, never through a path looked up
    again: replacing ``browser-tmp`` (or any component above it) by a symlink afterwards cannot
    send the removal anywhere else. Removal never follows a symlink (``shutil.rmtree`` with
    ``dir_fd``). Call :meth:`remove` only once the browser's processes are confirmed gone; it
    is idempotent and never raises.

    :meth:`remove` can be entered again on the thread that is running it: the SIGTERM handler
    (``browser_guard.kill_all_live``) runs on the main thread between two steps of whatever it
    interrupted, and a start that failed removes its run directory while the start is still
    pending, with this same removal as the pending start's cleanup (the native e-disclosure
    fetcher). The handler then removes what is left itself instead of waiting for the removal
    it interrupted, which cannot go on before the handler returns (round 3 review: it waited on a
    plain lock until launchd's SIGKILL).
    """

    def __init__(self, scratch: Path) -> None:
        self.name = f"{RUN_DIR_PREFIX}{os.getpid()}-{secrets.token_hex(6)}"
        self.path = scratch / self.name
        # Re-entrant: see the class docstring. Another thread still waits for a removal under way.
        self._lock = threading.RLock()
        self._removing = 0  # calls of remove() under way, all on the thread holding the lock
        self._parent_fd: int | None = None
        try:
            self._parent_fd = open_dir_nofollow(scratch)
            os.mkdir(self.name, mode=0o700, dir_fd=self._parent_fd)
        except OSError as exc:
            if self._parent_fd is not None:
                os.close(self._parent_fd)
                self._parent_fd = None
            raise UnsafePathError(
                f"cannot make the browser scratch directory {self.path}: {exc}"
            ) from exc

    def remove(self) -> bool:
        """Remove the directory and release the descriptor. ``True`` when it is gone; after a
        failed removal the descriptor is kept, so a later call can try again.

        Entered again on the same thread while a removal is under way (a signal handler, see the
        class docstring), it removes what is left through the same descriptor and leaves the
        descriptor open: the interrupted call still uses it, and closes it once it goes on."""
        with self._lock:
            # Counted before the descriptor is read: a call that interrupts this one before the
            # count goes up is the outermost one (it closes the descriptor), and this one then
            # finds the descriptor released.
            self._removing += 1
            try:
                fd = self._parent_fd
                if fd is None:
                    return True
                if not self._remove_entry(fd):
                    return False
                if self._removing > 1:
                    return True  # the call this one interrupted closes the descriptor
                self._parent_fd = None
                os.close(fd)
                return True
            finally:
                self._removing -= 1

    def _remove_entry(self, fd: int) -> bool:
        """Remove the directory's name in ``browser-tmp`` (open as ``fd``) with everything in it.
        ``True`` once that name is gone."""
        try:
            try:
                info = os.stat(self.name, dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                return True
            if not stat.S_ISDIR(info.st_mode):
                # Not ours any more (replaced by a link or a file): take the name away only.
                os.unlink(self.name, dir_fd=fd)
            else:
                shutil.rmtree(self.name, dir_fd=fd)
                log.info("removed browser scratch directory %s", self.path)
        except OSError as exc:
            # A removal that interrupted this one (remove(), entered again) may have removed
            # what this one was about to: its own steps then fail on entries already gone.
            try:
                os.stat(self.name, dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                return True
            except OSError:
                pass
            log.warning("cannot remove browser scratch directory %s: %s", self.path, exc)
            return False
        return True


def use_run_scratch(run: RunScratch) -> None:
    """Make ``run``'s directory the temporary directory of the Playwright driver started next and
    of its Chromium (``TMPDIR``, and ``MAC_CHROMIUM_TMPDIR`` for Chromium on macOS). Only inside
    :func:`pinned_environment`, which restores both."""
    os.environ["TMPDIR"] = os.environ[MAC_CHROMIUM_TMPDIR] = str(run.path)


def _headless_shell_executable() -> Path:
    """Ask the installed driver's registry, including revision/platform overrides.

    Python exposes only the headed path. This local registry query never launches a browser
    or invokes the installer. Keep the private package layout dependency in one place.
    """
    from playwright._impl._driver import compute_driver_executable

    node, cli = compute_driver_executable()
    package = Path(cli).parent
    script = """
const path = require('path');
const root = process.argv[1];
const bundle = path.join(root, 'lib/coreBundle.js');
const registry = require('fs').existsSync(bundle)
  ? require(bundle).registry.registry
  : require(path.join(root, 'lib/server/registry/index.js')).registry;
process.stdout.write(registry.findExecutable('chromium-headless-shell').executablePath());
"""
    seconds = _driver_seconds()
    if seconds <= 0:
        raise BrowserUnavailableError("Playwright driver lifecycle deadline exceeded")
    try:
        result = subprocess.run(
            [node, "-e", script, str(package)],
            capture_output=True,
            text=True,
            check=True,
            timeout=limit_to_deadline(seconds),  # startup: within the deadline
        )
        if not result.stdout.strip():
            raise ValueError("empty executable path")
        return Path(result.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise BrowserUnavailableError("cannot resolve Playwright Chromium headless shell") from exc


class _PlaywrightRuntime:
    def __init__(self, playwright: Any, driver_pid: int | None = None) -> None:
        self.chromium = playwright.chromium
        # The driver launches Chromium detached (its own process group): see browser_guard.
        self.driver_pid = driver_pid

    def executable_path(self, *, headed: bool) -> Path:
        return Path(self.chromium.executable_path) if headed else _headless_shell_executable()


def _driver_pid(manager: Any) -> int | None:
    connection = getattr(manager, "_connection", None)
    transport = getattr(connection, "_transport", None)
    process = getattr(transport, "_proc", None)
    if process is None or process.returncode is not None:
        return None
    return int(process.pid)


# The allowance (seconds, read when a step starts) of the Playwright driver's own lifecycle steps:
# set by a BrowserClient with a run deadline around its driver start and stop (_driver_seconds).
_driver_allowance: contextvars.ContextVar[Callable[[], float] | None] = contextvars.ContextVar(
    "mi_browser_driver_allowance", default=None
)


def _driver_seconds() -> float:
    """How long the next driver lifecycle step (handshake, stop, headless-shell lookup) may take:
    ``DEFAULT_TIMEOUT_SECONDS``, or less when the client driving it has a run deadline."""
    raw = os.environ.get("MI_BROWSER_DRIVER_DEADLINE_SECONDS")
    try:
        seconds = float(raw) if raw is not None else DEFAULT_TIMEOUT_SECONDS
        if not 0 < seconds < float("inf"):
            raise ValueError
    except ValueError:
        raise BrowserUnavailableError(
            "MI_BROWSER_DRIVER_DEADLINE_SECONDS must be a positive finite number"
        ) from None
    allowance = _driver_allowance.get()
    return seconds if allowance is None else min(seconds, allowance())


@contextlib.contextmanager
def _driver_watchdog(manager: Any, seconds: float | None = None) -> Iterator[None]:
    """Bound driver handshake/stop, which have no public timeout or sync RPC wrapper.

    The allowance is ``seconds`` (default :func:`_driver_seconds`). Once it has run out, the
    driver's tree is killed as soon as the driver process exists (the handshake may still be
    spawning it), so the step ends then, never only when the driver happens to answer. The
    watchdog thread only signals OS processes; every Playwright API/lifecycle call stays on the
    creating thread. Killing the local driver disconnects its pipe and unblocks its waiter.
    """
    if seconds is None:
        seconds = _driver_seconds()
    killed = threading.Event()
    finished = threading.Event()

    def watch() -> None:
        if finished.wait(max(seconds, 0.0)):
            return
        while not finished.is_set():
            pid = _driver_pid(manager)
            if pid is not None:
                killed.set()
                # Chromium first: once the driver is gone, its detached groups belong to launchd.
                BrowserProcesses(pid).kill()
                return
            finished.wait(DRIVER_WATCHDOG_POLL_SECONDS)

    thread = threading.Thread(target=watch, name="mi-playwright-driver-watchdog", daemon=True)
    thread.start()
    try:
        yield
    except Exception as exc:
        # A driver this watchdog killed makes the step fail with Playwright's own "Connection
        # closed while reading from the driver": say what really happened (on 2026-11-23 that
        # message, ``Connection.init: Connection closed ...``, was all the log held).
        if killed.is_set():
            raise BrowserUnavailableError(
                f"Playwright driver lifecycle deadline exceeded after {max(seconds, 0.0):g} s "
                f"(the driver was killed; the step failed with: {type(exc).__name__}: {exc})"
            ) from exc
        raise
    finally:
        finished.set()
        thread.join()
    if killed.is_set():  # the step returned, but its driver is gone
        raise BrowserUnavailableError("Playwright driver lifecycle deadline exceeded")


@contextlib.contextmanager
def default_playwright() -> Iterator[Any]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise BrowserUnavailableError(f"playwright is not installed: {exc}") from exc
    manager = sync_playwright()
    # A SIGTERM during the handshake (which can take tens of seconds when the host is loaded)
    # must find the driver it is spawning: tell browser_guard how, from the first moment.
    with driver_starting(lambda: _driver_pid(manager)):
        try:
            # the handshake is startup: it ends at the caller's deadline (a visit budget), if any
            try:
                with _driver_watchdog(manager, limit_to_deadline(_driver_seconds())):
                    playwright = manager.__enter__()
            except BrowserUnavailableError as exc:  # the watchdog killed the driver
                raise BrowserUnavailableError(f"playwright failed to start: {exc}") from exc
            yield _PlaywrightRuntime(playwright, _driver_pid(manager))
        finally:
            if hasattr(manager, "_connection"):
                with _driver_watchdog(manager):
                    manager.__exit__(None, None, None)


def require_chromium_executable(playwright: Any, *, headed: bool = False) -> Path:
    """Use the installed driver's revision/platform path, never a guessed cache layout.

    Called inside ``pinned_environment`` so the diagnostic's install command uses exactly the
    same browsers directory as the driver. This only checks the file; it never downloads it.
    """
    executable = Path(playwright.executable_path(headed=headed))
    if not executable.is_file():
        browsers = shlex.quote(os.environ["PLAYWRIGHT_BROWSERS_PATH"])
        raise BrowserUnavailableError(
            f"Playwright Chromium{' headless shell' if not headed else ''} executable is missing: {executable}. "
            f"Install it with: PLAYWRIGHT_BROWSERS_PATH={browsers} "
            "uv run playwright install chromium"
        )
    return executable


def check_chromium_executable(data_root: Path) -> Path:
    """Health preflight using the same guarded environment and check as BrowserClient.

    Starts only the local Playwright driver to resolve its executable path, never Chromium.
    The caller must guard the data root before this can create driver scratch directories.
    """
    with pinned_environment(data_root):
        try:
            with default_playwright() as playwright:
                return require_chromium_executable(playwright)
        except BrowserUnavailableError:
            raise
        except Exception as exc:
            raise BrowserUnavailableError(
                f"playwright failed to start: {describe_error(exc)}"
            ) from exc


def _host(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def _header(headers: Mapping[str, str], name: str) -> str | None:
    """A request header's value, by case-insensitive name."""
    wanted = name.lower()
    return next((value for key, value in headers.items() if key.lower() == wanted), None)


def _canonical(url: str) -> tuple[Origin | None, bytes] | None:
    try:
        return origin_of(url), httpx.URL(url).raw_path
    except (httpx.InvalidURL, TypeError, ValueError):
        return None


def _fulfill_headers(headers: httpx.Headers) -> list[dict[str, str]]:
    """A hop's response headers for ``Fetch.fulfillRequest`` (repeated ones kept apart)."""
    return [
        {"name": name, "value": value}
        for name, value in headers.multi_items()
        if name.lower() not in _FULFILL_DROP
    ]


def _post_data(request: Mapping[str, Any]) -> bytes | None:
    """The body of a paused request, or ``None`` without one."""
    if not request.get("hasPostData"):
        return None
    entries = request.get("postDataEntries")
    if entries:
        return b"".join(base64.b64decode(entry.get("bytes") or "") for entry in entries)
    if request.get("postData") is not None:
        return str(request["postData"]).encode("utf-8")
    raise RuntimeError("the request body is not available to replay")


@dataclass
class BrowserSettings:
    data_root: Path
    headed: bool = False
    user_agent: str | None = None
    # Sent only to ``source_url``'s origin: first-party document/XHR/fetch requests there and
    # download hops (see "Scoped requests").
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)
    source_url: str | None = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    delay_seconds: float = DEFAULT_DELAY_SECONDS
    # Randomized human-like extra delay (min, max) added between authenticated requests.
    jitter_seconds: tuple[float, float] | None = None
    # a loaded storage_state (mi.collectors.sessions.SessionInfo.state); cookie values inside
    storage_state: Mapping[str, Any] | None = field(default=None, repr=False)
    tls_trust: TlsTrust | None = None
    disable_http2: bool = False
    capture_xhr: bool = False
    settle_ms: int | None = None  # None: SETTLE_MS / SETTLE_MS_DISCOVER
    limits: BrowserLimits | None = None  # None: BrowserLimits.from_env() (MI_BROWSER_*)
    # Absolute time on the client's ``monotonic`` clock bounding every phase of every fetch
    # (see "run deadline" above); None: each fetch is bounded by ``timeout_seconds`` only.
    run_deadline: float | None = None


class _MainDocument:
    """Tracks the main frame's latest (non-redirect) document response."""

    def __init__(self, page: Any) -> None:
        self._page = page
        self.response: Any = None
        self.count = 0

    def on_response(self, response: Any) -> None:
        try:
            request = response.request
            if not request.is_navigation_request() or request.frame != self._page.main_frame:
                return
            if 300 <= int(response.status) < 400:
                return
        except Exception:  # best-effort: a detached frame or a closed page
            return
        self.response = response
        self.count += 1


@dataclass
class _Chain:
    """A paused request and its redirect hops (one DevTools network id)."""

    first_party: bool  # initiated from ``origin`` and every hop so far stayed on it
    origin: Origin | None


class _Interceptor:
    """The DevTools ``Fetch`` handler of one page (see "Scoped requests").

    With ``validate_url``, every main-frame document request (the page's navigation, each of its
    redirect hops, a later navigation of the page) is checked before Chromium sends it; a
    rejected one is failed unsent and its error kept in :attr:`rejected`."""

    def __init__(
        self,
        client: BrowserClient,
        session: Any,
        *,
        validate_url: Callable[[str], None] | None = None,
    ) -> None:
        self._client = client
        self._session = session
        self._validate = validate_url
        self.rejected: Exception | None = None
        self._navigation: tuple[Origin | None, bytes] | None = None
        self._chains: dict[str, _Chain] = {}
        self._main_frame = str(
            client._call(session, "send", "Page.getFrameTree")["frameTree"]["frame"]["id"]
        )
        session.on("Fetch.requestPaused", self._on_paused)
        patterns = FETCH_PATTERNS if client._intercepts else DOCUMENT_PATTERNS
        client._call(session, "send", "Fetch.enable", {"patterns": [dict(p) for p in patterns]})

    @contextlib.contextmanager
    def navigation(self, url: str) -> Iterator[None]:
        """Marks ``url`` as the page's own navigation while ``page.goto`` runs."""
        self._navigation = _canonical(url)
        try:
            yield
        finally:
            self._navigation = None

    def _on_paused(self, event: dict[str, Any]) -> None:
        request_id = event.get("requestId")
        url = str((event.get("request") or {}).get("url") or "")
        try:
            self._handle(event)
        except Exception as exc:
            log.warning(
                "intercepted browser request to %s failed: %s",
                redact_url(url),
                describe_error(exc, self._client._secrets),
            )
            with contextlib.suppress(Exception):
                self._client._call(
                    self._session,
                    "send",
                    "Fetch.failRequest",
                    {"requestId": request_id, "errorReason": "Failed"},
                )

    def _handle(self, event: dict[str, Any]) -> None:
        client = self._client
        request = event["request"]
        request_id = event["requestId"]
        url = str(request["url"])
        method = str(request.get("method") or "GET").upper()
        resource_type = str(event.get("resourceType") or "Other")
        if (
            self._validate is not None
            and resource_type == "Document"
            and str(event.get("frameId") or "") == self._main_frame
        ):
            try:
                if client._run_deadline_reached():
                    # No destination check (a DNS lookup) starts past the run deadline.
                    raise client._run_deadline_error("navigation")
                self._validate(url)
            except Exception as exc:
                # Never sent: a rejected hop of the navigation (a redirect included) fails here,
                # answered even past the run deadline (unanswered, it would hold the page).
                self.rejected = self.rejected or exc
                client._cleanup_call(
                    self._session,
                    "send",
                    "Fetch.failRequest",
                    {"requestId": request_id, "errorReason": "BlockedByClient"},
                )
                return
        headers = {str(k): str(v) for k, v in (request.get("headers") or {}).items()}
        preflight = resource_type == "Preflight" or (
            method == "OPTIONS" and _header(headers, "access-control-request-method") is not None
        )
        pinned = client._pinned(url)
        wants_headers = resource_type in HEADER_RESOURCE_TYPES and client._scope.covers(url)
        chain = (
            None
            if preflight
            else self._chain(event, url, resource_type, headers, pinned or wants_headers)
        )
        configured: dict[str, str] = {}
        if chain is not None and chain.first_party and wants_headers:
            configured = dict(client._scope.headers)
        if not pinned:
            self._continue(request_id, headers, configured)
            return
        reply = client._send_hop(
            method, url, client._hop_headers(url, headers, None, configured), _post_data(request)
        )
        params: dict[str, Any] = {
            "requestId": request_id,
            "responseCode": reply.status_code,
            "responseHeaders": _fulfill_headers(reply.headers),
            "body": base64.b64encode(reply.content).decode("ascii"),
        }
        self._client._call(self._session, "send", "Fetch.fulfillRequest", params)

    def _continue(
        self, request_id: str, headers: Mapping[str, str], configured: Mapping[str, str]
    ) -> None:
        params: dict[str, Any] = {"requestId": request_id}
        if configured:
            names = {name.lower() for name in configured}
            params["headers"] = [
                {"name": k, "value": v}
                for k, v in headers.items()
                if k.lower() not in names and not k.startswith(":")
            ] + [{"name": k, "value": v} for k, v in configured.items()]
        self._client._call(self._session, "send", "Fetch.continueRequest", params)

    def _chain(
        self,
        event: dict[str, Any],
        url: str,
        resource_type: str,
        headers: Mapping[str, str],
        relevant: bool,
    ) -> _Chain:
        """The chain of this hop, updated with it. Every hop is tracked, so a chain that left its
        origin (even through hops nothing scoped) is never first-party again."""
        network_id = event.get("networkId")
        origin = origin_of(url)
        known = self._chains.get(str(network_id)) if network_id else None
        if known is not None and event.get("redirectedRequestId"):
            known.first_party = known.first_party and origin is not None and origin == known.origin
            return known
        first_party = relevant and self._first_party(event, url, origin, resource_type, headers)
        chain = _Chain(first_party=first_party, origin=origin)
        if network_id:
            self._chains[str(network_id)] = chain
        return chain

    def _first_party(
        self,
        event: dict[str, Any],
        url: str,
        origin: Origin | None,
        resource_type: str,
        headers: Mapping[str, str],
    ) -> bool:
        """Whether a new request (not a redirect hop) is first-party (see "Scoped requests")."""
        if origin is None or event.get("redirectedRequestId"):
            return False  # a hop of a chain this page's handler never saw start
        frame_id = str(event.get("frameId") or "")
        document = resource_type == "Document"
        if (
            document
            and frame_id == self._main_frame
            and self._navigation is not None
            and self._navigation == _canonical(url)
        ):
            return True  # the client's own navigation of the page
        initiator = _header(headers, "origin")
        if initiator is not None and origin_of(initiator) != origin:
            return False  # a CORS request from another (or a null) origin
        frames = self._frames()
        lineage = self._lineage(frames, frame_id)
        if document and frame_id != self._main_frame:
            lineage = lineage[1:]  # a frame's navigation is initiated by its parent
        return bool(lineage) and all(origin_of(frames[f][1]) == origin for f in lineage)

    def _frames(self) -> dict[str, tuple[str | None, str]]:
        """Frame id -> (parent id, security origin) of the page's frame tree now."""
        frames: dict[str, tuple[str | None, str]] = {}
        pending: list[tuple[dict[str, Any], str | None]] = [
            (self._client._call(self._session, "send", "Page.getFrameTree")["frameTree"], None)
        ]
        while pending:
            node, parent = pending.pop()
            frame = node.get("frame") or {}
            frame_id = str(frame.get("id"))
            frames[frame_id] = (parent, str(frame.get("securityOrigin") or ""))
            pending.extend((child, frame_id) for child in node.get("childFrames") or [])
        return frames

    @staticmethod
    def _lineage(frames: Mapping[str, tuple[str | None, str]], frame_id: str) -> list[str]:
        """``frame_id`` and its ancestors up to the main frame (empty for an unknown frame)."""
        out: list[str] = []
        current: str | None = frame_id
        while current is not None and current in frames and current not in out:
            out.append(current)
            current = frames[current][0]
        return out


class _Custody:
    """What a client's browser holds outside Python: its global slot and its process tree.

    Shared with the client's finalizer (never the client itself): a client dropped without
    ``close()`` hands both to :func:`~mi.collectors.browser_guard.abandon`, which frees the slot
    only once the tree is confirmed gone."""

    def __init__(self, slot: BrowserSlot) -> None:
        self.slot = slot
        self.processes: BrowserProcesses | None = None
        self.run: RunScratch | None = None  # removed once the tree is gone, like the slot is freed

    def abandon(self) -> None:
        processes, self.processes = self.processes, None
        run, self.run = self.run, None
        abandon(processes, self.slot)
        if processes is None and run is not None:
            run.remove()  # no tree was ever recorded: nothing runs from it


class BrowserClient:
    """A :class:`~mi.collectors.http.Fetcher` backed by one lazily launched Chromium.

    ``playwright_factory`` returns the ``sync_playwright()`` context manager and is injectable for
    tests, as is ``hop_transport`` (the httpx transport of the hops httpx sends: pinned-domain
    requests and session downloads; by default the source's domain-scoped TLS trust).
    ``documents`` fetches direct document links over plain HTTP (``public_browser``); with none,
    they are downloaded hop by hop with the browser context's cookies (``authenticated_manual``).
    """

    def __init__(
        self,
        settings: BrowserSettings,
        *,
        documents: Fetcher | None = None,
        playwright_factory: Callable[[], AbstractContextManager[Any]] | None = None,
        sleep: Callable[[float], None] | None = None,
        monotonic: Callable[[], float] | None = None,
        wall_clock: Callable[[], float] | None = None,
        uniform: Callable[[float, float], float] | None = None,
        challenge_grace_seconds: float | None = None,
        hop_transport: httpx.BaseTransport | None = None,
        available_memory: Callable[[], int | None] | None = None,
        processes: Callable[..., BrowserProcesses] | None = None,
    ) -> None:
        if settings.jitter_seconds is not None:
            low, high = settings.jitter_seconds
            if low < 0 or high < low:
                raise ValueError(f"invalid jitter_seconds {settings.jitter_seconds!r}")
        self.settings = settings
        self._documents = documents
        self._factory = playwright_factory or default_playwright
        self._sleep = sleep or time.sleep
        self._monotonic = monotonic or time.monotonic
        # the launch breaker's state is shared between processes: wall-clock times (not monotonic)
        self._wall = wall_clock or time.time
        self._uniform = uniform or random.SystemRandom().uniform
        self._grace = (
            CHALLENGE_GRACE_SECONDS if challenge_grace_seconds is None else challenge_grace_seconds
        )
        self._args = launch_args(headed=settings.headed, disable_http2=settings.disable_http2)
        # built now so a missing or tampered CA bundle fails before any browser is launched
        transport = scoped_transport(settings.tls_trust, bundle_dir(settings.data_root))
        if hop_transport is not None:
            if transport is not None:
                transport.close()
            transport = hop_transport
        self._hop_client = httpx.Client(
            transport=transport or ValidatedHTTPTransport(verify=True),
            follow_redirects=False,
            timeout=httpx.Timeout(settings.timeout_seconds),
            trust_env=False,
        )
        self._scope = HeaderScope(settings.headers, settings.source_url)
        self._secrets = tuple(v for v in settings.headers.values() if v)
        # pages are intercepted only when something must be scoped (see "Scoped requests")
        self._intercepts = settings.tls_trust is not None or bool(self._scope)
        self._playwright_cm: AbstractContextManager[Any] | None = None
        self._browser: Any = None
        self._context: Any = None
        self._user_agent: str | None = settings.user_agent
        self._last_request: dict[str, float] = {}
        self._last_authenticated_request: float | None = None
        self._deadline: float | None = None
        self._rpc_timed_out = False
        self._limits = settings.limits or BrowserLimits.from_env()
        self._available_memory = available_memory
        self._process_factory = processes or BrowserProcesses
        self._processes: BrowserProcesses | None = None
        self._run: RunScratch | None = None  # this browser's TMPDIR (profile, artifacts)
        self._slot = BrowserSlot(
            settings.data_root,
            self._limits,
            sleep=self._sleep,
            monotonic=self._monotonic,
            processes=self._process_factory,
        )
        # A client dropped without close() must neither keep its global slot until process exit
        # nor free it while its Chromium may still run: the finalizer kills the tree and frees
        # the slot once the tree is confirmed gone (custody stays in browser_guard until then).
        self._custody = _Custody(self._slot)
        weakref.finalize(self, _Custody.abandon, self._custody)
        self._phase = "start"
        self._phases: dict[str, float] = {}

    # -- lifecycle -------------------------------------------------------------------------

    def _run_left(self) -> float | None:
        """Seconds left before the run deadline (``None``: no run deadline)."""
        run_deadline = self.settings.run_deadline
        return None if run_deadline is None else run_deadline - self._monotonic()

    def _run_deadline_reached(self) -> bool:
        left = self._run_left()
        return left is not None and left <= 0

    def _wait_left(self) -> float | None:
        """At most how long a startup wait (the global slot, confirming a failed launch attempt
        gone) may take: what is left of the run deadline and of the caller's response deadline
        (a web visit's budget, see :func:`~mi.collectors.http.response_deadline`), whichever
        ends first; ``None`` without either."""
        lefts = [left for left in (self._run_left(), deadline_left()) if left is not None]
        return min(lefts) if lefts else None

    def _run_deadline_error(self, phase: str) -> BrowserRunDeadlineError:
        report = self.phase_report()
        return BrowserRunDeadlineError(
            f"run deadline reached during {phase}" + (f" ({report})" if report else "")
        )

    def _capped(self, deadline: float) -> float:
        """``deadline``, no later than the run deadline."""
        run_deadline = self.settings.run_deadline
        return deadline if run_deadline is None else min(deadline, run_deadline)

    def _teardown_deadline(self) -> float | None:
        """When a teardown's graceful steps (context close, browser close, driver stop) must all
        have ended: the run deadline, or, for a run whose time is (nearly) up, one short
        allowance from now (``RUN_DEADLINE_CLEANUP_SECONDS``) shared by every step. ``None``
        without a run deadline: each step keeps its own bound."""
        run_deadline = self.settings.run_deadline
        if run_deadline is None:
            return None
        return max(run_deadline, self._monotonic() + RUN_DEADLINE_CLEANUP_SECONDS)

    def _teardown_seconds(self, until: float | None) -> float:
        seconds = self.settings.timeout_seconds
        return seconds if until is None else min(seconds, until - self._monotonic())

    @contextlib.contextmanager
    def _driver_lifecycle(self, *, until: float | None = None) -> Iterator[None]:
        """Bound the Playwright driver's own start (spawn and handshake, the headless-shell
        lookup) by the run deadline, and its stop by the teardown's end (``until``, see
        :meth:`_teardown_deadline`), through :func:`_driver_seconds`. Without a run deadline the
        driver keeps its own bound."""
        if self.settings.run_deadline is None:
            yield
            return
        end = self.settings.run_deadline if until is None else until

        def seconds() -> float:
            return end - self._monotonic()

        token = _driver_allowance.set(seconds)
        try:
            yield
        finally:
            _driver_allowance.reset(token)

    def _call(self, target: Any, method: str, *args: Any, **kwargs: Any) -> Any:
        seconds = self.settings.timeout_seconds
        if self._deadline is not None:
            seconds = min(seconds, self._deadline - self._monotonic())
        else:
            # browser startup (launch, context): bounded by the caller's deadline, if any
            seconds = limit_to_deadline(seconds)
        run_left = self._run_left()
        if run_left is not None:
            seconds = min(seconds, run_left)
        try:
            result = _browser_call(target, method, seconds, *args, **kwargs)
            if (
                self._deadline is not None and self._monotonic() >= self._deadline
            ) or self._run_deadline_reached():
                raise TimeoutError("browser fetch deadline exceeded")
            return result
        except TimeoutError:
            self._rpc_timed_out = True
            raise

    def _cleanup_seconds(self) -> float:
        """A cleanup call's own finite allowance, so an exhausted fetch can still close its page
        or answer a hop it refused: past a run deadline only a short one."""
        seconds = self.settings.timeout_seconds
        run_left = self._run_left()
        if run_left is not None:
            seconds = min(seconds, max(run_left, RUN_DEADLINE_CLEANUP_SECONDS))
        return seconds

    def _cleanup_call(self, target: Any, method: str, *args: Any) -> Any:
        try:
            return _browser_call(target, method, self._cleanup_seconds(), *args)
        except TimeoutError:
            self._rpc_timed_out = True  # wedged: the fetch ends with the tree killed
            raise

    def _close_page(self, page: Any) -> None:
        # A page that does not close is killed instead (with the rest of the tree).
        try:
            _browser_call(page, "close", self._cleanup_seconds())
        except Exception:
            # An unresolved close leaves a live page behind. Discard the context/driver at
            # fetch completion, using the same bounded teardown as a timed-out RPC.
            self._rpc_timed_out = True

    def _new_page(self, context: Any) -> Any:
        try:
            return self._call(context, "new_page")
        except Exception as exc:
            detail = (
                self._deadline_detail()
                if isinstance(exc, TimeoutError)
                else describe_error(exc, self._secrets)
            )
            raise httpx.TransportError(f"browser page creation failed: {detail}") from None

    def _start(self) -> Any:
        if self._context is not None:
            return self._context
        # Bounds before anything is spawned: the launch breaker (repeated failed starts of any
        # process sharing the data root), memory floor, this process's one browser, and a global
        # slot. Each refusal is a BrowserUnavailableError naming its knob.
        breaker_key = str(self.settings.data_root)
        probe = launch_breaker.check(breaker_key, self._limits, self._wall())
        try:
            context = self._start_bounded(breaker_key, probe)
        except BaseException:
            # a probe that ended without a verdict (deadline, busy slot, ...) gives its lease back
            launch_breaker.settle(breaker_key, probe)
            raise
        return context

    def _start_bounded(self, breaker_key: str, probe: str) -> Any:
        s = self.settings
        check_memory(self._limits, self._available_memory)
        claim_process_browser(self)
        try:
            self._slot.acquire(max_wait=self._wait_left())
        except BaseException as exc:
            release_process_browser(self)
            if isinstance(exc, BrowserBusyError) and self._run_deadline_reached():
                raise self._run_deadline_error("slot wait") from None
            raise
        try:
            # The first readings can be minutes old after a slot wait (another browser may have
            # just started, and the launches queued ahead of this one may have failed: of every
            # process sharing the data root, only the first failures may start a driver): ask
            # again immediately before anything is spawned.
            launch_breaker.check(breaker_key, self._limits, self._wall(), holding=probe)
            check_memory(self._limits, self._available_memory)
        except BaseException:
            self._slot.release()
            release_process_browser(self)
            raise
        launching = False  # the driver and Chromium are being started: a failure now counts
        try:
            # ``starting`` covers the start until the tree is registered below: a SIGTERM in
            # between (the driver handshake takes a while under load) stops the driver being
            # spawned and removes ``run``, which neither a tree nor the finalizer knows yet.
            with (
                pinned_environment(s.data_root) as scratch,
                self._driver_lifecycle(),
                starting() as pending,
            ):
                try:
                    run = RunScratch(scratch)
                except UnsafePathError as exc:
                    raise BrowserUnavailableError(f"unsafe browser scratch path: {exc}") from exc
                self._run = self._custody.run = run
                pending.cleanup = run.remove
                use_run_scratch(run)  # restored with the rest on exit
                try:
                    downloads = private_dir(s.data_root, BROWSER_ROOT_DIRNAME, "downloads")
                except UnsafePathError as exc:
                    raise BrowserUnavailableError(f"unsafe browser downloads path: {exc}") from exc
                launching = True
                cm = self._factory()
                try:
                    playwright = cm.__enter__()
                except Exception as exc:
                    detail = describe_error(exc)
                    if (
                        "Connection closed while reading from the driver" in detail
                        or "Playwright driver lifecycle deadline exceeded" in detail
                    ):
                        try:
                            check_memory(self._limits, self._available_memory)
                        except BrowserMemoryPressureError as pressure:
                            log.warning(
                                "playwright driver start classified as memory pressure: %s; %s",
                                detail,
                                pressure,
                            )
                            raise BrowserMemoryPressureError(
                                f"playwright driver start: {detail}; {pressure}"
                            ) from exc
                    if isinstance(exc, BrowserUnavailableError):
                        raise
                    raise BrowserUnavailableError(f"playwright failed to start: {detail}") from exc
                self._playwright_cm = cm
                driver_pid = getattr(playwright, "driver_pid", None)
                # With a known driver, Chromium also carries a unique switch so its group is
                # found even if the driver dies before answering launch (see browser_guard).
                marker = new_launch_marker() if driver_pid is not None else None
                self._processes = self._process_factory(driver_pid, marker=marker)
                self._processes.on_finish(run.remove)  # whichever path reaps the tree
                self._custody.processes = self._processes
                self._processes.register()
                if marker is not None:
                    # Write-ahead custody that outlives this process: should this browser not
                    # be confirmed gone before it ends, the slot's next holder reaps it first.
                    self._slot.record_tree(marker)
                require_chromium_executable(playwright, headed=s.headed)
                args = [*self._args, marker] if marker else self._args
                self._browser = self._launch(playwright, args, downloads)
                # Record Chromium's process groups while the driver (their parent) is alive. A
                # browser whose tree is unknown is never used: were this process terminated
                # while the table stays unreadable, its cleanup could not find that Chromium.
                if not self._processes.refresh():
                    raise BrowserUnavailableError(
                        "the launched browser's processes could not be listed (process table "
                        "unreadable); it is not used"
                    )
        except BaseException as exc:
            # The failure is recorded before the slot is freed (close_browser): the launches
            # queued on it, in this process or another, ask the breaker as soon as they hold it.
            try:
                if launching:
                    self._start_failed(breaker_key, exc)
            finally:
                self.close_browser()
            raise
        context_kwargs: dict[str, Any] = {}
        if s.user_agent:
            context_kwargs["user_agent"] = s.user_agent
        if s.storage_state is not None:
            # as data: given a path, Playwright would read the file again (following symlinks)
            context_kwargs["storage_state"] = dict(s.storage_state)
        try:
            self._context = self._call(self._browser, "new_context", **context_kwargs)
        except BaseException as exc:
            try:
                if isinstance(exc, Exception):
                    self._start_failed(breaker_key, exc)
            finally:
                self.close_browser()
            if not isinstance(exc, Exception):
                raise
            raise BrowserUnavailableError(
                f"playwright context creation failed: {describe_error(exc, self._secrets)}"
            ) from None
        launch_breaker.succeeded(breaker_key)
        return self._context

    def _start_failed(self, key: str, exc: BaseException) -> None:
        """Count a failed start towards the launch breaker, unless the failure says nothing about
        the browser: the caller's deadlines and the bounds that refuse before launching."""
        if not isinstance(exc, Exception) or isinstance(
            exc,
            (
                BrowserBusyError,
                BrowserMemoryPressureError,
                BrowserRunDeadlineError,
                BrowserLaunchSuspendedError,
                httpx.TimeoutException,
            ),
        ):
            return
        launch_breaker.failed(key, self._limits, self._wall())

    def _launch(self, playwright: Any, args: list[str], downloads: Path) -> Any:
        last: Exception | None = None
        for attempt in range(1, LAUNCH_ATTEMPTS + 1):
            seconds = self.settings.timeout_seconds
            run_left = self._run_left()
            if run_left is not None:
                seconds = min(seconds, run_left)
            try:
                return self._call(
                    playwright.chromium,
                    "launch",
                    headless=not self.settings.headed,
                    args=args,
                    downloads_path=str(downloads),
                    timeout=max(1, int(limit_to_deadline(seconds) * 1000)),
                )
            except Exception as exc:
                if isinstance(exc, TimeoutError) or type(exc).__name__ == "TimeoutError":
                    # A launch that times out may still have spawned Chromium. Never retry it
                    # (under memory pressure each retry adds a browser): kill the whole tree.
                    self._kill_processes()
                    if self._run_deadline_reached():
                        raise self._run_deadline_error("launch") from None
                    raise BrowserUnavailableError(
                        "playwright chromium launch timed out after "
                        f"{self.settings.timeout_seconds:g}s; killing the browser process tree"
                    ) from None
                if deadline_spent():
                    raise  # the caller's deadline ended the launch: no relaunch after it
                last = exc
                log.warning(
                    "chromium launch attempt %d/%d failed: %s",
                    attempt,
                    LAUNCH_ATTEMPTS,
                    describe_error(exc),
                )
                if attempt < LAUNCH_ATTEMPTS:
                    # A failed attempt may have spawned Chromium: never stack another on it. It
                    # is killed, and the launch is retried only once it is confirmed gone: an
                    # unreadable process table confirms nothing (its Chromium may run untracked).
                    if self._processes is not None and not self._processes.ensure_gone(
                        wait_seconds=self._kill_wait_seconds(), include_driver=False
                    ):
                        raise BrowserUnavailableError(
                            "playwright chromium launch failed and the failed attempt's "
                            "processes could not be confirmed gone, so it is not retried: "
                            f"{describe_error(exc)}"
                        ) from None
                    pause = 2.0 * attempt
                    run_left = self._run_left()
                    if run_left is not None and pause >= run_left:
                        raise self._run_deadline_error("launch") from None
                    pause_within_deadline(pause, self._sleep)
        detail = describe_error(last) if last is not None else "unknown error"
        raise BrowserUnavailableError(f"playwright chromium launch failed: {detail}") from last

    def _kill_processes(self) -> None:
        if self._processes is not None:
            self._processes.kill()

    def _kill_wait_seconds(self) -> float:
        """How long a kill may wait to be confirmed: ``KILL_WAIT_SECONDS``, and no longer than
        the time left of the run or of the caller's response deadline (past it, the launch
        fails and teardown takes over)."""
        left = self._wait_left()
        if left is None:
            return KILL_WAIT_SECONDS
        return max(0.0, min(KILL_WAIT_SECONDS, left))

    def close_browser(self) -> None:
        """Close the context, the browser and the driver (each even if another fails), then
        make sure no process of this browser survives, and free its slot. A tree that cannot be
        confirmed gone keeps the slot and is quarantined (:func:`browser_guard.quarantine`).

        After a timed-out call the browser is presumed wedged: its tree is killed first instead
        of spending a graceful-close allowance per object on it. So is a browser whose graceful
        close does not answer within its allowance. With a run deadline, the graceful steps share
        one allowance (:meth:`_teardown_deadline`): past the run's end, only a short one."""
        context, browser, cm = self._context, self._browser, self._playwright_cm
        processes, self._processes = self._processes, None
        run, self._run = self._run, None
        self._custody.processes = None  # this close takes custody of the tree from here on
        self._custody.run = None
        self._context = self._browser = self._playwright_cm = None
        wedged = self._rpc_timed_out
        self._rpc_timed_out = False
        until = self._teardown_deadline()
        try:
            tracked = processes is not None and processes.tracked
            if wedged and tracked:
                processes.kill()  # type: ignore[union-attr]
                context = browser = None
            for target in (context, browser):
                if target is None:
                    continue
                try:
                    _browser_call(target, "close", self._teardown_seconds(until))
                except TimeoutError:
                    if tracked:
                        # Wedged: kill the tree rather than wait out another close.
                        processes.kill()  # type: ignore[union-attr]
                        break
                except Exception:  # a close that failed (e.g. already gone): carry on
                    pass
            if cm is not None:
                with contextlib.suppress(Exception):
                    self._stop_driver(cm, until)
        finally:
            gone = processes is None
            try:
                if processes is not None:
                    gone = processes.ensure_gone()
                    if gone:
                        # Runs the cleanups too: the scratch directory goes (RunScratch).
                        processes.finish()
                if gone and run is not None:
                    run.remove()  # also when no process tree was ever recorded
            finally:
                if gone:
                    self._slot.release()
                else:
                    # Not confirmed gone (survivors, or no readable process table): the slot,
                    # SIGTERM/exit registration and watchdog custody stay with the tree, and
                    # this process launches nothing else until a later check reaps it.
                    quarantine(processes, self._slot.transfer())  # type: ignore[arg-type]
                release_process_browser(self)

    def _stop_driver(self, cm: AbstractContextManager[Any], until: float | None) -> None:
        with self._driver_lifecycle(until=until):
            cm.__exit__(None, None, None)

    def close(self) -> None:
        try:
            self.close_browser()
        finally:
            try:
                self._hop_client.close()
            finally:
                if self._documents is not None:
                    self._documents.close()

    def __enter__(self) -> BrowserClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- fetching --------------------------------------------------------------------------

    def get(
        self,
        url: str,
        validators: Validators | None = None,
        *,
        discover: bool = False,
        validate_url: Callable[[str], None] | None = None,
    ) -> HttpResponse:
        self._phases = {}
        if self._run_deadline_reached():
            raise self._run_deadline_error("start")
        if validate_url is not None:
            # Checked before anything is contacted, and only within the run's time.
            self._phase = "destination check"
            try:
                validate_url(url)
            except BrowserRunDeadlineError:
                raise
            except Exception:
                if self._run_deadline_reached():
                    raise self._run_deadline_error(self._phase) from None
                raise
            if self._run_deadline_reached():
                raise self._run_deadline_error(self._phase)
        try:
            response = self._fetch(url, validators, discover=discover, validate_url=validate_url)
        except (BrowserRunDeadlineError, BotChallengeError):
            # A challenge the page (or a download hop) answered with stands even when the run's
            # time ran out during its grace or the teardown after it: reported as the run
            # deadline, the caller would take a refusal for a slow fetch and go on requesting.
            raise
        except Exception:
            # Whatever ran out first (an RPC, the slot wait), a fetch that failed at or past the
            # run deadline is reported as the run deadline.
            if self._run_deadline_reached():
                raise self._run_deadline_error(self._phase) from None
            raise
        if self._run_deadline_reached():
            raise self._run_deadline_error(self._phase)
        return response

    def _fetch(
        self,
        url: str,
        validators: Validators | None,
        *,
        discover: bool,
        validate_url: Callable[[str], None] | None,
    ) -> HttpResponse:
        if is_document_url(url) and self._documents is not None:
            self._phase = "download"
            with response_deadline(
                self._capped(self._monotonic() + limit_to_deadline(self.settings.timeout_seconds)),
                self._monotonic,
            ):
                return self._documents.get(url, validators)
        # Pacing and Chromium startup run inside the caller's deadline (a visit budget set with
        # ``response_deadline``): every wait (the global slot and a failed attempt's kill
        # included), the driver start, each launch attempt and the context are capped to what
        # is left of it, so neither can overrun the visit (nor the run deadline, if any).
        self._phase = "pacing"
        self._wait_for_host(url)
        self._phases = {}
        self._enter_phase("launch")
        try:
            self._start()
        except Exception as exc:
            if not deadline_spent():
                raise
            raise httpx.TimeoutException(
                f"browser startup reached the response deadline: {describe_error(exc, self._secrets)}"
            ) from None
        self._enter_phase("page")
        # the fetch's own timeout starts once the browser is up, again within that deadline
        self._deadline = self._capped(
            self._monotonic() + limit_to_deadline(self.settings.timeout_seconds)
        )
        try:
            return self._get(url, validators, discover=discover, validate_url=validate_url)
        finally:
            self._enter_phase(None)
            self._deadline = None
            if self._rpc_timed_out:
                self.close_browser()

    # -- phase timing (diagnostics) ----------------------------------------------------------

    def _enter_phase(self, phase: str | None) -> None:
        """Close the running phase's clock and start ``phase`` (``None``: stop)."""
        now = self._monotonic()
        started = self._phases.pop("_started", None)
        if started is not None:
            self._phases[self._phase] = self._phases.get(self._phase, 0.0) + now - started
        if phase is not None:
            self._phase = phase
            self._phases["_started"] = now

    def phase_report(self) -> str:
        """``launch 0.4s, page 12.1s, navigation 17.9s`` for the latest fetch (no URLs)."""
        timings = dict(self._phases)
        started = timings.pop("_started", None)
        if started is not None:
            timings[self._phase] = timings.get(self._phase, 0.0) + self._monotonic() - started
        return ", ".join(f"{name} {seconds:.1f}s" for name, seconds in timings.items())

    def _deadline_detail(self) -> str:
        return (
            f"browser fetch deadline exceeded during {self._phase} "
            f"(budget {self.settings.timeout_seconds:g}s; {self.phase_report()})"
        )

    def _get(
        self,
        url: str,
        validators: Validators | None = None,
        *,
        discover: bool = False,
        validate_url: Callable[[str], None] | None = None,
    ) -> HttpResponse:
        """Render ``url`` (``validators`` cannot apply to a rendered page and are ignored)."""
        if is_document_url(url):
            return self._download(url, validators, validate_url)
        context = self._start()
        assert self._deadline is not None
        deadline = self._deadline
        capture = (
            JsonCapture(read=lambda response: self._call(response, "text"))
            if discover and self.settings.capture_xhr
            else None
        )
        page = self._new_page(context)
        main = _MainDocument(page)
        try:
            page.on("response", main.on_response)
            if capture is not None:
                page.on("response", capture.on_response)
            try:
                interceptor = (
                    _Interceptor(
                        self,
                        self._call(context, "new_cdp_session", page),
                        validate_url=validate_url,
                    )
                    if self._intercepts or validate_url is not None
                    else None
                )
                # The navigation's budget starts now: page creation (a window in headed mode,
                # slow under memory pressure) must not consume it. Each part stays bounded.
                self._enter_phase("navigation")
                self._deadline = deadline = self._capped(
                    self._monotonic() + limit_to_deadline(self.settings.timeout_seconds)
                )
                nav_seconds = self.settings.timeout_seconds
                run_left = self._run_left()
                if run_left is not None:
                    nav_seconds = min(nav_seconds, run_left)
                timeout_ms = max(1, int(nav_seconds * 1000))
                with interceptor.navigation(url) if interceptor else contextlib.nullcontext():
                    try:
                        reply = self._call(
                            page, "goto", url, wait_until="domcontentloaded", timeout=timeout_ms
                        )
                    except Exception:
                        if interceptor is not None and interceptor.rejected is not None:
                            raise interceptor.rejected from None  # why the navigation failed
                        raise
                self._enter_phase("settle")
                self._settle(page, capture is not None, deadline)
                self._enter_phase("content")
                html = self._content(page, deadline)
                # A client-side navigation can deliver a new response during content retries.
                shown = main.response or reply
                status = shown.status if shown is not None else 200
                headers = dict(shown.headers) if shown is not None else {}
                vendor = detect_bot_challenge(status, html, headers)
                if vendor:
                    self._enter_phase("challenge")
                    html, vendor, status = self._await_challenge(
                        page, main, vendor, status, headers, deadline
                    )
                final_url = page.url
                rejected = interceptor.rejected if interceptor is not None else None
                if rejected is not None and not (
                    vendor and isinstance(rejected, BrowserRunDeadlineError)
                ):
                    # A later navigation of the page was refused. One refused only because the
                    # run's time was up (the challenge reloading itself) leaves the challenge
                    # standing: running out of time is no answer of the page.
                    raise rejected
                if validate_url is not None and not vendor:
                    # The page is about to be returned: its final address is checked (a page
                    # that still shows a challenge is never returned, so it needs no check).
                    if self._run_deadline_reached():
                        raise self._run_deadline_error(self._phase)  # no check starts past it
                    validate_url(final_url)
            except BotChallengeError:
                raise
            except Exception as exc:
                detail = (
                    self._deadline_detail()
                    if isinstance(exc, TimeoutError)
                    else describe_error(exc, self._secrets)
                )
                raise httpx.TransportError(
                    f"browser navigation to {redact_url(url)} failed: {detail}"
                ) from None
        finally:
            self._close_page(page)
        if vendor:
            raise BotChallengeError(vendor, url, status)
        if status >= 400:
            request = httpx.Request("GET", url)
            raise httpx.HTTPStatusError(
                f"HTTP {status} for {redact_url(url)}",
                request=request,
                response=httpx.Response(status, request=request),
            )
        return HttpResponse(
            requested_url=url,
            final_url=final_url,
            status_code=status,
            headers=httpx.Headers({"content-type": "text/html; charset=utf-8"}),
            content=html.encode("utf-8"),
            encoding="utf-8",
            extra_link_bodies=tuple(capture.bodies) if capture is not None else (),
        )

    def _remaining_ms(self, deadline: float) -> int:
        return max(0, int((deadline - self._monotonic()) * 1000))

    def _settle(self, page: Any, discover: bool, deadline: float) -> None:
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

        # "load" is best-effort: long-lived resources must not prevent reading the DOM.
        timeout = min(LOAD_SETTLE_MS, self._remaining_ms(deadline))
        if timeout > 0:  # Playwright treats a zero timeout as unbounded.
            with contextlib.suppress(PlaywrightTimeoutError):
                self._call(page, "wait_for_load_state", "load", timeout=timeout)
        ms = self.settings.settle_ms
        if ms is None:
            ms = SETTLE_MS_DISCOVER if discover else SETTLE_MS
        ms = min(ms, self._remaining_ms(deadline))
        if ms > 0:
            self._call(page, "wait_for_timeout", ms)

    def _content(self, page: Any, deadline: float) -> str:
        """Retry only the transient DOM-read race, without issuing another navigation."""
        for attempt in range(CONTENT_ATTEMPTS):
            try:
                html = _browser_call(page, "content", deadline - self._monotonic())
                if self._monotonic() >= deadline:
                    raise TimeoutError("browser fetch deadline exceeded")
                return html
            except Exception as exc:
                if isinstance(exc, TimeoutError):
                    self._rpc_timed_out = True
                remaining = self._remaining_ms(deadline)
                if (
                    "page is navigating" not in str(exc).lower()
                    or attempt == CONTENT_ATTEMPTS - 1
                    or remaining <= 0
                ):
                    raise
                self._call(page, "wait_for_timeout", min(CONTENT_RETRY_MS, remaining))
                if self._remaining_ms(deadline) <= 0:
                    raise
        raise AssertionError("unreachable")

    def _await_challenge(
        self,
        page: Any,
        main: _MainDocument,
        vendor: str,
        status: int,
        headers: dict[str, str],
        fetch_deadline: float,
    ) -> tuple[str, str | None, int]:
        """Give a self-solving challenge a grace period; returns (html, vendor-or-None, status).

        Each poll re-checks against the main document now shown: a challenge that reloads the
        page is judged by the new response's status and headers, so an unchanged header-only
        challenge (``cf-mitigated: challenge``) never counts as cleared. A challenge that clears
        in place leaves only its own refusal status behind, which then no longer applies.

        The wait ends with the grace or at ``fetch_deadline`` (the fetch's own timeout, within
        the caller's response and run deadlines), whichever comes first, and only a poll that
        reads the page cleared ends it otherwise: a poll that time cuts (see :meth:`_poll`) ends
        the wait with the challenge still standing, never with a timeout. Every poll that
        completes in time is judged as soon as it answers, the first (right after the page's
        own read) included: one that finds the page cleared returns it even when no time is
        left for another poll."""
        deadline = min(self._monotonic() + self._grace, fetch_deadline)
        seen = main.count
        reloaded = False
        html: str | None = ""
        # The page's own read has already established the challenge. No read starts at/after
        # grace expiry, including after the final polling sleep.
        while self._monotonic() < deadline:
            html = self._poll(page, deadline)
            if html is None:
                break  # the wait's time ran out during the read: the challenge stands
            if main.count != seen and main.response is not None:
                seen, reloaded = main.count, True
                status, headers = main.response.status, dict(main.response.headers)
            vendor_now = detect_bot_challenge(status, html, headers)
            if vendor_now is None:
                if not reloaded and status in REFUSAL_STATUSES:
                    status = 200
                return html, None, status
            vendor = vendor_now
            left = deadline - self._monotonic()
            if left <= 0:
                break
            self._sleep(min(CHALLENGE_POLL_SECONDS, left))
        return html or "", vendor, status

    def _poll(self, page: Any, deadline: float) -> str | None:
        """A DOM read of a challenge's grace (:meth:`_content`, bounded by ``deadline``), or
        ``None`` when the grace's time ran out first: the read was cut at ``deadline`` or
        answered past it (a timed-out read: the browser is still torn down as wedged), or it
        failed with no time left for another attempt. Running out of time is no answer of the
        page, so the challenge stands. Any other failure, with time left, still fails the fetch."""
        try:
            return self._content(page, deadline)
        except Exception as exc:
            if isinstance(exc, TimeoutError) or self._remaining_ms(deadline) <= 0:
                return None
            raise

    # -- hops sent by httpx ------------------------------------------------------------------

    def _pinned(self, url: str) -> bool:
        """An HTTPS URL on a ``tls_trust`` domain: only httpx, with the pinned CA, may fetch it."""
        trust = self.settings.tls_trust
        try:
            https = urlsplit(url).scheme.lower() == "https"
        except ValueError:
            return False
        return https and trust is not None and trust.covers_host(_host(url))

    def _context_cookies(self) -> list[dict[str, Any]]:
        if self._context is None:
            return []
        try:
            return list(self._call(self._context, "cookies"))
        except Exception as exc:
            raise CookieSyncError(
                f"could not read the browser context's cookies: {describe_error(exc)}"
            ) from None

    def _hop_headers(
        self,
        url: str,
        base: Mapping[str, str],
        allowed: frozenset[str] | None,
        configured: Mapping[str, str],
    ) -> dict[str, str]:
        """Transport-safe hop headers plus ``configured``. ``allowed=None`` preserves Chromium's
        native cookies, including their absence. Only direct downloads select context cookies
        themselves, using the explicit SameSite set in ``allowed``."""
        headers = {
            k: v
            for k, v in base.items()
            if k.lower() not in _HOP_REQUEST_DROP
            and not k.startswith(":")
            and not (allowed is not None and k.lower() == "cookie")
        }
        headers["accept-encoding"] = _HOP_ACCEPT_ENCODING
        if allowed:
            cookie = cookie_header(self._context_cookies(), url, allowed=allowed)
            if cookie:
                headers["cookie"] = cookie
        names = {name.lower() for name in configured}
        headers = {k: v for k, v in headers.items() if k.lower() not in names}
        headers.update(configured)
        return headers

    def _send_hop(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes | None
    ) -> httpx.Response:
        """One request, no redirect followed; the body is read and the connection released."""
        seconds = self.settings.timeout_seconds
        if self._deadline is not None:
            seconds = min(seconds, self._deadline - self._monotonic())
        if seconds <= 0:
            raise httpx.TimeoutException("browser fetch deadline exceeded")
        request = self._hop_client.build_request(
            method, url, headers=headers, content=body, timeout=seconds
        )
        try:
            return send_with_deadline(
                self._hop_client,
                request,
                deadline=(
                    self._deadline if self._deadline is not None else self._monotonic() + seconds
                ),
                monotonic=self._monotonic,
            )
        finally:
            self._hop_client.cookies.clear()  # the browser context owns cookies

    def _store_cookies(self, reply: httpx.Response, url: str) -> None:
        """Store a hop's Set-Cookie answers in the browser context (raises if that fails)."""
        cookies = set_cookies(reply.headers.get_list("set-cookie"), url)
        if not cookies or self._context is None:
            return
        try:
            self._call(self._context, "add_cookies", cookies)
        except Exception as exc:
            raise CookieSyncError(
                f"could not store the cookies {redact_url(url)} set: "
                f"{describe_error(exc, self._secrets)}"
            ) from None

    def _browser_user_agent(self, context: Any) -> str | None:
        if self._user_agent is None:
            page = self._new_page(context)
            try:
                self._user_agent = str(self._call(page, "evaluate", "navigator.userAgent"))
            except Exception:
                return None
            finally:
                self._close_page(page)
        return self._user_agent

    def _download(
        self,
        url: str,
        validators: Validators | None,
        validate_url: Callable[[str], None] | None = None,
    ) -> HttpResponse:
        """A document fetched hop by hop with the browser context's cookies (see "Downloads")."""
        context = self._start()
        base = {"accept": "*/*"}
        user_agent = self._browser_user_agent(context)
        if user_agent:
            base["user-agent"] = user_agent
        if validators:
            base.update(validators.request_headers())
        try:
            reply, final_url = self._download_hops(url, base, validate_url)
        except httpx.HTTPError as exc:
            raise httpx.TransportError(
                f"browser-session download of {redact_url(url)} failed: "
                f"{describe_error(exc, self._secrets)}"
            ) from None
        reply_headers = reply.headers
        status = reply.status_code
        if status == 304:
            return HttpResponse(url, final_url, 304, reply_headers, not_modified=True)
        content_type = reply_headers.get("content-type", "").lower()
        if status in REFUSAL_STATUSES or content_type.startswith("text/html"):
            vendor = detect_bot_challenge(status, reply.text, dict(reply_headers))
            if vendor is not None:
                raise BotChallengeError(vendor, redact_url(final_url), status)
        if status >= 400:
            request = httpx.Request("GET", url)
            raise httpx.HTTPStatusError(
                f"HTTP {status} for {redact_url(url)}",
                request=request,
                response=httpx.Response(status, headers=reply_headers, request=request),
            )
        return HttpResponse(url, final_url, status, reply_headers, content=reply.content)

    def _download_hops(
        self,
        url: str,
        base: Mapping[str, str],
        validate_url: Callable[[str], None] | None = None,
    ) -> tuple[httpx.Response, str]:
        chain = self._scope.chain()
        first = origin_of(url)
        allowed = ALL_SAME_SITE
        hop = url
        for _ in range(MAX_HOP_REDIRECTS + 1):
            if validate_url is not None and hop != url:
                validate_url(hop)  # a redirect target, checked before it is contacted
            if origin_of(hop) != first:
                allowed = CROSS_SITE_NAVIGATION  # no Strict cookies once the chain left
            headers = self._hop_headers(hop, base, allowed, chain.headers_for(hop))
            reply = self._send_hop("GET", hop, headers, None)
            self._store_cookies(reply, hop)
            target = redirect_target(hop, reply.status_code, reply.headers.get("location"))
            if target is None:
                return reply, hop
            hop = target
        raise httpx.TooManyRedirects(
            f"more than {MAX_HOP_REDIRECTS} redirects", request=httpx.Request("GET", url)
        )

    def _effective_jitter(self) -> tuple[float, float] | None:
        if self.settings.jitter_seconds is not None:
            return self.settings.jitter_seconds
        if self.settings.storage_state is not None and self.settings.delay_seconds > 0:
            return AUTHENTICATED_JITTER_SECONDS
        return None

    def _wait_for_host(self, url: str) -> None:
        delay = self.settings.delay_seconds
        jitter = self._effective_jitter()
        host = _host(url)
        if (delay <= 0 and jitter is None) or not host:
            return
        authenticated = self.settings.storage_state is not None
        previous = self._last_request.get(host)
        if authenticated and self._last_authenticated_request is not None:
            previous = (
                self._last_authenticated_request
                if previous is None
                else max(previous, self._last_authenticated_request)
            )
        if previous is not None:
            extra = self._uniform(jitter[0], jitter[1]) if jitter is not None else 0.0
            target = max(0.0, delay) + extra
            wait = target - (self._monotonic() - previous)
            if wait > 0:
                run_left = self._run_left()
                if run_left is not None and wait >= run_left:
                    # Never sleep into (or past) the run deadline: nothing would be left to fetch.
                    raise BrowserRunDeadlineError(
                        f"run deadline reached during pacing: the next request is due in "
                        f"{wait:.1f}s, {max(run_left, 0.0):.1f}s left"
                    )
                pause_within_deadline(wait, self._sleep)  # ends at the caller's deadline
        stamp = self._monotonic()
        self._last_request[host] = stamp
        if authenticated:
            self._last_authenticated_request = stamp
