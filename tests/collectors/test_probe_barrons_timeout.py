"""Barron's session probe: 'browser fetch deadline exceeded' on host1 (2026-11-17/18), mocked.

Live observations (owner, host1): the Barron's probe failed both days with
``browser fetch deadline exceeded`` while the WSJ probe, which ``probe-sessions`` runs right
before it in the same process, passed (DataDome 401 on 11-17). Prod's headed launches timed
out under memory pressure on 11-18. Neither the failing phase nor the host's memory was
recorded. These tests reproduce, offline, the two mechanisms that fit those observations; the
manual live check in ``docs/04-collector-access-modes.md`` tells them apart on host1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mi.collectors import browser_guard
from mi.collectors.browser import BrowserClient, BrowserSettings
from mi.collectors.probe import probe_session, probe_sessions
from mi.collectors.sessions import SessionInfo

from .fake_browser_processes import ProcessLauncher
from .fake_playwright import FakeContext, FakePage, World
from .test_probe import NOW, TEST_PROBE_URLS, _full_article_html, _save_cookie

BARRONS = TEST_PROBE_URLS["barrons"]
WSJ = TEST_PROBE_URLS["wsj"]


def _slow_host(monkeypatch: pytest.MonkeyPatch, *, page_s: float, goto_s: float) -> list[float]:
    """A headed browser on a memory-starved host: opening the page's window takes ``page_s``
    and the heavy article reaches DOMContentLoaded ``goto_s`` later (fake clock)."""
    now = [0.0]
    new_page, goto = FakeContext.new_page, FakePage.goto

    def slow_new_page(self: FakeContext) -> FakePage:
        now[0] += page_s
        return new_page(self)

    def slow_goto(self: FakePage, *args: Any, **kwargs: Any) -> Any:
        now[0] += goto_s
        return goto(self, *args, **kwargs)

    monkeypatch.setattr(FakeContext, "new_page", slow_new_page)
    monkeypatch.setattr(FakePage, "goto", slow_goto)
    return now


def _probe_client(world: World, root: Path, now: list[float]):
    """Exactly the probe's own BrowserClient settings, plus the fake clock."""

    def build(info: SessionInfo, url: str) -> BrowserClient:
        return BrowserClient(
            BrowserSettings(
                data_root=root,
                headed=True,
                source_url=url,
                delay_seconds=0.0,
                storage_state=info.state,
            ),
            playwright_factory=world.factory,
            monotonic=lambda: now[0],
        )

    return build


def test_slow_page_creation_no_longer_starves_the_barrons_navigation(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mechanism 1: one 30 s budget used to cover page creation *and* the navigation. A
    12 s window creation plus a 20 s DOMContentLoaded (each well inside 30 s) exceeded it."""
    world = World()
    world.page(BARRONS, _full_article_html("Barron's cover story"))
    _save_cookie(data_root, "barrons", days=12.0)
    now = _slow_host(monkeypatch, page_s=12.0, goto_s=20.0)
    result = probe_session(
        data_root,
        "barrons",
        url=BARRONS,
        now=NOW,
        client_factory=_probe_client(world, data_root, now),
    )
    assert result.ok, result.reason
    assert world.urls == [BARRONS]


def test_a_deadline_failure_names_the_phase_and_its_timings(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World()
    world.page(BARRONS, _full_article_html("Barron's cover story"))
    _save_cookie(data_root, "barrons", days=12.0)
    now = _slow_host(monkeypatch, page_s=12.0, goto_s=40.0)
    result = probe_session(
        data_root,
        "barrons",
        url=BARRONS,
        now=NOW,
        client_factory=_probe_client(world, data_root, now),
    )
    assert not result.ok and result.alert_required
    reason = result.reason or ""
    assert "browser fetch deadline exceeded during navigation" in reason
    assert "budget 30s" in reason and "page 12.0s" in reason and "navigation 40.0s" in reason
    assert "SYNTHETIC-COOKIE-VAL" not in reason


def test_barrons_probe_after_wsj_starts_with_no_wsj_chromium_left(data_root: Path) -> None:
    """Mechanism 2: ``probe-sessions`` probes WSJ, then Barron's, each with a fresh headed
    Chromium. If WSJ's teardown left its Chromium running (its driver killed before it could
    clean up), Barron's always launched on a host already short of memory."""
    launcher = ProcessLauncher()
    try:
        for source, url in (("wsj", WSJ), ("barrons", BARRONS)):
            _save_cookie(data_root, source, days=12.0)
            launcher.world.page(url, _full_article_html(f"{source} dispatch"))
        report = probe_sessions(
            data_root,
            ["wsj", "barrons"],
            probe_urls={"wsj": WSJ, "barrons": BARRONS},
            now=NOW,
            playwright_factory=launcher.factory,
        )
        assert [r.ok for r in report.results] == [True, True], report.to_dict()
        assert len(launcher.chromium_groups) == 2
        wsj_left_at_barrons_launch = launcher.launches_seen_alive[1]
        assert wsj_left_at_barrons_launch == []
    finally:
        launcher.cleanup()


def test_memory_pressure_is_reported_instead_of_a_deadline(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World()
    world.page(BARRONS, _full_article_html("Barron's cover story"))
    _save_cookie(data_root, "barrons", days=12.0)
    monkeypatch.setenv("MI_BROWSER_MIN_FREE_MB", "1024")
    monkeypatch.setattr(browser_guard, "available_memory_bytes", lambda: 300 * 1024 * 1024)
    result = probe_session(
        data_root, "barrons", url=BARRONS, now=NOW, playwright_factory=world.factory
    )
    assert not result.ok and result.alert_required
    assert "refusing to launch Chromium under memory pressure: 300 MB available" in (
        result.reason or ""
    )
    assert world.started == 0 and world.launch_attempts == []
    assert result.days_remaining is not None  # the session itself was still assessed
