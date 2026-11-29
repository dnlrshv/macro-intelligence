"""Installed Playwright revisions are checked before Chromium launch, without downloads."""

import os
import shlex
from pathlib import Path

import pytest

from mi.collectors.browser import BrowserUnavailableError

from .fake_playwright import World
from .test_browser import URL, make


@pytest.mark.parametrize("override", [False, True], ids=["default-path", "effective-path"])
def test_missing_chromium_revision_fails_before_launch_with_install_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: bool
) -> None:
    root = tmp_path / "data"
    browsers = root / ("cache/ms-playwright" if override else "playwright-browsers")
    if override:
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(browsers))
    else:
        monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
    # A different installed revision must not satisfy the installed driver's executable path.
    old = browsers / "chromium-old" / "chrome"
    old.parent.mkdir(parents=True)
    old.touch()
    executable = browsers / "chromium-current" / "chrome"
    world = World(executable_path=str(executable))
    world.page(URL)
    with make(world, root) as client, pytest.raises(BrowserUnavailableError) as err:
        client.get(URL)
    message = str(err.value)
    assert str(executable) in message
    assert f"PLAYWRIGHT_BROWSERS_PATH={shlex.quote(str(browsers))}" in message
    assert "uv run playwright install chromium" in message
    assert world.launch_attempts == [] and world.urls == []
    assert world.started == world.stopped == 1
    assert not executable.exists()
    assert os.environ.get("PLAYWRIGHT_BROWSERS_PATH") == (str(browsers) if override else None)


@pytest.mark.parametrize("headed", [False, True], ids=["public-headless", "session-headed"])
@pytest.mark.parametrize("installed", ["full-only", "shell-only"])
def test_preflight_checks_the_binary_required_by_launch_mode(
    tmp_path: Path, headed: bool, installed: str
) -> None:
    full, shell = tmp_path / "full-chromium", tmp_path / "headless-shell"
    (full if installed == "full-only" else shell).touch()
    world = World(executable_path=str(full), headless_executable_path=str(shell))
    world.page(URL)
    required = full if headed else shell
    with make(world, tmp_path / "data", headed=headed) as client:
        if required.exists():
            assert client.get(URL).status_code == 200
            assert world.launch_attempts[0]["headless"] is (not headed)
        else:
            with pytest.raises(BrowserUnavailableError) as err:
                client.get(URL)
            assert str(required) in str(err.value)
            assert world.launch_attempts == []
    assert world.started == world.stopped == 1


def test_headless_resolution_uses_installed_driver_registry_without_browser_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mi.collectors.browser import (
        _headless_shell_executable,
        default_playwright,
        pinned_environment,
    )

    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "browser-cache"))
    with pinned_environment(tmp_path), default_playwright() as playwright:
        full = playwright.executable_path(headed=True)
        shell = _headless_shell_executable()
    assert full != shell
    assert "chromium_headless_shell-" in str(shell)
    assert shell.is_relative_to(tmp_path / "browser-cache")
    assert not shell.exists()  # registry lookup never installs it
