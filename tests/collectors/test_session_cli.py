"""``mi collect login`` and ``mi collect import-session``."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mi.cli import app
from mi.collectors import browser as browser_mod
from mi.collectors.login import guided_login
from mi.collectors.sessions import LOGIN_URLS, SessionError, state_path

from .fake_playwright import World

runner = CliRunner()
STATE = {
    "cookies": [{"name": "FTSession_s", "value": "TOP-SECRET", "domain": ".ft.com", "path": "/"}],
    "origins": [],
}


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = World(login_state=STATE)
    for login_url in LOGIN_URLS.values():
        w.page(login_url)
    monkeypatch.setattr(browser_mod, "default_playwright", w.factory)
    return w


def test_help_lists_the_session_commands() -> None:
    out = runner.invoke(app, ["collect", "--help"]).output
    assert "login" in out and "import-session" in out and "probe-sessions" in out


def test_import_session_stores_a_private_copy_under_the_data_root(
    data_root: Path, tmp_path: Path
) -> None:
    src = tmp_path / "legacy.json"
    src.write_text(json.dumps(STATE))
    result = runner.invoke(app, ["collect", "import-session", "ft", str(src)])
    assert result.exit_code == 0, result.output
    path = state_path(data_root, "ft")
    assert str(path) in result.output and "TOP-SECRET" not in result.output
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert json.loads(path.read_text()) == STATE


@pytest.mark.parametrize(
    ("source", "content", "message"),
    [
        ("ft", "{not json", "unreadable"),
        ("ft", '{"cookies": "x"}', "storage_state"),
        ("../x", json.dumps(STATE), "unknown premium source"),
    ],
)
def test_import_session_rejects_bad_input(
    data_root: Path, tmp_path: Path, source: str, content: str, message: str
) -> None:
    src = tmp_path / "bad.json"
    src.write_text(content)
    result = runner.invoke(app, ["collect", "import-session", source, str(src)])
    assert result.exit_code == 2 and message in result.output
    assert not (data_root / "secrets").exists() or not list((data_root / "secrets").iterdir())


def test_login_saves_the_session_the_operator_confirmed(data_root: Path, world: World) -> None:
    result = runner.invoke(app, ["collect", "login", "ft"], input="y\n")
    assert result.exit_code == 0, result.output
    assert world.launch_attempts[0]["headless"] is False  # a visible window for the operator
    assert world.browsers[0].closed and world.stopped == 1
    assert json.loads(state_path(data_root, "ft").read_text()) == STATE
    assert "TOP-SECRET" not in result.output and "verify" not in result.output


def test_login_opens_the_known_login_page_or_the_given_one(data_root: Path, world: World) -> None:
    world.page("https://sso.example/login")
    runner.invoke(app, ["collect", "login", "ft"], input="y\n")
    runner.invoke(
        app, ["collect", "login", "wsj", "--url", "https://sso.example/login"], input="y\n"
    )
    assert world.urls == ["https://accounts.ft.com/login", "https://sso.example/login"]


def test_login_without_confirmation_saves_nothing(data_root: Path, world: World) -> None:
    result = runner.invoke(app, ["collect", "login", "ft"], input="n\n")
    assert result.exit_code == 2 and "not confirmed" in result.output
    assert not state_path(data_root, "ft").exists()
    assert world.browsers[0].closed


def test_login_page_that_does_not_open_is_reported(data_root: Path, world: World) -> None:
    result = runner.invoke(
        app, ["collect", "login", "ft", "--url", "https://down.example/"], input="y\n"
    )
    assert result.exit_code == 2 and "could not open the login page" in result.output
    assert not state_path(data_root, "ft").exists() and world.browsers[0].closed


def test_login_for_an_unknown_source_is_refused(data_root: Path, world: World) -> None:
    result = runner.invoke(app, ["collect", "login", "nytimes"], input="y\n")
    assert result.exit_code == 2 and "unknown premium source" in result.output
    assert world.started == 0


def test_login_reports_an_unavailable_browser(data_root: Path, world: World) -> None:
    world.launch_failures = 1
    result = runner.invoke(app, ["collect", "login", "ft"], input="y\n")
    assert result.exit_code == 2 and "launch failed" in result.output
    assert not state_path(data_root, "ft").exists()


def test_guided_login_reports_whether_a_known_auth_cookie_was_seen(
    data_root: Path, world: World
) -> None:
    seen = guided_login(data_root, "ft", confirm=lambda: True, playwright_factory=world.factory)
    assert seen.logged_in_signal
    world.login_state = {"cookies": [{"name": "other", "value": "v"}], "origins": []}
    unseen = guided_login(data_root, "ft", confirm=lambda: True, playwright_factory=world.factory)
    assert not unseen.logged_in_signal


def test_guided_login_does_not_save_when_declined(data_root: Path, world: World) -> None:
    with pytest.raises(SessionError, match="not confirmed"):
        guided_login(data_root, "wsj", confirm=lambda: False, playwright_factory=world.factory)
    assert not state_path(data_root, "wsj").exists()


@pytest.mark.parametrize("confirmed", [True, False])
def test_guided_login_runs_its_headed_browser_in_a_run_directory_of_its_own(
    data_root: Path, world: World, confirmed: bool
) -> None:
    """Q10d: the operator's headed Chromium makes the same profile and singleton socket as a
    collector's: in a per-run directory of browser-tmp (the one layout the browser services'
    start check lets Chromium's singleton links dangle in), Chromium's own macOS temp directory
    included, and the directory is gone afterwards, also when the login is declined."""
    if confirmed:
        guided_login(data_root, "ft", confirm=lambda: True, playwright_factory=world.factory)
    else:
        with pytest.raises(SessionError):
            guided_login(data_root, "ft", confirm=lambda: False, playwright_factory=world.factory)
    driver_tmp = Path(world.env_at_start["TMPDIR"] or "")
    assert driver_tmp.parent == (data_root / "browser-tmp").resolve()
    assert driver_tmp.name.startswith(browser_mod.RUN_DIR_PREFIX)
    assert world.env_at_start["MAC_CHROMIUM_TMPDIR"] == str(driver_tmp)
    assert not driver_tmp.exists()


def test_import_session_refuses_a_symlinked_secrets_directory(
    data_root: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    data_root.mkdir(parents=True, exist_ok=True)
    (data_root / "secrets").symlink_to(outside, target_is_directory=True)
    src = tmp_path / "legacy.json"
    src.write_text(json.dumps(STATE))
    result = runner.invoke(app, ["collect", "import-session", "ft", str(src)])
    assert result.exit_code == 2 and "symlink" in result.output
    assert list(outside.iterdir()) == [] and "TOP-SECRET" not in result.output


def test_login_page_errors_never_echo_the_call_log(
    data_root: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_url = "https://op:SYNTHETIC-PASSWORD@accounts.ft.com/login"
    world.page(
        secret_url,
        error="net::ERR_CONNECTION_RESET\nCall log:\n  - cookie: FTSession_s=SYNTHETIC-SESSION",
    )
    result = runner.invoke(app, ["collect", "login", "ft", "--url", secret_url], input="y\n")
    assert result.exit_code == 2 and "ERR_CONNECTION_RESET" in result.output
    assert "SYNTHETIC-PASSWORD" not in result.output
    assert "SYNTHETIC-SESSION" not in result.output
