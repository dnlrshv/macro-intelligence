"""Stored storage_state sessions under the data root (ported premium_session logic)."""

from __future__ import annotations

import contextlib
import json
import os
import stat
import threading
import time
from pathlib import Path

import pytest

from mi.collectors import safepaths, sessions
from mi.collectors.sessions import (
    PREMIUM_HOSTS,
    SESSION_MAX_AGE_DAYS,
    SessionError,
    import_session,
    load_session,
    premium_source_for_url,
    resolve_session_path,
    save_session,
    state_path,
)

NOW = 1_800_000_000.0


def state(*cookies: dict) -> dict:
    return {"cookies": list(cookies), "origins": []}


def cookie(name: str, expires: float = -1, domain: str = ".ft.com") -> dict:
    return {
        "name": name,
        "value": "secret-value",
        "domain": domain,
        "path": "/",
        "expires": expires,
    }


@pytest.mark.parametrize(
    ("url", "key"),
    [
        ("https://www.wsj.com/news/markets", "wsj"),
        ("https://WSJ.com/x", "wsj"),
        ("https://www.barrons.com/articles/a-1", "barrons"),
        ("https://www.ft.com/markets", "ft"),
        ("https://ft.com/", "ft"),
        ("https://sponsr.ru/project/crimson", "sponsr"),
        ("https://www.sponsr.ru/", "sponsr"),
        ("https://wsj.com.evil.test/", None),
        ("https://example.com/ft.com", None),
        ("not a url", None),
        ("", None),
        (None, None),
    ],
)
def test_host_routing(url: str | None, key: str | None) -> None:
    assert premium_source_for_url(url) == key


def test_the_four_premium_outlets_are_routed() -> None:
    assert set(PREMIUM_HOSTS.values()) == {"wsj", "barrons", "ft", "sponsr"}


def test_sponsr_is_in_auth_cookies_and_tracks_expiry(tmp_path: Path) -> None:
    assert "sponsr" in sessions.AUTH_COOKIES
    cookie_name = sessions.AUTH_COOKIES["sponsr"]
    assert isinstance(cookie_name, str) and cookie_name
    valid = state(cookie(cookie_name, NOW + 5 * 86400, "sponsr.ru"))
    assert sessions.logged_in_signal(valid, "sponsr")
    save_session(tmp_path, "sponsr", valid)
    info = load_session(tmp_path, "https://sponsr.ru/crimsonanalytics/", now=NOW)
    assert info.source == "sponsr"
    assert info.days_remaining == pytest.approx(5.0)
    assert not info.stale

    save_session(tmp_path, "sponsr", state(cookie(cookie_name, NOW - 60, "sponsr.ru")))
    with pytest.raises(SessionError, match="expired"):
        load_session(tmp_path, "https://sponsr.ru/crimsonanalytics/", now=NOW)


def test_each_host_has_its_own_session_file(tmp_path: Path) -> None:
    assert state_path(tmp_path, "wsj") != state_path(tmp_path, "barrons")
    assert state_path(tmp_path, "ft") == tmp_path / "secrets" / "premium_ft_state.json"
    assert resolve_session_path(tmp_path, "https://www.barrons.com/x") == state_path(
        tmp_path, "barrons"
    )


def test_save_writes_a_private_file_in_a_private_directory(tmp_path: Path) -> None:
    path = save_session(tmp_path, "ft", state(cookie("FTSession_s", NOW + 86400)))
    assert path == state_path(tmp_path, "ft")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert json.loads(path.read_text())["cookies"][0]["name"] == "FTSession_s"
    assert [p.name for p in path.parent.iterdir()] == [path.name]  # no temp file left behind


def test_saving_replaces_atomically_and_keeps_the_mode(tmp_path: Path) -> None:
    save_session(tmp_path, "wsj", state(cookie("sso", NOW + 86400)))
    path = save_session(tmp_path, "wsj", state(cookie("sso", NOW + 2 * 86400)))
    assert json.loads(path.read_text())["cookies"][0]["expires"] == NOW + 2 * 86400
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize("bad", [{}, {"cookies": "x"}, [], "text"])
def test_save_rejects_something_that_is_not_a_storage_state(tmp_path: Path, bad: object) -> None:
    with pytest.raises(SessionError, match="storage_state"):
        save_session(tmp_path, "ft", bad)  # type: ignore[arg-type]
    assert not state_path(tmp_path, "ft").exists()


def test_save_rejects_an_unknown_source(tmp_path: Path) -> None:
    with pytest.raises(SessionError, match="unknown"):
        save_session(tmp_path, "../../etc/x", state())


def test_import_copies_a_state_file_and_hardens_it(tmp_path: Path) -> None:
    src = tmp_path / "legacy_state.json"
    src.write_text(json.dumps(state(cookie("FTSession_s", NOW + 86400))))
    src.chmod(0o644)
    root = tmp_path / "root"
    path = import_session(root, "ft", src)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and path.parent == root / "secrets"
    src.write_text("{not json")
    with pytest.raises(SessionError, match="unreadable"):
        import_session(root, "ft", src)


def test_load_returns_the_path_and_expiry_of_a_valid_session(tmp_path: Path) -> None:
    save_session(tmp_path, "ft", state(cookie("FTSession_s", NOW + 10 * 86400)))
    info = load_session(tmp_path, "https://www.ft.com/markets", now=NOW)
    assert info.path == state_path(tmp_path, "ft") and info.source == "ft"
    assert info.days_remaining == pytest.approx(10.0) and not info.stale


def test_load_refuses_a_missing_session(tmp_path: Path) -> None:
    with pytest.raises(SessionError, match="no stored session"):
        load_session(tmp_path, "https://www.wsj.com/x")


def test_load_refuses_a_session_whose_auth_cookie_expired(tmp_path: Path) -> None:
    save_session(tmp_path, "wsj", state(cookie("sso", NOW - 60, ".wsj.com")))
    with pytest.raises(SessionError, match="expired"):
        load_session(tmp_path, "https://www.wsj.com/x", now=NOW)


def test_a_session_cookie_without_expiry_is_not_treated_as_expired(tmp_path: Path) -> None:
    save_session(tmp_path, "ft", state(cookie("FTSession_s", -1)))
    info = load_session(tmp_path, "https://www.ft.com/x", now=NOW)
    assert info.days_remaining is None


def test_old_state_files_without_a_known_expiry_are_flagged_stale(tmp_path: Path) -> None:
    path = save_session(tmp_path, "sponsr", state(cookie("sid", -1, "sponsr.ru")))
    old = time.time() - (SESSION_MAX_AGE_DAYS + 2) * 86400
    os.utime(path, (old, old))
    assert load_session(tmp_path, "https://sponsr.ru/x").stale
    os.utime(path, None)
    assert not load_session(tmp_path, "https://sponsr.ru/x").stale


def test_load_refuses_a_corrupt_state_file_without_echoing_it(tmp_path: Path) -> None:
    path = state_path(tmp_path, "ft")
    path.parent.mkdir(parents=True)
    path.write_text('{"cookies": [{"name": "FTSession_s", "value": "TOPSECRET"')
    with pytest.raises(SessionError) as err:
        load_session(tmp_path, "https://www.ft.com/x")
    assert "TOPSECRET" not in str(err.value)


def test_override_path_must_stay_inside_the_data_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    inside = root / "custom" / "state.json"
    inside.parent.mkdir(parents=True)
    inside.write_text(json.dumps(state(cookie("x"))))
    assert resolve_session_path(root, "https://example.com/", str(inside)) == inside.resolve()
    assert load_session(root, "https://example.com/", override="custom/state.json").path == (
        inside.resolve()
    )
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(state()))
    for override in (str(outside), "../outside.json", "custom/../../outside.json"):
        with pytest.raises(SessionError, match="outside the data root"):
            resolve_session_path(root, "https://example.com/", override)
    link = root / "link.json"
    link.symlink_to(outside)
    with pytest.raises(SessionError, match="outside the data root"):
        resolve_session_path(root, "https://example.com/", "link.json")


def test_unknown_host_without_override_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SessionError, match="no known premium host"):
        resolve_session_path(tmp_path, "https://example.com/x")


# -- symlinks never move a session out of the data root ------------------------------------------


def outside_dir(tmp_path: Path) -> Path:
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o755)
    outside.chmod(0o755)
    return outside


def test_save_refuses_a_symlinked_secrets_directory_before_touching_it(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = outside_dir(tmp_path)
    (root / "secrets").symlink_to(outside, target_is_directory=True)
    with pytest.raises(SessionError, match="symlink"):
        save_session(root, "ft", state(cookie("FTSession_s")))
    assert list(outside.iterdir()) == []  # nothing written or left behind
    assert stat.S_IMODE(outside.stat().st_mode) == 0o755  # and never chmod-ed


def test_save_refuses_a_symlinked_session_file(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "secrets").mkdir(parents=True)
    victim = outside_dir(tmp_path) / "victim.json"
    victim.write_text("untouched")
    victim.chmod(0o644)
    state_path(root, "ft").symlink_to(victim)
    with pytest.raises(SessionError, match="symlink"):
        save_session(root, "ft", state(cookie("FTSession_s")))
    assert victim.read_text() == "untouched" and stat.S_IMODE(victim.stat().st_mode) == 0o644
    assert state_path(root, "ft").is_symlink()


def test_default_load_refuses_a_symlinked_secrets_directory(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = outside_dir(tmp_path)
    (outside / "premium_ft_state.json").write_text(json.dumps(state()))
    (root / "secrets").symlink_to(outside, target_is_directory=True)
    with pytest.raises(SessionError, match="symlink"):
        load_session(root, "https://www.ft.com/", now=NOW)
    with pytest.raises(SessionError, match="symlink"):
        resolve_session_path(root, "https://www.ft.com/")


def test_default_load_refuses_a_symlinked_session_file(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "secrets").mkdir(parents=True)
    synthetic = outside_dir(tmp_path) / "synthetic-state.json"
    synthetic.write_text(json.dumps(state()))
    state_path(root, "ft").symlink_to(synthetic)
    with pytest.raises(SessionError, match="symlink"):
        load_session(root, "https://www.ft.com/", now=NOW)


def test_a_symlink_swapped_in_after_resolution_is_not_followed(tmp_path: Path) -> None:
    from mi.collectors import sessions

    root = tmp_path / "root"
    (root / "secrets").mkdir(parents=True)
    synthetic = outside_dir(tmp_path) / "synthetic-state.json"
    synthetic.write_text(json.dumps(state()))
    path = state_path(root, "ft")
    path.symlink_to(synthetic)  # as if swapped in between the check and the open
    with pytest.raises(SessionError, match="unreadable"):
        sessions._read_state(path)


def test_save_still_hardens_an_existing_real_secrets_directory(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "secrets").mkdir(parents=True, mode=0o755)
    (root / "secrets").chmod(0o755)
    path = save_session(root, "ft", state(cookie("FTSession_s")))
    assert stat.S_IMODE((root / "secrets").stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [p.name for p in (root / "secrets").iterdir()] == ["premium_ft_state.json"]
    assert load_session(root, "https://www.ft.com/", now=NOW).path == path


# -- a component swapped after the check is never followed ----------------------------------------


OUTSIDE_STATE = {"cookies": [{"name": "OUTSIDE", "value": "SYNTHETIC-OUTSIDE"}], "origins": []}


def two_roots(tmp_path: Path) -> tuple[Path, Path]:
    """A real data root with a session, and an outside directory holding a decoy one."""
    root, outside = tmp_path / "data", outside_dir(tmp_path)
    save_session(root, "ft", state(cookie("FTSession_s", NOW + 86400)))
    (outside / "premium_ft_state.json").write_text(json.dumps(OUTSIDE_STATE))
    return root, outside


def swap_in_symlink(directory: Path, target: Path) -> None:
    directory.rename(directory.with_name(directory.name + "-moved"))
    directory.symlink_to(target, target_is_directory=True)


@pytest.mark.parametrize("override", [False, True])
def test_a_secrets_directory_swapped_after_resolution_is_never_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: bool
) -> None:
    """The review's reproducer: resolve, then swap ``secrets/`` for a symlink, then read."""
    root, outside = two_roots(tmp_path)
    original = sessions._read_state

    def swap_then_read(path: Path) -> tuple[dict, float]:
        swap_in_symlink(root / "secrets", outside)
        return original(path)

    monkeypatch.setattr(sessions, "_read_state", swap_then_read)
    with pytest.raises(SessionError, match="unreadable: a path component is a symlink"):
        load_session(
            root,
            "https://www.ft.com/",
            override="secrets/premium_ft_state.json" if override else None,
            now=NOW,
        )


def test_any_parent_swapped_after_resolution_is_never_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    holder = tmp_path / "holder"
    root = holder / "data"
    save_session(root, "ft", state(cookie("FTSession_s", NOW + 86400)))
    decoy = tmp_path / "decoy"
    (decoy / "data" / "secrets").mkdir(parents=True)
    (decoy / "data" / "secrets" / "premium_ft_state.json").write_text(json.dumps(OUTSIDE_STATE))
    original = sessions._read_state

    def swap_then_read(path: Path) -> tuple[dict, float]:
        swap_in_symlink(holder, decoy)  # a parent of the data root itself
        return original(path)

    monkeypatch.setattr(sessions, "_read_state", swap_then_read)
    with pytest.raises(SessionError, match="unreadable"):
        load_session(root, "https://www.ft.com/", now=NOW)


def test_a_swap_racing_the_open_itself_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The swap lands between opening the root's descriptor and opening ``secrets`` in it."""
    root, outside = two_roots(tmp_path)
    real_open = os.open
    swapped = []

    def racing_open(path, flags, *args, **kwargs):  # type: ignore[no-untyped-def]
        if path == "secrets" and not swapped:
            swap_in_symlink(root.resolve() / "secrets", outside)
            swapped.append(True)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(safepaths.os, "open", racing_open)
    with pytest.raises(SessionError, match="unreadable"):
        load_session(root, "https://www.ft.com/", now=NOW)
    assert swapped


def test_saving_through_a_directory_swapped_after_the_check_writes_nothing_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    outside = outside_dir(tmp_path)
    real_open_dir = sessions.open_dir_nofollow

    def check_then_swap(*args, **kwargs):  # type: ignore[no-untyped-def]
        directory = args[0]
        directory.mkdir(parents=True)
        swap_in_symlink(directory, outside)
        return real_open_dir(*args, **kwargs)

    monkeypatch.setattr(sessions, "open_dir_nofollow", check_then_swap)
    with pytest.raises(SessionError, match="unsafe"):
        save_session(root, "ft", state(cookie("FTSession_s")))
    assert list(outside.iterdir()) == [] and stat.S_IMODE(outside.stat().st_mode) == 0o755


def test_a_loaded_session_carries_its_state_but_never_shows_cookie_values(tmp_path: Path) -> None:
    saved = state(cookie("FTSession_s", NOW + 86400))
    save_session(tmp_path, "ft", saved)
    info = load_session(tmp_path, "https://www.ft.com/", now=NOW)
    assert info.state == saved
    assert "secret-value" not in repr(info) and "secret-value" not in str(info)


def test_a_fifo_planted_as_the_session_file_is_refused_without_blocking(tmp_path: Path) -> None:
    (tmp_path / "secrets").mkdir()
    os.mkfifo(state_path(tmp_path, "ft"))
    outcome: list[BaseException] = []

    def load() -> None:
        try:
            load_session(tmp_path, "https://www.ft.com/", now=NOW)
        except BaseException as exc:
            outcome.append(exc)

    worker = threading.Thread(target=load, daemon=True)
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive(), "opening the session file blocked on a FIFO"
    assert isinstance(outcome[0], SessionError) and "not a regular file" in str(outcome[0])


@pytest.mark.parametrize("component", ["data", "holder"])
def test_save_does_not_resolve_a_swapped_root_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, component: str
) -> None:
    holder = tmp_path / "holder"
    root = holder / "data"
    root.mkdir(parents=True)
    outside = outside_dir(tmp_path)
    original = sessions.check_not_escaping

    def check_then_swap(*args, **kwargs):  # type: ignore[no-untyped-def]
        checked = original(*args, **kwargs)
        swap_in_symlink(root if component == "data" else holder, outside)
        return checked

    monkeypatch.setattr(sessions, "check_not_escaping", check_then_swap)
    with pytest.raises(SessionError, match="unsafe"):
        save_session(root, "ft", state(cookie("FTSession_s")))
    assert list(outside.iterdir()) == []
    assert stat.S_IMODE(outside.stat().st_mode) == 0o755


@pytest.mark.parametrize("writer", ["session", "private_dir"])
def test_save_never_chmods_through_a_parent_swapped_before_directory_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer: str
) -> None:
    root = tmp_path / "data"
    directory = root / "secrets"
    directory.mkdir(parents=True)
    outside = outside_dir(tmp_path)
    external_secrets = outside / "secrets"
    external_secrets.mkdir(mode=0o755)
    original = os.open
    swapped = []

    def swap_then_open(path, flags, *args, **kwargs):  # type: ignore[no-untyped-def]
        if path in (directory, "secrets") and not swapped:
            swap_in_symlink(root, outside)
            swapped.append(True)
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(safepaths.os, "open", swap_then_open)
    # Refusing the race is safe; writing to the already opened real directory is safe too.
    with contextlib.suppress(SessionError, safepaths.UnsafePathError):
        if writer == "session":
            save_session(root, "ft", state(cookie("FTSession_s")))
        else:
            safepaths.private_dir(root, "secrets", mode=0o700)
    assert swapped
    assert list(external_secrets.iterdir()) == []
    assert stat.S_IMODE(external_secrets.stat().st_mode) == 0o755


@pytest.mark.parametrize("writer", ["session", "private_dir"])
def test_session_directory_creation_uses_the_opened_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer: str
) -> None:
    root = tmp_path / "data"
    root.mkdir()
    outside = outside_dir(tmp_path)
    original = os.mkdir
    swapped = []

    def swap_then_mkdir(path, *args, **kwargs):  # type: ignore[no-untyped-def]
        if path in (root / "secrets", "secrets") and not swapped:
            swap_in_symlink(root, outside)
            swapped.append(True)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(safepaths.os, "mkdir", swap_then_mkdir)
    with contextlib.suppress(SessionError, safepaths.UnsafePathError):
        if writer == "session":
            save_session(root, "ft", state(cookie("FTSession_s")))
        else:
            safepaths.private_dir(root, "secrets", mode=0o700)
    assert swapped
    assert list(outside.iterdir()) == []
    assert stat.S_IMODE(outside.stat().st_mode) == 0o755
