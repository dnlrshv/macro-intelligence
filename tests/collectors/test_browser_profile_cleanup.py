"""Q10c: BrowserClient removes its own throwaway Chromium profile on every exit path where
Playwright does not (offline; real stand-in processes from ``fake_browser_processes``).

Playwright deletes ``$TMPDIR/playwright_chromiumdev_profile-*`` on a clean ``Browser.close()`` only.
After a crash, a kill, a wedged close or a lost driver it stays, and its dangling ``Singleton*``
links stopped every LaunchAgent from starting (incident 2026-11-20..22). Each client therefore
gives the driver a private ``TMPDIR`` of its own, ``browser-tmp/playwright-artifacts-mi-*``
(RunScratch), removed through a directory descriptor once the browser's processes are confirmed
gone, on the close, finalizer, quarantine and process-exit paths alike. After a hard kill none of
that runs; the directory is then a stale ``playwright-artifacts-*`` directory, which the next
service start's sweep removes (tests/ops/test_service_start_resilience.py).
"""

from __future__ import annotations

import gc
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from mi.collectors.browser import RUN_DIR_PREFIX, RunScratch
from mi.collectors.browser_guard import (
    BrowserUnavailableError,
    kill_all_live,
    reap_quarantined,
)
from mi.collectors.safepaths import UnsafePathError

from .fake_browser_processes import ProcessLauncher, wait_until_dead
from .test_browser import HEALTHY, URL
from .test_browser_lifecycle import client


@pytest.fixture
def launcher() -> Iterator[ProcessLauncher]:
    launcher = ProcessLauncher()
    launcher.world.page(URL, HEALTHY)
    yield launcher
    launcher.cleanup()


@pytest.fixture
def profiled(launcher: ProcessLauncher) -> ProcessLauncher:
    launcher.profiles = True
    launcher.playwright_removes_profile = False  # what a crash / kill leaves behind
    return launcher


def scratch(root: Path) -> Path:
    return root / "browser-tmp"


def leftovers(root: Path) -> list[str]:
    """Every profile anywhere under the scratch, and every per-run directory."""
    base = scratch(root)
    return sorted(
        str(p.relative_to(base))
        for pattern in (
            "playwright_chromiumdev_profile-*",
            "*/playwright_chromiumdev_profile-*",
            f"{RUN_DIR_PREFIX}*",
        )
        for p in base.glob(pattern)
    )


def test_the_profile_exists_while_the_browser_runs_and_is_gone_after_close(
    profiled: ProcessLauncher, tmp_path: Path
) -> None:
    """Playwright (here: the fake) never removes it; BrowserClient's own cleanup does."""
    with client(profiled, tmp_path, timeout=3.0) as c:
        c.get(URL)
        (profile,) = profiled.profile_dirs
        assert profile.is_dir()
        run = profile.parent
        assert run.parent == scratch(tmp_path).resolve() and run.name.startswith(RUN_DIR_PREFIX)
    assert leftovers(tmp_path) == []
    assert not run.exists()


def test_clean_close_where_playwright_removed_the_profile_is_a_no_op(
    launcher: ProcessLauncher,
    tmp_path: Path,
) -> None:
    launcher.profiles = True  # Playwright cleans up after itself
    with client(launcher, tmp_path, timeout=3.0) as c:
        c.get(URL)
    assert leftovers(tmp_path) == []


def test_wedged_close_kills_the_tree_and_removes_the_profile(
    profiled: ProcessLauncher, tmp_path: Path
) -> None:
    profiled.close_hangs = True
    with client(profiled, tmp_path, timeout=3.0) as c:
        c.get(URL)
        (profile,) = profiled.profile_dirs
        assert profile.is_dir()
    assert not profile.exists()
    assert wait_until_dead(profiled.chromium_groups[0]) == []


def test_launch_timeout_removes_the_profile(profiled: ProcessLauncher, tmp_path: Path) -> None:
    profiled.launch_hangs = True
    stalled = client(profiled, tmp_path)
    with pytest.raises(BrowserUnavailableError, match="launch timed out"):
        stalled.get(URL)
    stalled.close()
    assert leftovers(tmp_path) == []
    assert not profiled.profile_dirs[0].exists()


@pytest.mark.parametrize("hangs", [True, False], ids=["launch-hangs", "launch-fails"])
def test_a_driver_lost_mid_launch_leaves_no_profile(
    profiled: ProcessLauncher, tmp_path: Path, hangs: bool
) -> None:
    profiled.driver_dies_mid_launch = True
    profiled.launch_hangs = hangs
    lost = client(profiled, tmp_path, timeout=3.0)
    with pytest.raises(BrowserUnavailableError):
        lost.get(URL)
    lost.close()
    assert wait_until_dead(profiled.chromium_groups[0]) == []
    assert leftovers(tmp_path) == []


def test_failure_after_launch_removes_the_profile(
    profiled: ProcessLauncher, tmp_path: Path
) -> None:
    profiled.context_error = "Target page, context or browser has been closed"
    with client(profiled, tmp_path, timeout=3.0) as broken, pytest.raises(BrowserUnavailableError):
        broken.get(URL)
    assert leftovers(tmp_path) == []


def test_only_this_browsers_profile_is_removed(profiled: ProcessLauncher, tmp_path: Path) -> None:
    """A sibling (another browser's run directory or profile, or unrelated) in the same scratch
    is not touched."""
    other = scratch(tmp_path) / "playwright_chromiumdev_profile-other1"
    other_run = (
        scratch(tmp_path) / f"{RUN_DIR_PREFIX}1-aaaaaaaaaaaa" / "playwright_chromiumdev_profile-x"
    )
    unrelated = scratch(tmp_path) / "notes"
    other.mkdir(parents=True)
    other_run.mkdir(parents=True)
    unrelated.mkdir()
    with client(profiled, tmp_path, timeout=3.0) as c:
        c.get(URL)
    assert other.is_dir() and other_run.is_dir() and unrelated.is_dir()
    assert leftovers(tmp_path) == sorted(
        [
            "playwright_chromiumdev_profile-other1",
            f"{RUN_DIR_PREFIX}1-aaaaaaaaaaaa",
            f"{RUN_DIR_PREFIX}1-aaaaaaaaaaaa/playwright_chromiumdev_profile-x",
        ]
    )


def test_removal_never_follows_symlinks_out_of_the_profile(
    profiled: ProcessLauncher, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    (outside / "keep").mkdir(parents=True)
    (outside / "keep" / "precious").write_text("data")
    with client(profiled, tmp_path, timeout=3.0) as c:
        c.get(URL)
        (profile,) = profiled.profile_dirs
        (profile / "escape").symlink_to(outside)
        (profile / "Default" / "up").symlink_to(outside / "keep")
    assert not profile.exists()
    assert (outside / "keep" / "precious").read_text() == "data"


def test_the_profile_is_kept_while_the_tree_cannot_be_confirmed_gone(
    profiled: ProcessLauncher, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Chromium that may still run keeps its profile: nothing is deleted under a live browser."""
    from mi.collectors.browser_guard import BrowserProcesses

    monkeypatch.setattr(BrowserProcesses, "ensure_gone", lambda self, **kw: False)
    c = client(profiled, tmp_path, timeout=3.0)
    try:
        c.get(URL)
        (profile,) = profiled.profile_dirs
        c.close()
        assert profile.is_dir()
    finally:
        monkeypatch.undo()
        profiled.cleanup()


# --- exit paths that used to leave the profile behind --------------------------------------


def test_a_profile_made_before_chromium_was_spawned_is_removed(
    profiled: ProcessLauncher, tmp_path: Path
) -> None:
    """The driver creates the profile first; if it dies before spawning Chromium, no process
    argv ever names it (discovering profiles from Chromium's arguments missed this)."""
    profiled.fail_after_profile = True
    broken = client(profiled, tmp_path, timeout=3.0)
    with pytest.raises(BrowserUnavailableError):
        broken.get(URL)
    assert profiled.profile_dirs  # every launch attempt made one first
    broken.close()
    assert not any(profile.exists() for profile in profiled.profile_dirs)
    assert leftovers(tmp_path) == []
    assert profiled.chromium_groups == []  # no Chromium was ever there to name it


def test_a_dropped_client_has_its_profile_removed_once_its_tree_is_gone(
    profiled: ProcessLauncher, tmp_path: Path
) -> None:
    """The finalizer path (no close()): the processes are killed and reaped, and the scratch
    directory goes with them."""
    dropped = client(profiled, tmp_path, timeout=3.0)
    dropped.get(URL)
    (profile,) = profiled.profile_dirs
    (group,) = profiled.chromium_groups
    assert profile.is_dir()
    del dropped
    gc.collect()
    assert reap_quarantined()
    assert wait_until_dead(group) == []
    assert not profile.exists()
    assert leftovers(tmp_path) == []


def test_a_quarantined_tree_has_its_profile_removed_when_it_is_finally_reaped(
    profiled: ProcessLauncher, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Close could not confirm the tree gone: the profile stays (something may still run from
    it), and goes when a later reap confirms it."""
    from mi.collectors.browser_guard import BrowserProcesses

    real = BrowserProcesses.ensure_gone
    monkeypatch.setattr(BrowserProcesses, "ensure_gone", lambda self, **kw: False)
    c = client(profiled, tmp_path, timeout=3.0)
    try:
        c.get(URL)
        (profile,) = profiled.profile_dirs
        c.close()
        assert profile.is_dir()
        monkeypatch.setattr(BrowserProcesses, "ensure_gone", real)
        assert reap_quarantined()
        assert not profile.exists()
        assert leftovers(tmp_path) == []
    finally:
        monkeypatch.undo()
        profiled.cleanup()


def test_process_exit_cleanup_removes_the_profile(
    profiled: ProcessLauncher, tmp_path: Path
) -> None:
    """SIGTERM / interpreter exit kill the registered trees (kill_all_live): the profile goes
    too, instead of waiting for the next start's sweep."""
    c = client(profiled, tmp_path, timeout=3.0)
    c.get(URL)
    (profile,) = profiled.profile_dirs
    (group,) = profiled.chromium_groups
    kill_all_live()
    assert wait_until_dead(group) == []
    assert not profile.exists()
    c.close()
    assert leftovers(tmp_path) == []


# --- the scratch directory is never reached through a path looked up again ------------------


def decoys(outside: Path, profile: Path) -> list[Path]:
    """Directories that look like this browser's profile below ``outside``, in every layout a
    removal that looked the path up again could end up in (profile directly in the scratch, or
    inside a per-run directory of it), each holding a sentinel."""
    found = [outside / profile.name, outside / profile.parent.name / profile.name]
    for decoy in found:
        decoy.mkdir(parents=True)
        (decoy / "sentinel").write_text("keep")
    return found


def test_replacing_the_scratch_directory_by_a_symlink_cannot_redirect_the_removal(
    profiled: ProcessLauncher, tmp_path: Path
) -> None:
    """The review's probe: after the profile was made, ``browser-tmp`` is moved away and a
    symlink to a directory with same-named directories takes its place. The removal stays on the
    original directory; what the link points at is left alone."""
    outside = tmp_path / "outside"
    with client(profiled, tmp_path, timeout=3.0) as c:
        c.get(URL)
        (profile,) = profiled.profile_dirs
        planted = decoys(outside, profile)
        moved = tmp_path / "moved-browser"
        scratch(tmp_path).rename(moved)
        scratch(tmp_path).symlink_to(outside)
        assert [p.name for p in moved.glob(f"{RUN_DIR_PREFIX}*")] == [profile.parent.name]
    for decoy in planted:
        assert (decoy / "sentinel").read_text() == "keep", decoy
    # the original run directory was cleaned through its descriptor
    assert not list(moved.glob(f"{RUN_DIR_PREFIX}*"))


def test_deleting_and_relinking_the_scratch_directory_leaves_the_target_alone(
    profiled: ProcessLauncher, tmp_path: Path
) -> None:
    import shutil

    outside = tmp_path / "outside"
    with client(profiled, tmp_path, timeout=3.0) as c:
        c.get(URL)
        (profile,) = profiled.profile_dirs
        planted = decoys(outside, profile)
        shutil.rmtree(scratch(tmp_path))
        scratch(tmp_path).symlink_to(outside)
    for decoy in planted:
        assert (decoy / "sentinel").read_text() == "keep", decoy


def test_run_scratch_creates_a_private_directory_and_removes_it_without_following_links(
    tmp_path: Path,
) -> None:
    base = tmp_path / "browser"
    base.mkdir()
    outside = tmp_path / "outside"
    (outside / "keep").mkdir(parents=True)
    (outside / "keep" / "precious").write_text("data")
    run = RunScratch(base)
    assert run.path.parent == base and run.path.name.startswith(RUN_DIR_PREFIX)
    assert (run.path.stat().st_mode & 0o777) == 0o700
    profile = run.path / "playwright_chromiumdev_profile-abc"
    (profile / "Default").mkdir(parents=True)
    (profile / "SingletonLock").symlink_to("nowhere")
    (profile / "escape").symlink_to(outside)
    (profile / "Default" / "up").symlink_to(outside / "keep")
    assert run.remove() is True
    assert not os.path.lexists(run.path)
    assert (outside / "keep" / "precious").read_text() == "data"
    assert run.remove() is True  # idempotent


def test_run_scratch_names_are_unique_and_refuse_a_symlinked_parent(tmp_path: Path) -> None:
    base = tmp_path / "browser"
    base.mkdir()
    one, two = RunScratch(base), RunScratch(base)
    assert one.name != two.name
    one.remove()
    two.remove()
    link = tmp_path / "link"
    link.symlink_to(base)
    with pytest.raises(UnsafePathError):
        RunScratch(link)
    assert list(base.iterdir()) == []


def test_a_replaced_run_directory_is_unlinked_not_followed(tmp_path: Path) -> None:
    base = tmp_path / "browser"
    base.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious").write_text("data")
    run = RunScratch(base)
    run.path.rmdir()
    run.path.symlink_to(outside)
    assert run.remove() is True
    assert not os.path.lexists(run.path)
    assert (outside / "precious").read_text() == "data"


def test_the_run_directory_is_named_under_the_start_sweeps_two_pattern_allowlist(
    tmp_path: Path,
) -> None:
    """The start sweep (ops/lib/browser-tmp.sh) may remove exactly two kinds of directory
    (binding spec): ``playwright_chromiumdev_profile-*`` and ``playwright-artifacts-*``. A run
    directory is named as the latter, so no third pattern is needed for it. The behaviour,
    with a hard-killed client, is in tests/ops/test_service_start_resilience.py."""
    import re
    from fnmatch import fnmatchcase

    from mi.ops import OPS_DIR

    sweep = (OPS_DIR / "lib" / "browser-tmp.sh").read_text()
    allowlist = re.findall(r"-name '([^']*)'", sweep)
    assert sorted(allowlist) == ["playwright-artifacts-*", "playwright_chromiumdev_profile-*"]
    base = tmp_path / "browser"
    base.mkdir()
    run = RunScratch(base)
    try:
        assert fnmatchcase(run.name, "playwright-artifacts-*")
    finally:
        run.remove()
