"""Killing or interrupting the export install step at any point keeps the dated directory.

``_swap_into_place`` runs under a profiler that stops it right after its k-th filesystem call
(rename, unlink, rmdir, mkdir, fsync) returns or fails, for every k: with SIGKILL in a child
process, or with KeyboardInterrupt. After each stop ``2026-10-28`` must hold one complete
export, the previous or the new one, with only hidden entries beside it, and removing the
leftovers (what the next export does first) must leave exactly that directory.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

import mi.db.export as export_mod

DAY = "2026-10-28"
STAGING = f".{DAY}.partial-new"
OLD = {"manifest.json": "previous export", "documents.jsonl": "previous rows\n"}
NEW = {"manifest.json": "replacement export", "chunks.jsonl": "replacement rows\n"}
FS_CALLS = (os.rename, os.replace, os.mkdir, os.rmdir, os.unlink, os.remove, os.fsync)
REPO = Path(__file__).resolve().parents[2]

KILL = """
import os, signal, sys
from pathlib import Path
from tests.db.test_export_crash import swap_stopping_after
kill = lambda: os.kill(os.getpid(), signal.SIGKILL)
swap_stopping_after(Path(sys.argv[1]), int(sys.argv[2]), kill)
"""


def swap_stopping_after(exports: Path, k: int, stop: Callable[[], None] | None) -> int:
    """Install ``exports/STAGING`` at ``exports/DAY``, calling ``stop`` right after the k-th
    filesystem call. Returns the number of filesystem calls made."""
    calls = 0

    def profile(frame: object, event: str, arg: object) -> None:
        nonlocal calls
        if event in ("c_return", "c_exception") and arg in FS_CALLS:
            calls += 1
            if calls == k and stop is not None:
                stop()

    sys.setprofile(profile)
    try:
        export_mod._swap_into_place(exports / STAGING, exports / DAY, exports)
    finally:
        sys.setprofile(None)
    return calls


def interrupt() -> None:
    raise KeyboardInterrupt


def write_tree(path: Path, files: dict[str, str]) -> None:
    path.mkdir(parents=True)
    for name, text in files.items():
        (path / name).write_text(text)


def make_exports(root: Path, *, previous: bool) -> Path:
    if previous:
        write_tree(root / DAY, OLD)
    write_tree(root / STAGING, NEW)
    return root


def names(exports: Path) -> list[str]:
    return sorted(p.name for p in exports.iterdir())


def tree(path: Path) -> dict[str, str]:
    return {p.name: p.read_text() for p in path.iterdir()}


def assert_one_complete_export(exports: Path, *, previous: bool, k: int) -> None:
    final = exports / DAY
    installed = tree(final) if final.is_dir() else None
    assert installed in ((OLD, NEW) if previous else (None, NEW)), (k, names(exports))
    assert all(n.startswith(".") for n in names(exports) if n != DAY), (k, names(exports))
    export_mod._remove_leftovers(exports)  # what the next export does first
    assert names(exports) == ([] if installed is None else [DAY]), (k, names(exports))
    if installed is not None:
        assert tree(final) == installed, k


def test_kill_at_any_point_of_a_replacement_keeps_one_complete_export(tmp_path: Path) -> None:
    dry = make_exports(tmp_path / "dry", previous=True)
    n = swap_stopping_after(dry, 0, None)
    assert names(dry) == [DAY] and tree(dry / DAY) == NEW
    roots = [make_exports(tmp_path / str(k), previous=True) for k in range(1, n + 1)]
    children = [
        subprocess.Popen([sys.executable, "-c", KILL, str(root), str(k)], cwd=REPO)
        for k, root in enumerate(roots, start=1)
    ]
    for k, (root, child) in enumerate(zip(roots, children, strict=True), start=1):
        assert child.wait(timeout=600) == -signal.SIGKILL, k
        assert_one_complete_export(root, previous=True, k=k)


@pytest.mark.parametrize("previous", [True, False], ids=["replacement", "first-export"])
def test_interrupt_at_any_point_of_an_install_keeps_one_complete_export(
    tmp_path: Path, previous: bool
) -> None:
    dry = make_exports(tmp_path / "dry", previous=previous)
    n = swap_stopping_after(dry, 0, None)
    assert names(dry) == [DAY] and tree(dry / DAY) == NEW
    for k in range(1, n + 1):
        root = make_exports(tmp_path / str(k), previous=previous)
        with pytest.raises(KeyboardInterrupt):
            swap_stopping_after(root, k, interrupt)
        assert_one_complete_export(root, previous=previous, k=k)
