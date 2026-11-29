"""Directories the collectors write into, confined to the data root.

A symlinked component (``<root>/secrets -> /elsewhere``) would silently move writes (sessions,
browser profiles, downloads) out of the data root, so every component below the root must be a
real directory. Nothing is created, chmod-ed or written through a rejected path.

Checking a path and then opening it by name leaves a window in which a component can be swapped
for a symlink. Where the collector itself opens a file (stored sessions, the cffi CA file), it
goes through :func:`open_dir_nofollow`, which opens every component of the resolved path one
directory descriptor at a time without following a symlink, so a swap makes the open fail
instead of leaving the data root. Directory creation uses those same descriptors with
``mkdir(dir_fd=...)``, and permission changes use ``fchmod`` on the opened directory.
"""

from __future__ import annotations

import contextlib
import os
import stat
from pathlib import Path


class UnsafePathError(RuntimeError):
    """A path below the data root is a symlink, not a directory, or escapes the root."""


def read_text_nofollow(root: Path, path: Path, *, private: bool = False) -> str:
    """Read a regular UTF-8 file inside an already guarded root, without following symlinks.

    Relative paths start at the root. Check permissions on the opened descriptor when the
    file holds secrets; all checks and the read refer to that same file, even during a swap.
    """
    candidate = path if path.is_absolute() else root / path
    try:
        parts = candidate.relative_to(root).parts
    except ValueError as exc:
        raise UnsafePathError("file must be inside MI_DATA_ROOT") from exc
    if not parts:
        raise UnsafePathError("file must be below MI_DATA_ROOT")
    candidate = check_not_escaping(root, *parts)
    dir_fd = open_dir_nofollow(candidate.parent)
    try:
        fd = os.open(candidate.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    with os.fdopen(fd, "r", encoding="utf-8") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise UnsafePathError("file must be a regular file")
        if private and info.st_mode & 0o077:
            raise UnsafePathError("secrets file is accessible by group/others; chmod 600 it")
        return handle.read()


def private_dir(root: Path, *parts: str, mode: int | None = None) -> Path:
    """Create ``root/parts...`` as needed and return it; fail closed on a symlinked or
    non-directory component. ``mode`` (e.g. ``0o700``) is applied to the last component."""
    current = check_not_escaping(root, *parts)
    try:
        fd = open_dir_nofollow(current, create=True, mode=mode)
    except OSError as exc:
        raise UnsafePathError(
            f"{current} is unsafe (a symlink, non-directory or inaccessible component)"
        ) from exc
    os.close(fd)
    return current


def check_not_escaping(root: Path, *parts: str) -> Path:
    """``root/parts...`` (not required to exist) after checking that no existing component is
    a symlink, so reading or writing it cannot leave the data root."""
    base = root.resolve()
    current = base
    for part in parts:
        if not part or part in {".", ".."} or "/" in part:
            raise UnsafePathError(f"invalid path component {part!r}")
        current = current / part
        if current.is_symlink():
            raise UnsafePathError(f"{current} is a symlink; refusing to use it")
    return current


def open_dir_nofollow(path: Path, *, create: bool = False, mode: int | None = None) -> int:
    """A directory descriptor for the absolute, already resolved ``path``, opened from ``/`` one
    component at a time with ``O_NOFOLLOW``: a component that is (or was swapped for) a symlink
    or a non-directory fails with ``OSError`` instead of being followed. With ``create``, missing
    components are created relative to the same descriptors. ``mode`` hardens the final directory
    through its descriptor, never a path lookup. The caller closes the returned descriptor."""
    path = Path(path)
    if not path.is_absolute() or any(part in {".", ".."} for part in path.parts):
        raise UnsafePathError(f"{path} is not an absolute, resolved path")
    fd = os.open(path.anchor or "/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.parts[1:]:
            if create:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, mode=mode if mode is not None else 0o777, dir_fd=fd)
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        if mode is not None:
            os.fchmod(fd, mode)
    except BaseException:
        os.close(fd)
        raise
    return fd
