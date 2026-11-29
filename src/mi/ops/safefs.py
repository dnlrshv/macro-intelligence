"""Writes beneath a guarded root that no symlink can redirect.

A root that passed the mount guard can still hold a symlink (``backups/``, ``rendered/``, a
report file, ...) pointing off the volume. Every directory the ops code writes into is
therefore resolved (every symlink followed) and checked to lie inside the resolved root,
before and after it is created; files are written to a fresh temporary name in that directory
and renamed over the destination, which is refused when it is a symlink or not a regular file.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from mi.core.guard import DataRootError


def contained_dir(root: Path, *parts: str) -> Path:
    """``root/parts...`` created on demand, refused unless its resolved path (every symlink
    followed) lies inside the resolved ``root`` - checked before and after creating it."""
    real_root = root.resolve(strict=True)
    if any(part in ("", ".", "..") or "/" in part for part in parts):
        raise DataRootError(f"invalid path components {parts!r} under {str(root)!r}")
    path = real_root.joinpath(*parts)
    if not path.resolve().is_relative_to(real_root):
        raise DataRootError(
            f"{str(path)!r} resolves to {str(path.resolve())!r}, outside {str(root)!r}"
        )
    path.mkdir(parents=True, exist_ok=True)
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(real_root) or not resolved.is_dir():
        raise DataRootError(f"{str(path)!r} resolves to {str(resolved)!r}, outside {str(root)!r}")
    return resolved


def relative_parts(root: Path, path: Path) -> tuple[str, ...]:
    """The components of the absolute ``path`` below ``root`` (as given or resolved), checked
    lexically: no ``.``/``..``, and ``path`` is not ``root`` itself."""
    if not path.is_absolute():
        raise DataRootError(f"{str(path)!r} must be an absolute path")
    if any(part in (".", "..") for part in path.parts):
        raise DataRootError(f"{str(path)!r} is not a normalised path")
    for base in (root, root.resolve()):
        if path != base and path.is_relative_to(base):
            return path.relative_to(base).parts
    raise DataRootError(f"{str(path)!r} is not inside {str(root)!r}")


def escaping_links(root: Path, tree: Path) -> list[Path]:
    """Symlinks under ``tree`` (not followed) whose targets resolve outside ``root``."""
    real_root = root.resolve(strict=True)
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(tree):
        for name in (*dirnames, *filenames):
            path = Path(dirpath) / name
            if path.is_symlink() and not path.resolve().is_relative_to(real_root):
                found.append(path)
    return found


def check_leaf(path: Path) -> None:
    """``path`` may be (re)written: absent or a regular file, never a symlink."""
    if path.is_symlink():
        raise DataRootError(f"{str(path)!r} is a symlink; refusing to write through it")
    if path.exists() and not path.is_file():
        raise DataRootError(f"{str(path)!r} is not a regular file")


def write_file(path: Path, data: bytes, mode: int) -> None:
    """Replace ``path`` with ``data`` (file mode ``mode``) atomically: written to a new
    ``O_EXCL`` temporary file in the same directory, flushed, renamed over ``path``. A symlink
    or non-regular ``path`` is refused, so nothing outside its directory is ever written."""
    check_leaf(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            os.fchmod(fh.fileno(), mode)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        check_leaf(path)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
