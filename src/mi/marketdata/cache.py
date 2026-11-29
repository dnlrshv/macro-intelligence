"""Parquet cache with TTL, rooted under `MI_DATA_ROOT/cache/marketdata`."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import secrets
import stat
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import pandas as pd

from mi.marketdata.config import cache_root, data_root

DEFAULT_TTL = 6 * 3600.0


class ParquetCache:
    """One parquet file per key. Entries older than `ttl` seconds (by file mtime) are
    treated as missing. Writes are atomic (temp file + rename). `root` must be
    `MI_DATA_ROOT/cache/marketdata` or a directory beneath it, and every read, write and
    delete uses pinned descriptors beneath that directory as resolved at construction."""

    def __init__(
        self,
        root: Path | None = None,
        ttl: float = DEFAULT_TTL,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        base = cache_root()
        # resolved once: re-resolving per check would follow a symlink swapped in for the base
        self._base = base.resolve()
        configured_root = data_root().resolve()
        if not self._base.is_relative_to(configured_root):
            raise ValueError(f"cache path {str(base)!r} is outside {str(configured_root)!r}")
        self.root = Path(root) if root is not None else base
        self._check_confined(self.root)
        self.ttl = ttl
        self._clock = clock

    def _check_confined(self, path: Path) -> None:
        """Raise unless `path` (symlinks and `..` resolved) is inside the cache root."""
        if not path.resolve().is_relative_to(self._base):
            raise ValueError(f"cache path {str(path)!r} is outside {str(self._base)!r}")

    def path_for(self, key: str) -> Path:
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", key).strip("._")[:80] or "key"
        digest = hashlib.sha256(key.encode()).hexdigest()[:16]
        return self.root / f"{slug}-{digest}.parquet"

    def _entry(self, key: str) -> Path:
        """`path_for(key)`, confinement-checked before any filesystem access: `root` (or the
        entry itself) may have been reassigned or swapped for a symlink since __init__."""
        path = self.path_for(key)
        self._check_confined(path)
        return path

    @contextmanager
    def _directory(self, path: Path, *, create: bool = False) -> Iterator[int]:
        """Pin each component without following links after resolving confinement.

        All subsequent IO is relative to the returned descriptor, even if a checked
        directory is renamed and replaced with a symlink while an operation runs.
        """
        resolved = path.resolve()
        self._check_confined(resolved)
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(resolved.anchor, flags)
        try:
            for part in resolved.parts[1:]:
                try:
                    child = os.open(part, flags, dir_fd=fd)
                except FileNotFoundError:
                    if not create:
                        raise
                    # Another writer may create it; still open without following links.
                    with suppress(FileExistsError):
                        os.mkdir(part, dir_fd=fd)
                    child = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = child
            yield fd
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                raise ValueError(
                    f"cache path {str(path)!r} redirected outside pinned root"
                ) from exc
            raise
        finally:
            os.close(fd)

    def get(self, key: str, ttl: float | None = None) -> pd.DataFrame | None:
        path = self._entry(key)
        try:
            with self._directory(path.parent) as directory:
                fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
                with os.fdopen(fd, "rb") as entry:
                    age = self._clock() - os.fstat(entry.fileno()).st_mtime
                    if age > (self.ttl if ttl is None else ttl):
                        return None
                    return pd.read_parquet(entry)
        except FileNotFoundError:
            return None

    def put(self, key: str, df: pd.DataFrame) -> Path:
        path = self._entry(key)
        with self._directory(path.parent, create=True) as directory:
            # Unique per call, exclusively created relative to the pinned directory.
            while True:
                name = f".{path.name}.{secrets.token_hex(16)}.tmp"
                try:
                    fd = os.open(
                        name,
                        os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                        0o600,
                        dir_fd=directory,
                    )
                    break
                except FileExistsError:
                    continue
            try:
                with os.fdopen(fd, "w+b") as temporary:
                    df.to_parquet(temporary, index=False)
                    temporary.flush()  # close must not flush buffered bytes after stamping mtime
                    now = self._clock()
                    os.utime(temporary.fileno(), (now, now))
                os.replace(name, path.name, src_dir_fd=directory, dst_dir_fd=directory)
            finally:
                with suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=directory)
        return path

    def invalidate(self, key: str) -> None:
        path = self._entry(key)
        try:
            with self._directory(path.parent) as directory:
                os.unlink(path.name, dir_fd=directory)
        except FileNotFoundError:
            pass

    def purge_expired(self, ttl: float | None = None) -> int:
        """Remove expired parquet entries beneath this root and return the count.

        Uses the same mtime/TTL rule as `get`, with an optional per-call override.
        Directory and file symlinks are skipped; root redirects are rejected just as
        for keyed operations. Temporary files and unrelated files are left alone.
        """
        cutoff = self._clock() - (self.ttl if ttl is None else ttl)
        removed = 0
        try:
            with self._directory(self.root) as root:
                for _, _, files, directory in os.fwalk(".", dir_fd=root, follow_symlinks=False):
                    for name in files:
                        if Path(name).suffix != ".parquet":
                            continue
                        try:
                            info = os.stat(name, dir_fd=directory, follow_symlinks=False)
                            if stat.S_ISREG(info.st_mode) and info.st_mtime < cutoff:
                                os.unlink(name, dir_fd=directory)
                                removed += 1
                        except FileNotFoundError:
                            continue  # another writer/cleanup may have removed the entry
        except FileNotFoundError:
            pass
        return removed

    def get_or_fetch(
        self, key: str, fetch: Callable[[], pd.DataFrame], ttl: float | None = None
    ) -> pd.DataFrame:
        hit = self.get(key, ttl)
        if hit is not None:
            return hit
        df = fetch()
        self.put(key, df)
        return df
