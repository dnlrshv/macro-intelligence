"""Nightly backup: ``pg_dump`` + Parquet export to ARCHIVE, second copy of the dump on mi-fast.

Layout::

    MI_DATA_ROOT/backups/pg/<stamp>/        ARCHIVE (first copy)
        mi.dump                             pg_dump --format=custom
        manifest.json                       sha256 of mi.dump, per-table rows + checksums
    MI_PG_ROOT/backups/pg/<stamp>/          mi-fast (second copy, sha256-verified)
    MI_DATA_ROOT/exports/YYYY-MM-DD/        Parquet + JSONL (mi.db.export)
    MI_PG_ROOT/backups/exports/YYYY-MM-DD/  second copy of the export's manifest.json and
                                            blob_manifest.jsonl

``<stamp>`` is the UTC start time ``YYYYMMDDTHHMMSSZ`` (optionally ``-<label>``). The dump and
the manifest statistics come from one exported snapshot (``pg_export_snapshot`` +
``pg_dump --snapshot``), so the manifest describes exactly the rows in the dump. A dump
directory is written under a hidden ``.partial-`` name and renamed into place complete; the
directory with a ``manifest.json`` is the commit point. Nothing is ever pruned: deleting old
backups needs the owner's explicit OK.

Dumps and exports hold the whole database. File modes only keep other local users out on a
volume that enforces ownership, so both volumes must be mounted with ownership enabled
(``Owners: Enabled``; :func:`require_owners`) - a ``noowners`` mount treats every file as
owned by whoever accesses it. On top of that, every backup directory is created ``0700`` and
every file in it ``0600``, whatever the umask; the export runs under umask ``077`` inside a
``0700`` ``exports/`` directory, so it is private while it is being written and if it is
interrupted. Directories under both roots are resolved (symlinks followed) and must stay
inside them: a symlinked ``backups`` cannot redirect a copy off the volume.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import Engine, text

from mi.core.guard import (
    MNT_IGNORE_OWNERSHIP,
    DataRootError,
    DiskutilFn,
    StatfsFn,
    check_data_root,
    darwin_statfs,
    diskutil_info,
)
from mi.core.settings import Settings, get_settings
from mi.db.export import BLOB_MANIFEST, export_all
from mi.db.export import MANIFEST as EXPORT_MANIFEST
from mi.ops.pgtools import libpq_connection, run_tool, table_stats, tool, tool_version
from mi.ops.safefs import contained_dir
from mi.ops.window import heavy

__all__ = ["contained_dir"]  # re-exported: the CLI and tests import it from here

log = logging.getLogger(__name__)

FORMAT_VERSION = 1
KIND = "mi-pg-dump"
DUMP_NAME = "mi.dump"
MANIFEST = "manifest.json"
STAMP_FORMAT = "%Y%m%dT%H%M%SZ"
STAMP_RE = re.compile(r"^\d{8}T\d{6}Z(?:-[a-z0-9][a-z0-9-]{0,40})?$")
PRIVATE_DIR = 0o700
PRIVATE_FILE = 0o600


class DumpError(RuntimeError):
    """A dump directory is missing, incomplete or does not match its manifest."""


class OpsSettings(BaseSettings):
    """``MI_PG_ROOT`` (mi-fast root), ``MI_PG_BIN`` (Postgres tools), ``MI_SCRATCH_DIR``
    (restore-drill clusters; default ``MI_PG_ROOT/scratch``)."""

    model_config = SettingsConfigDict(env_prefix="MI_", extra="ignore", frozen=True)

    pg_root: Path = Path("/Volumes/mi-fast/market-intelligence")
    pg_bin: Path | None = None
    scratch_dir: Path | None = None


@dataclass(frozen=True)
class BackupResult:
    dump_dir: Path
    second_copy: Path
    export_dir: Path
    export_copy: Path


def require_owners(
    root: Path, *, statfs_fn: StatfsFn | None = None, diskutil_fn: DiskutilFn | None = None
) -> None:
    """Refuse a volume that ignores ownership (``noowners``, Finder's "Ignore ownership on
    this volume"): there every file counts as owned by whoever accesses it, so ``0700`` /
    ``0600`` keep no other local user out. Both ``statfs`` (``MNT_IGNORE_OWNERSHIP``) and
    ``diskutil`` (``GlobalPermissionsEnabled``, shown as ``Owners: Enabled``) must agree that
    ownership is enforced; anything else, including a missing key, is refused."""
    mount = (statfs_fn or darwin_statfs)(str(root))
    if mount.flags & MNT_IGNORE_OWNERSHIP:
        raise DataRootError(
            f"{mount.mount_point!r} ignores ownership (noowners); enable ownership on the "
            f"volume before running services or backups: sudo diskutil enableOwnership "
            f"{mount.mount_point} (docs/ops.md)"
        )
    info = (diskutil_fn or diskutil_info)(mount.mount_point)
    if info.get("GlobalPermissionsEnabled") is not True:
        raise DataRootError(
            f"{mount.mount_point!r}: diskutil does not report 'Owners: Enabled'; enable "
            f"ownership on the volume before running services or backups: "
            f"sudo diskutil enableOwnership {mount.mount_point} (docs/ops.md)"
        )
    owner_uid = root.stat().st_uid
    if owner_uid != os.getuid():
        raise DataRootError(
            f"{str(root)!r} is owned by uid {owner_uid}, expected uid {os.getuid()}; "
            f"enable ownership on the volume and fix ownership: "
            f"sudo diskutil enableOwnership {mount.mount_point} && "
            f"sudo chown -R $(id -un):$(id -gn) {root} (docs/ops.md)"
        )


def guarded_root(root: Path, settings: Settings) -> Path:
    """``root`` checked by the fail-closed data-root guard, plus :func:`require_owners`
    (both skipped only with ``MI_ALLOW_ANY_DATA_ROOT``, tests only)."""
    resolved = check_data_root(
        Settings(data_root=root, allow_any_data_root=settings.allow_any_data_root)
    )
    if not settings.allow_any_data_root:
        require_owners(resolved)
    return resolved


def guarded_data_root(settings: Settings) -> Path:
    """MI_DATA_ROOT (ARCHIVE) for backups and services: guarded, ownership enabled."""
    return guarded_root(settings.data_root, settings)


def guarded_pg_root(settings: Settings, ops: OpsSettings) -> Path:
    """The mi-fast root, checked like MI_DATA_ROOT (guard + ownership enabled)."""
    return guarded_root(ops.pg_root, settings)


@contextmanager
def private_umask() -> Iterator[None]:
    """Files and directories created inside are ``0600`` / ``0700`` unless chmod'ed (umask
    ``077``). The umask is per process: the backup job runs alone in its process."""
    old = os.umask(0o077)
    try:
        yield
    finally:
        os.umask(old)


def make_private(path: Path) -> None:
    """``chmod`` a backup directory tree to 0700 (directories) / 0600 (files); symlinks are
    refused rather than followed."""
    if path.is_symlink():
        raise DumpError(f"{path} is a symlink")
    if path.is_dir():
        for child in path.iterdir():
            make_private(child)
        path.chmod(PRIVATE_DIR)
    else:
        path.chmod(PRIVATE_FILE)


def _copy_private(src: Path, dst: Path) -> None:
    fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, PRIVATE_FILE)
    with os.fdopen(fd, "wb") as out, src.open("rb") as inp:
        shutil.copyfileobj(inp, out, 1 << 20)
    dst.chmod(PRIVATE_FILE)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _install(staging: Path, final: Path) -> None:
    """Flush ``staging`` and rename it to ``final`` (which must not exist)."""
    for path in staging.iterdir():
        _fsync(path)
    _fsync(staging)
    if final.exists():
        raise DumpError(f"{final} already exists")
    staging.rename(final)
    _fsync(final.parent)


def _staging(parent: Path, name: str) -> Path:
    staging = parent / f".{name}.partial-{uuid.uuid4().hex}"
    staging.mkdir(mode=PRIVATE_DIR)
    staging.chmod(PRIVATE_DIR)  # mkdir's mode is masked by the umask
    return staging


def dump_database(
    engine: Engine,
    dest_parent: Path,
    *,
    pg_bin: Path | None = None,
    stamp: str | None = None,
) -> Path:
    """``pg_dump`` the database behind ``engine`` into ``dest_parent/<stamp>/`` with a
    manifest of per-table row counts and checksums taken in the dump's own snapshot."""
    started = datetime.now(UTC)
    stamp = stamp or started.strftime(STAMP_FORMAT)
    if not STAMP_RE.match(stamp):
        raise DumpError(f"invalid dump name {stamp!r}")
    dest_parent.mkdir(parents=True, exist_ok=True)
    final = dest_parent / stamp
    if final.exists():
        raise DumpError(f"{final} already exists")
    pg_dump = tool("pg_dump", pg_bin)
    conninfo, env = libpq_connection(engine.url.render_as_string(hide_password=False))
    staging = _staging(dest_parent, stamp)
    try:
        dump_path = staging / DUMP_NAME
        with engine.connect() as conn:
            conn = conn.execution_options(isolation_level="REPEATABLE READ")
            with conn.begin():
                conn.execute(text("SET TRANSACTION READ ONLY"))
                snapshot = conn.execute(text("SELECT pg_export_snapshot()")).scalar_one()
                run_tool(
                    [
                        pg_dump,
                        "--format=custom",
                        "--no-password",
                        f"--dbname={conninfo}",
                        f"--snapshot={snapshot}",
                        f"--file={dump_path}",
                    ],
                    env,
                )
                stats = table_stats(conn)
                server_version = conn.execute(text("SHOW server_version")).scalar_one()
                database = conn.execute(text("SELECT current_database()")).scalar_one()
                revision = None
                if conn.execute(text("SELECT to_regclass('public.alembic_version')")).scalar():
                    revision = conn.execute(
                        text(
                            "SELECT string_agg(version_num, ',' ORDER BY version_num) "
                            "FROM alembic_version"
                        )
                    ).scalar()
        dump_path.chmod(PRIVATE_FILE)
        manifest = {
            "format_version": FORMAT_VERSION,
            "kind": KIND,
            "name": stamp,
            "created_at": started.isoformat(),
            "database": database,
            "server_version": server_version,
            "pg_dump_version": tool_version("pg_dump", pg_bin),
            "alembic_revision": revision,
            "dump": {
                "name": DUMP_NAME,
                "sha256": sha256_file(dump_path),
                "bytes": dump_path.stat().st_size,
            },
            "tables": {name: s.as_dict() for name, s in stats.items()},
        }
        fd = os.open(staging / MANIFEST, os.O_WRONLY | os.O_CREAT | os.O_EXCL, PRIVATE_FILE)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        _install(staging, final)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    log.info("dumped %s (%d tables) to %s", database, len(stats), final)
    return final


def read_manifest(dump_dir: Path) -> dict[str, Any]:
    path = dump_dir / MANIFEST
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DumpError(f"{path}: unreadable manifest ({exc})") from exc
    if not isinstance(manifest, dict) or manifest.get("kind") != KIND:
        raise DumpError(f"{path}: not an mi dump manifest")
    if manifest.get("format_version") != FORMAT_VERSION:
        raise DumpError(f"{path}: unsupported format_version {manifest.get('format_version')!r}")
    if not isinstance(manifest.get("tables"), dict) or not isinstance(manifest.get("dump"), dict):
        raise DumpError(f"{path}: manifest lacks tables/dump")
    return manifest


def verify_dump_dir(dump_dir: Path) -> dict[str, Any]:
    """The manifest of ``dump_dir`` after checking the dump file's size and sha256."""
    manifest = read_manifest(dump_dir)
    info = manifest["dump"]
    if info.get("name") != DUMP_NAME:
        raise DumpError(f"{dump_dir}: unexpected dump file name {info.get('name')!r}")
    dump = dump_dir / DUMP_NAME
    if dump.is_symlink() or not dump.is_file():
        raise DumpError(f"{dump} is missing")
    if dump.stat().st_size != info.get("bytes"):
        raise DumpError(f"{dump}: size {dump.stat().st_size} != manifest {info.get('bytes')}")
    actual = sha256_file(dump)
    if actual != info.get("sha256"):
        raise DumpError(f"{dump}: sha256 {actual} != manifest {info.get('sha256')}")
    return manifest


def list_dumps(parent: Path) -> list[Path]:
    """Complete dump directories under ``parent``, oldest first (names sort by time)."""
    if not parent.is_dir():
        return []
    return sorted(
        p
        for p in parent.iterdir()
        if p.is_dir() and not p.is_symlink() and STAMP_RE.match(p.name) and (p / MANIFEST).is_file()
    )


def latest_dump(parent: Path) -> Path:
    dumps = list_dumps(parent)
    if not dumps:
        raise DumpError(f"no complete dump under {parent}")
    return dumps[-1]


def copy_dump(src: Path, dest_parent: Path) -> Path:
    """Copy a verified dump directory to ``dest_parent/<name>`` and verify the copy."""
    verify_dump_dir(src)
    dest_parent.mkdir(parents=True, exist_ok=True)
    final = dest_parent / src.name
    if final.exists() or final.is_symlink():
        # An earlier run already made this copy - or a different dump has this name. Never
        # overwrite it: it must be the same bytes as the source, file for file.
        if final.is_symlink() or not final.is_dir():
            raise DumpError(f"{final} exists and is not a dump directory")
        verify_dump_dir(final)
        for name in (DUMP_NAME, MANIFEST):
            if sha256_file(final / name) != sha256_file(src / name):
                raise DumpError(
                    f"{final} already exists with a different {name} than {src}; "
                    "refusing to overwrite or reuse it"
                )
        make_private(final)
        return final
    staging = _staging(dest_parent, src.name)
    try:
        for name in (DUMP_NAME, MANIFEST):
            _copy_private(src / name, staging / name)
        verify_dump_dir(staging)
        _install(staging, final)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return final


def copy_export_manifests(export_dir: Path, dest_parent: Path) -> Path:
    """Second copy of an export's manifest and blob manifest (replaced on a same-day re-run)."""
    dest_parent.mkdir(parents=True, exist_ok=True)
    final = dest_parent / export_dir.name
    staging = _staging(dest_parent, export_dir.name)
    try:
        for name in (EXPORT_MANIFEST, BLOB_MANIFEST):
            if (export_dir / name).is_file():
                _copy_private(export_dir / name, staging / name)
                if sha256_file(staging / name) != sha256_file(export_dir / name):
                    raise DumpError(f"copy of {export_dir / name} does not match")
        if final.exists():
            old = dest_parent / f".{export_dir.name}.replaced-{uuid.uuid4().hex}"
            final.rename(old)
            try:
                _install(staging, final)
            except BaseException:
                old.rename(final)
                raise
            shutil.rmtree(old, ignore_errors=True)
        else:
            _install(staging, final)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return final


@heavy
def nightly_backup(
    engine: Engine,
    *,
    settings: Settings | None = None,
    ops: OpsSettings | None = None,
) -> BackupResult:
    """Dump to ARCHIVE, copy the dump to mi-fast, export Parquet to ARCHIVE, copy the export
    manifests to mi-fast. Both volumes, and every backup directory's resolved path, are
    checked before anything is written."""
    settings = settings or get_settings()
    ops = ops or OpsSettings()
    data_root = guarded_data_root(settings)
    pg_root = guarded_pg_root(settings, ops)
    pg_dumps = contained_dir(pg_root, "backups", "pg")
    pg_exports = contained_dir(pg_root, "backups", "exports")
    archive_dumps = contained_dir(data_root, "backups", "pg")
    exports = contained_dir(data_root, "exports")
    started = datetime.now(UTC)
    dump_dir = dump_database(
        engine, archive_dumps, pg_bin=ops.pg_bin, stamp=started.strftime(STAMP_FORMAT)
    )
    second = copy_dump(dump_dir, pg_dumps)
    # Private before the first row is written: the staging directory and every file in it
    # are created 0700/0600 inside a 0700 exports/, also if the export dies half-way.
    exports.chmod(PRIVATE_DIR)
    with private_umask():
        export = export_all(engine, settings=settings, day=started.date())
    make_private(export.directory)
    export_copy = copy_export_manifests(export.directory, pg_exports)
    return BackupResult(
        dump_dir=dump_dir, second_copy=second, export_dir=export.directory, export_copy=export_copy
    )
