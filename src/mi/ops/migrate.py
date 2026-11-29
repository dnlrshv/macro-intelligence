"""host2 -> host1 migration (December cutover), as an ordered, resumable list of steps.

The plan is printed by default; ``--apply`` runs it on host1, stopping at the first failing
step (resume with ``--from-step``). Every command is an argv list (no local shell); the two
remote commands are quoted with :func:`shlex.join`. The steps:

 1 preflight          both host1 volumes mounted, MI_PG_DSN database empty
 2 stop-source        stop the interim writers on host2 (launchctl bootout per label)
 3 dump-source        ``mi ops dump`` on host2: pg_dump + manifest, one snapshot; refused
                      unless host2's MI_DATA_ROOT passes the volume guard with ownership
                      enabled (``MI_ALLOW_ANY_DATA_ROOT`` is unset for it)
 4 fetch-dump         rsync the dump directory into MI_DATA_ROOT/backups/pg/ (ARCHIVE)
 5 verify-dump        sha256 check + second copy on mi-fast
 6 restore-drill      restore into a scratch cluster and verify (the first restore drill)
 7 restore            restore into the empty production database and verify again
 8 migrate-db         ``mi db upgrade`` then ``mi db current --check``
 9 sync-blobs         rsync blobs and legacy/raw (never --delete, never overwrite)
10 start-services     printed only: bootstrap the LaunchAgents by hand (docs/ops.md)

The rsync destination directories are created by ``mi ops prepare-dir`` first, which refuses
them when they, or a symlink on the way or below them, resolve outside the guarded MI_DATA_ROOT: a
symlinked ``backups/``, ``blobs/`` or ``legacy/raw/`` cannot redirect a write off ARCHIVE.

rsync hands the remote half of ``host:path`` to host2's login shell. rsync >= 3.2.4 escapes it
first; macOS ``/usr/bin/rsync`` (openrsync, or rsync 2.6.9 on older macOS) passes it as it is
and has no ``--protect-args``, so a ``;`` or a space in the path would be run or split by that
shell. No quoting works for every version (escaping would reach rsync >= 3.2.4 doubled), so the
remote paths (``--source-data-root``, ``--source-blob-dir`` and the dump directory built from
them) may only use characters no shell interprets: letters, digits and ``. _ - + @ ,``.
Anything else is refused before the plan is printed or anything runs. The host is an ssh alias
(letters, digits, ``.``, ``-``) and never starts with ``-``.

Nothing on host2 is deleted; host2 stays the fallback until the owner retires it.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlparse

from sqlalchemy import text
from sqlalchemy.engine import Connection

from mi.db import migrate as db_migrate
from mi.db.engine import make_engine
from mi.ops.backup import (
    PRIVATE_FILE,
    STAMP_FORMAT,
    STAMP_RE,
    sha256_file,
    verify_dump_dir,
)
from mi.ops.drill import compare_stats
from mi.ops.pgtools import TableStat, table_stats
from mi.ops.safefs import check_leaf, contained_dir, escaping_links, relative_parts, write_file

Runner = Callable[[Sequence[str]], int]
Echo = Callable[[str], None]
# Patterns are applied with fullmatch: ``$`` would also accept a trailing newline.
_HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]*")
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# An absolute path whose characters mean nothing to any shell (see the module docstring).
_REMOTE_PATH = re.compile(r"(?:/[A-Za-z0-9._+@,-]+)+/?")
_REMOTE_PATH_CHARS = "letters, digits and . _ - + @ ,"

HOST2_INTERIM_ROOT = "/Volumes/mi-interim"
HOST2_INTERIM_ENV = f"{HOST2_INTERIM_ROOT}/etc/mi.env"
HOST2_INTERIM_MI = f"{HOST2_INTERIM_ROOT}/repo/.venv/bin/mi"
HOST2_INTERIM_DATA_ROOT = f"{HOST2_INTERIM_ROOT}/data"
HOST2_INTERIM_BLOB_DIR = f"{HOST2_INTERIM_DATA_ROOT}/blobs"
HOST2_INTERIM_LABELS = (
    "com.mi.interim.telegram",
    "com.mi.interim.api",
    "com.mi.interim.mcp",
)


class MigrationError(ValueError):
    """The migration parameters are incomplete or unsafe."""


@dataclass(frozen=True)
class MigrationParams:
    source_host: str = "host2"  # ssh alias of host2 (tailnet)
    source_env: str = HOST2_INTERIM_ENV  # env file on host2 that sets MI_PG_DSN / MI_DATA_ROOT
    source_mi: str = HOST2_INTERIM_MI  # path of the `mi` executable on host2
    source_data_root: str = HOST2_INTERIM_DATA_ROOT  # host2's MI_DATA_ROOT
    source_blob_dir: str = HOST2_INTERIM_BLOB_DIR  # host2's blob directory
    mi_bin: str = "/Volumes/mi-fast/market-intelligence/repo/.venv/bin/mi"
    data_root: str = "/Volumes/mi-archive/market-intelligence"
    blob_dir: str = "/Volumes/mi-archive/market-intelligence/blobs"
    uid: int = 501
    source_uid: int = 501
    source_labels: tuple[str, ...] = HOST2_INTERIM_LABELS
    labels: tuple[str, ...] = ()
    stamp: str = field(
        default_factory=lambda: datetime.now(UTC).strftime(STAMP_FORMAT) + "-migration"
    )

    def validate(self) -> None:
        if not _HOST.fullmatch(self.source_host):
            raise MigrationError(f"invalid source host {self.source_host!r}")
        if not STAMP_RE.fullmatch(self.stamp):
            raise MigrationError(f"invalid dump name {self.stamp!r}")
        for name in (
            "source_env",
            "source_mi",
            "source_data_root",
            "source_blob_dir",
            "mi_bin",
            "data_root",
            "blob_dir",
        ):
            value = getattr(self, name)
            p = PurePosixPath(value)
            if not value or not p.is_absolute() or ".." in p.parts:
                raise MigrationError(f"{name} must be an absolute path, got {value!r}")
        if not PurePosixPath(self.blob_dir).is_relative_to(self.data_root):
            raise MigrationError("blob_dir must be inside the host1 data root")
        for name in ("source_data_root", "source_blob_dir"):  # rsync remote paths
            _check_remote_path(name, getattr(self, name))
        for label in (*self.source_labels, *self.labels):
            if not _LABEL.fullmatch(label):
                raise MigrationError(f"invalid launchd label {label!r}")


def _check_remote_path(name: str, path: str) -> None:
    if not _REMOTE_PATH.fullmatch(path) or ".." in PurePosixPath(path).parts:
        raise MigrationError(
            f"{name} {path!r} reaches host2's shell through rsync, which does not quote it on "
            f"every version: use an absolute path of {_REMOTE_PATH_CHARS} only (no spaces)"
        )


def _rsync_remote(host: str, path: str) -> str:
    """The ``host:path`` operand of rsync; the path (as rsync will send it) is checked again."""
    _check_remote_path("remote rsync path", path)
    return f"{host}:{path}"


@dataclass(frozen=True)
class Step:
    name: str
    description: str
    commands: tuple[tuple[str, ...], ...]
    manual: bool = False  # printed, never executed


def _ssh(host: str, argv: Sequence[str]) -> tuple[str, ...]:
    return ("ssh", "-o", "BatchMode=yes", host, "--", shlex.join(argv))


def build_plan(p: MigrationParams) -> list[Step]:
    p.validate()
    mi = p.mi_bin
    dump_dir = f"{p.data_root}/backups/pg/{p.stamp}"
    remote_dump = f"{p.source_data_root.rstrip('/')}/backups/pg/{p.stamp}/"
    dump_script = (
        "set -euo pipefail; set -a; . "
        + shlex.quote(p.source_env)
        + "; set +a; unset MI_ALLOW_ANY_DATA_ROOT; exec "  # the guard + ownership gate stay on
        + shlex.join([p.source_mi, "ops", "dump", "--name", p.stamp])
    )
    stop = tuple(
        _ssh(p.source_host, ["launchctl", "bootout", f"gui/{p.source_uid}/{label}"])
        for label in p.source_labels
    )
    return [
        Step(
            "preflight",
            "host1: both volumes mounted and guarded; the production database is empty",
            ((mi, "ops", "preflight", "--require-empty-db"),),
        ),
        Step(
            "stop-source",
            "host2: stop every interim writer so the final dump is the last state",
            stop,
            manual=not stop,
        ),
        Step(
            "dump-source",
            "host2: pg_dump + manifest (row counts, checksums) from one snapshot",
            (_ssh(p.source_host, ["/bin/bash", "-c", dump_script]),),
        ),
        Step(
            "fetch-dump",
            "copy the dump directory to ARCHIVE over the tailnet",
            (
                (mi, "ops", "preflight"),  # re-checked: a resumed run skips step 1
                (mi, "ops", "prepare-dir", dump_dir),
                (
                    "rsync",
                    "-a",
                    "--partial",
                    "-e",
                    "ssh -o BatchMode=yes",
                    _rsync_remote(p.source_host, remote_dump),
                    f"{dump_dir}/",
                ),
            ),
        ),
        Step(
            "verify-dump",
            "check the dump's sha256 and make the second copy on mi-fast",
            ((mi, "ops", "verify-dump", dump_dir, "--copy-to-pg-root"),),
        ),
        Step(
            "restore-drill",
            "restore into a scratch cluster and verify rows + checksums (first restore drill)",
            ((mi, "ops", "restore-drill", "--dump", dump_dir),),
        ),
        Step(
            "restore",
            "restore into the empty production database and verify rows + checksums",
            ((mi, "ops", "restore", "--dump", dump_dir, "--into-production"),),
        ),
        Step(
            "migrate-db",
            "bring the restored schema to the Alembic head",
            ((mi, "db", "upgrade"), (mi, "db", "current", "--check")),
        ),
        Step(
            "sync-blobs",
            "copy blobs and legacy/raw to ARCHIVE (no delete, no overwrite) and verify sha256",
            (
                (mi, "ops", "preflight"),
                (mi, "ops", "prepare-dir", p.blob_dir),
                (
                    "rsync",
                    "-a",
                    "--ignore-existing",
                    "-e",
                    "ssh -o BatchMode=yes",
                    _rsync_remote(p.source_host, f"{p.source_blob_dir.rstrip('/')}/"),
                    f"{p.blob_dir}/",
                ),
                (mi, "ops", "verify-blobs", p.blob_dir),
                (mi, "ops", "prepare-dir", f"{p.data_root}/legacy/raw"),
                (
                    "rsync",
                    "-a",
                    "--ignore-existing",
                    "--include=/legacy/",
                    "--include=/legacy/raw/***",
                    "--exclude=*",
                    "-e",
                    "ssh -o BatchMode=yes",
                    _rsync_remote(p.source_host, f"{p.source_data_root.rstrip('/')}/"),
                    f"{p.data_root}/",
                ),
            ),
        ),
        Step(
            "start-services",
            "bootstrap the remaining host1 LaunchAgents by hand (docs/ops.md, 'LaunchAgents')",
            tuple(
                (
                    "launchctl",
                    "bootstrap",
                    f"gui/{p.uid}",
                    str(Path(f"~/Library/LaunchAgents/{label}.plist").expanduser()),
                )
                for label in p.labels
            ),
            manual=True,
        ),
    ]


def subprocess_runner(argv: Sequence[str]) -> int:
    return subprocess.run(list(argv), check=False).returncode


def run_plan(
    steps: list[Step],
    *,
    apply: bool,
    from_step: int = 1,
    runner: Runner = subprocess_runner,
    echo: Echo = print,
) -> int:
    """Print (dry run) or execute ``steps`` from ``from_step`` (1-based). Returns 0 on
    success, else the failing command's exit code (resume with ``from_step``)."""
    if not 1 <= from_step <= len(steps):
        raise MigrationError(f"--from-step must be 1..{len(steps)}")
    if not apply:
        echo("# dry run: nothing is executed; re-run with --apply")
    for number, step in enumerate(steps, start=1):
        if number < from_step:
            continue
        tag = " (manual)" if step.manual else ""
        echo(f"[{number}/{len(steps)}] {step.name}{tag}: {step.description}")
        for argv in step.commands:
            echo("  + " + shlex.join(argv))
            if apply and not step.manual:
                rc = runner(argv)
                if rc != 0:
                    echo(
                        f"step {number} ({step.name}) failed with exit code {rc}; "
                        f"fix it and resume with --from-step {number}"
                    )
                    return rc
        if step.manual and step.name == "stop-source" and apply:
            echo(
                f"step {number} needs --source-label: stop host2's writers, then resume "
                f"with --from-step {number + 1}"
            )
            return 2
    return 0


_EXT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_NON_BLOB_ROOT_DIRS = frozenset({"backups", "exports", "logs", "cache", "tmp", ".mi-data-root"})


def _blob_sha_from_name(name: str) -> str | None:
    """Return the 64-hex sha256 from ``<sha>`` or ``<sha>.<ext>``, else None."""
    if _SHA256_RE.fullmatch(name):
        return name
    if "." in name:
        stem, _, ext = name.partition(".")
        if _SHA256_RE.fullmatch(stem) and _EXT_RE.fullmatch(ext):
            return stem
    return None


def _valid_shard_parents(sha: str) -> set[tuple[str, ...]]:
    return {
        (),
        (sha[:2],),
        ("sha256", sha[:2]),
        (sha[:2], sha[2:4]),
        ("sha256", sha[:2], sha[2:4]),
    }


def _resolve_blob_uri(
    uri: object,
    sha: str,
    *,
    real_root: Path,
    data_root: Path,
    resolved_dir: Path,
    blob_dir: Path,
    source_data_root: Path | None,
) -> tuple[Path | None, str | None]:
    """Resolve a ``blobs.uri`` value to a contained path inside ``real_root``.

    Supported layouts:
    * Relative content-addressed URIs under ``blobs/`` (or ``blob_dir``):
      - ``blobs/<sha[:2]>/<sha>`` (:class:`mi.collectors.blobs.BlobStore`)
      - ``blobs/sha256/<sha[:2]>/<sha>[.<ext>]`` (custom and email importers)
      - ``blobs/<sha[:2]>/<sha[2:4]>/<sha>[.<ext>]`` and ``blobs/<sha>[.<ext>]``
    * Legacy ``file://`` URIs pointing inside ``data_root`` / ``blob_dir``.
      With an explicit ``source_data_root``, its ``legacy/raw/`` paths are mapped to the
      same relative paths under ``real_root``. Source files are never read.

    Refuses any traversal component (``.``, ``..``), unsupported scheme/host, symlink along
    the path below ``real_root``, or target resolving outside ``real_root``.
    """
    if not isinstance(uri, str) or not uri.strip() or "\x00" in uri or "\\" in uri:
        return None, f"blobs.{sha}: invalid uri {uri!r}"
    try:
        parsed = urlparse(uri)
    except ValueError:
        return None, f"blobs.{sha}: invalid uri {uri!r}"

    candidates: list[tuple[Path, tuple[str, ...]]] = []
    if parsed.scheme:
        if parsed.scheme != "file":
            return None, f"blobs.{sha}: unsupported uri scheme in {uri!r}"
        if (
            parsed.netloc not in ("", "localhost")
            or parsed.params
            or parsed.query
            or parsed.fragment
        ):
            return None, f"blobs.{sha}: invalid file uri {uri!r}"
        raw_path = unquote(parsed.path)
        if not raw_path.startswith("/") or "\x00" in raw_path or "\\" in raw_path:
            return None, f"blobs.{sha}: invalid file uri {uri!r}"
        raw_parts = raw_path.split("/")[1:]
        if not raw_parts or any(part in ("", ".", "..") for part in raw_parts):
            return None, f"blobs.{sha}: uri {uri!r} contains invalid or traversal path components"
        abs_path = Path(raw_path)
        if source_data_root is not None and abs_path.is_relative_to(
            source_data_root / "legacy" / "raw"
        ):
            abs_path = real_root / abs_path.relative_to(source_data_root)
        matched = False
        for base, target_base in ((blob_dir, resolved_dir), (resolved_dir, resolved_dir)):
            if abs_path != base and abs_path.is_relative_to(base):
                candidates.append((target_base, abs_path.relative_to(base).parts))
                matched = True
                break
        if not matched:
            for base in (data_root, real_root):
                if abs_path != base and abs_path.is_relative_to(base):
                    rel = abs_path.relative_to(base).parts
                    if rel[0] in _NON_BLOB_ROOT_DIRS:
                        return (
                            None,
                            f"blobs.{sha}: uri {uri!r} points to non-blob path {rel[0]!r}",
                        )
                    candidates.append((real_root, rel))
                    matched = True
                    break
        if not matched:
            return None, f"blobs.{sha}: uri {uri!r} resolves outside data root {real_root}"
    else:
        if parsed.netloc or parsed.params or parsed.query or parsed.fragment:
            return None, f"blobs.{sha}: invalid uri {uri!r}"
        if uri.startswith("/"):
            return None, f"blobs.{sha}: bare absolute path {uri!r} is not a supported blob uri"
        raw_parts = uri.split("/")
        if not raw_parts or any(part in ("", ".", "..") for part in raw_parts):
            return None, f"blobs.{sha}: uri {uri!r} contains invalid or traversal path components"
        sub_parts = tuple(raw_parts[1:]) if raw_parts[0] == "blobs" else tuple(raw_parts)
        if not sub_parts:
            return None, f"blobs.{sha}: invalid uri {uri!r}"
        leaf_sha = _blob_sha_from_name(sub_parts[-1])
        dir_parts = sub_parts[:-1]
        if leaf_sha != sha or dir_parts not in _valid_shard_parents(sha):
            return None, f"blobs.{sha}: unsupported blob uri {uri!r}"
        candidates.append((resolved_dir, sub_parts))
        if raw_parts[0] == "blobs" and resolved_dir != real_root / "blobs":
            candidates.append((real_root, tuple(raw_parts)))

    first_resolved: Path | None = None
    for base_dir, rel_parts in candidates:
        current = base_dir
        for part in rel_parts:
            current = current / part
            if current.is_symlink():
                return None, f"blobs.{sha}: symlink is not allowed in blob path {current}"
        try:
            resolved_candidate = current.resolve()
        except (OSError, RuntimeError):
            return None, f"blobs.{sha}: unresolvable path {current}"
        if not resolved_candidate.is_relative_to(real_root):
            return None, f"blobs.{sha}: uri {uri!r} resolves outside data root {real_root}"
        if first_resolved is None:
            first_resolved = resolved_candidate
        if resolved_candidate.is_file():
            return resolved_candidate, None
    return first_resolved, None


@dataclass(frozen=True)
class BlobVerifyReport:
    ok: bool
    blob_dir: str
    files_checked: int
    content_addressed_checked: int
    db_blobs_checked: int
    bytes_checked: int
    mismatches: list[str]


def verify_blobs(
    blob_dir: Path,
    *,
    data_root: Path,
    conn: Connection | None = None,
    strict: bool = False,
    source_data_root: Path | None = None,
) -> BlobVerifyReport:
    """Verify content-addressed blobs under ``blob_dir`` (inside ``data_root``) by SHA-256.

    * Refuses any symlink or path escaping ``data_root``.
    * Computes ``sha256_file`` for every file under ``blob_dir`` and verifies that every
      64-hex content-addressed file (``<sha>`` or ``<sha>.<ext>``) matches its filename digest
      and shard directory.
    * When ``conn`` is given, resolves each ``public.blobs.uri`` with containment checks and
      verifies that the target file exists on disk with matching ``size_bytes`` and ``sha256``.
      ``source_data_root`` explicitly maps old ``file://.../legacy/raw/`` URIs to this root;
      it need not exist locally and is never used as a fallback for missing target files.
    """
    if source_data_root is not None and (
        not source_data_root.is_absolute() or ".." in source_data_root.parts
    ):
        raise MigrationError("source_data_root must be an absolute path without traversal")
    real_root = data_root.resolve(strict=True)
    resolved_dir = contained_dir(data_root, *relative_parts(data_root, blob_dir))
    escapes = escaping_links(data_root, resolved_dir)
    if escapes:
        raise MigrationError(
            f"{len(escapes)} symlink(s) under {str(resolved_dir)!r} lead outside "
            f"{str(data_root)!r}, e.g. {str(escapes[0])!r}"
        )
    mismatches: list[str] = []
    files_checked = 0
    ca_checked = 0
    bytes_checked = 0
    checked_files: set[Path] = set()
    non_ca_files: list[Path] = []

    for entry in sorted(resolved_dir.rglob("*")):
        if entry.is_symlink():
            mismatches.append(f"{entry}: symlink is not allowed in blob store")
            continue
        if not entry.is_file():
            continue
        checked_files.add(entry)
        files_checked += 1
        size = entry.stat().st_size
        bytes_checked += size
        digest = sha256_file(entry)
        expected_sha = _blob_sha_from_name(entry.name)
        if expected_sha is not None:
            ca_checked += 1
            rel_parent = entry.parent.relative_to(resolved_dir).parts
            if rel_parent not in _valid_shard_parents(expected_sha):
                mismatches.append(
                    f"{entry}: shard directory {entry.parent.name!r} != {expected_sha[:2]!r}"
                )
            if digest != expected_sha:
                mismatches.append(
                    f"{entry}: sha256 mismatch (got {digest}, expected {expected_sha})"
                )
        else:
            non_ca_files.append(entry)

    db_checked = 0
    db_verified_paths: set[Path] = set()
    if conn is not None:
        has_blobs = conn.execute(
            text(
                "SELECT EXISTS (SELECT 1 FROM pg_tables "
                "WHERE schemaname = 'public' AND tablename = 'blobs')"
            )
        ).scalar_one()
        if has_blobs:
            rows = conn.execute(
                text("SELECT sha256, uri, size_bytes FROM blobs ORDER BY sha256")
            ).all()
            for sha, uri, expected_size in rows:
                db_checked += 1
                if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
                    mismatches.append(f"blobs row has invalid sha256 {sha!r}")
                    continue
                candidate, uri_error = _resolve_blob_uri(
                    uri,
                    sha,
                    real_root=real_root,
                    data_root=data_root,
                    resolved_dir=resolved_dir,
                    blob_dir=blob_dir,
                    source_data_root=source_data_root,
                )
                if candidate is None:
                    mismatches.append(uri_error or f"blobs.{sha}: invalid uri {uri!r}")
                    continue
                if candidate.is_symlink() or not candidate.is_file():
                    mismatches.append(f"blobs.{sha}: missing file {candidate}")
                    continue
                db_verified_paths.add(candidate)
                actual_size = candidate.stat().st_size
                if candidate not in checked_files:
                    checked_files.add(candidate)
                    files_checked += 1
                    bytes_checked += actual_size
                if actual_size != expected_size:
                    mismatches.append(
                        f"blobs.{sha}: size mismatch (disk {actual_size} != db {expected_size})"
                    )
                actual_sha = sha256_file(candidate)
                if actual_sha != sha:
                    mismatches.append(f"blobs.{sha}: sha256 mismatch on disk (got {actual_sha})")

    if strict:
        for entry in non_ca_files:
            if entry not in db_verified_paths:
                mismatches.append(f"{entry}: filename is not a 64-char hex sha256 digest")

    return BlobVerifyReport(
        ok=not mismatches,
        blob_dir=str(resolved_dir),
        files_checked=files_checked,
        content_addressed_checked=ca_checked,
        db_blobs_checked=db_checked,
        bytes_checked=bytes_checked,
        mismatches=mismatches,
    )


def copy_blobs_verified(
    src_dir: Path,
    dst_dir: Path,
    *,
    data_root: Path,
    conn: Connection | None = None,
) -> BlobVerifyReport:
    """Copy content-addressed blobs from ``src_dir`` into ``dst_dir`` (under ``data_root``)
    without overwriting existing blobs, verifying SHA-256 digests before and after copy."""
    if not src_dir.is_dir() or src_dir.is_symlink():
        raise MigrationError(f"source blob directory {str(src_dir)!r} is missing or a symlink")
    target_root = contained_dir(data_root, *relative_parts(data_root, dst_dir))
    for entry in sorted(src_dir.rglob("*")):
        if entry.is_symlink():
            raise MigrationError(f"refusing symlink in source blob store: {entry}")
        if not entry.is_file():
            continue
        rel = entry.relative_to(src_dir)
        expected_sha = _blob_sha_from_name(entry.name)
        if expected_sha is not None:
            src_sha = sha256_file(entry)
            if src_sha != expected_sha:
                raise MigrationError(
                    f"source blob {entry} failed sha256 verification ({src_sha} != {expected_sha})"
                )
        parent = contained_dir(target_root, *rel.parts[:-1]) if len(rel.parts) > 1 else target_root
        dest = parent / rel.name
        check_leaf(dest)
        if dest.exists():
            if expected_sha is not None and sha256_file(dest) != expected_sha:
                raise MigrationError(f"existing destination blob {dest} is corrupt")
            continue
        write_file(dest, entry.read_bytes(), PRIVATE_FILE)
    report = verify_blobs(target_root, data_root=data_root, conn=conn, strict=False)
    if not report.ok:
        raise MigrationError(f"blob verification failed: {'; '.join(report.mismatches)}")
    return report


@dataclass(frozen=True)
class ParityReport:
    ok: bool
    dump_name: str
    started_at: str
    finished_at: str
    tables_checked: int
    source_rows: int
    target_rows: int
    blobs_checked: int
    blob_bytes_checked: int
    table_parity: dict[str, dict[str, Any]]
    mismatches: list[str]
    dry_run: bool = False


def parity_report(
    dump_dir: Path,
    target_dsn: str | None,
    *,
    data_root: Path,
    blob_dir: Path | None = None,
    dry_run: bool = False,
    source_data_root: Path | None = None,
) -> tuple[ParityReport, Path | None]:
    """Compare source dump manifest (row counts + row checksums) against the restored target
    database and verify all blobs on disk by SHA-256.

    Reuses :func:`verify_dump_dir`, :func:`table_stats`, :func:`compare_stats`, and
    :func:`verify_blobs`. Writes an atomic ``0600`` JSON report to
    ``MI_DATA_ROOT/backups/drills/<stamp>-parity.json`` unless ``dry_run=True``.
    """
    started = datetime.now(UTC)
    manifest = verify_dump_dir(dump_dir)
    expected: dict[str, TableStat] = {
        name: TableStat(rows=int(v["rows"]), checksum=str(v["checksum"]))
        for name, v in manifest["tables"].items()
    }
    target_blob_dir = blob_dir or (data_root / "blobs")

    if dry_run and not target_dsn:
        table_summary = {
            name: {
                "source_rows": stat.rows,
                "target_rows": None,
                "source_checksum": stat.checksum,
                "target_checksum": None,
                "ok": True,
            }
            for name, stat in sorted(expected.items())
        }
        report = ParityReport(
            ok=True,
            dump_name=dump_dir.name,
            started_at=started.strftime(STAMP_FORMAT),
            finished_at=datetime.now(UTC).strftime(STAMP_FORMAT),
            tables_checked=len(expected),
            source_rows=sum(s.rows for s in expected.values()),
            target_rows=0,
            blobs_checked=0,
            blob_bytes_checked=0,
            table_parity=table_summary,
            mismatches=[],
            dry_run=True,
        )
        return report, None

    if not target_dsn:
        raise MigrationError("MI_PG_DSN is required for parity-report")

    mismatches: list[str] = []
    engine = make_engine(target_dsn)
    try:
        with engine.connect() as conn:
            actual = table_stats(conn)
            manifest_for_compare = {**manifest, "tables": dict(manifest["tables"])}
            expected_for_compare = dict(expected)
            actual_for_compare = dict(actual)
            # After step 8 (`mi db upgrade`), alembic_version may have advanced from the
            # source snapshot revision to the current single head; accept either the dump's
            # revision checksum or the current Alembic head.
            alembic_key = "public.alembic_version"
            if (
                alembic_key in expected_for_compare
                and alembic_key in actual_for_compare
                and expected_for_compare[alembic_key] != actual_for_compare[alembic_key]
            ):
                heads = db_migrate.heads()
                current_revs = list(
                    conn.execute(text("SELECT version_num FROM public.alembic_version")).scalars()
                )
                if len(heads) == 1 and current_revs == list(heads):
                    expected_for_compare[alembic_key] = actual_for_compare[alembic_key]
                    manifest_for_compare["tables"][alembic_key] = actual_for_compare[
                        alembic_key
                    ].as_dict()
                    manifest_for_compare["alembic_revision"] = ",".join(current_revs)

        with engine.connect() as conn:
            stat_problems, _ = compare_stats(conn, manifest_for_compare)
            mismatches.extend(stat_problems)
            blob_report = verify_blobs(
                target_blob_dir, data_root=data_root, conn=conn, source_data_root=source_data_root
            )
            mismatches.extend(blob_report.mismatches)
    finally:
        engine.dispose()

    all_tables = sorted(set(expected) | set(actual))
    table_parity: dict[str, dict[str, Any]] = {}
    for name in all_tables:
        src_stat = expected.get(name)
        tgt_stat = actual.get(name)
        exp_cmp = expected_for_compare.get(name)
        act_cmp = actual_for_compare.get(name)
        table_parity[name] = {
            "source_rows": src_stat.rows if src_stat else None,
            "target_rows": tgt_stat.rows if tgt_stat else None,
            "source_checksum": src_stat.checksum if src_stat else None,
            "target_checksum": tgt_stat.checksum if tgt_stat else None,
            "ok": exp_cmp is not None and exp_cmp == act_cmp,
        }

    report = ParityReport(
        ok=not mismatches,
        dump_name=dump_dir.name,
        started_at=started.strftime(STAMP_FORMAT),
        finished_at=datetime.now(UTC).strftime(STAMP_FORMAT),
        tables_checked=len(actual),
        source_rows=sum(s.rows for s in expected.values()),
        target_rows=sum(s.rows for s in actual.values()),
        blobs_checked=max(blob_report.content_addressed_checked, blob_report.db_blobs_checked),
        blob_bytes_checked=blob_report.bytes_checked,
        table_parity=table_parity,
        mismatches=mismatches,
        dry_run=dry_run,
    )
    if dry_run:
        return report, None

    report_dir = contained_dir(data_root, "backups", "drills")
    report_path = report_dir / f"{started.strftime(STAMP_FORMAT)}-parity.json"
    write_file(
        report_path,
        (json.dumps(asdict(report), indent=2, sort_keys=True) + "\n").encode("utf-8"),
        PRIVATE_FILE,
    )
    return report, report_path
