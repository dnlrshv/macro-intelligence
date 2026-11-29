"""Restore drill: restore a dump into a scratch cluster and verify it against its manifest.

1. pick the latest complete dump (ARCHIVE copy by default, or the mi-fast copy),
2. ``initdb`` a throw-away cluster under ``MI_SCRATCH_DIR`` (127.0.0.1 only, random port,
   random password, no Unix socket) and read its system identifier from its control file,
3. check the dump file's size and sha256 against the manifest,
4. restore it into the cluster's empty ``mi_drill`` database in one transaction
   (:func:`restore_dump`),
5. recompute every table's row count and checksum and compare them with the manifest
   (missing, extra or differing tables all fail), and check the Alembic revision,
6. stop and delete the scratch cluster, then write a JSON report under
   ``MI_DATA_ROOT/backups/drills/`` (the directory resolved inside the data root, the report
   file written atomically and never through a symlink). The files are deleted only once the
   server is confirmed stopped. A failed stop keeps them, and a failed deletion leaves
   (part of) the restored database behind: either fails the drill
   (:class:`ScratchCleanupError`), and the report says what is left where.

The drill takes no target: it restores only into the cluster it has just created. Every one of
its connections must authenticate with SCRAM (``require_auth``) using that cluster's random
password, which no other server can verify, and must reach a database of the cluster whose
control file the drill read. A server that answers on the drill's port instead - another
cluster, production behind a forwarded port - is refused before any of the dump is restored.

Where a restore writes is checked by the connection that writes. ``pg_restore`` only turns the
archive into SQL and never connects; one ``psql`` session opens a transaction, proves it
reached the database that was identified and checked beforehand (system identifier + OID,
:class:`~mi.ops.pgtools.DatabaseIdentity`) and that this database is still empty, and only
then runs the script. A route that changes after the check (a repointed socket symlink,
another server on the port) fails that guard, and nothing is restored. The verification
checks the identity again in its own transaction. Every client tool connects with one quoted
connection string (:func:`~mi.ops.pgtools.libpq_connection`): a database name is never
reinterpreted as connection parameters.

:func:`restore_and_verify` is also the production restore (``mi ops restore
--into-production``, the cutover): it restores only into the empty database ``MI_PG_DSN``
reaches, behind the same guard.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, text

from mi.core.settings import Settings, get_settings
from mi.db.engine import make_engine
from mi.ops.backup import (
    DUMP_NAME,
    PRIVATE_FILE,
    STAMP_FORMAT,
    DumpError,
    OpsSettings,
    guarded_data_root,
    guarded_pg_root,
    latest_dump,
    verify_dump_dir,
)
from mi.ops.pgtools import (
    IDENTITY_SQL,
    NON_EMPTY_SQL,
    DatabaseIdentity,
    PgToolError,
    database_identity,
    database_is_empty,
    describe_dsn,
    libpq_connection,
    run_tool,
    table_stats,
    tool,
    tool_database_identity,
)
from mi.ops.safefs import check_leaf, contained_dir, relative_parts, write_file

DRILL_USER = "mi_drill"
DRILL_DB = "mi_drill"
# Required of every connection to a scratch cluster: libpq refuses a server that does not run
# SCRAM, and SCRAM makes the server prove it knows the drill's random password.
SCRATCH_AUTH = "scram-sha-256"
_REFUSED = "mi-restore-refused"  # marks the restore guard's errors in psql's output
_SYSTEM_IDENTIFIER = re.compile(r"^Database system identifier:\s*(\d+)\s*$", re.MULTILINE)


class RestoreRefused(RuntimeError):
    """The restore target is not safe to restore into; nothing was restored."""


class TargetChanged(RuntimeError):
    """A connection after the restore reached another database than the restored one."""


class ScratchCleanupError(PgToolError):
    """The scratch cluster could not be stopped (its directory was kept) or, once stopped,
    could not be deleted (what is left is named)."""


@dataclass(frozen=True)
class ScratchCluster:
    """A running scratch cluster: the DSN of its empty ``mi_drill`` database and the system
    identifier its control file holds."""

    dsn: str
    system_identifier: int


@dataclass
class DrillReport:
    ok: bool
    dump_dir: str
    dump_name: str
    target: str
    started_at: str
    finished_at: str = ""
    tables_checked: int = 0
    rows_checked: int = 0
    alembic_revision: str | None = None
    mismatches: list[str] = field(default_factory=list)
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_stats(
    conn: Connection, manifest: dict[str, Any], identity: DatabaseIdentity | None = None
) -> tuple[list[str], int]:
    """Mismatches between the database behind ``conn`` and ``manifest`` (empty = identical),
    plus the number of rows checked. Runs in one REPEATABLE READ transaction, which first
    checks that ``conn`` reached ``identity`` (when given; :class:`TargetChanged` if not)."""
    conn = conn.execution_options(isolation_level="REPEATABLE READ")
    with conn.begin():
        if identity is not None:
            reached = database_identity(conn)
            if reached != identity:
                raise TargetChanged(
                    f"the verification reached database {_identity_text(reached)}, not the "
                    f"restored database {_identity_text(identity)}"
                )
        actual = table_stats(conn)
        revision = None
        if conn.execute(text("SELECT to_regclass('public.alembic_version')")).scalar():
            revision = conn.execute(
                text(
                    "SELECT string_agg(version_num, ',' ORDER BY version_num) FROM alembic_version"
                )
            ).scalar()
    expected: dict[str, dict[str, Any]] = manifest["tables"]
    problems: list[str] = []
    for name in sorted(set(expected) - set(actual)):
        problems.append(f"{name}: missing after restore")
    for name in sorted(set(actual) - set(expected)):
        problems.append(f"{name}: not in the dump manifest")
    for name in sorted(set(expected) & set(actual)):
        want, got = expected[name], actual[name]
        if want.get("rows") != got.rows:
            problems.append(f"{name}: {got.rows} rows, manifest says {want.get('rows')}")
        elif want.get("checksum") != got.checksum:
            problems.append(f"{name}: checksum {got.checksum} != manifest {want.get('checksum')}")
    if revision != manifest.get("alembic_revision"):
        problems.append(
            f"alembic revision {revision!r} != manifest {manifest.get('alembic_revision')!r}"
        )
    return problems, sum(s.rows for s in actual.values())


def _identity_text(identity: DatabaseIdentity) -> str:
    """``system identifier:OID``, as ``IDENTITY_SQL`` prints it."""
    return f"{identity.system_identifier}:{identity.database_oid}"


def _guard_sql(identity: DatabaseIdentity) -> str:
    """A ``DO`` block that fails unless its connection reached ``identity`` and that database
    is empty: the checks made before the restore, repeated inside the restoring transaction."""
    expected = _identity_text(identity)  # digits, '-' and ':' only
    return (
        f"DO $mi$ DECLARE reached text := ({IDENTITY_SQL}); BEGIN "
        f"IF reached IS DISTINCT FROM '{expected}' THEN RAISE EXCEPTION "
        f"'{_REFUSED}: the restoring connection reached database % (system identifier:OID), "
        f"not the checked {expected}', reached; END IF; "
        f"IF ({NON_EMPTY_SQL}) <> 0 THEN RAISE EXCEPTION "
        f"'{_REFUSED}: the target database is no longer empty'; END IF; "
        "END $mi$"
    )


def _tool_errors(output: str) -> str:
    # The script's own BEGIN inside the guard's transaction only warns; that is expected.
    lines = [ln for ln in output.splitlines() if "already a transaction in progress" not in ln]
    return "\n".join(lines).strip() or "no error output"


def restore_dump(
    archive: Path,
    dsn: str,
    identity: DatabaseIdentity,
    pg_bin: Path | None = None,
    *,
    timeout: float = 6 * 3600,
) -> None:
    """Restore the custom-format ``archive`` into the database of ``dsn`` in one transaction,
    on a connection that first proves it reached ``identity`` and that the database is empty.

    ``pg_restore --file=-`` turns the archive into a script and never connects. ``psql`` runs
    on its one connection ``BEGIN``, the guard (:func:`_guard_sql`), then the script, read
    from a pipe. The script's own ``BEGIN`` (``--single-transaction``) is a no-op inside the
    open transaction (Postgres only warns), and its last statement, ``COMMIT``, commits the
    whole restore. When the guard fails, nothing of the script runs. When ``pg_restore`` stops
    early, its script never reaches the ``COMMIT`` and the transaction is rolled back when
    ``psql`` disconnects.

    Raises :class:`RestoreRefused` when the guard fails, :class:`PgToolError` when a tool fails
    or does not finish within ``timeout`` seconds."""
    conninfo, env = libpq_connection(dsn)
    commands = (
        (
            [tool("pg_restore", pg_bin), "--single-transaction", "--no-owner",
             "--no-privileges", "--file=-", str(archive)],
            _clean_env(),
        ),
        (
            [tool("psql", pg_bin), "-X", "-q", "--no-password", "-v", "ON_ERROR_STOP=1",
             f"--dbname={conninfo}", "-c", "BEGIN", "-c", _guard_sql(identity), "-f", "-"],
            env,
        ),
    )  # fmt: skip
    script_r, script_w = os.pipe()
    err_r, err_w = os.pipe()
    procs: list[subprocess.Popen[bytes]] = []
    try:
        for (argv, tool_env), stdin, stdout in zip(
            commands, (subprocess.DEVNULL, script_r), (script_w, subprocess.DEVNULL), strict=True
        ):
            procs.append(
                subprocess.Popen(argv, stdin=stdin, stdout=stdout, stderr=err_w, env=tool_env)
            )
    except BaseException as exc:
        _kill(procs)
        for proc in procs:
            proc.wait()
        os.close(err_r)
        if isinstance(exc, OSError):
            raise PgToolError(f"cannot start the restore: {exc}") from exc
        raise
    finally:
        for fd in (script_r, script_w, err_w):
            os.close(fd)
    timed_out = threading.Event()

    def stop_on_timeout() -> None:
        timed_out.set()
        _kill(procs)

    timer = threading.Timer(timeout, stop_on_timeout)
    timer.start()
    try:
        with os.fdopen(err_r, "rb") as err:  # until both tools have exited
            output = err.read().decode("utf-8", "replace")
    except BaseException:
        _kill(procs)
        raise
    finally:
        timer.cancel()
        restore_rc, psql_rc = (proc.wait() for proc in procs)
    if _REFUSED in output:
        reason = output.split(f"{_REFUSED}: ", 1)[1].splitlines()[0].strip()
        raise RestoreRefused(f"refusing to restore into {describe_dsn(dsn)}: {reason}")
    if timed_out.is_set():
        raise PgToolError(f"the restore did not finish within {timeout:.0f} s and was stopped")
    if restore_rc or psql_rc:
        raise PgToolError(
            f"pg_restore exited {restore_rc}, psql exited {psql_rc}: {_tool_errors(output)}"
        )


def _kill(procs: list[subprocess.Popen[bytes]]) -> None:
    for proc in procs:
        if proc.poll() is None:
            proc.kill()


def restore_and_verify(
    dump_dir: Path,
    target_dsn: str,
    *,
    pg_bin: Path | None = None,
    target_label: str | None = None,
    system_identifier: int | None = None,
) -> DrillReport:
    """Restore ``dump_dir`` into the empty database ``target_dsn`` and verify it.

    The target is identified (:class:`DatabaseIdentity`) the way the Postgres tools connect
    and the way Python does; the restore (:func:`restore_dump`) and the verification then
    check, inside their own connections, that they reached that same database. With
    ``system_identifier`` (the drill's scratch cluster) the target must belong to that
    cluster.

    Raises :class:`RestoreRefused` (nothing restored) when the target is in another cluster
    than ``system_identifier``, when Python and the tools reach different databases for
    ``target_dsn``, when the target is not empty, or when the restoring connection reaches
    another database or finds it no longer empty. Raises :class:`PgToolError` when the target
    cannot be identified. Returns a report with ``ok=False`` when the dump fails its checksum,
    the restore fails, the verification reaches another database, or the restored data
    differs from the manifest."""
    report = DrillReport(
        ok=False,
        dump_dir=str(dump_dir),
        dump_name=dump_dir.name,
        target=target_label or describe_dsn(target_dsn),
        started_at=datetime.now(UTC).isoformat(),
    )
    target = tool_database_identity(target_dsn, pg_bin)  # the way psql connects to restore
    engine = make_engine(target_dsn)
    try:
        with engine.connect() as conn:
            # The emptiness check and the verification run here: on what psql writes to.
            if database_identity(conn) != target:
                raise RestoreRefused(
                    f"{report.target} reaches a different database from Python than from "
                    "pg_restore (check the PG* environment variables); refusing to restore"
                )
            empty = database_is_empty(conn)
        if system_identifier is not None and target.system_identifier != system_identifier:
            raise RestoreRefused(
                f"{report.target} reached a database of cluster {target.system_identifier}, "
                f"not of the cluster {system_identifier} created for this restore; refusing "
                "to restore"
            )
        if not empty:
            raise RestoreRefused(f"target database {report.target} is not empty")
        try:
            manifest = verify_dump_dir(dump_dir)
            report.alembic_revision = manifest.get("alembic_revision")
            restore_dump(dump_dir / DUMP_NAME, target_dsn, target, pg_bin)
            with engine.connect() as conn:
                report.mismatches, report.rows_checked = compare_stats(conn, manifest, target)
            report.tables_checked = len(manifest["tables"])
            report.ok = not report.mismatches
        except (DumpError, PgToolError, TargetChanged) as exc:
            report.error = str(exc)
    finally:
        engine.dispose()
        report.finished_at = datetime.now(UTC).isoformat()
    return report


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not k.startswith("PG")}


def control_system_identifier(datadir: Path, pg_bin: Path | None = None) -> int:
    """The system identifier in the control file of ``datadir`` (``pg_controldata``), as
    ``pg_control_system()`` shows it: a signed bigint."""
    out = run_tool(
        [tool("pg_controldata", pg_bin), "-D", str(datadir)],
        {**_clean_env(), "LC_ALL": "C"},  # untranslated labels
        timeout=300,
    )
    match = _SYSTEM_IDENTIFIER.search(out)
    if not match:
        raise PgToolError(f"pg_controldata printed no system identifier for {datadir}")
    value = int(match[1])
    return value - (1 << 64) if value >= 1 << 63 else value


def _stop_scratch(datadir: Path, pg_bin: Path | None) -> str | None:
    """Stop the scratch server if one may be running; the error, or None once it is down."""
    if not (datadir / "postmaster.pid").exists():
        return None  # never started (or already stopped): nothing holds the files
    try:
        run_tool(
            [tool("pg_ctl", pg_bin), "-D", str(datadir), "-w", "-t", "300", "-m", "immediate",
             "stop"],
            _clean_env(),
            timeout=600,
        )  # fmt: skip
    except PgToolError as exc:
        return str(exc)
    return None


def _delete_scratch(workdir: Path) -> str | None:
    """Delete a stopped scratch cluster's directory, as much of it as possible; the first
    error (and how many there were), or None once it is gone."""
    errors: list[str] = []
    shutil.rmtree(workdir, onexc=lambda _func, path, exc: errors.append(f"{path}: {exc}"))
    if not errors and os.path.lexists(workdir):
        errors.append(f"{workdir} still exists")
    if not errors:
        return None
    more = f" (and {len(errors) - 1} more)" if len(errors) > 1 else ""
    return errors[0] + more


def _cleanup_scratch(workdir: Path, datadir: Path, pg_bin: Path | None) -> str | None:
    """Stop the scratch server, then delete its directory; what went wrong, or None."""
    error = _stop_scratch(datadir, pg_bin)
    if error is not None:
        return f"scratch cluster {workdir} could not be stopped and was kept: {error}"
    error = _delete_scratch(workdir)
    if error is not None:
        return (
            f"scratch cluster {workdir} was stopped but could not be deleted (restored data "
            f"may be left on the volume; delete it by hand): {error}"
        )
    return None


@contextmanager
def scratch_cluster(base: Path, pg_bin: Path | None = None) -> Iterator[ScratchCluster]:
    """A throw-away cluster in a new directory under ``base``; yields its empty ``mi_drill``
    database (:class:`ScratchCluster`). On exit the cluster is stopped, then its directory
    deleted.

    Its DSN requires SCRAM (``require_auth``) with the random password set at ``initdb``, and
    the database is only created once the server on the cluster's port proves to be this
    cluster (the system identifier of its control file).

    The directory is deleted only after the server is confirmed down. If the stop fails the
    files stay where they are; if the deletion fails, what could not be deleted stays. After a
    clean run either raises :class:`ScratchCleanupError`; after a failure the original
    exception propagates with the cleanup failure noted on it. SIGTERM unwinds the same
    cleanup path and exits 143; further SIGTERMs cannot interrupt cleanup. The caller's
    signal handler is restored on every exit. Must be entered on the main thread."""
    if threading.current_thread() is not threading.main_thread():
        raise RestoreRefused("scratch clusters require the main thread for SIGTERM cleanup")

    def terminate(signum: int, _frame: Any) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        with _scratch_cluster(base, pg_bin) as scratch:
            yield scratch
    finally:
        signal.signal(signal.SIGTERM, previous)


@contextmanager
def _scratch_cluster(base: Path, pg_bin: Path | None) -> Iterator[ScratchCluster]:
    """Scratch lifetime, entered only while the SIGTERM cleanup handler is installed."""
    base.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="restore-drill-", dir=base))
    datadir = workdir / "pgdata"
    password = secrets.token_hex(24)
    pwfile = workdir / "pwfile"
    failure: BaseException | None = None
    try:
        fd = os.open(pwfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(password + "\n")
        run_tool(
            [
                tool("initdb", pg_bin),
                "-D",
                str(datadir),
                "-U",
                DRILL_USER,
                f"--pwfile={pwfile}",
                "--auth=scram-sha-256",
                "--encoding=UTF8",
                "--locale-provider=builtin",
                "--builtin-locale=C.UTF-8",
                "--locale=C",
                "--no-sync",
            ],
            _clean_env(),
            timeout=600,
        )
        pwfile.unlink()
        system_identifier = control_system_identifier(datadir, pg_bin)
        port = _free_port()
        with (datadir / "postgresql.conf").open("a", encoding="utf-8") as conf:
            conf.write(
                "\n# restore drill scratch cluster\n"
                "listen_addresses = '127.0.0.1'\n"
                f"port = {port}\n"
                "unix_socket_directories = ''\n"
                "fsync = off\nsynchronous_commit = off\nfull_page_writes = off\n"
                "max_wal_size = '4GB'\n"
            )
        pg_ctl = tool("pg_ctl", pg_bin)
        run_tool(
            [
                pg_ctl,
                "-D",
                str(datadir),
                "-w",
                "-t",
                "300",
                "-l",
                str(workdir / "server.log"),
                "start",
            ],
            _clean_env(),
            timeout=600,
        )
        server = f"postgresql+psycopg://{DRILL_USER}:{password}@127.0.0.1:{port}"
        query = f"?require_auth={SCRATCH_AUTH}"
        engine = make_engine(f"{server}/postgres{query}", isolation_level="AUTOCOMMIT")
        try:
            with engine.connect() as conn:
                reached = int(
                    conn.execute(
                        text("SELECT system_identifier FROM pg_control_system()")
                    ).scalar_one()
                )
                if reached != system_identifier:
                    raise RestoreRefused(
                        f"127.0.0.1:{port} is not the scratch cluster in {datadir} (system "
                        f"identifier {reached}, its control file says {system_identifier})"
                    )
                conn.execute(text(f'CREATE DATABASE "{DRILL_DB}"'))
        finally:
            engine.dispose()
        yield ScratchCluster(f"{server}/{DRILL_DB}{query}", system_identifier)
    except BaseException as exc:
        failure = exc
        raise
    finally:
        # Once cleanup starts it must finish, even if launchd sends SIGTERM again.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        error = _cleanup_scratch(workdir, datadir, pg_bin)
        if error is not None:
            if failure is None:
                raise ScratchCleanupError(error)
            # The drill's own failure wins; a failed cleanup is recorded on it.
            failure.add_note(error)
            if isinstance(failure, SystemExit):
                # Python does not display exception notes for SystemExit (SIGTERM).
                print(f"warning: {error}", file=sys.stderr)


def run_drill(
    *,
    settings: Settings | None = None,
    ops: OpsSettings | None = None,
    dump_dir: Path | None = None,
    source: str = "archive",
    report_path: Path | None = None,
) -> tuple[DrillReport, Path]:
    """Run the restore drill in a new scratch cluster; returns the report and the path it was
    written to. The drill has no target: it restores only into the cluster it creates
    (:func:`scratch_cluster`). Restoring into MI_PG_DSN is ``mi ops restore
    --into-production``."""
    settings = settings or get_settings()
    ops = ops or OpsSettings()
    data_root = guarded_data_root(settings)
    # The report's directory is checked before the drill runs, its file again when written.
    if report_path is None:
        report_dir = contained_dir(data_root, "backups", "drills")
    else:
        report_dir = contained_dir(
            data_root, *relative_parts(settings.data_root, report_path.parent)
        )
        check_leaf(report_dir / report_path.name)
    if dump_dir is None:
        if source == "archive":
            parent = contained_dir(data_root, "backups", "pg")
        elif source == "fast":
            parent = guarded_pg_root(settings, ops) / "backups" / "pg"
        else:
            raise ValueError(f"unknown dump source {source!r}")
        dump_dir = latest_dump(parent)
    pg_root = guarded_pg_root(settings, ops)
    scratch_base = ops.scratch_dir or pg_root / "scratch"
    if not settings.allow_any_data_root and not scratch_base.resolve().is_relative_to(pg_root):
        raise RestoreRefused(f"MI_SCRATCH_DIR {scratch_base} is outside MI_PG_ROOT {pg_root}")
    report: DrillReport | None = None
    try:
        with scratch_cluster(scratch_base, ops.pg_bin) as scratch:
            report = restore_and_verify(
                dump_dir,
                scratch.dsn,
                pg_bin=ops.pg_bin,
                target_label="scratch cluster",
                system_identifier=scratch.system_identifier,
            )
    except ScratchCleanupError as exc:
        if report is None:
            raise
        # The restore ran, but a server or restored data is left behind: the drill fails, and
        # its report says why and where.
        report.ok = False
        report.error = "; ".join(filter(None, (report.error, str(exc))))
    assert report is not None
    name = report_path.name if report_path else f"{datetime.now(UTC).strftime(STAMP_FORMAT)}.json"
    report_path = report_dir / name
    write_file(report_path, (json.dumps(report.as_dict(), indent=2) + "\n").encode(), PRIVATE_FILE)
    return report, report_path
