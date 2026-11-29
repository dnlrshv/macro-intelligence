"""Nightly backup and restore drill against the CI Postgres (MI_TEST_PG_DSN).

Each test works on its own throw-away databases; dumps, exports and reports go to temp dirs
with MI_ALLOW_ANY_DATA_ROOT semantics (``allow_any_data_root=True``).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, text

from mi.core.settings import Settings
from mi.db import migrate
from mi.db.engine import make_engine
from mi.ops import backup as backup_mod
from mi.ops import drill as drill_mod
from mi.ops.backup import (
    DUMP_NAME,
    MANIFEST,
    DumpError,
    OpsSettings,
    dump_database,
    nightly_backup,
    verify_dump_dir,
)
from mi.ops.drill import (
    RestoreRefused,
    ScratchCleanupError,
    compare_stats,
    restore_and_verify,
    run_drill,
    scratch_cluster,
)
from mi.ops.pgtools import PgToolError, database_is_empty, table_stats, tool
from tests.db.test_export import seed
from tests.ops.conftest import assert_private_tree, counts

pytestmark = pytest.mark.db


def settings_for(
    tmp_path: Path, dsn: str | None = None, pg_bin: Path | None = None
) -> tuple[Settings, OpsSettings]:
    settings = Settings(data_root=tmp_path / "archive", allow_any_data_root=True, pg_dsn=dsn)
    ops = OpsSettings(pg_root=tmp_path / "fast", scratch_dir=tmp_path / "scratch", pg_bin=pg_bin)
    return settings, ops


@pytest.fixture
def scratch_counts(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, int]]:
    """Row counts of every scratch database a drill restored, read before it is deleted."""
    seen: list[dict[str, int]] = []
    real = drill_mod.restore_and_verify

    def restore_and_count(dump_dir: Path, dsn: str, **kw: Any) -> drill_mod.DrillReport:
        report = real(dump_dir, dsn, **kw)
        engine = make_engine(dsn)
        try:
            seen.append(counts(engine))
        finally:
            engine.dispose()
        return report

    monkeypatch.setattr(drill_mod, "restore_and_verify", restore_and_count)
    return seen


def test_dump_manifest_describes_the_dump(source: tuple[str, Engine], tmp_path: Path) -> None:
    _, engine = source
    dump_dir = dump_database(engine, tmp_path / "dumps", stamp="20261201T031500Z")
    assert dump_dir == tmp_path / "dumps" / "20261201T031500Z"
    assert sorted(p.name for p in dump_dir.iterdir()) == [MANIFEST, DUMP_NAME]
    assert [p.name for p in (tmp_path / "dumps").iterdir()] == [dump_dir.name]  # no staging
    manifest = json.loads((dump_dir / MANIFEST).read_text())
    data = (dump_dir / DUMP_NAME).read_bytes()
    assert data[:5] == b"PGDMP"  # custom format
    assert manifest["dump"] == {
        "name": DUMP_NAME,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
    }
    assert manifest["alembic_revision"] == migrate.heads()[0]
    actual = counts(engine)
    assert {k: v["rows"] for k, v in manifest["tables"].items()} == actual
    assert actual["public.documents"] >= 2 and actual["public.events"] >= 2
    with engine.connect() as conn, conn.begin():
        stats = table_stats(conn)
    assert {k: v.checksum for k, v in stats.items()} == {
        k: v["checksum"] for k, v in manifest["tables"].items()
    }
    assert verify_dump_dir(dump_dir) == manifest
    with pytest.raises(DumpError, match="already exists"):
        dump_database(engine, tmp_path / "dumps", stamp="20261201T031500Z")


def test_dump_and_manifest_share_one_snapshot(
    source: tuple[str, Engine], tmp_path: Path, new_database: Callable[[], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    """Rows committed while pg_dump runs are in neither the dump nor the manifest."""
    _, engine = source
    real_run_tool = backup_mod.run_tool
    calls: list[list[str]] = []

    def run_tool_with_concurrent_writes(args, env, **kw):  # type: ignore[no-untyped-def]
        calls.append(list(args))
        seed(engine)  # commits in another transaction after the snapshot was exported
        return real_run_tool(args, env, **kw)

    monkeypatch.setattr(backup_mod, "run_tool", run_tool_with_concurrent_writes)
    before = counts(engine)
    dump_dir = dump_database(engine, tmp_path, stamp="20261201T031500Z")
    assert any(a.startswith("--snapshot=") for a in calls[0])
    manifest = json.loads((dump_dir / MANIFEST).read_text())
    assert {k: v["rows"] for k, v in manifest["tables"].items()} == before
    assert counts(engine)["public.documents"] > before["public.documents"]
    report = restore_and_verify(dump_dir, new_database())
    assert report.ok, report


@pytest.mark.serial
def test_restore_drill_passes_and_restores_everything(
    source: tuple[str, Engine], tmp_path: Path, pg_bin: Path,
    scratch_counts: list[dict[str, int]],
) -> None:  # fmt: skip
    src_dsn, engine = source
    settings, ops = settings_for(tmp_path, dsn=src_dsn, pg_bin=pg_bin)
    dump_dir = dump_database(engine, tmp_path / "archive" / "backups" / "pg")
    report, report_path = run_drill(settings=settings, ops=ops)
    assert report.ok, report
    assert report.dump_dir == str(dump_dir)  # the latest dump was picked
    assert report.mismatches == [] and report.error is None
    assert report.tables_checked == len(counts(engine)) >= 24
    assert report.rows_checked == sum(counts(engine).values())
    assert report.alembic_revision == migrate.heads()[0]
    assert report_path.parent == (tmp_path / "archive" / "backups" / "drills").resolve()
    assert json.loads(report_path.read_text())["ok"] is True
    assert scratch_counts == [counts(engine)]  # the scratch database held the whole dump
    assert list((tmp_path / "scratch").iterdir()) == []  # and is gone


def test_drill_fails_on_a_corrupted_dump_without_restoring(
    source: tuple[str, Engine], tmp_path: Path, new_database: Callable[[], str]
) -> None:
    _, engine = source
    dump_dir = dump_database(engine, tmp_path)
    dump = dump_dir / DUMP_NAME
    data = bytearray(dump.read_bytes())
    data[len(data) // 2] ^= 0xFF
    dump.write_bytes(bytes(data))
    target = new_database()
    report = restore_and_verify(dump_dir, target)
    assert not report.ok and "sha256" in (report.error or "")
    target_engine = make_engine(target)
    try:
        with target_engine.connect() as conn:
            assert database_is_empty(conn)
    finally:
        target_engine.dispose()


def test_drill_detects_manifest_disagreements(
    source: tuple[str, Engine], tmp_path: Path, new_database: Callable[[], str]
) -> None:
    _, engine = source
    dump_dir = dump_database(engine, tmp_path)
    manifest = json.loads((dump_dir / MANIFEST).read_text())
    manifest["tables"]["public.documents"]["rows"] += 1
    manifest["tables"]["public.sources"]["checksum"] = "12345"
    del manifest["tables"]["public.jobs"]
    manifest["tables"]["public.ghost"] = {"rows": 0, "checksum": "0"}
    (dump_dir / MANIFEST).write_text(json.dumps(manifest))
    report = restore_and_verify(dump_dir, new_database())
    assert not report.ok
    joined = "\n".join(report.mismatches)
    assert "public.documents:" in joined and "rows, manifest says" in joined
    assert "public.sources: checksum" in joined
    assert "public.jobs: not in the dump manifest" in joined
    assert "public.ghost: missing after restore" in joined


def test_a_restore_that_stops_half_way_commits_nothing(
    source: tuple[str, Engine], tmp_path: Path, new_database: Callable[[], str]
) -> None:
    """pg_restore fails part-way through the archive (its last data block cut short, the
    manifest rewritten to match): psql has already run the schema and most of the data, but
    the script never reaches its COMMIT, so nothing of it stays in the target."""
    _, engine = source
    dump_dir = dump_database(engine, tmp_path)
    dump = dump_dir / DUMP_NAME
    dump.write_bytes(dump.read_bytes()[:-8])
    script = subprocess.run(
        [tool("pg_restore"), "--single-transaction", "--file=-", str(dump)], capture_output=True
    )
    assert script.returncode == 1 and b"CREATE TABLE" in script.stdout  # a partial script ...
    assert b"COPY " in script.stdout and b"COMMIT;" not in script.stdout  # ... with no COMMIT
    manifest = json.loads((dump_dir / MANIFEST).read_text())
    manifest["dump"].update(
        sha256=hashlib.sha256(dump.read_bytes()).hexdigest(), bytes=dump.stat().st_size
    )
    (dump_dir / MANIFEST).write_text(json.dumps(manifest))
    target = new_database()
    report = restore_and_verify(dump_dir, target)
    assert not report.ok and "pg_restore exited 1" in (report.error or ""), report
    assert _is_empty(target)


def test_restore_refuses_a_target_filled_after_the_check(
    source: tuple[str, Engine], tmp_path: Path, new_database: Callable[[], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    """Someone writes into the target after it was found empty: the restoring connection
    checks again, in its own transaction, and restores nothing."""
    _, engine = source
    dump_dir = dump_database(engine, tmp_path)
    target = new_database()
    real_verify = drill_mod.verify_dump_dir

    def filled_after_the_check(dump: Path) -> dict[str, Any]:
        intruder = make_engine(target)
        try:
            with intruder.begin() as conn:
                conn.execute(text("CREATE TABLE intruder (x int)"))
        finally:
            intruder.dispose()
        return real_verify(dump)

    monkeypatch.setattr(drill_mod, "verify_dump_dir", filled_after_the_check)
    with pytest.raises(RestoreRefused, match="no longer empty"):
        restore_and_verify(dump_dir, target)
    restored = make_engine(target)
    try:
        assert counts(restored) == {"public.intruder": 0}  # nothing of the dump
    finally:
        restored.dispose()


def test_checksum_catches_a_changed_value_with_equal_row_count(
    source: tuple[str, Engine], tmp_path: Path, new_database: Callable[[], str]
) -> None:
    _, engine = source
    dump_dir = dump_database(engine, tmp_path)
    target = new_database()
    assert restore_and_verify(dump_dir, target).ok
    restored = make_engine(target)
    try:
        with restored.begin() as conn:
            conn.execute(text("UPDATE sources SET name = name || '!' WHERE ctid = "
                              "(SELECT min(ctid) FROM sources)"))  # fmt: skip
        with restored.connect() as conn:
            problems, _ = compare_stats(conn, verify_dump_dir(dump_dir))
    finally:
        restored.dispose()
    assert len(problems) == 1 and problems[0].startswith("public.sources: checksum")


@pytest.mark.serial
def test_restore_refuses_non_empty_targets_and_the_drill_takes_none(
    source: tuple[str, Engine], tmp_path: Path, new_database: Callable[[], str], pg_bin: Path,
    scratch_counts: list[dict[str, int]],
) -> None:  # fmt: skip
    src_dsn, engine = source
    dump_dir = dump_database(engine, tmp_path)
    before = counts(engine)
    with pytest.raises(RestoreRefused, match="not empty"):
        restore_and_verify(dump_dir, src_dsn)
    assert counts(engine) == before
    target = new_database()
    settings, ops = settings_for(tmp_path, dsn=target, pg_bin=pg_bin)
    with pytest.raises(TypeError, match="target_dsn"):  # the drill has no target at all
        run_drill(settings=settings, ops=ops, dump_dir=dump_dir, target_dsn=target)  # type: ignore[call-arg]
    # MI_PG_DSN is never where the drill restores: it uses its own scratch cluster.
    report, _ = run_drill(settings=settings, ops=ops, dump_dir=dump_dir)
    assert report.ok, report
    assert report.target == "scratch cluster"
    assert scratch_counts == [before]
    assert _is_empty(target)


@pytest.mark.serial
def test_restore_drill_in_a_scratch_cluster(
    source: tuple[str, Engine], tmp_path: Path, pg_bin: Path
) -> None:
    _, engine = source
    settings, ops = settings_for(tmp_path, pg_bin=pg_bin)
    dump_database(engine, tmp_path / "archive" / "backups" / "pg")
    report, _ = run_drill(settings=settings, ops=ops)
    assert report.ok, report
    assert report.target == "scratch cluster"
    assert report.rows_checked == sum(counts(engine).values())
    assert list((tmp_path / "scratch").iterdir()) == []  # cluster stopped and deleted


@pytest.mark.serial
def test_nightly_backup_writes_both_copies_and_the_export(
    source: tuple[str, Engine], tmp_path: Path, pg_bin: Path
) -> None:
    _, engine = source
    settings, ops = settings_for(tmp_path, pg_bin=pg_bin)
    result = nightly_backup(engine, settings=settings, ops=ops)
    archive, fast = (tmp_path / "archive").resolve(), (tmp_path / "fast").resolve()
    assert result.dump_dir.parent == archive / "backups" / "pg"
    assert result.second_copy == fast / "backups" / "pg" / result.dump_dir.name
    for name in (DUMP_NAME, MANIFEST):
        assert (result.dump_dir / name).read_bytes() == (result.second_copy / name).read_bytes()
    assert result.export_dir.parent == archive / "exports"
    assert (result.export_dir / "documents.parquet").is_file()
    for name in ("manifest.json", "blob_manifest.jsonl"):
        assert (result.export_copy / name).read_bytes() == (result.export_dir / name).read_bytes()
    assert result.export_copy.parent == fast / "backups" / "exports"
    # The second copy is restorable on its own.
    report, _ = run_drill(settings=settings, ops=ops, source="fast")
    assert report.ok and report.dump_dir == str(result.second_copy)


def _is_empty(dsn: str, *statements: str) -> bool:
    engine = make_engine(dsn)
    try:
        with engine.begin() as conn:
            for stmt in statements:
                conn.execute(text(stmt))
        with engine.connect() as conn:
            return database_is_empty(conn)
    finally:
        engine.dispose()


def test_empty_check_allows_only_a_bare_vector_extension_in_public(
    new_database: Callable[[], str],
) -> None:
    assert _is_empty(new_database())
    assert _is_empty(new_database(), "CREATE EXTENSION vector")  # what pg-init-cluster leaves
    # Anything beyond the bare extension still counts.
    assert not _is_empty(new_database(), "CREATE EXTENSION vector", "CREATE TABLE t (v vector(3))")
    assert not _is_empty(
        new_database(),
        "CREATE EXTENSION vector",
        "CREATE FUNCTION f() RETURNS vector LANGUAGE sql AS $$ SELECT '[1]'::vector $$",
    )
    assert not _is_empty(new_database(), "CREATE SCHEMA ext", "CREATE EXTENSION vector SCHEMA ext")
    assert not _is_empty(new_database(), "CREATE EXTENSION pg_trgm")
    assert not _is_empty(new_database(), "CREATE EXTENSION vector", "CREATE EXTENSION pg_trgm")
    assert not _is_empty(new_database(), "CREATE TYPE mood AS ENUM ('a')")


def test_restore_into_a_database_with_pgvector_preinstalled(
    source: tuple[str, Engine], tmp_path: Path, new_database: Callable[[], str]
) -> None:
    _, engine = source
    dump_dir = dump_database(engine, tmp_path)
    target = new_database()
    pre = make_engine(target)
    try:
        with pre.begin() as conn:
            conn.execute(text("CREATE EXTENSION vector"))
    finally:
        pre.dispose()
    report = restore_and_verify(dump_dir, target)
    assert report.ok, report
    restored = make_engine(target)
    try:
        assert counts(restored) == counts(engine)
    finally:
        restored.dispose()


def test_nightly_backup_files_are_private_under_umask_022(
    source: tuple[str, Engine], tmp_path: Path, umask_022: None
) -> None:
    _, engine = source
    settings, ops = settings_for(tmp_path)
    result = nightly_backup(engine, settings=settings, ops=ops)
    for path in (result.dump_dir, result.second_copy, result.export_dir, result.export_copy):
        assert_private_tree(path)
    assert_private_tree(dump_database(engine, tmp_path / "dumps"))


@pytest.mark.serial
def test_real_scratch_cluster_kept_when_its_stop_fails(
    tmp_path: Path, pg_bin: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_run_tool = drill_mod.run_tool

    def stop_fails(args, env, **kw):  # type: ignore[no-untyped-def]
        if args[-1] == "stop":
            raise PgToolError("pg_ctl exited 1: injected stop failure")
        return real_run_tool(args, env, **kw)

    monkeypatch.setattr(drill_mod, "run_tool", stop_fails)
    base = tmp_path / "scratch"
    postmasters: list[int] = []
    try:
        with pytest.raises(ScratchCleanupError, match="was kept"), scratch_cluster(base, pg_bin):
            (pid_file,) = base.glob("*/pgdata/postmaster.pid")
            postmasters.append(int(pid_file.read_text().split()[0]))
        (workdir,) = base.iterdir()
        status = subprocess.run([str(pg_bin / "pg_ctl"), "-D", str(workdir / "pgdata"), "status"],
                                capture_output=True, text=True)  # fmt: skip
        assert status.returncode == 0, status.stdout  # still running: its files must stay
    finally:
        for datadir in base.glob("*/pgdata"):
            subprocess.run([str(pg_bin / "pg_ctl"), "-D", str(datadir), "-w", "-m", "immediate",
                            "stop"], capture_output=True)  # fmt: skip
        for pid in postmasters:  # a regression may have deleted the directory under it
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGQUIT)  # immediate shutdown


@pytest.mark.serial
@pytest.mark.parametrize("stage", ["start", "restore"])
def test_sigterm_stops_real_scratch_postgres_through_cli(
    tmp_path: Path, pg_bin: Path, stage: str
) -> None:
    """Cancel just after pg_ctl starts and during restoration: the real postmaster must
    exit and its PGDATA must disappear."""
    script = """
import os, signal, sys
from pathlib import Path
from mi.ops import drill
from mi.ops.cli import ops_app
base = Path(os.environ['MI_PG_ROOT']) / 'scratch'
stage = sys.argv[1]
real_run = drill.run_tool
def pause():
    print(next(base.glob('*/pgdata')), flush=True)
    signal.pause()
def run_tool(args, env, **kw):
    result = real_run(args, env, **kw)
    if args[-1] == 'start' and stage == 'start':
        pause()
    return result
drill.run_tool = run_tool
drill.restore_and_verify = lambda *a, **kw: pause()
ops_app(['restore-drill', '--dump', str(base.parent / 'dump')])
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MI_", "PG"))}
    env.update(
        MI_DATA_ROOT=str(tmp_path / "archive"),
        MI_PG_ROOT=str(tmp_path / "fast"),
        MI_PG_BIN=str(pg_bin),
        MI_ALLOW_ANY_DATA_ROOT="1",
    )
    proc = subprocess.Popen([sys.executable, "-c", script, stage], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)  # fmt: skip
    datadir: Path | None = None
    pid: int | None = None
    try:
        assert proc.stdout is not None
        ready = proc.stdout.readline().strip()
        assert ready, proc.communicate(timeout=900)
        datadir = Path(ready)
        pid = int((datadir / "postmaster.pid").read_text().splitlines()[0])
        status = subprocess.run([str(pg_bin / "pg_ctl"), "-D", str(datadir), "status"],
                                capture_output=True)  # fmt: skip
        assert status.returncode == 0
        proc.terminate()
        out, err = proc.communicate(timeout=900)
        assert proc.returncode == 143, out + err
        assert not datadir.parent.exists()
        status = subprocess.run([str(pg_bin / "pg_ctl"), "-D", str(datadir), "status"],
                                capture_output=True)  # fmt: skip
        assert status.returncode != 0
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)  # stopped, not merely unlinked while running
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate()
        if datadir is not None:
            subprocess.run([str(pg_bin / "pg_ctl"), "-D", str(datadir), "-w", "-m",
                            "immediate", "stop"], capture_output=True)  # fmt: skip
        if pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGQUIT)


# --- the export is private while it is written, and after it fails ------------------------


def staging_modes(exports: Path) -> dict[str, int]:
    """Modes of ``exports/`` and of every staging directory and file in it."""
    found = {"exports": exports.stat().st_mode & 0o777}
    for path in exports.glob(".*.partial-*"):
        found[path.name] = path.stat().st_mode & 0o777
        for child in path.rglob("*"):
            found[f"{path.name}/{child.name}"] = child.stat().st_mode & 0o777
    return found


def assert_private_modes(found: dict[str, int]) -> None:
    for name, m in found.items():
        want = 0o600 if "/" in name else 0o700
        assert m == want, f"{name}: {oct(m)}"


def test_export_is_private_while_it_is_being_written(
    source: tuple[str, Engine], tmp_path: Path, umask_022: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.db.export as export_mod

    src_dsn, engine = source
    settings, ops = settings_for(tmp_path, dsn=src_dsn)
    exports = tmp_path / "archive" / "exports"
    probes: list[dict[str, int]] = []
    real = export_mod._export_table

    def probing_export_table(conn, table, staging, batch_size):  # type: ignore[no-untyped-def]
        result = real(conn, table, staging, batch_size)
        probes.append(staging_modes(exports))  # the table's .parquet + .jsonl now exist
        return result

    monkeypatch.setattr(export_mod, "_export_table", probing_export_table)
    nightly_backup(engine, settings=settings, ops=ops)
    assert len(probes) >= 24
    assert any(any(n.endswith(".jsonl") for n in p) for p in probes)
    for found in probes:
        assert_private_modes(found)
    assert_private_modes(staging_modes(exports))


@pytest.mark.parametrize("cleanup", ["runs", "killed"])
def test_a_failed_export_leaves_nothing_readable(
    source: tuple[str, Engine], tmp_path: Path, umask_022: None,
    monkeypatch: pytest.MonkeyPatch, cleanup: str,
) -> None:  # fmt: skip
    """The export dies after its first table; ``killed`` also skips the staging cleanup, as
    when the process is killed, so the half-written staging directory stays behind."""
    import types

    import mi.db.export as export_mod

    src_dsn, engine = source
    settings, ops = settings_for(tmp_path, dsn=src_dsn)
    exports = tmp_path / "archive" / "exports"
    real = export_mod._export_table
    calls: list[str] = []

    def failing_export_table(conn, table, staging, batch_size):  # type: ignore[no-untyped-def]
        result = real(conn, table, staging, batch_size)
        calls.append(table.name)
        if len(calls) == 2:
            raise RuntimeError("disk full")
        return result

    monkeypatch.setattr(export_mod, "_export_table", failing_export_table)
    if cleanup == "killed":
        monkeypatch.setattr(
            export_mod, "shutil", types.SimpleNamespace(rmtree=lambda *a, **k: None)
        )
    with pytest.raises(RuntimeError, match="disk full"):
        nightly_backup(engine, settings=settings, ops=ops)
    found = staging_modes(exports)
    if cleanup == "killed":
        assert any(n.endswith(".jsonl") for n in found), found  # leftovers really exist
    assert_private_modes(found)
    assert not any(p.name[0] != "." for p in exports.iterdir())  # no dated export installed
