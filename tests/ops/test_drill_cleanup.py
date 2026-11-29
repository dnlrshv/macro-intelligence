"""Scratch-cluster cleanup in the restore drill, with the Postgres tools stubbed out.

The scratch directory may only be deleted once its server is confirmed stopped; a failed stop
keeps the files and is reported, never swallowed. So is a failed deletion of the stopped
cluster: it leaves restored data on the Postgres volume, and the drill fails."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.engine import make_url
from typer.testing import CliRunner

from mi.core.settings import Settings
from mi.ops import drill
from mi.ops.backup import OpsSettings
from mi.ops.cli import ops_app
from mi.ops.drill import (
    DrillReport,
    RestoreRefused,
    ScratchCleanupError,
    run_drill,
    scratch_cluster,
)
from mi.ops.pgtools import PgToolError
from tests.ops.test_backup_files import fake_dump

SYSTEM_IDENTIFIER = 12_000_000_000_000_000_001  # the stub cluster's: unsigned, above 2**63


class FakeTools:
    """initdb / pg_controldata / pg_ctl stand-ins: start writes postmaster.pid, a successful
    stop removes it."""

    def __init__(self, *, fail: Sequence[str] = ()) -> None:
        self.fail = set(fail)
        self.calls: list[str] = []

    def __call__(self, args: Sequence[str], env: Any, **kw: Any) -> str:
        datadir = Path(args[args.index("-D") + 1])
        name = Path(args[0]).name
        action = name if name in ("initdb", "pg_controldata") else args[-1]
        self.calls.append(action)
        if action in self.fail:
            raise PgToolError(f"{action} failed (injected)")
        if action == "initdb":
            datadir.mkdir()
            (datadir / "postgresql.conf").write_text("")
        elif action == "pg_controldata":
            return f"Database system identifier:           {SYSTEM_IDENTIFIER}\n"
        elif action == "start":
            (datadir / "postmaster.pid").write_text("1\n")
        elif action == "stop":
            (datadir / "postmaster.pid").unlink()
        return ""


class FakeEngine:
    """The scratch server as seen from Python: its system identifier, as a signed bigint."""

    @contextmanager
    def connect(self) -> Iterator[Any]:
        class Result:
            def scalar_one(self) -> int:
                return SYSTEM_IDENTIFIER - (1 << 64)

        class Conn:
            def execute(self, *a: Any) -> Result:
                return Result()

        yield Conn()

    def dispose(self) -> None:
        pass


@pytest.fixture
def undeletable() -> Iterator[Callable[[Path], Path]]:
    """``lock(workdir)``: restored rows under the scratch cluster that cannot be deleted (their
    directory is read-only), like files the drill's user may not remove. Unlocked afterwards."""
    locked: list[Path] = []

    def lock(workdir: Path) -> Path:
        base = workdir / "pgdata" / "base" / "16384"
        base.mkdir(parents=True)
        (base / "2619").write_text("restored rows")
        base.chmod(0o500)
        locked.append(base)
        return base / "2619"

    yield lock
    for path in locked:
        path.chmod(0o700)


def only_workdir(base: Path) -> Path:
    (workdir,) = base.iterdir()
    return workdir


@pytest.fixture
def tools(monkeypatch: pytest.MonkeyPatch) -> FakeTools:
    fake = FakeTools()
    monkeypatch.setattr(drill, "run_tool", fake)
    monkeypatch.setattr(drill, "tool", lambda name, pg_bin=None: f"/fake/{name}")
    monkeypatch.setattr(drill, "make_engine", lambda *a, **kw: FakeEngine())
    return fake


def test_clean_run_stops_then_deletes(tools: FakeTools, tmp_path: Path) -> None:
    with scratch_cluster(tmp_path) as scratch:
        url = make_url(scratch.dsn)
        assert url.database == "mi_drill"
        assert url.query == {"require_auth": "scram-sha-256"}  # SCRAM or no connection
        assert scratch.system_identifier == SYSTEM_IDENTIFIER - (1 << 64)
    assert tools.calls == ["initdb", "pg_controldata", "start", "stop"]
    assert list(tmp_path.iterdir()) == []


def test_a_server_that_is_not_the_scratch_cluster_is_refused(
    tools: FakeTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Something else answers on the scratch port: its system identifier is not the one in
    the new cluster's control file, so not even the drill database is created there."""
    executed: list[str] = []

    class Impostor(FakeEngine):
        @contextmanager
        def connect(self) -> Iterator[Any]:
            class Result:
                def scalar_one(self) -> int:
                    return 42

            class Conn:
                def execute(self, statement: Any) -> Result:
                    executed.append(str(statement))
                    return Result()

            yield Conn()

    monkeypatch.setattr(drill, "make_engine", lambda *a, **kw: Impostor())
    with (
        pytest.raises(RestoreRefused, match="is not the scratch cluster"),
        scratch_cluster(tmp_path),
    ):
        pass  # pragma: no cover
    assert not any("CREATE DATABASE" in sql for sql in executed)
    assert tools.calls == ["initdb", "pg_controldata", "start", "stop"]
    assert list(tmp_path.iterdir()) == []


def test_failed_stop_after_a_clean_run_keeps_the_files_and_raises(
    tools: FakeTools, tmp_path: Path
) -> None:
    tools.fail = {"stop"}
    kept = "could not be stopped and was kept"
    with pytest.raises(ScratchCleanupError, match=kept), scratch_cluster(tmp_path):
        pass
    (workdir,) = tmp_path.iterdir()
    assert (workdir / "pgdata" / "postmaster.pid").exists()  # files kept with the server


def test_failed_stop_after_a_failed_run_keeps_the_files_and_the_original_error(
    tools: FakeTools, tmp_path: Path
) -> None:
    tools.fail = {"stop"}
    with pytest.raises(ValueError, match="restore blew up") as info, scratch_cluster(tmp_path):
        raise ValueError("restore blew up")
    assert any("could not be stopped and was kept" in n for n in info.value.__notes__)
    assert len(list(tmp_path.iterdir())) == 1


def test_failed_run_with_a_clean_stop_deletes(tools: FakeTools, tmp_path: Path) -> None:
    with pytest.raises(ValueError), scratch_cluster(tmp_path):
        raise ValueError("restore blew up")
    assert tools.calls[-1] == "stop"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failure", [False, True])
def test_scratch_restores_sigterm_handler(tools: FakeTools, tmp_path: Path, failure: bool) -> None:
    previous = signal.getsignal(signal.SIGTERM)
    if failure:
        with pytest.raises(ValueError), scratch_cluster(tmp_path):
            raise ValueError("restore failed")
    else:
        with scratch_cluster(tmp_path):
            pass
    assert signal.getsignal(signal.SIGTERM) == previous


@pytest.mark.parametrize("fail_stop", [False, True])
def test_sigterm_unwinds_cleanup_and_reports_failures_in_a_process(
    tmp_path: Path, fail_stop: bool
) -> None:
    """The signal goes to a child, never the pytest process. Stubbed tools exercise both
    cleanup outcomes; the DB suite also checks a real postmaster through the CLI."""
    script = """
import os, signal, sys
from pathlib import Path
from mi.ops import drill
from tests.ops.test_drill_cleanup import FakeEngine, FakeTools
base = Path(sys.argv[1])
drill.run_tool = FakeTools(fail=['stop'] if sys.argv[2] == 'True' else [])
drill.tool = lambda name, pg_bin=None: '/fake/' + name
drill.make_engine = lambda *a, **kw: FakeEngine()
real_cleanup = drill._cleanup_scratch
def cleanup(*a, **kw):
    os.kill(os.getpid(), signal.SIGTERM)  # a repeated cancellation cannot cut cleanup short
    return real_cleanup(*a, **kw)
drill._cleanup_scratch = cleanup
with drill.scratch_cluster(base):
    print('ready', flush=True)
    signal.pause()
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path), str(fail_stop)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "ready"
        proc.terminate()
        out, err = proc.communicate(timeout=900)
        assert proc.returncode == 143, out + err
        if fail_stop:
            workdir = only_workdir(tmp_path)
            assert (workdir / "pgdata" / "postmaster.pid").exists()
            assert f"warning: scratch cluster {workdir} could not be stopped and was kept" in err
        else:
            assert list(tmp_path.iterdir()) == []
            assert err == ""
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate()


@pytest.mark.parametrize("cleanup", ["stop", "delete"])
def test_cli_displays_cleanup_warning_after_restore_refusal(
    tools: FakeTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cleanup: str,
    undeletable: Callable[[Path], Path],
) -> None:  # fmt: skip
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "archive"))
    monkeypatch.setenv("MI_PG_ROOT", str(tmp_path / "fast"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    if cleanup == "stop":
        tools.fail = {"stop"}
    base = tmp_path / "fast" / "scratch"

    def refused(*a: Any, **kw: Any) -> None:
        if cleanup == "delete":
            undeletable(only_workdir(base))
        raise RestoreRefused("restore refused (injected)")

    monkeypatch.setattr(drill, "restore_and_verify", refused)
    result = CliRunner().invoke(ops_app, ["restore-drill", "--dump", str(tmp_path / "dump")])
    assert result.exit_code == 2, result.output
    assert "error: restore refused (injected)" in result.output
    workdir = only_workdir(base)
    assert f"warning: scratch cluster {workdir}" in result.output
    expected = (
        "could not be stopped and was kept"
        if cleanup == "stop"
        else ("was stopped but could not be deleted")
    )
    assert expected in result.output
    assert not list((tmp_path / "archive" / "backups" / "drills").iterdir())


def test_initdb_failure_needs_no_stop_and_deletes(tools: FakeTools, tmp_path: Path) -> None:
    tools.fail = {"initdb"}
    with pytest.raises(PgToolError, match="initdb"), scratch_cluster(tmp_path):
        pass  # pragma: no cover
    assert tools.calls == ["initdb"]
    assert list(tmp_path.iterdir()) == []


def test_unreadable_control_file_needs_no_stop_and_deletes(
    tools: FakeTools, tmp_path: Path
) -> None:
    tools.fail = {"pg_controldata"}  # the cluster's identity cannot be read: never started
    with pytest.raises(PgToolError, match="pg_controldata"), scratch_cluster(tmp_path):
        pass  # pragma: no cover
    assert tools.calls == ["initdb", "pg_controldata"]
    assert list(tmp_path.iterdir()) == []


def test_failed_start_with_a_running_server_still_stops_it(
    tools: FakeTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tools.__call__

    def start_times_out(args: Sequence[str], env: Any, **kw: Any) -> str:
        out = real(args, env, **kw)
        if args[-1] == "start":  # postmaster came up, but pg_ctl -w gave up waiting
            raise PgToolError("pg_ctl exited 1: server did not start in time")
        return out

    monkeypatch.setattr(drill, "run_tool", start_times_out)
    with pytest.raises(PgToolError, match="did not start"), scratch_cluster(tmp_path):
        pass  # pragma: no cover
    assert tools.calls == ["initdb", "pg_controldata", "start", "stop"]
    assert list(tmp_path.iterdir()) == []


def test_run_drill_reports_a_failed_scratch_cleanup(
    tools: FakeTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools.fail = {"stop"}
    settings = Settings(data_root=tmp_path / "archive", allow_any_data_root=True)
    ops = OpsSettings(pg_root=tmp_path / "fast", scratch_dir=tmp_path / "scratch")
    dump_dir = fake_dump(tmp_path / "dumps", "20261201T031500Z")

    def restored_ok(dump_dir: Path, dsn: str, **kw: Any) -> DrillReport:
        return DrillReport(ok=True, dump_dir=str(dump_dir), dump_name=dump_dir.name,
                           target="scratch cluster", started_at="now")  # fmt: skip

    monkeypatch.setattr(drill, "restore_and_verify", restored_ok)
    report, path = run_drill(settings=settings, ops=ops, dump_dir=dump_dir)
    assert not report.ok
    assert "could not be stopped and was kept" in (report.error or "")
    assert '"ok": false' in path.read_text()
    assert len(list((tmp_path / "scratch").iterdir())) == 1  # files kept for the operator


def test_failed_delete_after_a_clean_run_raises(
    tools: FakeTools, tmp_path: Path, undeletable: Callable[[Path], Path]
) -> None:
    left = "was stopped but could not be deleted"
    with pytest.raises(ScratchCleanupError, match=left), scratch_cluster(tmp_path):
        rows = undeletable(only_workdir(tmp_path))
    assert tools.calls == ["initdb", "pg_controldata", "start", "stop"]  # deleted after the stop
    assert rows.read_text() == "restored rows"  # what is left is still there - and reported
    assert os.access(rows.parent, os.W_OK) is False


def test_failed_delete_after_a_failed_run_keeps_the_original_error(
    tools: FakeTools, tmp_path: Path, undeletable: Callable[[Path], Path]
) -> None:
    with pytest.raises(ValueError, match="restore blew up") as info, scratch_cluster(tmp_path):
        undeletable(only_workdir(tmp_path))
        raise ValueError("restore blew up")
    assert any("was stopped but could not be deleted" in n for n in info.value.__notes__)


def test_run_drill_fails_when_the_restored_scratch_cluster_cannot_be_deleted(
    tools: FakeTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    undeletable: Callable[[Path], Path],
) -> None:  # fmt: skip
    """The restore and the verification pass, the server stops, but deleting the cluster
    fails: restored data stays on the Postgres volume, so the drill must not pass."""
    settings = Settings(data_root=tmp_path / "archive", allow_any_data_root=True)
    ops = OpsSettings(pg_root=tmp_path / "fast", scratch_dir=tmp_path / "scratch")
    dump_dir = fake_dump(tmp_path / "dumps", "20261201T031500Z")
    rows: list[Path] = []

    def restored_ok(dump_dir: Path, dsn: str, **kw: Any) -> DrillReport:
        rows.append(undeletable(only_workdir(tmp_path / "scratch")))
        return DrillReport(ok=True, dump_dir=str(dump_dir), dump_name=dump_dir.name,
                           target="scratch cluster", started_at="now")  # fmt: skip

    monkeypatch.setattr(drill, "restore_and_verify", restored_ok)
    report, path = run_drill(settings=settings, ops=ops, dump_dir=dump_dir)
    assert not report.ok
    assert "was stopped but could not be deleted" in (report.error or "")
    assert str(rows[0].parent) in (report.error or "")  # names what is left
    assert '"ok": false' in path.read_text()
    assert rows[0].read_text() == "restored rows"
