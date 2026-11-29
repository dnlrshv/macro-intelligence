"""docs/ops.md is the runbook: it covers every script and procedure in ops/."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from mi.ops import OPS_DIR
from tests.ops.conftest import write_exe

DOC = (OPS_DIR.parent / "docs" / "ops.md").read_text(encoding="utf-8")


def test_runbook_covers_every_script() -> None:
    for script in (OPS_DIR / "bin").iterdir():
        assert f"ops/bin/{script.name}" in DOC, script.name


def test_runbook_sections() -> None:
    for heading in (
        "## Layout", "## Render", "## Postgres cluster", "## LaunchAgents", "## Tailnet",
        "## Caches", "## Nightly backup", "## Restore drill", "## Migration", "## Rollback",
    ):  # fmt: skip
        assert heading in DOC, heading
    for command in ("mi ops render", "mi ops backup", "mi ops restore-drill", "mi ops migrate",
                    "launchctl bootstrap gui/501", "tailscale serve"):  # fmt: skip
        assert command in DOC, command


def test_runbook_notes_source_ownership_and_launchd_locale() -> None:
    assert "host2's source data volume (the one holding its `MI_DATA_ROOT`)" in DOC
    assert "must also be mounted with ownership enabled" in DOC
    assert "LANG=en_US.UTF-8" in DOC and "`LC_ALL` is not set" in DOC


def test_runbook_notes_drill_targets_scratch_cleanup_remote_paths_and_caches() -> None:
    flat = " ".join(DOC.split())
    assert "The drill restores only into the scratch cluster it creates; it takes no target" in flat
    assert "If anything else answers on the drill's port" in flat
    assert "### Where a restore writes" in DOC
    assert (
        "checks that it reached the identified database and that the database is still empty"
        in flat
    )
    assert (
        "a database called `dbname=mi` or `postgresql:///mi` is that database, never `mi`" in flat
    )
    assert "if the deletion fails, part of the restored database is left on mi-fast" in flat
    assert "digits and `. _ - + @ ,` only; anything else, including spaces, is refused" in flat
    assert "(`mi_contained_caches` in `ops/lib/volume-guard.sh`)" in flat
    assert "every symlink below each directory, at any depth, must resolve inside" in flat
    assert "A dangling link or a loop is refused too" in flat


@pytest.mark.parametrize("fail_at", [None, "launchctl", "dropdb", "createdb", "psql"])
def test_runbook_rollback_pins_cluster_and_keeps_postgres_running(
    tmp_path: Path, fail_at: str | None
) -> None:
    """Execute the runbook itself, with every external command stubbed: no real reset.

    Conflicting libpq defaults must never choose the rollback target, and a failed stop
    or database command must prevent all later commands.
    """
    rollback = DOC.split("## Rollback\n", 1)[1].split("\n## Checks", 1)[0]
    script = rollback.split("```sh\n", 1)[1].split("```", 1)[0]
    pg_bin = tmp_path / "configured pg bin"
    stub_bin = tmp_path / "stubs"
    log = tmp_path / "calls.jsonl"
    stub = f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
tool = Path(sys.argv[0]).name
with open(os.environ['ROLLBACK_LOG'], 'a') as out:
    out.write(json.dumps([tool, *sys.argv[1:]]) + '\\n')
if tool == os.environ.get('ROLLBACK_FAIL_AT'):
    sys.exit(42)
"""
    for tool in ("dropdb", "createdb", "psql"):
        write_exe(pg_bin / tool, stub)
    write_exe(stub_bin / "launchctl", stub)
    for tool in ("dropdb", "createdb", "psql"):
        write_exe(stub_bin / tool, "#!/bin/bash\nexit 99\n")
    socket_dir = str(tmp_path / "configured socket")
    settings = {
        "MI_PG_BIN": str(pg_bin),
        "MI_PG_SOCKET_DIR": socket_dir,
        "MI_PG_PORT": "55499",
        "MI_PG_USER": "rollback_owner",
        "MI_PG_DATABASE": "rollback_target",
        "MI_PG_DSN": "postgresql:///rollback_target",
    }
    env_file = tmp_path / "rendered env"
    env_file.write_text("".join(f"{key}={shlex.quote(value)}\n" for key, value in settings.items()))
    env = {key: value for key, value in os.environ.items() if not key.startswith(("MI_", "PG"))}
    env.update(
        E=str(env_file),
        PATH=str(stub_bin),
        PGHOST="/tmp",
        PGPORT="5432",
        PGUSER="wrong_owner",
        PGDATABASE="wrong_database",
        ROLLBACK_LOG=str(log),
        ROLLBACK_FAIL_AT=fail_at or "",
    )
    result = subprocess.run(["/bin/bash", "-c", script], env=env, capture_output=True, text=True)
    socket = ["-h", socket_dir, "-p", "55499", "-U", "rollback_owner"]
    expected = [
        ["launchctl", "bootout", f"gui/501/com.mi.{service}"]
        for service in ("backup", "scheduler", "workers", "telegram", "mcp", "api")
    ]
    expected.extend([
        ["dropdb", *socket, "rollback_target"],
        ["createdb", *socket, "rollback_target"],
        ["psql", *socket, "-d", "rollback_target", "-X", "-v", "ON_ERROR_STOP=1",
         "-c", "CREATE EXTENSION vector"],
    ])  # fmt: skip
    if fail_at:
        expected = expected[: next(i for i, call in enumerate(expected) if call[0] == fail_at) + 1]
    assert result.returncode == (42 if fail_at else 0), result.stderr
    assert [json.loads(line) for line in log.read_text().splitlines()] == expected
