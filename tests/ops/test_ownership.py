"""Both data volumes must enforce ownership ("Owners: Enabled") before services or backups run.

On a ``noowners`` volume every file counts as owned by whoever accesses it, so 0700/0600 keep
no other local user out of PGDATA, dumps or exports. The Python guard (:func:`require_owners`,
behind ``guarded_data_root`` / ``guarded_pg_root``) and the shell mount guard both refuse it.
statfs/diskutil and the mount table are faked; no real volume is inspected or changed.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from mi.core.guard import DataRootError, MountInfo
from mi.core.settings import Settings
from mi.ops import backup as backup_mod
from mi.ops.backup import (
    MNT_IGNORE_OWNERSHIP,
    OpsSettings,
    guarded_data_root,
    guarded_pg_root,
    nightly_backup,
    require_owners,
)
from mi.ops.cli import ops_app
from tests.ops.conftest import FakeHost, assert_private_tree, write_exe

MNT_LOCAL = 0x1000


class Volumes:
    """Fake statfs/diskutil: every path is on one external volume with these properties."""

    def __init__(self, *, ignore_ownership: bool = False, owners: Any = True) -> None:
        self.flags = MNT_LOCAL | (MNT_IGNORE_OWNERSHIP if ignore_ownership else 0)
        self.owners = owners

    def statfs(self, path: str) -> MountInfo:
        return MountInfo(
            mount_point="/Volumes/x", fs_type="apfs", device="/dev/d", flags=self.flags
        )

    def diskutil(self, target: str) -> dict[str, Any]:
        info: dict[str, Any] = {"MountPoint": target, "FilesystemType": "apfs"}
        if self.owners is not ...:
            info["GlobalPermissionsEnabled"] = self.owners
        return info


def test_require_owners_accepts_an_ownership_enabled_volume(tmp_path: Path) -> None:
    v = Volumes()
    require_owners(tmp_path, statfs_fn=v.statfs, diskutil_fn=v.diskutil)


@pytest.mark.parametrize(
    "volumes",
    [Volumes(ignore_ownership=True), Volumes(owners=False), Volumes(owners=...),
     Volumes(owners=1)],
    ids=["statfs-noowners", "diskutil-disabled", "diskutil-missing", "diskutil-not-bool"],
)  # fmt: skip
def test_require_owners_refuses_disabled_or_unknown_ownership(
    tmp_path: Path, volumes: Volumes
) -> None:
    with pytest.raises(DataRootError, match=r"enable ownership.*diskutil enableOwnership"):
        require_owners(tmp_path, statfs_fn=volumes.statfs, diskutil_fn=volumes.diskutil)


def test_require_owners_refuses_wrong_owner_uid_with_remediation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v = Volumes()
    monkeypatch.setattr("os.getuid", lambda: 99999)
    with pytest.raises(DataRootError, match=r"owned by uid .*diskutil enableOwnership.*chown"):
        require_owners(tmp_path, statfs_fn=v.statfs, diskutil_fn=v.diskutil)


@pytest.fixture
def volumes(monkeypatch: pytest.MonkeyPatch) -> Volumes:
    """The production path (no MI_ALLOW_ANY_DATA_ROOT): the data-root guard itself passes, the
    ownership check sees the fake volume."""
    v = Volumes()
    monkeypatch.setattr(backup_mod, "check_data_root", lambda s: Path(s.data_root).resolve())
    monkeypatch.setattr(backup_mod, "darwin_statfs", lambda p: v.statfs(p))
    monkeypatch.setattr(backup_mod, "diskutil_info", lambda t: v.diskutil(t))
    return v


def roots(tmp_path: Path) -> tuple[Settings, OpsSettings]:
    for name in ("archive", "fast"):
        (tmp_path / name).mkdir()
    settings = Settings(data_root=tmp_path / "archive", allow_any_data_root=False)
    return settings, OpsSettings(pg_root=tmp_path / "fast")


def test_guarded_roots_pass_with_ownership_enabled(tmp_path: Path, volumes: Volumes) -> None:
    settings, ops = roots(tmp_path)
    assert guarded_data_root(settings) == (tmp_path / "archive").resolve()
    assert guarded_pg_root(settings, ops) == (tmp_path / "fast").resolve()


@pytest.mark.parametrize("how", ["noowners", "owners-disabled"])
def test_guarded_roots_and_backup_refuse_noowners_before_writing(
    tmp_path: Path, volumes: Volumes, how: str
) -> None:
    if how == "noowners":
        volumes.flags |= MNT_IGNORE_OWNERSHIP
    else:
        volumes.owners = False
    settings, ops = roots(tmp_path)
    with pytest.raises(DataRootError):
        guarded_data_root(settings)
    with pytest.raises(DataRootError):
        guarded_pg_root(settings, ops)
    with pytest.raises(DataRootError):
        nightly_backup(engine=None, settings=settings, ops=ops)  # type: ignore[arg-type]
    assert list((tmp_path / "archive").iterdir()) == []  # nothing written on either volume
    assert list((tmp_path / "fast").iterdir()) == []


def test_cli_preflight_refuses_noowners(
    tmp_path: Path, volumes: Volumes, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots(tmp_path)
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "archive"))
    monkeypatch.setenv("MI_PG_ROOT", str(tmp_path / "fast"))
    ok = CliRunner().invoke(ops_app, ["preflight"])
    assert ok.exit_code == 0, ok.output
    volumes.flags |= MNT_IGNORE_OWNERSHIP
    refused = CliRunner().invoke(ops_app, ["preflight"])
    assert refused.exit_code == 2 and "ignores ownership" in refused.output


# --- `mi ops dump`: the migration's dump on host2 (and any manual dump) --------------------

STUB_PG_DUMP = r"""#!/bin/bash
# stub pg_dump: logs every call, writes a fake dump to --file=...
echo "$*" >>"$STUB_PG_DUMP_LOG"
if [[ $1 == --version ]]; then echo "pg_dump (PostgreSQL) 17.0 stub"; exit 0; fi
for arg; do case $arg in --file=*) printf 'PGDMP stub' >"${arg#--file=}" ;; esac; done
"""
STAMP = "20261201T090000Z-migration"


def stub_pg_dump(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """MI_PG_BIN with a stub pg_dump; returns the file its calls are logged to."""
    write_exe(tmp_path / "pgbin" / "pg_dump", STUB_PG_DUMP)
    log = tmp_path / "pg_dump.log"
    monkeypatch.setenv("MI_PG_BIN", str(tmp_path / "pgbin"))
    monkeypatch.setenv("STUB_PG_DUMP_LOG", str(log))
    return log


@pytest.mark.parametrize("how", ["noowners", "owners-disabled", "owners-unknown"])
def test_cli_dump_refuses_a_source_volume_without_ownership_before_pg_dump(
    tmp_path: Path, volumes: Volumes, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """host2's MI_DATA_ROOT mounted noowners (or ownership not reported): no backups/
    directory, no dump file, pg_dump never runs. The DSN is never connected to."""
    if how == "noowners":
        volumes.flags |= MNT_IGNORE_OWNERSHIP
    else:
        volumes.owners = False if how == "owners-disabled" else ...
    roots(tmp_path)
    log = stub_pg_dump(tmp_path, monkeypatch)
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "archive"))
    monkeypatch.setenv("MI_PG_DSN", "postgresql+psycopg://nobody@127.0.0.1:9/never")
    result = CliRunner().invoke(ops_app, ["dump", "--name", STAMP])
    assert result.exit_code == 2, result.output
    assert "enable ownership" in result.output
    assert list((tmp_path / "archive").iterdir()) == []  # no backups/pg, no staging, no dump
    assert not log.exists()  # pg_dump was never invoked


@pytest.mark.db
def test_cli_dump_with_ownership_enabled_writes_a_private_dump(
    tmp_path: Path,
    volumes: Volumes,
    monkeypatch: pytest.MonkeyPatch,
    new_database: Callable[[], str],
) -> None:
    roots(tmp_path)
    log = stub_pg_dump(tmp_path, monkeypatch)
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "archive"))
    monkeypatch.setenv("MI_PG_DSN", new_database())
    result = CliRunner().invoke(ops_app, ["dump", "--name", STAMP])
    assert result.exit_code == 0, result.output
    dump_dir = (tmp_path / "archive" / "backups" / "pg" / STAMP).resolve()
    assert Path(result.output.strip().splitlines()[-1]) == dump_dir
    assert (dump_dir / "mi.dump").read_bytes() == b"PGDMP stub"
    assert (dump_dir / "manifest.json").is_file()
    assert_private_tree(dump_dir)
    calls = log.read_text().splitlines()
    assert sum("--snapshot=" in c for c in calls) == 1, calls


# --- the shell mount guard (mi-service, pg-init-cluster) -----------------------------------


@pytest.mark.parametrize("which", ["data", "pg"])
def test_shell_guard_refuses_a_noowners_volume(fake_host: FakeHost, which: str) -> None:
    cfg = fake_host.cfg
    data = (cfg.data_volume, "apfs", "noowners") if which == "data" else (cfg.data_volume, "apfs")
    pg = (cfg.pg_volume, "apfs", "noowners") if which == "pg" else (cfg.pg_volume, "apfs")
    fake_host.mount(data, pg)
    result = fake_host.run("mi-service", "backup", str(fake_host.env_file))
    assert result.returncode == 78, result.stderr
    assert "ignores ownership (noowners)" in result.stderr
    assert "diskutil enableOwnership" in result.stderr
    assert not (cfg.pg_root / "mi-args").exists()  # `mi ops backup` never ran
    if which == "data":
        assert not cfg.log_dir.exists()  # nothing written
    else:
        # The data volume is fine: the refusal of the other one is in its service log, and that
        # is all that was written.
        assert "ignores ownership (noowners)" in (cfg.log_dir / "backup.log").read_text()
        assert sorted(p.name for p in cfg.log_dir.iterdir()) == ["backup.log"]
    init = fake_host.run("pg-init-cluster", str(fake_host.env_file))
    assert init.returncode == 2 and "ignores ownership" in init.stderr
    assert "diskutil enableOwnership" in init.stderr


@pytest.mark.parametrize("which", ["data", "pg"])
def test_shell_guard_refuses_diskutil_owners_disabled(fake_host: FakeHost, which: str) -> None:
    cfg = fake_host.cfg
    vol = cfg.data_volume if which == "data" else cfg.pg_volume
    fake_host.disk_info(
        vol,
        {
            "MountPoint": str(vol),
            "Internal": False,
            "APFSContainerReference": "disk9",
            "GlobalPermissionsEnabled": False,
        },
    )
    result = fake_host.run("mi-service", "backup", str(fake_host.env_file))
    assert result.returncode == 78, result.stderr
    assert "ignores ownership (noowners)" in result.stderr
    assert "diskutil enableOwnership" in result.stderr
    assert not (cfg.pg_root / "mi-args").exists()


def test_shell_guard_accepts_ownership_enabled_volumes(fake_host: FakeHost) -> None:
    fake_host.mount_both()  # mount table without `noowners`, i.e. "Owners: Enabled"
    result = fake_host.run("mi-service", "backup", str(fake_host.env_file))
    assert result.returncode == 0, result.stderr
    assert (fake_host.cfg.pg_root / "mi-args").read_text().splitlines() == ["ops", "backup"]
