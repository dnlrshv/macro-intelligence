"""Drill reports are written inside MI_DATA_ROOT only, never through a symlink.

The scratch cluster and the restore are replaced by stubs (no database needed); the report
write is real.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mi.core.guard import DataRootError
from mi.core.settings import Settings
from mi.ops import drill as drill_mod
from mi.ops.backup import OpsSettings
from mi.ops.drill import DrillReport, ScratchCluster, run_drill
from tests.ops.conftest import mode
from tests.ops.test_backup_files import fake_dump

STAMP = "20261201T031500Z"


class FixedClock(datetime):
    @classmethod
    def now(cls, tz=None):  # type: ignore[no-untyped-def, override]
        return datetime(2026, 12, 1, 3, 15, 0, tzinfo=UTC)


@pytest.fixture
def drill_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """A ARCHIVE root with one dump, a fixed report timestamp, a stub scratch cluster and
    restore, ``outside``."""
    archive = tmp_path / "archive"
    fake_dump(archive / "backups" / "pg", STAMP)
    (tmp_path / "outside").mkdir()
    restores: list[Path] = []

    @contextmanager
    def fake_scratch(base: Path, pg_bin: Path | None = None) -> Iterator[ScratchCluster]:
        yield ScratchCluster("postgresql://x/y", 1)

    def fake_restore(dump_dir: Path, dsn: str, **kw: object) -> DrillReport:
        assert dsn == "postgresql://x/y" and kw["system_identifier"] == 1  # the scratch only
        restores.append(dump_dir)
        return DrillReport(ok=True, dump_dir=str(dump_dir), dump_name=dump_dir.name,
                           target="stub", started_at="t")  # fmt: skip

    monkeypatch.setattr(drill_mod, "scratch_cluster", fake_scratch)
    monkeypatch.setattr(drill_mod, "restore_and_verify", fake_restore)
    monkeypatch.setattr(drill_mod, "datetime", FixedClock)
    return {
        "settings": Settings(data_root=archive, allow_any_data_root=True),
        "ops": OpsSettings(pg_root=tmp_path / "fast"),
        "archive": archive,
        "outside": tmp_path / "outside",
        "restores": restores,
    }


def drill(env: dict, **kw: object) -> tuple[DrillReport, Path]:
    return run_drill(settings=env["settings"], ops=env["ops"], **kw)


def test_report_is_written_privately_inside_the_data_root(drill_env: dict) -> None:
    report, path = drill(drill_env)
    drills = (drill_env["archive"] / "backups" / "drills").resolve()
    assert path == drills / f"{STAMP}.json"
    assert json.loads(path.read_text())["ok"] is True and report.ok
    assert mode(path) == 0o600
    # a re-run with the same name replaces the regular file in place, no temp file left
    drill(drill_env)
    assert [p.name for p in drills.iterdir()] == [f"{STAMP}.json"]


def test_report_refuses_a_symlinked_report_file(drill_env: dict) -> None:
    """The default timestamped report name pre-linked to a file outside the data root."""
    drills = drill_env["archive"] / "backups" / "drills"
    drills.mkdir(parents=True)
    victim = drill_env["outside"] / "victim"
    victim.write_text("precious")
    (drills / f"{STAMP}.json").symlink_to(victim)
    with pytest.raises(DataRootError, match="symlink"):
        drill(drill_env)
    assert victim.read_text() == "precious"  # never overwritten
    assert (drills / f"{STAMP}.json").is_symlink()


@pytest.mark.parametrize("case", ["drills-dir", "backups-dir", "explicit-outside",
                                  "explicit-symlink"])  # fmt: skip
def test_report_refuses_destinations_outside_the_data_root(drill_env: dict, case: str) -> None:
    archive, outside = drill_env["archive"], drill_env["outside"]
    kw: dict[str, object] = {}
    if case == "drills-dir":
        (archive / "backups" / "drills").symlink_to(outside)
    elif case == "backups-dir":
        moved = archive.parent / "moved-backups"
        (archive / "backups").rename(moved)
        (archive / "backups").symlink_to(moved)  # resolves outside the root too
        kw["dump_dir"] = moved / "pg" / STAMP
        kw["_moved"] = moved
    elif case == "explicit-outside":
        kw["report_path"] = outside / "report.json"
    elif case == "explicit-symlink":
        victim = outside / "victim"
        victim.write_text("precious")
        (archive / "r.json").symlink_to(victim)
        kw["report_path"] = archive / "r.json"
    moved = kw.pop("_moved", None)
    with pytest.raises(DataRootError):
        drill(drill_env, **kw)
    if isinstance(moved, Path):
        assert not (moved / "drills").exists()
    assert drill_env["restores"] == []  # refused before the drill ran
    assert sorted(p.name for p in outside.iterdir()) == (
        ["victim"] if case == "explicit-symlink" else []
    )
    if case == "explicit-symlink":
        assert (outside / "victim").read_text() == "precious"
