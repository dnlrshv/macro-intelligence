"""Dump directory handling that needs no database: latest dump, copies, guard order."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mi.core.guard import DataRootError
from mi.core.settings import Settings
from mi.ops.backup import (
    DUMP_NAME,
    FORMAT_VERSION,
    KIND,
    MANIFEST,
    DumpError,
    OpsSettings,
    contained_dir,
    copy_dump,
    copy_export_manifests,
    latest_dump,
    list_dumps,
    nightly_backup,
    sha256_file,
    verify_dump_dir,
)
from mi.ops.cli import ops_app
from tests.ops.conftest import assert_private_tree, mode


def fake_dump(parent: Path, name: str, payload: bytes = b"PGDMP-data") -> Path:
    d = parent / name
    d.mkdir(parents=True)
    (d / DUMP_NAME).write_bytes(payload)
    manifest = {
        "format_version": FORMAT_VERSION,
        "kind": KIND,
        "name": name,
        "dump": {"name": DUMP_NAME, "sha256": sha256_file(d / DUMP_NAME), "bytes": len(payload)},
        "tables": {"public.t": {"rows": 1, "checksum": "1"}},
        "alembic_revision": "0001",
    }
    (d / MANIFEST).write_text(json.dumps(manifest))
    return d


def test_latest_dump_ignores_partial_and_foreign_directories(tmp_path: Path) -> None:
    fake_dump(tmp_path, "20261130T031500Z")
    newest = fake_dump(tmp_path, "20261201T031500Z")
    fake_dump(tmp_path, ".20261202T031500Z.partial-abc")
    (tmp_path / "20261203T031500Z").mkdir()  # no manifest: incomplete
    fake_dump(tmp_path, "not-a-dump")
    assert [p.name for p in list_dumps(tmp_path)] == ["20261130T031500Z", "20261201T031500Z"]
    assert latest_dump(tmp_path) == newest
    with pytest.raises(DumpError, match="no complete dump"):
        latest_dump(tmp_path / "missing")


@pytest.mark.parametrize("damage", ["flip", "truncate", "missing", "manifest", "kind"])
def test_verify_dump_dir_detects_damage(tmp_path: Path, damage: str) -> None:
    d = fake_dump(tmp_path, "20261201T031500Z")
    if damage == "flip":
        (d / DUMP_NAME).write_bytes(b"PGDMP-dat4")
    elif damage == "truncate":
        (d / DUMP_NAME).write_bytes(b"PGDMP")
    elif damage == "missing":
        (d / DUMP_NAME).unlink()
    elif damage == "manifest":
        (d / MANIFEST).write_text("{not json")
    elif damage == "kind":
        (d / MANIFEST).write_text(json.dumps({"kind": "other"}))
    with pytest.raises(DumpError):
        verify_dump_dir(d)


def test_copy_dump_verifies_source_and_copy(tmp_path: Path) -> None:
    src = fake_dump(tmp_path / "archive", "20261201T031500Z")
    copy = copy_dump(src, tmp_path / "fast")
    assert copy == tmp_path / "fast" / src.name
    assert verify_dump_dir(copy)["name"] == src.name
    assert copy_dump(src, tmp_path / "fast") == copy  # idempotent re-run
    bad = fake_dump(tmp_path / "archive", "20261202T031500Z")
    (bad / DUMP_NAME).write_bytes(b"corrupt!!!")
    with pytest.raises(DumpError):
        copy_dump(bad, tmp_path / "fast")
    assert sorted(p.name for p in (tmp_path / "fast").iterdir()) == [src.name]


def test_copy_export_manifests_replaces_same_day_copy(tmp_path: Path) -> None:
    export = tmp_path / "exports" / "2026-12-01"
    export.mkdir(parents=True)
    (export / "manifest.json").write_text("{}")
    (export / "blob_manifest.jsonl").write_text("a\n")
    first = copy_export_manifests(export, tmp_path / "copy")
    (export / "blob_manifest.jsonl").write_text("a\nb\n")
    second = copy_export_manifests(export, tmp_path / "copy")
    assert first == second
    assert (second / "blob_manifest.jsonl").read_text() == "a\nb\n"
    assert [p.name for p in (tmp_path / "copy").iterdir()] == ["2026-12-01"]


def test_nightly_backup_checks_both_volumes_before_writing(tmp_path: Path) -> None:
    unguarded = Settings(data_root=tmp_path / "archive", allow_any_data_root=False)
    ops = OpsSettings(pg_root=tmp_path / "fast")
    with pytest.raises(DataRootError):
        nightly_backup(engine=None, settings=unguarded, ops=ops)  # type: ignore[arg-type]
    assert not (tmp_path / "archive").exists() and not (tmp_path / "fast").exists()


def test_contained_dir_creates_directories_inside_the_root(tmp_path: Path) -> None:
    root = tmp_path / "fast"
    root.mkdir()
    made = contained_dir(root, "backups", "pg")
    assert made == (root / "backups" / "pg").resolve() and made.is_dir()
    (root / "real-exports").mkdir()
    (root / "backups" / "exports").symlink_to(root / "real-exports")  # stays inside: fine
    assert contained_dir(root, "backups", "exports") == (root / "real-exports").resolve()


@pytest.mark.parametrize("case", ["backups", "pg", "dangling", "dotdot", "slash"])
def test_contained_dir_refuses_symlinks_out_of_the_root(tmp_path: Path, case: str) -> None:
    root, outside = tmp_path / "fast", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    parts: tuple[str, ...] = ("backups", "pg")
    if case == "backups":
        (root / "backups").symlink_to(outside)
    elif case == "pg":
        (root / "backups").mkdir()
        (root / "backups" / "pg").symlink_to(outside)
    elif case == "dangling":
        (root / "backups").symlink_to(outside / "missing")
    elif case == "dotdot":
        parts = ("..", "outside")
    elif case == "slash":
        parts = ("backups/../../outside",)
    with pytest.raises(DataRootError):
        contained_dir(root, *parts)
    assert list(outside.iterdir()) == []  # nothing created through the symlink


def test_nightly_backup_refuses_a_symlinked_pg_backups_dir_before_any_work(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "fast").mkdir()
    (tmp_path / "fast" / "backups").symlink_to(outside)
    settings = Settings(data_root=tmp_path / "archive", allow_any_data_root=True)
    ops = OpsSettings(pg_root=tmp_path / "fast")
    with pytest.raises(DataRootError, match="resolves to"):
        nightly_backup(engine=None, settings=settings, ops=ops)  # type: ignore[arg-type]
    assert list(outside.iterdir()) == []
    assert not (tmp_path / "archive" / "backups").exists()  # refused before the dump


def test_cli_verify_dump_refuses_to_copy_through_a_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = fake_dump(tmp_path / "archive" / "backups" / "pg", "20261201T031500Z")
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "fast").mkdir()
    (tmp_path / "fast" / "backups").symlink_to(outside)
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "archive"))
    monkeypatch.setenv("MI_PG_ROOT", str(tmp_path / "fast"))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    result = CliRunner().invoke(ops_app, ["verify-dump", str(src), "--copy-to-pg-root"])
    assert result.exit_code == 2 and "resolves to" in result.output
    assert list(outside.iterdir()) == []


def test_dump_and_export_copies_are_private_under_umask_022(
    tmp_path: Path, umask_022: None
) -> None:
    src = fake_dump(tmp_path / "archive", "20261201T031500Z")
    copy = copy_dump(src, tmp_path / "fast")
    assert_private_tree(copy)
    export = tmp_path / "exports" / "2026-12-01"
    export.mkdir(parents=True)
    (export / "manifest.json").write_text("{}")
    (export / "blob_manifest.jsonl").write_text("a\n")
    assert mode(export / "manifest.json") == 0o644  # the umask alone would expose them
    export_copy = copy_export_manifests(export, tmp_path / "copy")
    assert_private_tree(export_copy)
    export_copy = copy_export_manifests(export, tmp_path / "copy")  # same-day replacement
    assert_private_tree(export_copy)


def test_copy_dump_rerun_makes_an_existing_copy_private(tmp_path: Path, umask_022: None) -> None:
    src = fake_dump(tmp_path / "archive", "20261201T031500Z")
    old_copy = fake_dump(tmp_path / "fast", src.name)  # e.g. made before this fix: 0755/0644
    assert mode(old_copy) == 0o755
    assert copy_dump(src, tmp_path / "fast") == old_copy
    assert_private_tree(old_copy)


@pytest.mark.parametrize("differs", ["dump", "manifest"])
def test_copy_dump_refuses_a_conflicting_existing_copy(tmp_path: Path, differs: str) -> None:
    """Same stamp, different content: the existing second copy is kept, byte for byte."""
    if differs == "dump":
        src = fake_dump(tmp_path / "archive", "20261201T031500Z", payload=b"PGDMP-NEW")
        old = fake_dump(tmp_path / "fast", src.name, payload=b"PGDMP-OLD")
    else:
        src = fake_dump(tmp_path / "archive", "20261201T031500Z")
        old = fake_dump(tmp_path / "fast", src.name)
        manifest = json.loads((src / MANIFEST).read_text())
        manifest["tables"]["public.t"]["rows"] = 2  # a different database, same dump bytes
        (src / MANIFEST).write_text(json.dumps(manifest))
    before = {name: (old / name).read_bytes() for name in (DUMP_NAME, MANIFEST)}
    with pytest.raises(DumpError, match="different"):
        copy_dump(src, tmp_path / "fast")
    assert {name: (old / name).read_bytes() for name in (DUMP_NAME, MANIFEST)} == before
    assert sorted(p.name for p in old.iterdir()) == sorted([DUMP_NAME, MANIFEST])
    assert [p.name for p in (tmp_path / "fast").iterdir()] == [src.name]  # no staging left


def test_copy_dump_refuses_a_symlinked_existing_copy(tmp_path: Path) -> None:
    src = fake_dump(tmp_path / "archive", "20261201T031500Z")
    elsewhere = fake_dump(tmp_path / "elsewhere", src.name)
    (tmp_path / "fast").mkdir()
    (tmp_path / "fast" / src.name).symlink_to(elsewhere)
    with pytest.raises(DumpError, match="not a dump directory"):
        copy_dump(src, tmp_path / "fast")
