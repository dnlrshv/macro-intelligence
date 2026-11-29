"""Snapshot transport, checkpointing and recovery need only local files."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import httpx
import pyarrow.parquet as pq
import pytest

from mi.core.guard import DataRootError
from mi.core.settings import Settings
from mi.db import export as db_export
from mi.tb_feed import snapshot


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(httpx.Client, "send", Mock(side_effect=AssertionError("network forbidden")))
    monkeypatch.setattr(
        httpx.AsyncClient, "send", Mock(side_effect=AssertionError("network forbidden"))
    )
    rows = {name: [] for name in snapshot.TABLES}
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    rows["documents"] = [snapshot._record("doc", "doc", 1, stamp, {"clean_text": "новости"})]
    monkeypatch.setattr(snapshot, "_collect", lambda engine, as_of: (rows, "0013"))
    return rows


def _export(tmp_path: Path, **kwargs) -> Path:
    return snapshot.export_snapshot(
        Mock(),
        settings=Settings(data_root=tmp_path, allow_any_data_root=True),
        as_of=datetime(2026, 1, 2, tzinfo=UTC),
        **kwargs,
    )


def test_self_contained_daily_parquet_copy_integrity_and_private_files(
    offline, tmp_path: Path
) -> None:
    out = _export(tmp_path / "mi")
    manifest = snapshot.verify_snapshot(out)
    assert out.is_relative_to(tmp_path / "mi" / "exports" / "tb-feed" / "v1" / "2026-01-02")
    assert manifest["complete"] and manifest["schema_version"] == 1
    assert set(manifest["tables"]) == set(snapshot.TABLES)
    assert manifest["tables"]["documents"]["rows"] == 1
    assert out.stat().st_mode & 0o777 == 0o700
    for path in out.iterdir():
        assert path.stat().st_mode & 0o777 == 0o600
    # Independently consumable after MI's original files are gone; no blob URI/DB lookup.
    copied = tmp_path / "prod" / "snapshot"
    shutil.copytree(out, copied)
    shutil.rmtree(tmp_path / "mi")
    assert snapshot.read_snapshot(copied) == offline
    assert pq.read_table(copied / "annotations.parquet").schema == snapshot.SCHEMA
    assert snapshot.verify_snapshot(copied)["watermark"] == manifest["watermark"]


@pytest.mark.parametrize(
    "damage",
    [
        "bytes",
        "missing",
        "count",
        "schema",
        "version",
        "complete",
        "manifest",
        "filename",
        "symlink",
        "duplicate",
        "future",
    ],
)
def test_verification_rejects_incomplete_corrupt_or_incompatible_snapshot(
    offline, tmp_path: Path, damage: str
) -> None:
    out = _export(tmp_path)
    path = out / "documents.parquet"
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if damage == "bytes":
        path.write_bytes(path.read_bytes() + b"broken")
    elif damage == "missing":
        path.unlink()
    elif damage == "count":
        manifest["tables"]["documents"]["rows"] = 99
    elif damage == "version":
        manifest["schema_version"] = 2
    elif damage == "complete":
        manifest["complete"] = False
    elif damage == "manifest":
        manifest["as_of"] = "2026-01-02T01:00:00+00:00"
    elif damage == "filename":
        manifest["tables"]["documents"]["name"] = "../../outside.parquet"
    elif damage == "symlink":
        external = tmp_path / "external.parquet"
        shutil.copy(path, external)
        path.unlink()
        path.symlink_to(external)
    else:
        import pyarrow as pa

        if damage == "schema":
            table = pa.table({"wrong": [1]})
        else:
            records = (
                offline["documents"] * 2
                if damage == "duplicate"
                else [{**offline["documents"][0], "available_at": datetime(2026, 1, 3, tzinfo=UTC)}]
            )
            table = pa.Table.from_pylist(records, schema=snapshot.SCHEMA)
        pq.write_table(table, path)
        manifest["tables"]["documents"] = {
            **vars(db_export._sha256_file(path)),
            "rows": table.num_rows,
        }
    if damage != "manifest":
        manifest["watermark"] = snapshot._watermark(manifest)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises((ValueError, FileNotFoundError)):
        snapshot.verify_snapshot(out)


def test_stable_watermarks_retry_and_exact_incremental_checkpoint(offline, tmp_path: Path) -> None:
    first = _export(tmp_path)
    token = snapshot.verify_snapshot(first)["watermark"]
    assert _export(tmp_path) == first
    offline["documents"].append(
        snapshot._record("tied", "tied", 1, offline["documents"][0]["available_at"], {})
    )
    second = _export(tmp_path, since=token)
    changes = snapshot.read_changes(second, since=token)
    assert [(row["id"], row["operation"]) for row in changes] == [("tied", "upsert")]
    assert len({(row["table"], row["id"]) for row in changes}) == len(changes)
    assert snapshot.read_changes(second, since=token) == changes  # replay is idempotent by key
    assert _export(tmp_path, since=token) == second
    assert snapshot.verify_snapshot(first)["watermark"] == token
    for out, wrong in ((first, token), (second, snapshot.verify_snapshot(second)["watermark"])):
        with pytest.raises(ValueError, match="consumer watermark"):
            snapshot.read_changes(out, since=wrong)


@pytest.mark.parametrize(
    "token", ["../../escape", "v2:2026-01-02:" + "0" * 64, "v1:2026-99-99:" + "0" * 64]
)
def test_rejects_invalid_watermark_before_reading_database(
    offline, tmp_path: Path, token: str
) -> None:
    with pytest.raises(ValueError):
        _export(tmp_path, since=token)


def test_missing_base_and_rewind_are_explicit_bootstrap_errors(offline, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _export(tmp_path, since="v1:2026-01-02:" + "0" * 64)
    first = _export(tmp_path)
    with pytest.raises(ValueError, match="rewind"):
        snapshot.export_snapshot(
            Mock(),
            settings=Settings(data_root=tmp_path, allow_any_data_root=True),
            as_of=datetime(2026, 1, 1, tzinfo=UTC),
            since=snapshot.verify_snapshot(first)["watermark"],
        )


def test_guard_and_symlink_escape_refuse_before_database_access(offline, tmp_path: Path) -> None:
    engine = Mock()
    with pytest.raises(DataRootError):
        snapshot.export_snapshot(
            engine, settings=Settings(data_root=tmp_path / "unmounted", allow_any_data_root=False)
        )
    engine.connect.assert_not_called()
    assert not (tmp_path / "unmounted").exists()
    root = tmp_path / "root"
    escape = tmp_path / "outside"
    escape.mkdir()
    (root / "exports").mkdir(parents=True)
    (root / "exports" / "tb-feed").symlink_to(escape)
    with pytest.raises(DataRootError):
        _export(root)
    assert list(escape.iterdir()) == []


def test_symlinked_base_watermark_cannot_escape_data_root(offline, tmp_path: Path) -> None:
    out = _export(tmp_path / "root")
    token = snapshot.verify_snapshot(out)["watermark"]
    moved = tmp_path / "moved"
    out.rename(moved)
    out.symlink_to(moved, target_is_directory=True)
    with pytest.raises(DataRootError):
        _export(tmp_path / "root", since=token)


@pytest.mark.parametrize("failure", ["write", "install"])
def test_failed_export_preserves_previous_generation_and_cleans_staging(
    offline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    first = _export(tmp_path)
    original = (first / "manifest.json").read_bytes()
    offline["documents"][0]["payload"] = '{"changed":true}'
    fail = Mock(side_effect=OSError("disk unavailable"))
    if failure == "write":
        monkeypatch.setattr(pq, "write_table", fail)
    else:
        monkeypatch.setattr(db_export, "_swap_into_place", fail)
    with pytest.raises(OSError, match="disk unavailable"):
        _export(tmp_path)
    assert (first / "manifest.json").read_bytes() == original
    assert list(first.parent.iterdir()) == [first]


def test_next_run_cleans_killed_staging_without_removing_retained_generations(
    offline, tmp_path: Path
) -> None:
    first = _export(tmp_path)
    (first.parent / ".2026-01-02.partial-dead").mkdir()
    assert _export(tmp_path) == first
    assert list(first.parent.iterdir()) == [first]


@pytest.mark.parametrize("stamp", [datetime(2026, 1, 1), datetime.now(UTC) + timedelta(days=1)])
def test_refuses_naive_or_future_cutoff_before_any_write(tmp_path: Path, stamp: datetime) -> None:
    with pytest.raises(ValueError):
        snapshot.export_snapshot(
            Mock(),
            settings=Settings(data_root=tmp_path / "unused", allow_any_data_root=True),
            as_of=stamp,
        )
    assert not (tmp_path / "unused").exists()
