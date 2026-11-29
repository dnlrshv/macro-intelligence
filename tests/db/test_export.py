"""Nightly export: every table to Parquet + JSONL under exports/YYYY-MM-DD + blob manifest."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import threading
import uuid
from datetime import UTC, date, datetime
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from sqlalchemy import Connection, Engine, inspect, text
from sqlalchemy.orm import Session

from mi.core.guard import DataRootError
from mi.core.ids import sha256_text
from mi.core.settings import Settings
from mi.db import migrate, queue
from mi.db.events import record_event
from mi.db.export import BLOB_MANIFEST, MANIFEST, ExportResult, export_all
from mi.db.models import Blob, Chunk, Document, PublishedAtConfidence, Source

pytestmark = pytest.mark.db

DAY = date(2026, 10, 28)


def seed(engine: Engine) -> dict[str, object]:
    tag = uuid.uuid4().hex[:10]
    body = f"Swiss franc outlook {tag}"
    sha = sha256_text(body)
    with Session(engine) as s, s.begin():
        src = Source(
            slug=f"exp-{tag}", name="Export test", source_type="web",
            region_tags=["CH", "EU"], my_pick=True,
        )  # fmt: skip
        s.add(src)
        s.flush()
        s.add(Blob(sha256=sha, uri=f"file:///Volumes/archive/blobs/{sha}", size_bytes=len(body)))
        s.flush()
        doc = Document(
            source_id=src.id, blob_sha=sha, title="CHF", lang="en", clean_text=body,
            authors=["A. Analyst"], published_at=datetime(2026, 10, 1, 8, tzinfo=UTC),
            published_at_confidence=PublishedAtConfidence.HIGH, meta={"k": [1, "ü"]},
        )  # fmt: skip
        s.add(doc)
        s.flush()
        s.add(
            Chunk(document_id=doc.id, ord=0, text=body, char_start=0, char_end=len(body),
                  embedding=[0.5, -0.25, 1.0], embedding_model_id="emb-test")
        )  # fmt: skip
        record_event(s, "export.test", entity_type="document", entity_id=doc.id)
        doc_id = doc.id
    queue.enqueue(engine, "triage", {"doc": str(doc_id)})
    return {"doc_id": doc_id, "sha": sha, "tag": tag}


def settings_for(root: Path) -> Settings:
    return Settings(data_root=root, allow_any_data_root=True)


def db_counts(engine: Engine) -> dict[str, int]:
    names = inspect(engine).get_table_names()
    with engine.connect() as conn:
        return {n: conn.execute(text(f'SELECT count(*) FROM "{n}"')).scalar_one() for n in names}


def test_export_writes_every_table(engine: Engine, tmp_path: Path) -> None:
    seeded = seed(engine)
    counts = db_counts(engine)
    result = export_all(engine, settings=settings_for(tmp_path / "data"), day=DAY)

    out = tmp_path / "data" / "exports" / "2026-10-28"
    assert result.directory == out.resolve()
    assert set(result.tables) == set(counts)
    assert len(counts) >= 24
    for name, n in counts.items():
        pq_path, jl_path = out / f"{name}.parquet", out / f"{name}.jsonl"
        assert pq_path.is_file() and jl_path.is_file(), name
        assert pq.read_table(pq_path).num_rows == n, name
        lines = jl_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == n, name
        assert result.tables[name].rows == n
    # no staging leftovers
    assert [p.name for p in (tmp_path / "data" / "exports").iterdir()] == ["2026-10-28"]

    # typed values survive in both formats
    docs = {r["id"]: r for r in map(json.loads, (out / "documents.jsonl").read_text().splitlines())}
    doc = docs[str(seeded["doc_id"])]
    assert doc["authors"] == ["A. Analyst"] and doc["meta"] == {"k": [1, "ü"]}
    assert doc["published_at"] == "2026-10-01T08:00:00+00:00"
    assert doc["published_at_confidence"] == "high"
    assert "chf" in doc["tsv"]
    tbl = pq.read_table(out / "documents.parquet").to_pylist()
    prow = next(r for r in tbl if r["id"] == str(seeded["doc_id"]))
    assert prow["published_at"] == datetime(2026, 10, 1, 8, tzinfo=UTC)
    assert json.loads(prow["meta"]) == {"k": [1, "ü"]}
    assert prow["authors"] == ["A. Analyst"]
    chunks = pq.read_table(out / "chunks.parquet").to_pylist()
    crow = next(r for r in chunks if r["document_id"] == str(seeded["doc_id"]))
    assert crow["embedding"] == pytest.approx([0.5, -0.25, 1.0])
    jchunk = next(
        json.loads(line)
        for line in (out / "chunks.jsonl").read_text().splitlines()
        if str(seeded["doc_id"]) in line
    )
    assert jchunk["embedding"] == pytest.approx([0.5, -0.25, 1.0])


def test_blob_manifest_and_manifest_checksums(engine: Engine, tmp_path: Path) -> None:
    seeded = seed(engine)
    result = export_all(engine, settings=settings_for(tmp_path), day=DAY)
    out = result.directory
    blobs = [json.loads(line) for line in (out / BLOB_MANIFEST).read_text().splitlines()]
    with engine.connect() as conn:
        db_blobs = conn.execute(
            text("SELECT sha256, uri, size_bytes, mime FROM blobs ORDER BY sha256")
        ).all()
    assert [(b["sha256"], b["uri"], b["size_bytes"], b["mime"]) for b in blobs] == [
        tuple(r) for r in db_blobs
    ]
    assert any(b["sha256"] == seeded["sha"] for b in blobs)

    (head,) = migrate.heads()
    manifest = json.loads((out / MANIFEST).read_text())
    assert manifest["day"] == "2026-10-28"
    assert manifest["alembic_revision"] == head == "0023"
    assert manifest["blob_manifest"]["blobs"] == len(blobs)
    assert manifest["blob_manifest"]["total_bytes"] == sum(b["size_bytes"] for b in blobs)
    for name, info in manifest["tables"].items():
        for kind in ("parquet", "jsonl"):
            f = out / info[kind]["name"]
            assert hashlib.sha256(f.read_bytes()).hexdigest() == info[kind]["sha256"], name
            assert f.stat().st_size == info[kind]["bytes"]
    bm = out / manifest["blob_manifest"]["name"]
    assert hashlib.sha256(bm.read_bytes()).hexdigest() == manifest["blob_manifest"]["sha256"]


def test_rerun_same_day_replaces_export(engine: Engine, tmp_path: Path) -> None:
    s = settings_for(tmp_path)
    first = export_all(engine, settings=s, day=DAY)
    (first.directory / "stray.txt").write_text("old")
    seed(engine)
    second = export_all(engine, settings=s, day=DAY)
    assert second.directory == first.directory
    assert not (second.directory / "stray.txt").exists()
    assert second.tables["documents"].rows >= first.tables["documents"].rows + 1
    assert sorted(p.name for p in (tmp_path / "exports").iterdir()) == ["2026-10-28"]


def test_export_default_day_is_today_utc(engine: Engine, tmp_path: Path) -> None:
    result = export_all(engine, settings=settings_for(tmp_path))
    assert result.directory.name == datetime.now(UTC).date().isoformat()


def test_export_refuses_unguarded_data_root(engine: Engine, tmp_path: Path) -> None:
    bad = Settings(data_root=tmp_path / "not-mounted", allow_any_data_root=False)
    with pytest.raises(DataRootError):
        export_all(engine, settings=bad, day=DAY)
    assert not (tmp_path / "not-mounted").exists()


def test_failed_export_leaves_no_partial_directory(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.db.export as export_mod

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(export_mod, "_write_blob_manifest", boom)
    with pytest.raises(RuntimeError, match="disk full"):
        export_all(engine, settings=settings_for(tmp_path), day=DAY)
    assert list((tmp_path / "exports").iterdir()) == []


def test_failed_replacement_restores_previous_export(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = settings_for(tmp_path)
    first = export_all(engine, settings=s, day=DAY)
    previous = (first.directory / MANIFEST).read_bytes()
    real_rename = Path.rename

    def rename(self: Path, target: Path) -> Path:
        if ".partial-" in self.name:  # installing the new export fails
            raise OSError("rename failed")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(OSError, match="rename failed"):
        export_all(engine, settings=s, day=DAY)
    assert [p.name for p in (tmp_path / "exports").iterdir()] == ["2026-10-28"]
    assert (first.directory / MANIFEST).read_bytes() == previous


def test_replacement_without_atomic_exchange_keeps_previous_export(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.db.export as export_mod

    s = settings_for(tmp_path)
    first = export_all(engine, settings=s, day=DAY)
    previous = (first.directory / MANIFEST).read_bytes()

    def unsupported(a: Path, b: Path) -> None:
        raise OSError(errno.ENOTSUP, os.strerror(errno.ENOTSUP), str(a), None, str(b))

    monkeypatch.setattr(export_mod, "_exchange", unsupported)
    with pytest.raises(OSError) as exc:
        export_all(engine, settings=s, day=DAY)
    assert exc.value.errno == errno.ENOTSUP
    assert [p.name for p in (tmp_path / "exports").iterdir()] == ["2026-10-28"]
    assert (first.directory / MANIFEST).read_bytes() == previous


def test_interrupt_right_after_the_swap_keeps_new_export(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.db.export as export_mod

    s = settings_for(tmp_path)
    first = export_all(engine, settings=s, day=DAY)
    previous = (first.directory / MANIFEST).read_bytes()
    real = export_mod._exchange

    def exchange_then_interrupt(a: Path, b: Path) -> None:
        real(a, b)
        raise KeyboardInterrupt

    monkeypatch.setattr(export_mod, "_exchange", exchange_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        export_all(engine, settings=s, day=DAY)
    assert [p.name for p in (tmp_path / "exports").iterdir()] == ["2026-10-28"]
    manifest = json.loads((first.directory / MANIFEST).read_bytes())
    assert manifest != json.loads(previous)
    for info in manifest["tables"].values():  # the new export, complete
        for kind in ("parquet", "jsonl"):
            f = first.directory / info[kind]["name"]
            assert hashlib.sha256(f.read_bytes()).hexdigest() == info[kind]["sha256"]


def test_next_export_removes_what_killed_runs_left_behind(engine: Engine, tmp_path: Path) -> None:
    s = settings_for(tmp_path)
    first = export_all(engine, settings=s, day=DAY)
    previous = (first.directory / MANIFEST).read_bytes()
    exports = tmp_path / "exports"
    # killed right after its swap: the replaced export is left in the staging directory;
    # killed while writing: a partial staging directory
    shutil.copytree(first.directory, exports / f".2026-10-28.partial-{uuid.uuid4().hex}")
    (exports / f".2026-10-29.partial-{uuid.uuid4().hex}").mkdir()
    export_all(engine, settings=s, day=date(2026, 10, 30))
    assert sorted(p.name for p in exports.iterdir()) == ["2026-10-28", "2026-10-30"]
    assert (first.directory / MANIFEST).read_bytes() == previous


def test_concurrent_export_waits_for_the_running_one(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.db.export as export_mod

    s = settings_for(tmp_path)
    real = export_mod._write_blob_manifest
    results: list[ExportResult] = []

    def second_export():
        # This test isolates the export file lock. Main-thread/process deadline behavior
        # is covered by night_window tests; explicitly admit this threaded owner call.
        from mi.ops.window import override_window

        with override_window():
            results.append(export_all(engine, settings=s, day=DAY))

    second = threading.Thread(target=second_export, daemon=True)

    def write_blob_manifest(conn: Connection, staging: Path, batch_size: int) -> tuple[int, int]:
        if second.ident is None:  # the first export, mid-run: start another one
            second.start()
            second.join(timeout=1)
            assert second.is_alive()  # it waits, and has not touched our staging
            assert list(staging.parent.glob(".*.partial-*")) == [staging]
        return real(conn, staging, batch_size)

    monkeypatch.setattr(export_mod, "_write_blob_manifest", write_blob_manifest)
    first = export_all(engine, settings=s, day=DAY)
    second.join(timeout=600)
    assert [r.directory for r in results] == [first.directory]
    assert [p.name for p in (tmp_path / "exports").iterdir()] == ["2026-10-28"]
