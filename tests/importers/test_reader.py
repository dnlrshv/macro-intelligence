"""The DuckDB clone is only ever opened read-only."""

from __future__ import annotations

import hashlib
import os
import stat
from datetime import datetime
from pathlib import Path

import duckdb
import pytest

from mi.importers.legacy.reader import open_clone
from tests.importers import legacy_fixture as lf

EPOCH = datetime(1900, 1, 1)


def test_clone_connection_rejects_writes(fx: lf.Fixture) -> None:
    with open_clone(fx.duckdb) as clone:
        with pytest.raises(duckdb.Error):
            clone._con.execute("DELETE FROM research_documents")
        with pytest.raises(duckdb.Error):
            clone._con.execute("CREATE TABLE scribble (x INTEGER)")


def test_clone_opens_from_a_read_only_file(fx: lf.Fixture) -> None:
    """A file the importer has no permission to write must still be readable."""
    fx.duckdb.chmod(stat.S_IRUSR)
    try:
        with open_clone(fx.duckdb) as clone:
            assert clone.count(EPOCH) == len(lf.DEFAULT_DOCS)
    finally:
        fx.duckdb.chmod(stat.S_IRUSR | stat.S_IWUSR)


def test_reading_everything_leaves_the_file_unchanged(fx: lf.Fixture) -> None:
    before = hashlib.sha256(fx.duckdb.read_bytes()).hexdigest()
    mtime = os.stat(fx.duckdb).st_mtime_ns
    with open_clone(fx.duckdb) as clone:
        docs = [d for batch in clone.documents(EPOCH, 2) for d in batch]
    assert len(docs) == len(lf.DEFAULT_DOCS)
    assert hashlib.sha256(fx.duckdb.read_bytes()).hexdigest() == before
    assert os.stat(fx.duckdb).st_mtime_ns == mtime


def test_missing_clone_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError), open_clone(tmp_path / "nope.duckdb"):
        pass


def test_not_a_legacy_clone_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "other.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE unrelated (x INTEGER)")
    con.close()
    with pytest.raises(ValueError, match="research_documents"), open_clone(path):
        pass


def test_documents_batches_are_stable_and_complete(fx: lf.Fixture) -> None:
    with open_clone(fx.duckdb) as clone:
        batches = list(clone.documents(EPOCH, 4))
    assert [len(b) for b in batches] == [4, 4, 1]
    keys = [(d.source_id, d.content_hash) for b in batches for d in b]
    assert keys == sorted(keys)
    assert len(set(keys)) == len(lf.DEFAULT_DOCS)


def test_since_filters_on_first_collection(fx: lf.Fixture) -> None:
    with open_clone(fx.duckdb) as clone:
        assert clone.count(datetime(2026, 1, 1)) == len(lf.DEFAULT_DOCS) - 1
        docs = [d for b in clone.documents(datetime(2026, 1, 1), 100) for d in b]
    assert "Ancient" not in {d.title for d in docs}


def test_processed_record_sections_and_chunks_are_attached_to_the_primary_only(
    fx: lf.Fixture,
) -> None:
    with open_clone(fx.duckdb) as clone:
        docs = {(d.source_id, d.content_hash): d for b in clone.documents(EPOCH, 100) for d in b}
    primary = docs[("cbr_analytics", lf.sha("a"))]
    secondary = docs[("aton", lf.sha("a"))]
    assert primary.is_primary and not secondary.is_primary
    assert [c.chunk_index for c in primary.chunks] == [1, 2, 3]
    assert len(primary.sections) == 1
    assert secondary.processed is not None and secondary.chunks == []
    assert docs[("aton", lf.sha("c"))].processed is None


def test_since_uses_first_collection_not_the_latest_recollection(fx: lf.Fixture) -> None:
    """Everything was re-collected on 2026-06-10, but first seen on 2026-05-20 (or earlier)."""
    with open_clone(fx.duckdb) as clone:
        docs = [d for b in clone.documents(datetime(2026, 6, 1), 100) for d in b]
    assert [d.title for d in docs] == ["Telegram post"]  # no first_collected_at: collected 06-01
