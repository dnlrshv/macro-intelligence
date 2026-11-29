"""Nightly export: every table to Parquet + JSONL, plus a blob manifest.

Layout under the guarded data root::

    MI_DATA_ROOT/exports/YYYY-MM-DD/
        <table>.parquet         zstd-compressed, typed columns
        <table>.jsonl           one JSON object per row
        blob_manifest.jsonl     sha256, uri, size_bytes, mime for every blob
        manifest.json           row counts, file sha256s, alembic revision

All tables are read in one REPEATABLE READ, READ ONLY transaction, so the export is a
consistent snapshot. Files are written into a hidden staging directory
``exports/.YYYY-MM-DD.partial-<hex>``, flushed to disk and installed with a single rename (the
day's first export) or a single atomic exchange with the previous export (a re-run; on a file
system that cannot exchange, the re-run fails and the previous export stays). From the moment
a dated directory appears it holds a complete export, wherever a run is killed, so readers
never have anything to recover. A killed run can only leave hidden ``.partial-`` directories
behind; the next export deletes them before it starts, holding an exclusive lock on
``exports/`` so that it never touches the staging directory of a run still in progress.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import enum
import errno
import fcntl
import hashlib
import json
import logging
import os
import shutil
import sys
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from pgvector.sqlalchemy import HALFVEC, VECTOR
from sqlalchemy import (
    BigInteger,
    Boolean,
    Connection,
    Date,
    DateTime,
    Engine,
    Float,
    Integer,
    MetaData,
    Numeric,
    SmallInteger,
    Table,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSON, JSONB
from sqlalchemy.types import TypeEngine

from mi.core.guard import DataRootError, check_data_root, data_dir
from mi.core.redistribution import (
    document_access_fields,
    premium_bodies_allowed,
    withholds_premium_body,
)
from mi.core.settings import Settings
from mi.ops.window import heavy

log = logging.getLogger(__name__)

FORMAT_VERSION = 1
BLOB_MANIFEST = "blob_manifest.jsonl"
MANIFEST = "manifest.json"


@dataclass(frozen=True)
class FileInfo:
    name: str
    sha256: str
    bytes: int


@dataclass(frozen=True)
class TableExport:
    table: str
    rows: int
    parquet: FileInfo
    jsonl: FileInfo


@dataclass
class ExportResult:
    directory: Path
    day: date
    alembic_revision: str | None
    tables: dict[str, TableExport] = field(default_factory=dict)
    blob_manifest: FileInfo | None = None
    blob_count: int = 0
    blob_bytes: int = 0


# --- value conversion ----------------------------------------------------------------------


def _vector_list(value: Any) -> list[float] | None:
    if value is None:
        return None
    if hasattr(value, "to_list"):
        return [float(x) for x in value.to_list()]
    return [float(x) for x in value]


def _json_value(value: Any) -> Any:
    """A JSON-serialisable form of a database value."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, datetime) and value.tzinfo is not None:
        return value.astimezone(UTC).isoformat()
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, bytes | bytearray | memoryview):
        return bytes(value).hex()
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_value(v) for v in value]
    if hasattr(value, "to_list"):  # pgvector Vector / HalfVector
        return _vector_list(value)
    return str(value)


def _arrow_column(sa_type: TypeEngine[Any]) -> tuple[pa.DataType, Callable[[Any], Any]]:
    """Arrow type for a column plus the converter for its Python values."""

    def ident(v: Any) -> Any:
        return v

    def as_str(v: Any) -> Any:
        if v is None:
            return None
        return v.value if isinstance(v, enum.Enum) else str(v)

    def as_json(v: Any) -> Any:
        return None if v is None else json.dumps(_json_value(v), ensure_ascii=False, sort_keys=True)

    if isinstance(sa_type, HALFVEC):
        return pa.list_(pa.float32()), _vector_list
    if isinstance(sa_type, VECTOR):
        return pa.list_(pa.float32()), _vector_list
    if isinstance(sa_type, JSON | JSONB):
        return pa.string(), as_json
    if isinstance(sa_type, ARRAY):
        item_type, item_conv = _arrow_column(sa_type.item_type)
        return pa.list_(item_type), lambda v: None if v is None else [item_conv(x) for x in v]
    if isinstance(sa_type, Boolean):
        return pa.bool_(), ident
    if isinstance(sa_type, SmallInteger):
        return pa.int16(), ident
    if isinstance(sa_type, BigInteger):
        return pa.int64(), ident
    if isinstance(sa_type, Integer):
        return pa.int32(), ident
    if isinstance(sa_type, Numeric) and not isinstance(sa_type, Float):
        return pa.string(), as_str  # lossless
    if isinstance(sa_type, Float):
        return pa.float64(), lambda v: None if v is None else float(v)
    if isinstance(sa_type, DateTime):
        if sa_type.timezone:
            return pa.timestamp("us", tz="UTC"), ident
        return pa.timestamp("us"), ident
    if isinstance(sa_type, Date):
        return pa.date32(), ident
    return pa.string(), as_str  # text, uuid, enums, tsvector, ...


# --- writers -------------------------------------------------------------------------------


def _sha256_file(path: Path) -> FileInfo:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return FileInfo(name=path.name, sha256=digest.hexdigest(), bytes=path.stat().st_size)


def _ordered_select(table: Table) -> Any:
    keys = list(table.primary_key.columns) or list(table.columns)
    return select(table).order_by(*keys)


def _stream(conn: Connection, table: Table, batch_size: int) -> Iterable[list[Any]]:
    result = conn.execution_options(stream_results=True, max_row_buffer=batch_size).execute(
        _ordered_select(table)
    )
    for part in result.partitions(batch_size):
        yield list(part)


def _export_table(conn: Connection, table: Table, staging: Path, batch_size: int) -> TableExport:
    columns = list(table.columns)
    converters = [_arrow_column(c.type) for c in columns]
    schema = pa.schema(
        [pa.field(c.name, t, nullable=True) for c, (t, _) in zip(columns, converters, strict=True)]
    )
    pq_path = staging / f"{table.name}.parquet"
    jl_path = staging / f"{table.name}.jsonl"
    rows = 0
    with (
        pq.ParquetWriter(pq_path, schema, compression="zstd") as writer,
        jl_path.open("w", encoding="utf-8") as jl,
    ):
        for batch in _stream(conn, table, batch_size):
            arrays = [
                pa.array([conv(row[i]) for row in batch], type=t)
                for i, (t, conv) in enumerate(converters)
            ]
            writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
            for row in batch:
                record = {c.name: _json_value(row[i]) for i, c in enumerate(columns)}
                jl.write(json.dumps(record, ensure_ascii=False, sort_keys=False) + "\n")
            rows += len(batch)
        if rows == 0:
            writer.write_table(schema.empty_table())
    return TableExport(
        table=table.name, rows=rows, parquet=_sha256_file(pq_path), jsonl=_sha256_file(jl_path)
    )


def _write_blob_manifest(conn: Connection, staging: Path, batch_size: int) -> tuple[int, int]:
    count = total = 0
    result = conn.execution_options(stream_results=True, max_row_buffer=batch_size).execute(
        text("SELECT sha256, uri, size_bytes, mime FROM blobs ORDER BY sha256")
    )
    with (staging / BLOB_MANIFEST).open("w", encoding="utf-8") as fh:
        for part in result.partitions(batch_size):
            for sha, uri, size, mime in part:
                record = {"sha256": sha, "uri": uri, "size_bytes": size, "mime": mime}
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
                total += int(size)
    return count, total


@heavy
def export_all(
    engine: Engine,
    *,
    settings: Settings | None = None,
    day: date | None = None,
    batch_size: int = 5000,
) -> ExportResult:
    """Export every table of the ``public`` schema plus the blob manifest for ``day``
    (default: today, UTC). Refuses to run unless the data-root guard passes."""
    day = day or datetime.now(UTC).date()
    exports = data_dir("exports", settings=settings)
    final = exports / day.isoformat()
    with _staging(exports, day) as staging:
        metadata = MetaData()
        with engine.connect() as conn:
            conn = conn.execution_options(isolation_level="REPEATABLE READ")
            with conn.begin():
                conn.execute(text("SET TRANSACTION READ ONLY"))
                conn.execute(text("SET LOCAL TIME ZONE 'UTC'"))  # deterministic timestamps
                metadata.reflect(conn, schema=None)
                revision = None
                if "alembic_version" in metadata.tables:
                    revision = conn.execute(
                        text("SELECT string_agg(version_num, ',') FROM alembic_version")
                    ).scalar_one_or_none()
                result = ExportResult(directory=final, day=day, alembic_revision=revision)
                for name in sorted(metadata.tables):
                    result.tables[name] = _export_table(
                        conn, metadata.tables[name], staging, batch_size
                    )
                if "blobs" in metadata.tables:
                    result.blob_count, result.blob_bytes = _write_blob_manifest(
                        conn, staging, batch_size
                    )
                    result.blob_manifest = _sha256_file(staging / BLOB_MANIFEST)
        _write_manifest(result, staging)
        _swap_into_place(staging, final, exports)
    return result


def _withheld_training_row(row: Any) -> bool:
    """Whether the owner policy withholds this training row."""
    if not isinstance(row, dict):
        return withholds_premium_body(getattr(row, "meta", None))
    document = row.get("document")
    return withholds_premium_body(row.get("meta")) or (
        isinstance(document, dict) and withholds_premium_body(document.get("meta"))
    )


def _training_row_access(row: dict[str, Any]) -> dict[str, Any]:
    document = row.get("document")
    document = document if isinstance(document, dict) else row
    source = document.get("source")
    license_class = document.get("license_class") or row.get("license_class")
    if not license_class and isinstance(source, dict):
        license_class = source.get("license_class")
    meta = {**(row.get("meta") or {}), **(document.get("meta") or {})}
    access = document.get("full_text_access") or row.get("full_text_access")
    if access is not None:
        meta.setdefault("full_text_access", access)
    return {**row, **document_access_fields(meta, license_class)}


@heavy
def export_training_jsonl(
    rows: Iterable[dict[str, Any]],
    destination: str | Path,
    *,
    frozen_gold_sets: Iterable[Any],
) -> int:
    """Serialize training rows as JSONL after excluding frozen-gold documents and stories.

    ``frozen_gold_sets`` accepts loaded ``EvalSet`` values or paths to frozen eval sets.
    Training dataset builders should use this boundary instead of serializing candidate rows
    directly. The owner policy governs premium-session bodies (:mod:`mi.core.redistribution`).
    The nightly ``export_all`` snapshot is a complete backup under the guarded roots.
    Relative destinations are beneath ``MI_DATA_ROOT/eval``; absolute destinations must be
    beneath the guarded root. Existing frozen gold and symlinked destinations are refused.
    """
    from mi.eval.schema import EvalSet, exclude_gold_documents, load_eval_set, write_eval_artifact

    gold_sets = [
        load_eval_set(value) if isinstance(value, str | Path) else value
        for value in frozen_gold_sets
    ]
    if not gold_sets or any(not isinstance(gold, EvalSet) or not gold.frozen for gold in gold_sets):
        raise ValueError("training export requires at least one frozen eval set")
    filtered_rows = [
        row
        for row in exclude_gold_documents(list(rows), gold_sets)
        if not _withheld_training_row(row)
    ]
    if premium_bodies_allowed():
        filtered_rows = [_training_row_access(row) for row in filtered_rows]
    write_eval_artifact(
        destination,
        "".join(json.dumps(_json_value(row), ensure_ascii=False) + "\n" for row in filtered_rows),
    )
    return len(filtered_rows)


@heavy
def export_dataset(
    engine: Engine,
    *,
    frozen_gold_sets: Iterable[Any],
    settings: Settings | None = None,
    test_fraction: float = 0.2,
) -> Path:
    """Publish an immutable Q5 training generation, including card and integrity manifest.

    Reuses the nightly snapshot's isolation, guarded staging, lock, fsync and atomic
    installation. A content hash versions the *entire* generation; identical inputs
    reuse verified bytes, and a failure cannot replace any previous generation.
    """
    from sqlalchemy.orm import Session

    from mi.dataset.build import assemble, canonical, frozen_sets

    root = check_data_root(settings)
    gold = frozen_sets(frozen_gold_sets, root=root)
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    # Reject even in-root symlinks: exports must not redirect, replace or chmod an
    # unrelated directory. No arbitrary destination argument is accepted.
    parent = root
    for component in ("exports", "dataset", "v1"):
        parent /= component
        if parent.is_symlink():
            raise DataRootError(f"dataset directory must not contain symlinks: {parent}")
    exports = data_dir("exports", "dataset", "v1", settings=settings)
    exports.chmod(0o700)
    with _staging(exports, datetime.now(UTC).date()) as staging:
        staging.chmod(0o700)
        with (
            engine.connect().execution_options(isolation_level="REPEATABLE READ") as conn,
            conn.begin(),
        ):
            conn.execute(text("SET TRANSACTION READ ONLY"))
            conn.execute(text("SET LOCAL TIME ZONE 'UTC'"))
            revision = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
            with Session(bind=conn, autoflush=False) as session:
                records, card = assemble(session, gold, test_fraction=test_fraction)
        files = {}
        for name, content in (
            ("dataset.jsonl", "".join(canonical(record) + "\n" for record in records)),
            ("dataset_card.json", canonical(card) + "\n"),
        ):
            path = staging / name
            path.write_text(content, encoding="utf-8")
            path.chmod(0o600)
            files[name] = vars(_sha256_file(path))
        manifest = {
            "contract": "mi.dataset",
            "schema_version": 1,
            "alembic_revision": revision,
            "records": len(records),
            "files": files,
        }
        identity = hashlib.sha256(canonical(manifest).encode()).hexdigest()
        manifest["dataset_id"] = identity
        manifest_path = staging / "manifest.json"
        manifest_path.write_text(canonical(manifest) + "\n", encoding="utf-8")
        manifest_path.chmod(0o600)
        final = exports / identity
        if final.is_symlink():
            raise DataRootError("dataset generation must not be a symlink")
        if final.exists():
            for name in ("dataset.jsonl", "dataset_card.json", "manifest.json"):
                existing = final / name
                if (
                    existing.is_symlink()
                    or not existing.is_file()
                    or _sha256_file(existing).sha256 != _sha256_file(staging / name).sha256
                ):
                    raise ValueError(f"dataset integrity mismatch: {existing}")
        else:
            _swap_into_place(staging, final, exports)
    return final


def _write_manifest(result: ExportResult, staging: Path) -> None:
    manifest = {
        "format_version": FORMAT_VERSION,
        "day": result.day.isoformat(),
        "created_at": datetime.now(UTC).isoformat(),
        "alembic_revision": result.alembic_revision,
        "tables": {
            name: {
                "rows": t.rows,
                "parquet": vars(t.parquet),
                "jsonl": vars(t.jsonl),
            }
            for name, t in result.tables.items()
        },
        "blob_manifest": (
            {
                **vars(result.blob_manifest),
                "blobs": result.blob_count,
                "total_bytes": result.blob_bytes,
            }
            if result.blob_manifest
            else None
        ),
    }
    path = staging / MANIFEST
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# --- installing an export ------------------------------------------------------------------


@contextmanager
def _staging(exports: Path, day: date) -> Iterator[Path]:
    """A new staging directory for ``day``, deleted on the way out: by then it has been
    installed, or it holds the export that was replaced or never finished.

    Holds an exclusive lock on ``exports/`` throughout (the kernel drops it if the process
    dies), so only one export runs at a time and the leftovers of killed runs, removed first,
    cannot include a live run's staging directory."""
    fd = os.open(exports, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _remove_leftovers(exports)
        staging = exports / f".{day.isoformat()}.partial-{uuid.uuid4().hex}"
        staging.mkdir()
        try:
            yield staging
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    finally:
        os.close(fd)


def _remove_leftovers(exports: Path) -> None:
    """Delete what killed runs left behind: staging directories holding an unfinished export
    or one that was replaced. Dated directories are never touched. Caller holds the lock."""
    for leftover in exports.glob(".*.partial-*"):
        log.warning("removing %s, left behind by an interrupted export", leftover)
        shutil.rmtree(leftover, ignore_errors=True)


def _swap_into_place(staging: Path, final: Path, exports: Path) -> None:
    """Install the finished export ``staging`` at ``final`` without ``final`` ever going
    missing: the day's first export is renamed into place, a re-run is exchanged with the
    previous export in one atomic step. That rename or exchange is the commit point; after
    it ``staging`` holds the replaced export (if any), which is then deleted."""
    for path in staging.iterdir():
        _fsync(path)  # the new export is on disk before it is installed
    _fsync(staging)
    try:
        staging.rename(final)
    except OSError as exc:
        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            raise
        _exchange(staging, final)  # final holds an export: swap, never remove
    _fsync(exports)
    shutil.rmtree(staging, ignore_errors=True)


_RENAME_SWAP = 0x2  # macOS <stdio.h>, renamex_np(2)
_RENAME_EXCHANGE = 0x2  # Linux <linux/fs.h>, renameat2(2)
_AT_FDCWD = -100  # Linux <fcntl.h>


def _exchange(a: Path, b: Path) -> None:
    """Atomically swap two existing paths: ``renamex_np(RENAME_SWAP)`` on macOS (APFS),
    ``renameat2(RENAME_EXCHANGE)`` on Linux. Raises OSError where the file system cannot."""
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    src, dst = os.fsencode(a), os.fsencode(b)
    if sys.platform == "darwin":
        fn = libc.renamex_np
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        args: tuple[Any, ...] = (src, dst, _RENAME_SWAP)
    else:
        fn = getattr(libc, "renameat2", None)
        if fn is None:
            raise OSError(errno.ENOSYS, "renameat2 is not available", str(b))
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        args = (_AT_FDCWD, src, _AT_FDCWD, dst, _RENAME_EXCHANGE)
    fn.restype = ctypes.c_int
    if fn(*args) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(a), None, str(b))


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
