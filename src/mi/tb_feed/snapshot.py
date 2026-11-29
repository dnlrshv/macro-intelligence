"""Q7 snapshots over the existing MI stores; no ingestion or scoring is performed here."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import Engine, select, text

from mi.core.doc_time import effective_availability, parse_timestamp_with_provenance
from mi.core.guard import DataRootError, data_dir
from mi.core.redistribution import withholds_premium_body
from mi.core.settings import Settings
from mi.db import export as db_export
from mi.db.models import (
    Annotation,
    AnnotationEntity,
    DisclosureScore,
    Document,
    ExtractionRun,
    Source,
)
from mi.edisclosure.scorer import compute_disclosure_input_signature
from mi.ops.window import heavy

CONTRACT = "mi.tb-feed"
VERSION = 1
TABLES = ("documents", "annotations", "annotation_entities", "disclosure_scores", "stories")
SCHEMA = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("document_id", pa.string()),
        pa.field("content_version", pa.int32()),
        pa.field("available_at", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("payload", pa.large_string(), nullable=False),
    ]
)
CHANGE_SCHEMA = pa.schema(
    [
        pa.field("table", pa.string(), nullable=False),
        pa.field("operation", pa.string(), nullable=False),
        *[pa.field(f.name, f.type, nullable=f.nullable or f.name == "payload") for f in SCHEMA],
    ]
)
TOKEN = re.compile(r"v1:(\d{4}-\d{2}-\d{2}):([0-9a-f]{64})\Z")
SOURCE_FIELDS = ("id", "slug", "name", "url", "source_type", "region_tags", "tier", "license_class")
RUN_FIELDS = (
    "id",
    "task",
    "provider",
    "mode",
    "model",
    "prompt_sha",
    "schema_version",
    "provenance",
    "created_at",
)


def _json(value: Any) -> str:
    return json.dumps(
        db_export._json_value(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("as_of must include a timezone")
    return value.astimezone(UTC)


def _row(model: Any) -> dict[str, Any]:
    return {
        column.name: getattr(model, column.name)
        for column in model.__table__.columns
        if column.name != "tsv"
    }


def _record(
    key: Any, document_id: Any, version: int | None, available: datetime, payload: Any
) -> dict[str, Any]:
    return {
        "id": str(key),
        "document_id": str(document_id) if document_id else None,
        "content_version": version,
        "available_at": available,
        "payload": _json(payload),
    }


def _eligible(doc: Document, source: Source) -> bool:
    if withholds_premium_body(doc.meta):
        return False
    russian = (
        (doc.lang or "").lower().split("-")[0] == "ru"
        or bool({tag.lower() for tag in source.region_tags} & {"ru", "russia"})
        or source.config.get("russian_feed") is True
    )
    return russian and (
        doc.doc_type in {"news", "disclosure"}
        or source.source_type in {"rss", "telegram", "edisclosure"}
    )


def _document_available(doc: Document, source: Source) -> datetime:
    # Current metadata/text cannot be reconstructed as an earlier version. Be conservative
    # about mutable row metadata too; Q1a revision entries do not contain historical text.
    candidates = [
        effective_availability(doc).prospective_available_at,
        doc.created_at,
        doc.updated_at,
        source.updated_at,
    ]
    for revision in doc.meta.get("revisions", []):
        stamp = parse_timestamp_with_provenance(revision.get("superseded_at"))
        if stamp is not None:
            candidates.append(stamp.value)
    return max(candidates)


def _collect(engine: Engine, as_of: datetime) -> tuple[dict[str, list[dict[str, Any]]], str]:
    from sqlalchemy.orm import Session

    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in TABLES}
    docs: dict[Any, tuple[Document, datetime]] = {}
    annotations: dict[Any, tuple[Annotation, datetime]] = {}
    stories: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with (
        engine.connect().execution_options(isolation_level="REPEATABLE READ") as conn,
        conn.begin(),
    ):
        conn.execute(text("SET TRANSACTION READ ONLY"))
        conn.execute(text("SET LOCAL TIME ZONE 'UTC'"))
        revision = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        with Session(bind=conn, autoflush=False) as session:
            for doc, source in session.execute(
                select(Document, Source).join(Source, Document.source_id == Source.id)
            ):
                if not _eligible(doc, source):
                    continue
                available = _document_available(doc, source)
                if available > as_of:
                    continue
                payload = _row(doc)
                payload["source"] = {key: getattr(source, key) for key in SOURCE_FIELDS}
                payload["anchors_next_session_open"] = effective_availability(
                    doc
                ).anchors_next_session_open
                rows["documents"].append(
                    _record(doc.id, doc.id, doc.content_version, available, payload)
                )
                docs[doc.id] = doc, available
                story = doc.story_cluster_id or f"document:{doc.id}"
                stories[story].append(
                    {
                        "document_id": str(doc.id),
                        "content_version": doc.content_version,
                        "available_at": available,
                    }
                )

            for ann, run in session.execute(
                select(Annotation, ExtractionRun).join(
                    ExtractionRun, Annotation.extraction_run_id == ExtractionRun.id
                )
            ):
                if ann.document_id not in docs:
                    continue
                doc, doc_available = docs[ann.document_id]
                available = max(doc_available, ann.created_at, run.created_at)
                if ann.content_version != doc.content_version or available > as_of:
                    continue
                payload = _row(ann)
                # Raw batch outputs can contain unrelated documents. Only include this
                # annotation's stored payload and run provenance, never the whole batch.
                payload["run"] = {key: getattr(run, key) for key in RUN_FIELDS}
                rows["annotations"].append(
                    _record(ann.id, doc.id, doc.content_version, available, payload)
                )
                annotations[ann.id] = ann, available

            for entity in session.scalars(select(AnnotationEntity)):
                if entity.annotation_id not in annotations:
                    continue
                ann, ann_available = annotations[entity.annotation_id]
                available = max(ann_available, entity.created_at)
                if available <= as_of:
                    rows["annotation_entities"].append(
                        _record(
                            entity.id, ann.document_id, ann.content_version, available, _row(entity)
                        )
                    )

            for score in session.scalars(select(DisclosureScore)):
                if score.document_id not in docs:
                    continue
                doc, doc_available = docs[score.document_id]
                signature = compute_disclosure_input_signature(
                    title=doc.title or str(doc.meta.get("title") or ""),
                    summary=str(doc.meta.get("summary") or ""),
                    body=str(doc.meta.get("body") or ""),
                    filing_type=str(doc.meta.get("filing_type") or score.filing_type),
                    scorer=score.scorer,
                    scorer_version=score.scorer_version,
                )
                available = max(doc_available, score.created_at)
                if signature != score.input_signature or available > as_of:
                    continue
                rows["disclosure_scores"].append(
                    _record(score.id, doc.id, doc.content_version, available, _row(score))
                )

    for key, sightings in stories.items():
        sightings.sort(key=lambda sighting: sighting["document_id"])
        rows["stories"].append(
            _record(
                key,
                None,
                None,
                max(s["available_at"] for s in sightings),
                {
                    "sightings": sightings,
                    "first_available_at": min(s["available_at"] for s in sightings),
                },
            )
        )
    for records in rows.values():
        records.sort(key=lambda row: row["id"])
    return rows, revision


def _watermark(manifest: dict[str, Any]) -> str:
    content = {key: value for key, value in manifest.items() if key != "watermark"}
    return f"v1:{manifest['day']}:{hashlib.sha256(_json(content).encode()).hexdigest()}"


def _token_path(root: Path, watermark: str) -> Path:
    match = TOKEN.fullmatch(watermark)
    if match is None:
        raise ValueError("invalid v1 watermark")
    date.fromisoformat(match[1])
    path = root / match[1] / match[2]
    if not path.resolve().is_relative_to(root.resolve()):
        raise DataRootError("snapshot watermark escapes the data root")
    return path


def _changes(
    base: dict[str, list[dict[str, Any]]], current: dict[str, list[dict[str, Any]]], as_of: datetime
) -> list[dict[str, Any]]:
    changes = []
    for name in TABLES:
        old = {row["id"]: row for row in base[name]}
        new = {row["id"]: row for row in current[name]}
        for key in sorted(old.keys() | new.keys()):
            if key not in new:
                changes.append(
                    {
                        "table": name,
                        "operation": "delete",
                        **old[key],
                        "available_at": as_of,
                        "payload": None,
                    }
                )
            elif old.get(key) != new[key]:
                changes.append({"table": name, "operation": "upsert", **new[key]})
    return changes


@heavy
def export_snapshot(
    engine: Engine,
    *,
    settings: Settings | None = None,
    as_of: datetime | None = None,
    since: str | None = None,
) -> Path:
    """Install a complete immutable snapshot and optional delta under the guarded root.

    ``since`` names any retained snapshot, not an event timestamp. Comparing complete
    visible states catches ties, late commits, revisions and metadata-only changes.
    """
    as_of = _utc(as_of or datetime.now(UTC))
    if as_of > datetime.now(UTC):
        raise ValueError("as_of cannot be in the future")
    root = data_dir("exports", "tb-feed", "v1", settings=settings)
    base = None
    if since is not None:
        previous = _token_path(root, since)
        manifest = verify_snapshot(previous)
        if manifest["watermark"] != since:
            raise ValueError("base watermark mismatch")
        if datetime.fromisoformat(manifest["as_of"]) > as_of:
            raise ValueError("cannot rewind an incremental feed")
        base = _read_tables(previous)
    day = as_of.date()
    parent = data_dir("exports", "tb-feed", "v1", day.isoformat(), settings=settings)
    # Keep the feed private even under a permissive shell umask. All writes use db.export's
    # locked staging / fsync / atomic rename lifecycle; existing generations are immutable.
    root.chmod(0o700)
    parent.chmod(0o700)
    with db_export._staging(parent, day) as staging:
        staging.chmod(0o700)
        rows, revision = _collect(engine, as_of)
        files = {}
        for name in TABLES:
            path = staging / f"{name}.parquet"
            pq.write_table(
                pa.Table.from_pylist(rows[name], schema=SCHEMA), path, compression="zstd"
            )
            path.chmod(0o600)
            files[name] = {**vars(db_export._sha256_file(path)), "rows": len(rows[name])}
        delta = None
        if base is not None:
            changes = _changes(base, rows, as_of)
            path = staging / "changes.parquet"
            pq.write_table(
                pa.Table.from_pylist(changes, schema=CHANGE_SCHEMA), path, compression="zstd"
            )
            path.chmod(0o600)
            delta = {
                **vars(db_export._sha256_file(path)),
                "rows": len(changes),
                "base_watermark": since,
            }
        manifest = {
            "contract": CONTRACT,
            "schema_version": VERSION,
            "complete": True,
            "day": day.isoformat(),
            "as_of": as_of.isoformat(),
            "alembic_revision": revision,
            "tables": files,
            "delta": delta,
        }
        manifest["watermark"] = _watermark(manifest)
        path = staging / "manifest.json"
        path.write_text(_json(manifest) + "\n", encoding="utf-8")
        path.chmod(0o600)
        final = _token_path(root, manifest["watermark"])
        if final.exists():
            verify_snapshot(final)
        else:
            db_export._swap_into_place(staging, final, parent)
    return final


def verify_snapshot(directory: Path) -> dict[str, Any]:
    """Verify a locally copied snapshot without MI, a DB, blobs or network access."""
    directory = Path(directory)
    if (directory / "manifest.json").is_symlink():
        raise ValueError("snapshot manifest escapes directory")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("contract") != CONTRACT or manifest.get("schema_version") != VERSION:
        raise ValueError("unsupported feed contract/version")
    if manifest.get("complete") is not True or set(manifest.get("tables", {})) != set(TABLES):
        raise ValueError("incomplete feed snapshot")
    if manifest.get("watermark") != _watermark(manifest):
        raise ValueError("manifest watermark integrity mismatch")
    as_of = _utc(datetime.fromisoformat(manifest["as_of"]))
    if (
        manifest["day"] != as_of.date().isoformat()
        or TOKEN.fullmatch(manifest["watermark"]) is None
    ):
        raise ValueError("invalid snapshot day/watermark")
    entries = [(f"{name}.parquet", info, SCHEMA) for name, info in manifest["tables"].items()]
    if manifest.get("delta") is not None:
        delta = manifest["delta"]
        if TOKEN.fullmatch(delta["base_watermark"]) is None:
            raise ValueError("invalid base watermark")
        entries.append(("changes.parquet", delta, CHANGE_SCHEMA))
    for name, info, schema in entries:
        if info["name"] != name:
            raise ValueError("invalid snapshot filename")
        path = directory / name
        if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("snapshot file escapes directory")
        actual = db_export._sha256_file(path)
        if actual.sha256 != info["sha256"] or actual.bytes != info["bytes"]:
            raise ValueError(f"integrity mismatch: {name}")
        table = pq.read_table(path)
        if table.num_rows != info["rows"] or not table.schema.equals(schema):
            raise ValueError(f"schema/count mismatch: {name}")
        keys = set()
        for row in table.to_pylist():
            if name == "changes.parquet" and (
                row["table"] not in TABLES
                or row["operation"] not in {"upsert", "delete"}
                or (row["payload"] is None) != (row["operation"] == "delete")
            ):
                raise ValueError("invalid delta operation")
            key = (row.get("table"), row["id"])
            if key in keys or row["available_at"] > as_of:
                raise ValueError(f"duplicate key or future availability: {name}")
            keys.add(key)
    return manifest


def _read_tables(directory: Path) -> dict[str, list[dict[str, Any]]]:
    return {name: pq.read_table(directory / f"{name}.parquet").to_pylist() for name in TABLES}


def read_snapshot(directory: Path) -> dict[str, list[dict[str, Any]]]:
    """Read a verified, self-contained snapshot. Payload fields are JSON strings."""
    verify_snapshot(directory)
    return _read_tables(directory)


def read_changes(directory: Path, *, since: str) -> list[dict[str, Any]]:
    """Return a verified delta only when it starts at the consumer's exact checkpoint."""
    manifest = verify_snapshot(directory)
    if manifest["delta"] is None or manifest["delta"]["base_watermark"] != since:
        raise ValueError(
            "delta does not start at the consumer watermark; bootstrap the full snapshot"
        )
    return pq.read_table(directory / "changes.parquet").to_pylist()
