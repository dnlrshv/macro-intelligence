"""Read-only access to the trading-bot DuckDB serving clone.

The clone is opened with ``read_only=True`` and only ever ``SELECT``-ed from. The old
collector keeps writing to the original archive, so this importer must never write to it.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb


@dataclass
class LegacyChunk:
    chunk_id: str
    chunk_index: int
    section_id: str | None
    text: str
    updated_at: datetime | None = None


@dataclass
class LegacySection:
    section_id: str
    section_index: int
    heading: str | None
    text: str
    start_char: int | None = None
    end_char: int | None = None


@dataclass
class LegacyDocument:
    """One ``research_documents`` row joined with its processed (parsed + chunked) record."""

    source_id: str
    content_hash: str
    local_path: str
    size_bytes: int | None
    document_kind: str
    title: str | None
    provider_document_id: str | None
    source_url: str | None
    published_at: datetime | None
    collected_at: datetime
    first_collected_at: datetime | None
    raw_metadata: dict[str, Any]
    updated_at: datetime | None
    # research_doc_documents (None when the document was never processed)
    processed: dict[str, Any] | None = None
    sections: list[LegacySection] = field(default_factory=list)
    chunks: list[LegacyChunk] = field(default_factory=list)

    @property
    def is_primary(self) -> bool:
        """True for the row that owns the processed record (and so the chunks).

        One blob can be collected by several sources; the legacy processed record is keyed
        by content hash and belongs to the first of them.
        """
        return self.processed is not None and self.processed["source_id"] == self.source_id


_DOC_SQL = """
SELECT d.source_id, d.content_hash, d.local_path, d.size_bytes, d.document_kind, d.title,
       d.provider_document_id, d.source_url, d.published_at, d.collected_at,
       d.first_collected_at, d.raw_metadata_json, d.updated_at
FROM research_documents d
WHERE coalesce(d.first_collected_at, d.collected_at) >= ?
  AND (d.source_id, d.content_hash) > (?, ?)
ORDER BY d.source_id, d.content_hash
LIMIT ?
"""


@contextmanager
def open_clone(path: Path) -> Iterator[LegacyClone]:
    if not path.is_file():
        raise FileNotFoundError(f"DuckDB clone not found: {path}")
    connection = duckdb.connect(str(path), read_only=True)
    try:
        yield LegacyClone(connection)
    finally:
        connection.close()


class LegacyClone:
    def __init__(self, connection: duckdb.DuckDBPyConnection) -> None:
        self._con = connection
        self._tables = {
            row[0]
            for row in connection.execute(
                "SELECT table_name FROM information_schema.tables"
            ).fetchall()
        }
        for required in ("research_documents",):
            if required not in self._tables:
                raise ValueError(f"not a legacy research clone: no {required} table")

    def _rows(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        cursor = self._con.execute(sql, params or [])
        names = [column[0] for column in cursor.description]
        return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]

    def has(self, table: str) -> bool:
        return table in self._tables

    def count(self, since: datetime) -> int:
        row = self._con.execute(
            "SELECT count(*) FROM research_documents"
            " WHERE coalesce(first_collected_at, collected_at) >= ?",
            [since],
        ).fetchone()
        return int(row[0]) if row else 0

    def orphan_processed_count(self) -> int:
        """Processed records that have no ``research_documents`` row (not importable)."""
        if not self.has("research_doc_documents"):
            return 0
        row = self._con.execute(
            "SELECT count(*) FROM research_doc_documents p WHERE NOT EXISTS"
            " (SELECT 1 FROM research_documents d WHERE d.content_hash = p.content_hash)"
        ).fetchone()
        return int(row[0]) if row else 0

    def source_rows(self) -> dict[str, dict[str, Any]]:
        if not self.has("research_sources"):
            return {}
        return {row["source_id"]: row for row in self._rows("SELECT * FROM research_sources")}

    def source_facts(self) -> dict[str, tuple[list[int], list[str]]]:
        """Per source: tiers and languages seen on processed documents."""
        facts: dict[str, tuple[list[int], list[str]]] = {}
        if not self.has("research_doc_documents"):
            return facts
        for row in self._rows(
            "SELECT source_id, source_tier, language, count(*) AS n FROM research_doc_documents"
            " GROUP BY ALL ORDER BY n DESC"
        ):
            tiers, languages = facts.setdefault(row["source_id"], ([], []))
            if row["source_tier"] is not None:
                tiers.append(int(row["source_tier"]))
            if row["language"]:
                languages.extend([row["language"]] * int(row["n"]))
        return facts

    def source_ids(self, since: datetime) -> list[str]:
        rows = self._con.execute(
            "SELECT DISTINCT source_id FROM research_documents"
            " WHERE coalesce(first_collected_at, collected_at) >= ? ORDER BY 1",
            [since],
        ).fetchall()
        return [row[0] for row in rows]

    def documents(self, since: datetime, batch_size: int) -> Iterator[list[LegacyDocument]]:
        """Batches of documents in a stable (source_id, content_hash) order (keyset paged)."""
        after = ("", "")
        while True:
            rows = self._con.execute(_DOC_SQL, [since, *after, batch_size]).fetchall()
            if not rows:
                return
            docs = [_document(row) for row in rows]
            self._attach_processed(docs)
            yield docs
            after = (docs[-1].source_id, docs[-1].content_hash)

    def _attach_processed(self, docs: list[LegacyDocument]) -> None:
        if not self.has("research_doc_documents"):
            return
        hashes = sorted({doc.content_hash for doc in docs})
        placeholders = ", ".join("?" for _ in hashes)
        processed = {
            row["content_hash"]: row
            for row in self._rows(
                f"SELECT * FROM research_doc_documents WHERE content_hash IN ({placeholders})",
                hashes,
            )
        }
        by_document_id: dict[str, list[LegacyDocument]] = {}
        for doc in docs:
            doc.processed = processed.get(doc.content_hash)
            if doc.processed is not None and doc.is_primary:
                by_document_id.setdefault(doc.processed["document_id"], []).append(doc)
        if not by_document_id:
            return
        ids = sorted(by_document_id)
        id_placeholders = ", ".join("?" for _ in ids)
        if self.has("research_doc_sections"):
            for row in self._rows(
                "SELECT section_id, document_id, section_index, heading, text, start_char,"
                f" end_char FROM research_doc_sections WHERE document_id IN ({id_placeholders})"
                " ORDER BY document_id, section_index",
                ids,
            ):
                for doc in by_document_id[row["document_id"]]:
                    doc.sections.append(
                        LegacySection(
                            row["section_id"],
                            row["section_index"],
                            row["heading"],
                            row["text"],
                            row["start_char"],
                            row["end_char"],
                        )
                    )
        if self.has("research_doc_chunks"):
            for row in self._rows(
                "SELECT chunk_id, document_id, chunk_index, section_id, text, updated_at"
                f" FROM research_doc_chunks WHERE document_id IN ({id_placeholders})"
                " ORDER BY document_id, chunk_index",
                ids,
            ):
                for doc in by_document_id[row["document_id"]]:
                    doc.chunks.append(
                        LegacyChunk(
                            row["chunk_id"],
                            row["chunk_index"],
                            row["section_id"],
                            row["text"],
                            row["updated_at"],
                        )
                    )


def _document(row: tuple[Any, ...]) -> LegacyDocument:
    return LegacyDocument(
        source_id=row[0],
        content_hash=row[1],
        local_path=row[2],
        size_bytes=row[3],
        document_kind=row[4],
        title=row[5],
        provider_document_id=row[6],
        source_url=row[7],
        published_at=row[8],
        collected_at=row[9],
        first_collected_at=row[10],
        raw_metadata=_json_object(row[11]),
        updated_at=row[12],
    )


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}
