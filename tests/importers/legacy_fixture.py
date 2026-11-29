"""A tiny trading-bot archive: DuckDB serving clone, raw blobs, parsed output and config.

Column names follow ``ingestion/research_documents`` in trading-bot (``db.py`` and
``processing_migrations.py``); only the columns the importer reads are populated.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import duckdb

NOW = datetime(2026, 10, 28, 12, 0, 0)

SOURCES_YAML = """\
defaults:
  enabled: false
  language: en
sources:
  - source_id: cbr_analytics
    provider: CBR
    display_name: Bank of Russia analytics and reports
    source_type: web
    access_mode: public_http
    enabled: true
    base_url: https://www.cbr.ru/analytics/
    country: RU
    language: en
    tags: [macro, russia, central_bank]
  - source_id: aton
    provider: ATON
    display_name: ATON - Russian equity research
    source_type: web
    access_mode: authenticated_manual
    base_url: https://www.aton.ru/expertise/
    country: RU
    language: ru
    tags: [russia, broker, equity, paywall]
"""

PROCESSING_YAML = """\
source_tiers:
  cbr_analytics: 1
  aton: 2
  broken_entry: 9
"""


def sha(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


@dataclass
class Doc:
    source_id: str
    label: str
    title: str = "Untitled"
    kind: str = "pdf"
    published_at: datetime | None = None
    collected_at: datetime = datetime(2026, 6, 10, 8, 0)  # re-collected after first sight
    first_collected_at: datetime | None = datetime(2026, 5, 20, 8, 0)
    size_bytes: int | None = 100
    url: str | None = None
    # processed record; None = never parsed
    paragraphs: list[str] | None = None
    heading: str = "Overview"
    publication_date: datetime | None = None
    publication_confidence: float | None = None
    language: str | None = "en"
    source_tier: int = 1
    write_parsed: bool = True
    write_sections: bool = True
    chunk_texts: list[str] | None = None  # default: one chunk per paragraph pair
    extra_chunks: list[str] = field(default_factory=list)

    @property
    def content_hash(self) -> str:
        return sha(self.label)

    @property
    def local_path(self) -> str:
        h = self.content_hash
        return f"{h[:2]}/{h[2:4]}/{h}"


def clean_text(doc: Doc) -> str:
    return "\n\n".join([doc.heading, *(doc.paragraphs or [])])


DEFAULT_DOCS = [
    # A: fully processed, high-confidence parsed date, chunks match the text
    Doc(
        "cbr_analytics",
        "a",
        title="Inflation report",
        url="https://www.cbr.ru/a.pdf",
        published_at=datetime(2026, 5, 19, 0, 0),
        paragraphs=["Inflation slowed to 8.1 percent.", "The key rate stays at 16 percent."],
        publication_date=datetime(2026, 5, 19, 9, 30),
        publication_confidence=1.0,
        chunk_texts=[
            "Overview\n\nInflation slowed to 8.1 percent.",
            "The key rate stays at 16 percent.",
            "Table 1\n\nCPI | 8.1",  # a table chunk: not a substring of the text
        ],
    ),
    # B: year-0001 publication date
    Doc(
        "cbr_analytics",
        "b",
        title="Broken date",
        published_at=datetime(1, 1, 1),
        paragraphs=["Paragraph of B."],
        publication_confidence=0.9,
        publication_date=datetime(1, 1, 1),
    ),
    # C: far-future date, no parsed record
    Doc("aton", "c", title="Future date", published_at=datetime(2099, 1, 1), size_bytes=None),
    # D: pre-1990 date
    Doc("aton", "d", title="Old date", published_at=datetime(1985, 6, 1)),
    # E: plain collector date, unprocessed
    Doc("cbr_analytics", "e", title="Collector date", published_at=datetime(2026, 5, 18, 0, 0)),
    # F: same blob as A seen by a second source
    Doc(
        "aton",
        "a",
        title="Inflation report (aton copy)",
        paragraphs=["Inflation slowed to 8.1 percent.", "The key rate stays at 16 percent."],
    ),
    # G: valid-looking date that is long after first collection (DB constraint territory)
    Doc(
        "cbr_analytics",
        "g",
        title="Late date",
        published_at=datetime(2026, 9, 1),
        first_collected_at=datetime(2026, 5, 20, 8, 0),
    ),
    # H: unknown source id (not in yaml) whose parsed output is not reachable
    Doc(
        "tg_unlisted",
        "h",
        title="Telegram post",
        kind="html",
        paragraphs=["Post body."],
        language="ru",
        source_tier=2,
        write_parsed=False,
        first_collected_at=None,
        collected_at=datetime(2026, 6, 1, 9, 0),
    ),
    # I: no date anywhere, collected long before the others (excluded by --since)
    Doc(
        "cbr_analytics",
        "i",
        title="Ancient",
        collected_at=datetime(2025, 1, 1, 0, 0),
        first_collected_at=datetime(2025, 1, 1, 0, 0),
    ),
]


@dataclass
class Fixture:
    duckdb: Path
    archive_root: Path
    config_dir: Path
    docs: list[Doc]

    def parsed_dir(self, doc: Doc) -> Path:
        return self.archive_root / "parsed" / doc.content_hash / "parser=pdf" / "version=1"

    def blob_path(self, label: str) -> Path:
        """Where the raw blob of ``label`` belongs (the fixture writes no raw blobs)."""
        h = sha(label)
        return self.archive_root / h[:2] / h[2:4] / h


def _article(doc: Doc) -> dict:
    text = clean_text(doc)
    return {
        "schema_version": 1,
        "title": doc.title,
        "sections": [
            {
                "heading": doc.heading,
                "page_span": {"start": 1, "end": 1},
                "blocks": [
                    {"type": "paragraph", "text": p, "page_span": {"start": 1, "end": 1}}
                    for p in doc.paragraphs or []
                ],
            }
        ],
        "links": [],
        "parse_confidence": 0.9,
        "clean_text_hash": hashlib.sha256(text.encode()).hexdigest(),
        "metadata": {"language": doc.language, "authors": ["Research Dept"]},
    }


def write_parsed(fx: Fixture, doc: Doc) -> None:
    out = fx.parsed_dir(doc)
    out.mkdir(parents=True, exist_ok=True)
    (out / "article.json").write_text(json.dumps(_article(doc)), encoding="utf-8")
    (out / "article.md").write_text(f"# {doc.title}\n\n{clean_text(doc)}\n", encoding="utf-8")


def build(root: Path, docs: list[Doc] | None = None) -> Fixture:
    docs = list(DEFAULT_DOCS) if docs is None else docs
    archive = root / "archive"
    config = root / "config"
    archive.mkdir()
    config.mkdir()
    (config / "research_document_sources.yaml").write_text(SOURCES_YAML)
    (config / "research_processing.yaml").write_text(PROCESSING_YAML)
    fx = Fixture(root / "research_documents.duckdb", archive, config, docs)

    con = duckdb.connect(str(fx.duckdb))
    con.execute(
        """CREATE TABLE research_sources (
            source_id VARCHAR PRIMARY KEY, provider VARCHAR NOT NULL, display_name VARCHAR NOT NULL,
            source_type VARCHAR NOT NULL, access_mode VARCHAR NOT NULL, enabled BOOLEAN NOT NULL,
            base_url VARCHAR, country VARCHAR, language VARCHAR, tags_json VARCHAR NOT NULL)"""
    )
    con.execute(
        """CREATE TABLE research_documents (
            source_id VARCHAR NOT NULL, content_hash VARCHAR NOT NULL, local_path VARCHAR NOT NULL,
            size_bytes BIGINT, document_kind VARCHAR NOT NULL, title VARCHAR,
            provider_document_id VARCHAR, source_url VARCHAR, published_at TIMESTAMP,
            collected_at TIMESTAMP NOT NULL, first_collected_at TIMESTAMP,
            raw_metadata_json VARCHAR NOT NULL, updated_at TIMESTAMP NOT NULL,
            PRIMARY KEY (source_id, content_hash))"""
    )
    con.execute(
        """CREATE TABLE research_doc_documents (
            document_id VARCHAR PRIMARY KEY, content_hash VARCHAR NOT NULL UNIQUE,
            source_id VARCHAR NOT NULL, source_tier INTEGER NOT NULL, status VARCHAR NOT NULL,
            document_type VARCHAR, title VARCHAR, authors_json VARCHAR NOT NULL DEFAULT '[]',
            published_at TIMESTAMP, publication_date TIMESTAMP,
            publication_date_confidence DOUBLE, language VARCHAR, canonical_uri VARCHAR,
            source_uri VARCHAR, storage_uri VARCHAR, parsed_uri VARCHAR,
            first_collected_at TIMESTAMP,
            availability_quality VARCHAR NOT NULL DEFAULT 'reconstructed', summary VARCHAR,
            observed_source_ids_json VARCHAR NOT NULL DEFAULT '[]',
            created_at TIMESTAMP NOT NULL, updated_at TIMESTAMP NOT NULL)"""
    )
    con.execute(
        """CREATE TABLE research_doc_sections (
            section_id VARCHAR PRIMARY KEY, document_id VARCHAR NOT NULL,
            section_index INTEGER NOT NULL, heading VARCHAR, section_type VARCHAR DEFAULT 'body',
            text VARCHAR NOT NULL, start_char INTEGER, end_char INTEGER,
            updated_at TIMESTAMP NOT NULL)"""
    )
    con.execute(
        """CREATE TABLE research_doc_chunks (
            chunk_id VARCHAR PRIMARY KEY, document_id VARCHAR NOT NULL,
            chunk_index INTEGER NOT NULL, section_id VARCHAR, text VARCHAR NOT NULL,
            retrieval_role VARCHAR NOT NULL DEFAULT 'pending', status VARCHAR NOT NULL DEFAULT 'structured',
            updated_at TIMESTAMP NOT NULL)"""
    )
    seen_hashes: set[str] = set()
    for doc in docs:
        insert_doc(con, fx, doc, primary=doc.content_hash not in seen_hashes)
        seen_hashes.add(doc.content_hash)
    con.close()
    return fx


def insert_doc(con: duckdb.DuckDBPyConnection, fx: Fixture, doc: Doc, *, primary: bool) -> None:
    h = doc.content_hash
    con.execute(
        "INSERT INTO research_documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            doc.source_id,
            h,
            doc.local_path,
            doc.size_bytes,
            doc.kind,
            doc.title,
            None,
            doc.url,
            doc.published_at,
            doc.collected_at,
            doc.first_collected_at,
            json.dumps({"origin": "fixture"}),
            doc.collected_at,
        ],
    )
    if doc.paragraphs is None or not primary:
        return
    document_id = f"doc-{doc.source_id}-{doc.label}"
    parsed_uri = (
        "file:///Volumes/old-archive/research/parsed/"
        + h
        + "/"
        + quote("parser=pdf")
        + "/"
        + quote("version=1")
    )
    con.execute(
        "INSERT INTO research_doc_documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            document_id,
            h,
            doc.source_id,
            doc.source_tier,
            "chunked",
            None,
            doc.title,
            json.dumps(["Research Dept"]),
            None,
            doc.publication_date,
            doc.publication_confidence,
            doc.language,
            doc.url,
            doc.url,
            f"file:///Volumes/old-archive/research/{doc.local_path}",
            parsed_uri,
            doc.first_collected_at,
            "observed",
            None,
            "[]",
            doc.collected_at,
            doc.collected_at,
        ],
    )
    text = clean_text(doc)
    if doc.write_sections:
        con.execute(
            "INSERT INTO research_doc_sections"
            " (section_id, document_id, section_index, heading, text, updated_at)"
            " VALUES (?,?,?,?,?,?)",
            [
                f"{document_id}-s1",
                document_id,
                1,
                doc.heading,
                "\n\n".join(doc.paragraphs),
                doc.collected_at,
            ],
        )
    chunks = doc.chunk_texts or [text]
    for index, chunk in enumerate(chunks, start=1):
        con.execute(
            "INSERT INTO research_doc_chunks (chunk_id, document_id, chunk_index, section_id, text, updated_at)"
            " VALUES (?,?,?,?,?,?)",
            [
                f"{document_id}-c{index}",
                document_id,
                index,
                f"{document_id}-s1",
                chunk,
                doc.collected_at,
            ],
        )
    if doc.write_parsed:
        write_parsed(fx, doc)
