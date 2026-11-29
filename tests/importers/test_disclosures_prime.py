"""Database and CLI coverage for the staged Prime disclosure archive."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.cli import app
from mi.collectors.scheduler import COLLECTOR_KINDS, collector_kind_for_source, schedule_day
from mi.collectors.sources import collector_job_kind
from mi.core.chunking import sync_document_chunks
from mi.core.doc_time import effective_availability
from mi.core.ids import sha256_bytes
from mi.core.settings import Settings
from mi.db.models import (
    BackfillRange,
    Blob,
    Chunk,
    Document,
    Event,
    Job,
    LicenseClass,
    PublishedAtConfidence,
    Source,
)
from mi.importers.disclosures_prime import import_disclosures_prime
from mi.tb_feed.snapshot import export_snapshot, read_snapshot
from tests.db.test_tb_feed import _by_id

pytestmark = pytest.mark.db

NOW = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)
NEXT_RUN = NOW + timedelta(hours=1)
D1 = date(2026, 11, 10)
D2 = date(2026, 11, 11)
D3 = date(2026, 11, 12)
TITLE = "Решения совета директоров <Сбербанк> & итоги заседания"
SCHEMA = pa.schema(
    [
        (name, pa.string())
        for name in (
            "id",
            "ticker",
            "emitent_id",
            "title",
            "summary",
            "url",
            "filing_type",
            "source",
            "issuer_inn",
            "source_message_id",
        )
    ]
    + [
        ("published", pa.timestamp("ns", tz="UTC")),
        ("published_ts_utc", pa.timestamp("ns", tz="UTC")),
    ]
)


def _row(message: int, day: date, ticker: str = "SBER", **overrides: Any) -> dict[str, Any]:
    guid = "{" + str(UUID(int=0xFA999282B9AF4EAEA7C89987A72A13C0 + message)).upper() + "}"
    published = datetime(day.year, day.month, day.day, 19, 31, 47, tzinfo=UTC)
    return {
        "id": f"{ticker}-{message}",
        "ticker": ticker,
        "emitent_id": None,
        "title": TITLE,
        "summary": "",
        "url": f"https://disclosure.1prime.ru/news/-12/{guid}.uif?utm_source=archive",
        "published": published,
        "published_ts_utc": published,
        "filing_type": "board_decision",
        "source": "disclosure.1prime.ru",
        "issuer_inn": "0123456789",
        "source_message_id": guid,
        **overrides,
    }


def _write(directory: Path, day: date, *rows: dict[str, Any]) -> Path:
    path = directory / f"{day}.parquet"
    pq.write_table(pa.Table.from_pylist(list(rows), schema=SCHEMA), path)
    return path


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    directory = tmp_path / "disclosures_prime"
    directory.mkdir()
    _write(directory, D1, _row(1, D1, "SBERP"), _row(1, D1))
    _write(directory, D2, _row(2, D2, "LKOH", title="Сообщение о существенном факте"))
    _write(directory, D3, _row(3, D3, "GAZP", title="Дата закрытия реестра"))
    (directory / ".prime_progress.json").write_text("{}", encoding="utf-8")
    (directory / "part-0001.parquet").write_bytes(b"ignored")
    return directory


def test_import_maps_messages_with_exact_point_in_time_availability(
    pg: Engine, settings: Settings, archive: Path
) -> None:
    result = import_disclosures_prime(pg, settings, archive, now=NOW)
    assert result.to_dict() == {
        "files_seen": 3,
        "slices_done": 3,
        "slices_skipped": 0,
        "ranges_failed": 0,
        "rows_seen": 4,
        "messages_seen": 3,
        "documents_new": 3,
        "documents_updated": 0,
        "documents_unchanged": 0,
        "invalid": 0,
        "out_of_bounds": 0,
        "blobs_written": 3,
        "errors": [],
    }

    row = _row(1, D1)
    external_id = f"prime:{row['source_message_id'][1:-1]}"
    with Session(pg) as session:
        docs = session.scalars(select(Document).order_by(Document.published_at)).all()
        assert len(docs) == 3
        for doc in docs:
            assert doc.doc_type == "disclosure"
            assert doc.lang == "ru"
            assert doc.authors == []
            assert doc.backfill is True
            assert doc.content_version == 1
            assert doc.published_at_tz == "Europe/Moscow"
            assert doc.published_at_confidence is PublishedAtConfidence.HIGH
            assert doc.first_seen_at == doc.ingested_at == doc.available_at == NOW
            assert effective_availability(doc).prospective_available_at == NOW
            assert doc.story_cluster_id and doc.story_cluster_id.startswith("sc1:")
            blob = session.get(Blob, doc.blob_sha)
            assert blob is not None and blob.mime == "text/html"
            blob_bytes = (settings.data_root / blob.uri).read_bytes()
            assert sha256_bytes(blob_bytes) == doc.blob_sha
            chunk = session.scalar(select(Chunk).where(Chunk.document_id == doc.id))
            assert chunk is not None and chunk.text == doc.clean_text

        doc = docs[0]
        assert doc.title == doc.clean_text == TITLE
        assert doc.url == row["url"]
        assert doc.published_at == row["published_ts_utc"]
        blob = session.get(Blob, doc.blob_sha)
        assert blob is not None and b"&lt;" in (settings.data_root / blob.uri).read_bytes()
        event = session.scalar(select(Event).where(Event.kind == "import.disclosures_prime"))
        assert event is not None and event.actor == "mi.importers.disclosures_prime"
        assert result.to_dict().items() <= event.payload.items()
        assert doc.meta == {
            "external_id": external_id,
            "format": "prime_disclosure_v1",
            "collector": "disclosures_prime_import",
            "untrusted_content": True,
            "license_class": "public",
            "ticker": "SBER",
            "tickers": ["SBER", "SBERP"],
            "issuer_inn": "0123456789",
            "prime_message_id": row["source_message_id"],
            "filing_type": "board_decision",
            "summary": "",
            "body": None,
            "published_at_raw": row["published_ts_utc"].isoformat(),
            "published_at_date_only": False,
            "canonical_url": row["url"].split("?")[0],
            "archive_import": {
                "input_file": f"{D1}.parquet",
                "slice_date": D1.isoformat(),
                "run_id": event.payload["run_id"],
                "imported_at": NOW.isoformat(),
            },
        }
        checkpoint = session.scalar(select(BackfillRange).where(BackfillRange.date_from == D1))
        assert checkpoint is not None
        assert checkpoint.date_to == D1
        assert checkpoint.documents_seen == checkpoint.documents_new == 1
        assert checkpoint.started_at == checkpoint.completed_at == NOW
        [path] = checkpoint.input_manifest
        assert path == str((archive / f"{D1}.parquet").resolve())
        assert len(checkpoint.input_manifest[path]["sha256"]) == 64
        assert checkpoint.input_manifest[path]["external_ids"] == [external_id]


def test_completed_slices_skip_and_rescan_keeps_documents_unchanged(
    pg: Engine, settings: Settings, archive: Path
) -> None:
    import_disclosures_prime(pg, settings, archive, now=NOW)
    skipped = import_disclosures_prime(pg, settings, archive, now=NEXT_RUN)
    assert skipped.slices_skipped == 3 and skipped.slices_done == 0
    assert skipped.documents_new == skipped.documents_updated == skipped.documents_unchanged == 0

    rescanned = import_disclosures_prime(pg, settings, archive, rescan=True, now=NEXT_RUN)
    assert rescanned.slices_done == rescanned.documents_unchanged == 3
    assert rescanned.documents_new == rescanned.documents_updated == rescanned.blobs_written == 0
    with Session(pg) as session:
        docs = session.scalars(select(Document)).all()
        assert len(docs) == 3
        for doc in docs:
            assert doc.available_at == doc.ingested_at == doc.first_seen_at == NOW
            assert doc.content_version == 1
            assert doc.meta["archive_import"]["imported_at"] == NOW.isoformat()


def test_changed_title_appends_a_revision_and_rechunks(
    pg: Engine, settings: Settings, archive: Path
) -> None:
    import_disclosures_prime(pg, settings, archive, now=NOW)
    with Session(pg) as session:
        doc = session.scalar(select(Document).order_by(Document.published_at))
        assert doc is not None
        doc_id, old_blob, old_text_hash = doc.id, doc.blob_sha, doc.text_sha256
    title = "Уточнённые решения совета директоров"
    _write(archive, D1, _row(1, D1, title=title), _row(1, D1, "SBERP", title=title))

    result = import_disclosures_prime(pg, settings, archive, now=NEXT_RUN)
    assert result.slices_skipped == 2 and result.slices_done == result.documents_updated == 1
    assert result.documents_new == 0
    with Session(pg) as session:
        doc = session.get(Document, doc_id)
        assert doc is not None
        assert doc.title == doc.clean_text == title
        assert doc.published_at == _row(1, D1)["published_ts_utc"]
        assert doc.first_seen_at == NOW
        assert doc.available_at == doc.ingested_at == NEXT_RUN
        assert doc.edited_at is None
        assert doc.content_version == 2
        assert doc.blob_sha != old_blob
        assert doc.meta["previous_blob_shas"] == [old_blob]
        [revision] = doc.meta["revisions"]
        assert revision["version"] == 1
        assert revision["blob_sha"] == old_blob
        assert revision["text_sha256"] == old_text_hash
        assert revision["superseded_at"] == NEXT_RUN.isoformat()
        chunk = session.scalar(select(Chunk).where(Chunk.document_id == doc.id))
        assert chunk is not None and chunk.text == title


def test_revision_retains_publication_time_when_new_time_is_out_of_bounds(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    row = _row(1, D1)
    _write(tmp_path, D1, row)
    import_disclosures_prime(pg, settings, tmp_path, now=NOW)
    with Session(pg) as session, session.begin():
        [doc] = session.scalars(select(Document)).all()
        doc.published_at_tz = "UTC"

    title = "Исправленный заголовок"
    _write(tmp_path, D1, {**row, "title": title, "published_ts_utc": NOW + timedelta(days=3)})
    result = import_disclosures_prime(pg, settings, tmp_path, now=NEXT_RUN)

    assert result.documents_updated == result.out_of_bounds == 1
    with Session(pg) as session:
        [doc] = session.scalars(select(Document)).all()
        assert doc.title == title and doc.content_version == 2
        assert doc.published_at == row["published_ts_utc"]
        assert doc.published_at_confidence is PublishedAtConfidence.HIGH
        assert doc.published_at_tz == "UTC"


def test_changed_tickers_advance_availability_without_a_content_revision(
    pg: Engine, settings: Settings, archive: Path
) -> None:
    import_disclosures_prime(pg, settings, archive, now=NOW)
    _write(archive, D1, _row(1, D1, "SBERP"))
    result = import_disclosures_prime(pg, settings, archive, now=NEXT_RUN)
    assert result.documents_updated == 1
    assert result.documents_new == result.blobs_written == 0
    with Session(pg) as session:
        doc = session.scalar(select(Document).order_by(Document.published_at))
        assert doc is not None
        assert doc.meta["tickers"] == ["SBERP"] and doc.meta["ticker"] == "SBERP"
        assert doc.available_at == NEXT_RUN
        assert doc.first_seen_at == doc.ingested_at == NOW
        assert doc.content_version == 1 and "revisions" not in doc.meta


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("filing_type", "material_fact"),
        ("issuer_inn", "0987654321"),
        ("url", "https://disclosure.1prime.ru/news/corrected.uif?utm_source=archive"),
        ("published_ts_utc", datetime(2026, 11, 10, 19, 32, tzinfo=UTC)),
    ],
)
def test_metadata_corrections_advance_availability_without_a_content_revision(
    pg: Engine, settings: Settings, tmp_path: Path, field: str, value: str | datetime
) -> None:
    _write(tmp_path, D1, _row(1, D1))
    import_disclosures_prime(pg, settings, tmp_path, now=NOW)
    corrected = _row(1, D1, **{field: value})
    _write(tmp_path, D1, corrected)
    result = import_disclosures_prime(pg, settings, tmp_path, now=NEXT_RUN)

    assert result.documents_updated == 1
    assert result.documents_new == result.documents_unchanged == result.blobs_written == 0
    with Session(pg) as session:
        [doc] = session.scalars(select(Document)).all()
        assert doc.title == doc.clean_text == TITLE
        assert doc.meta["issuer_inn"] == corrected["issuer_inn"]
        assert doc.meta["filing_type"] == corrected["filing_type"]
        assert doc.url == corrected["url"]
        assert doc.meta["canonical_url"] == corrected["url"].split("?")[0]
        assert doc.published_at == corrected["published_ts_utc"]
        assert doc.meta["published_at_raw"] == corrected["published_ts_utc"].isoformat()
        assert doc.published_at_confidence is PublishedAtConfidence.HIGH
        assert doc.published_at_tz == "Europe/Moscow"
        assert doc.available_at == NEXT_RUN
        assert doc.first_seen_at == doc.ingested_at == NOW
        assert doc.content_version == 1 and "revisions" not in doc.meta


def test_canonical_url_recovers_a_legacy_document_without_merging_established_guids(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    original = _row(1, D1)
    _write(tmp_path, D1, original)
    import_disclosures_prime(pg, settings, tmp_path, now=NOW)
    with Session(pg) as session, session.begin():
        [doc] = session.scalars(select(Document)).all()
        doc_id = doc.id
        doc.meta = {key: value for key, value in doc.meta.items() if key != "external_id"}

    canonical = original["url"].split("?")[0]
    updated = {**original, "url": canonical, "title": "Исправленный заголовок"}
    _write(tmp_path, D1, updated, _row(2, D1, url=canonical))
    result = import_disclosures_prime(pg, settings, tmp_path, now=NEXT_RUN)
    assert result.documents_updated == result.documents_new == 1
    with Session(pg) as session:
        docs = {doc.meta["prime_message_id"]: doc for doc in session.scalars(select(Document))}
        assert len(docs) == 2
        doc = docs[original["source_message_id"]]
        assert doc.id == doc_id and doc.title == updated["title"]
        assert doc.content_version == 2


@pytest.mark.parametrize("field", ["issuer_inn", "filing_type"])
def test_optional_null_fields_match_empty_strings_and_import(
    pg: Engine, settings: Settings, tmp_path: Path, field: str
) -> None:
    _write(tmp_path, D1, _row(1, D1, **{field: None}), _row(1, D1, "SBERP", **{field: ""}))
    result = import_disclosures_prime(pg, settings, tmp_path, now=NOW)

    assert result.messages_seen == result.documents_new == 1
    assert result.invalid == 0
    with Session(pg) as session:
        [doc] = session.scalars(select(Document)).all()
        assert doc.meta[field] == ""
        assert doc.meta["tickers"] == ["SBER", "SBERP"]


def test_message_without_tickers_still_imports(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    row = {**_row(1, D1), "ticker": None}
    _write(tmp_path, D1, row)
    result = import_disclosures_prime(pg, settings, tmp_path, now=NOW)

    assert result.documents_new == 1 and result.invalid == 0
    with Session(pg) as session:
        [doc] = session.scalars(select(Document)).all()
        assert doc.meta["ticker"] == "" and doc.meta["tickers"] == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("url", "https://disclosure.1prime.ru/news/other.uif"),
        ("issuer_inn", "0987654321"),
        ("filing_type", "material_fact"),
        ("published_ts_utc", datetime(2026, 11, 10, 19, 32, tzinfo=UTC)),
    ],
)
def test_conflicting_metadata_invalidates_the_whole_message(
    pg: Engine, settings: Settings, tmp_path: Path, field: str, value: str | datetime
) -> None:
    _write(tmp_path, D1, _row(1, D1), _row(1, D1, "SBERP", **{field: value}))
    result = import_disclosures_prime(pg, settings, tmp_path, now=NOW)

    assert result.rows_seen == 2
    assert result.messages_seen == result.invalid == 1
    assert result.documents_new == result.blobs_written == 0
    with Session(pg) as session:
        assert session.scalars(select(Document)).all() == []


def test_missing_or_empty_guid_counts_each_row_as_an_invalid_message(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    rows = [_row(1, D1, source_message_id=guid) for guid in (None, None, "", "", "   ", " { } ")]
    _write(tmp_path, D1, *rows)
    result = import_disclosures_prime(pg, settings, tmp_path, now=NOW)

    assert result.rows_seen == result.messages_seen == result.invalid == len(rows)
    assert result.documents_new == 0
    with Session(pg) as session:
        assert session.scalars(select(Document)).all() == []


def test_guid_normalization_merges_whitespace_braces_and_case_variants(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    clean = _row(1, D1)["source_message_id"][1:-1]
    padded = f"   {{ {clean.lower()} }}  "
    _write(
        tmp_path,
        D1,
        _row(1, D1, source_message_id=padded),
        _row(1, D1, "SBERP", source_message_id=clean),
    )
    result = import_disclosures_prime(pg, settings, tmp_path, now=NOW)

    assert result.messages_seen == result.documents_new == 1
    assert result.invalid == 0
    with Session(pg) as session:
        [doc] = session.scalars(select(Document)).all()
        assert doc.meta["external_id"] == f"prime:{clean}"
        assert doc.meta["prime_message_id"] == padded.strip()
        assert doc.meta["tickers"] == ["SBER", "SBERP"]


def test_conflicting_groups_and_later_duplicate_guids_are_invalid(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    first = _row(1, D1)
    _write(tmp_path, D1, first, _row(2, D1), _row(2, D1, "SBERP", title="Другой заголовок"))
    _write(tmp_path, D2, {**first, "title": "Дубликат из другого дня"})
    result = import_disclosures_prime(pg, settings, tmp_path, now=NOW)
    assert result.invalid == 2
    assert result.messages_seen == 3
    assert result.documents_new == 1 and result.slices_done == 2
    with Session(pg) as session:
        [doc] = session.scalars(select(Document)).all()
        assert doc.title == TITLE
        assert doc.meta["prime_message_id"] == first["source_message_id"]

    # A completed first slice still owns its GUID when a later slice changes.
    _write(tmp_path, D2, {**first, "title": "Ещё один дубликат"}, _row(3, D2))
    resumed = import_disclosures_prime(pg, settings, tmp_path, now=NEXT_RUN)
    assert resumed.slices_skipped == 1 and resumed.slices_done == 1
    assert resumed.invalid == 2
    assert resumed.documents_new == 1 and resumed.documents_updated == 0


def test_since_excluding_original_slice_still_rejects_duplicate_guid(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    _write(tmp_path, D1, _row(1, D1))
    _write(tmp_path, D2, _row(1, D2, "SBERP", title="Дубликат из другого дня"))
    first = import_disclosures_prime(pg, settings, tmp_path, until=D1, now=NOW)
    assert first.documents_new == 1
    with Session(pg) as session:
        [doc] = session.scalars(select(Document)).all()
        doc_id = doc.id
        original_meta = doc.meta

    duplicate = import_disclosures_prime(pg, settings, tmp_path, since=D2, now=NEXT_RUN)
    assert duplicate.files_seen == duplicate.messages_seen == duplicate.invalid == 1
    assert (
        duplicate.documents_new == duplicate.documents_updated == duplicate.documents_unchanged == 0
    )
    repeated = import_disclosures_prime(pg, settings, tmp_path, since=D2, now=NEXT_RUN)
    assert repeated.slices_skipped == repeated.invalid == 1
    with Session(pg) as session:
        [doc] = session.scalars(select(Document)).all()
        assert doc.id == doc_id
        assert doc.title == doc.clean_text == TITLE
        assert doc.meta == original_meta
        assert doc.meta["tickers"] == ["SBER"]
        assert doc.available_at == NOW
        assert doc.meta["archive_import"]["slice_date"] == D1.isoformat()


def test_out_of_bounds_timestamp_uses_only_authoritative_column(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    invalid_time = NOW + timedelta(days=3)
    _write(tmp_path, D1, _row(1, D1, published_ts_utc=invalid_time))
    result = import_disclosures_prime(pg, settings, tmp_path, now=NOW)
    assert result.documents_new == result.out_of_bounds == 1
    assert result.invalid == 0
    with Session(pg) as session:
        doc = session.scalar(select(Document))
        assert doc is not None
        assert doc.published_at is None
        assert doc.published_at_confidence is PublishedAtConfidence.UNKNOWN
        assert doc.meta["published_at_raw"] == invalid_time.isoformat()
        assert doc.available_at == NOW


def test_corrupt_parquet_fails_only_its_slice_and_can_resume(
    pg: Engine, settings: Settings, archive: Path
) -> None:
    (archive / f"{D2}.parquet").write_bytes(b"invalid parquet")
    result = import_disclosures_prime(pg, settings, archive, now=NOW)
    assert result.ranges_failed == 1
    assert result.slices_done == result.documents_new == 2
    with Session(pg) as session:
        ranges = session.scalars(select(BackfillRange).order_by(BackfillRange.date_from)).all()
        assert [(item.date_from, item.state) for item in ranges] == [
            (D1, "done"),
            (D2, "failed"),
            (D3, "done"),
        ]

    _write(archive, D2, _row(2, D2))
    resumed = import_disclosures_prime(pg, settings, archive, now=NEXT_RUN)
    assert resumed.ranges_failed == 0
    assert resumed.slices_skipped == 2 and resumed.slices_done == resumed.documents_new == 1
    with Session(pg) as session:
        checkpoint = session.scalar(select(BackfillRange).where(BackfillRange.date_from == D2))
        assert checkpoint is not None and checkpoint.state == "done"


def test_cli_reports_db_write_failure_and_rolls_back_only_its_slice(
    pg: Engine, settings: Settings, archive: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.core.settings
    import mi.db.engine

    failed_title = "Второе сообщение из неудачного среза"
    _write(archive, D2, _row(2, D2), _row(4, D2, title=failed_title))

    def fail_after_chunk_write(session: Session, doc_id: UUID, clean_text: str) -> int:
        count = sync_document_chunks(session, doc_id, clean_text)
        if clean_text == failed_title:
            raise RuntimeError("chunk write failure detail")
        return count

    monkeypatch.setattr(
        "mi.importers.disclosures_prime.sync_document_chunks", fail_after_chunk_write
    )
    monkeypatch.setattr(mi.core.settings, "get_settings", lambda: settings)
    monkeypatch.setattr(Settings, "require_pg_dsn", lambda self: "test-dsn")
    monkeypatch.setattr(mi.db.engine, "make_engine", lambda _dsn: pg)
    result = CliRunner().invoke(app, ["import", "disclosures-prime", str(archive)])

    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    assert payload["ranges_failed"] == 1
    assert payload["invalid"] == 0
    assert payload["slices_done"] == payload["documents_new"] == payload["blobs_written"] == 2
    assert payload["errors"] == [f"{D2}.parquet: RuntimeError"]
    with Session(pg) as session:
        ranges = session.scalars(select(BackfillRange).order_by(BackfillRange.date_from)).all()
        assert [(item.date_from, item.state, item.documents_new) for item in ranges] == [
            (D1, "done", 1),
            (D2, "failed", 0),
            (D3, "done", 1),
        ]
        docs = session.scalars(select(Document)).all()
        assert {doc.meta["archive_import"]["slice_date"] for doc in docs} == {
            D1.isoformat(),
            D3.isoformat(),
        }
        assert len(docs) == len(session.scalars(select(Chunk)).all()) == 2
        assert len(session.scalars(select(Blob)).all()) == 2


def test_window_filters_by_file_date_inclusively(
    pg: Engine, settings: Settings, archive: Path
) -> None:
    row = _row(2, D1)
    _write(archive, D2, row)
    result = import_disclosures_prime(pg, settings, archive, since=D2, until=D2, now=NOW)
    assert result.files_seen == result.slices_done == result.documents_new == 1
    with Session(pg) as session:
        [checkpoint] = session.scalars(select(BackfillRange)).all()
        assert checkpoint.date_from == checkpoint.date_to == D2
        [doc] = session.scalars(select(Document)).all()
        assert doc.published_at == row["published_ts_utc"]


def test_archive_source_is_reused_and_never_scheduled(
    pg: Engine, settings: Settings, archive: Path
) -> None:
    import_disclosures_prime(pg, settings, archive, now=NOW)
    with Session(pg) as session, session.begin():
        [source] = session.scalars(select(Source)).all()
        assert source.slug == "disclosure_1prime"
        assert source.name == "Prime disclosure newswire (disclosure.1prime.ru, 714-P)"
        assert source.url == "https://disclosure.1prime.ru/"
        assert source.source_type == "disclosure_archive"
        assert source.license_class is LicenseClass.PUBLIC
        assert source.region_tags == ["RU", "russia"]
        assert source.asset_tags == ["equities", "credit"]
        assert source.type_tags == ["regulatory"]
        assert source.tier == 1 and source.enabled is False
        assert source.config == {
            "timezone": "Europe/Moscow",
            "russian_feed": True,
            "collector_kind": "archive_import",
            "archive": "disclosure.1prime.ru",
        }
        assert collector_kind_for_source(source) is None
        assert collector_job_kind(source) is None
        source_id = source.id
        config = {**source.config, "owner_note": "Preserve existing source configuration"}
        source.config = config
        source.updated_at = NOW - timedelta(minutes=1)

    assert schedule_day(pg, NOW.date(), enabled_kinds=COLLECTOR_KINDS).enqueued == []
    import_disclosures_prime(pg, settings, archive, rescan=True, now=NEXT_RUN)
    with Session(pg) as session, session.begin():
        [source] = session.scalars(select(Source)).all()
        assert source.id == source_id
        assert source.config == config
        assert source.updated_at == NOW - timedelta(minutes=1)
        # Even if an operator enables the row, its archive collector kind is unsupported.
        source.enabled = True
        assert collector_kind_for_source(source) is None
        assert collector_job_kind(source) is None

    scheduled = schedule_day(pg, NOW.date(), enabled_kinds=COLLECTOR_KINDS)
    assert scheduled.enqueued == []
    assert scheduled.unsupported == ["disclosure_1prime"]
    with Session(pg) as session:
        assert session.scalars(select(Job)).all() == []


def test_tb_feed_snapshot_respects_the_import_cutoff(
    pg: Engine, settings: Settings, archive: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import_disclosures_prime(pg, settings, archive, since=D1, until=D1, now=NOW)
    with Session(pg) as session:
        [doc] = session.scalars(select(Document)).all()
        source = session.get(Source, doc.source_id)
        assert source is not None
        doc_id = doc.id
        # The feed also gates on the database's row timestamps.
        after = max(NOW, doc.created_at, doc.updated_at, source.updated_at) + timedelta(seconds=1)

    class SnapshotClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return after

    monkeypatch.setattr("mi.tb_feed.snapshot.datetime", SnapshotClock)
    before = NOW - timedelta(seconds=1)
    early = read_snapshot(export_snapshot(pg, settings=settings, as_of=before))
    assert early["documents"] == []
    late = read_snapshot(export_snapshot(pg, settings=settings, as_of=after))
    record = _by_id(late, "documents", doc_id)
    payload = json.loads(record["payload"])
    assert payload["doc_type"] == "disclosure"
    assert payload["meta"]["filing_type"] == "board_decision"
    assert datetime.fromisoformat(payload["available_at"]) == NOW


def test_cli_outputs_json_and_maps_exit_codes(
    pg: Engine, settings: Settings, archive: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mi.core.settings
    import mi.db.engine

    monkeypatch.setattr(mi.core.settings, "get_settings", lambda: settings)
    monkeypatch.setattr(Settings, "require_pg_dsn", lambda self: "test-dsn")
    monkeypatch.setattr(mi.db.engine, "make_engine", lambda _dsn: pg)
    runner = CliRunner()
    command = ["import", "disclosures-prime", str(archive)]

    ok = runner.invoke(app, [*command, "--since", D1.isoformat(), "--until", D1.isoformat()])
    assert ok.exit_code == 0, ok.output
    assert json.loads(ok.stdout)["documents_new"] == 1
    rescanned = runner.invoke(app, [*command, "--until", D1.isoformat(), "--rescan"])
    assert rescanned.exit_code == 0, rescanned.output
    assert json.loads(rescanned.stdout)["documents_unchanged"] == 1

    (archive / f"{D2}.parquet").write_bytes(b"invalid parquet")
    partial = runner.invoke(app, command)
    assert partial.exit_code == 1, partial.output
    payload = json.loads(partial.stdout)
    assert payload["ranges_failed"] == payload["slices_done"] == payload["slices_skipped"] == 1

    bad_date = runner.invoke(app, [*command, "--since", "invalid"])
    assert bad_date.exit_code == 2 and "invalid --since" in bad_date.output
    missing = runner.invoke(app, ["import", "disclosures-prime", str(archive / "missing")])
    assert missing.exit_code == 2 and "directory not found" in missing.output

    unsafe_root = archive / "unmarked-data-root"
    unsafe_settings = Settings(data_root=unsafe_root, allow_any_data_root=False)
    monkeypatch.setattr(mi.core.settings, "get_settings", lambda: unsafe_settings)
    refused = runner.invoke(app, command)
    assert refused.exit_code == 2 and "data root refused" in refused.output
    assert not unsafe_root.exists()
