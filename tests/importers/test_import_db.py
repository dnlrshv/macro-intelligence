"""Importing into Postgres: attribution, idempotency, revisions, safety."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session

from mi.core.guard import DataRootError
from mi.core.ids import sha256_bytes
from mi.core.settings import Settings
from mi.db.models import (
    Blob,
    Document,
    Event,
    Institution,
    LicenseClass,
    PublishedAtConfidence,
    Source,
)
from mi.importers import custom
from mi.importers.custom import KNOWN_SOURCES, ImportSourceError, import_jsonl, seed_known_sources
from tests.importers.helpers import FIXTURES, make_source

pytestmark = pytest.mark.db

SPONSR_URL = "https://sponsr.ru/crimsonanalytics/"
TG_URL = "https://t.me/s/ProfitKing"


def _write(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", "utf-8")
    return path


def _sponsr(post_id: int, html: str = "<p>x</p>", **kw: Any) -> dict[str, Any]:
    return {
        "id": post_id,
        "date": "2025-03-04T09:30:00",
        "title": f"Post {post_id}",
        "available": True,
        "html": html,
        "url": f"{SPONSR_URL}{post_id}/",
        **kw,
    }


def _docs(engine: Engine, slug: str) -> list[Document]:
    with Session(engine) as s:
        return list(
            s.scalars(
                select(Document).join(Source).where(Source.slug == slug).order_by(Document.url)
            )
        )


def _blob_files(settings: Settings) -> list[Path]:
    return sorted((settings.data_root / "blobs").rglob("*.html"))


def _count(engine: Engine, model: type) -> int:
    with Session(engine) as s:
        return s.scalar(select(func.count()).select_from(model)) or 0


@pytest.fixture
def sponsr_slug(engine: Engine) -> str:
    return make_source(engine, "sponsr", SPONSR_URL, authors=["Crimson Analytics"])


@pytest.fixture
def tg_slug(engine: Engine) -> str:
    return make_source(engine, "telegram", TG_URL, authors=["Роман Дмитриев"])


@pytest.fixture
def known_clean(engine: Engine) -> None:
    """The known sources are shared by the whole session: start each test without documents."""
    with Session(engine) as s, s.begin():
        s.execute(
            text(
                "DELETE FROM documents WHERE source_id IN (SELECT id FROM sources WHERE slug = ANY(:s))"
            ),
            {"s": list(KNOWN_SOURCES)},
        )


# --- sponsr import ----------------------------------------------------------------------


def test_sponsr_fixture_import(engine: Engine, settings: Settings, sponsr_slug: str) -> None:
    summary = import_jsonl(engine, settings, FIXTURES / "sponsr.jsonl", sponsr_slug)
    assert summary["new"] == 3
    assert (summary["seen"], summary["invalid"], summary["empty"], summary["rejected"]) == (
        10,
        4,
        2,
        1,
    )
    docs = _docs(engine, sponsr_slug)
    assert [d.meta["external_id"] for d in docs] == ["1001", "1002", "1008"]
    doc = docs[0]
    assert doc.url == "https://sponsr.ru/crimsonanalytics/1001/rubl-i-stavka/"
    assert doc.title == "Рубль и ставка"
    assert doc.authors == ["Crimson Analytics"]
    assert doc.lang == "ru"
    assert doc.doc_type == "post"
    assert doc.backfill is True
    assert doc.published_at == datetime(2025, 3, 4, 9, 30, tzinfo=UTC)
    assert doc.published_at_confidence is PublishedAtConfidence.HIGH
    assert doc.clean_text == "Курс рубля & ставка ЦБ.\nВторой абзац"  # script content dropped
    assert doc.meta["tags"] == ["RUB", "CBR"]
    assert doc.meta["views"] == 120
    assert doc.meta["archive_import"]["input_file"] == "sponsr.jsonl"
    assert docs[1].published_at == datetime(2025, 3, 6, 9, 0, tzinfo=UTC)
    # the html body is kept verbatim as document content in the blob
    data = (
        settings.data_root / "blobs" / "sha256" / doc.blob_sha[:2] / f"{doc.blob_sha}.html"
    ).read_bytes()
    assert sha256_bytes(data) == doc.blob_sha
    assert "<script>alert(1)</script>" in data.decode()


def test_blob_rows_match_files_under_data_root(
    engine: Engine, settings: Settings, sponsr_slug: str
) -> None:
    import_jsonl(engine, settings, FIXTURES / "sponsr.jsonl", sponsr_slug)
    files = _blob_files(settings)
    assert len(files) == 3
    assert all(f.resolve().is_relative_to(settings.data_root.resolve()) for f in files)
    with Session(engine) as s:
        for doc in _docs(engine, sponsr_slug):
            blob = s.get(Blob, doc.blob_sha)
            assert blob is not None
            assert blob.mime == "text/html"
            path = settings.data_root / blob.uri
            assert path.is_file()
            assert blob.size_bytes == path.stat().st_size
            assert sha256_bytes(path.read_bytes()) == blob.sha256


def test_import_records_event(engine: Engine, settings: Settings, sponsr_slug: str) -> None:
    summary = import_jsonl(engine, settings, FIXTURES / "sponsr.jsonl", sponsr_slug)
    with Session(engine) as s:
        ev = s.scalars(
            select(Event).where(
                Event.kind == "import.jsonl", Event.payload["run_id"].astext == summary["run_id"]
            )
        ).one()
    assert ev.payload["new"] == 3
    assert ev.payload["source"] == sponsr_slug


# --- telegram import --------------------------------------------------------------------


def test_telegram_fixture_import(engine: Engine, settings: Settings, tg_slug: str) -> None:
    summary = import_jsonl(engine, settings, FIXTURES / "telegram.jsonl", tg_slug)
    assert summary["new"] == 3
    assert (summary["seen"], summary["invalid"], summary["empty"]) == (9, 4, 2)
    docs = {d.meta["external_id"]: d for d in _docs(engine, tg_slug)}
    assert sorted(docs) == ["101", "104", "107"]
    d101 = docs["101"]
    assert d101.url == "https://t.me/ProfitKing/101"
    assert d101.title == "SBER <b>buy</b> & hold"
    assert d101.authors == ["Роман Дмитриев"]
    assert d101.published_at == datetime(2026, 2, 12, 14, 36, 27, tzinfo=UTC)
    html = (
        settings.data_root / "blobs" / "sha256" / d101.blob_sha[:2] / f"{d101.blob_sha}.html"
    ).read_text()
    assert "<p>SBER &lt;b&gt;buy&lt;/b&gt; &amp; hold</p>" in html
    assert "<p>second line</p>" in html
    assert "<script" not in html
    assert docs["104"].title == "Х" * 200
    assert docs["107"].published_at == datetime(2026, 2, 18, 1, 30, tzinfo=UTC)
    assert docs["107"].url == "https://t.me/ProfitKing/107"


# --- source identity --------------------------------------------------------------------


def test_record_fields_cannot_select_another_source(engine: Engine, settings: Settings) -> None:
    a = make_source(engine, "sponsr", SPONSR_URL)
    b = make_source(engine, "telegram", TG_URL)
    import_jsonl(engine, settings, FIXTURES / "sponsr.jsonl", a)
    assert len(_docs(engine, a)) == 3  # 1008 carries "source": "tg_profitking"
    assert _docs(engine, b) == []


def test_same_post_id_in_two_sources_is_two_documents(engine: Engine, settings: Settings) -> None:
    a = make_source(engine, "sponsr", SPONSR_URL)
    b = make_source(engine, "sponsr", SPONSR_URL)
    path = _write(settings.data_root.parent / "a.jsonl", [_sponsr(1)])
    import_jsonl(engine, settings, path, a)
    import_jsonl(engine, settings, path, b)
    assert len(_docs(engine, a)) == len(_docs(engine, b)) == 1
    assert _docs(engine, a)[0].id != _docs(engine, b)[0].id


def test_unknown_source_is_a_clear_error_and_writes_nothing(
    engine: Engine, settings: Settings
) -> None:
    with pytest.raises(ImportSourceError, match="unknown source 'nope'"):
        import_jsonl(engine, settings, FIXTURES / "sponsr.jsonl", "nope")
    assert not settings.data_root.exists()


def test_source_without_jsonl_format_is_unsupported(engine: Engine, settings: Settings) -> None:
    slug = make_source(engine, None, "https://example.com/")
    with pytest.raises(ImportSourceError, match="no supported JSONL format"):
        import_jsonl(engine, settings, FIXTURES / "sponsr.jsonl", slug)
    assert _docs(engine, slug) == []
    assert not _blob_files(settings)


def test_telegram_source_with_bad_url_is_rejected(engine: Engine, settings: Settings) -> None:
    slug = make_source(engine, "telegram", "https://t.me/ProfitKing")
    with pytest.raises(ImportSourceError, match=r"t\.me/s/<channel>"):
        import_jsonl(engine, settings, FIXTURES / "telegram.jsonl", slug)


@pytest.mark.parametrize("kind", ["missing", "directory"])
def test_input_must_be_a_regular_file(
    engine: Engine, settings: Settings, sponsr_slug: str, tmp_path: Path, kind: str
) -> None:
    path = tmp_path / "nothing.jsonl"
    if kind == "directory":
        path.mkdir()
    with pytest.raises(ImportSourceError, match="input file not found"):
        import_jsonl(engine, settings, path, sponsr_slug)


# --- idempotency ------------------------------------------------------------------------


def test_rerun_creates_nothing_and_rewrites_nothing(
    engine: Engine, settings: Settings, sponsr_slug: str
) -> None:
    import_jsonl(engine, settings, FIXTURES / "sponsr.jsonl", sponsr_slug)
    docs_before = {d.id: d.updated_at for d in _docs(engine, sponsr_slug)}
    files_before = {f: f.stat().st_mtime_ns for f in _blob_files(settings)}
    blobs_before = _count(engine, Blob)

    again = import_jsonl(engine, settings, FIXTURES / "sponsr.jsonl", sponsr_slug)

    assert (again["new"], again["updated"], again["unchanged"], again["blobs_written"]) == (
        0,
        0,
        3,
        0,
    )
    assert {d.id: d.updated_at for d in _docs(engine, sponsr_slug)} == docs_before
    assert {f: f.stat().st_mtime_ns for f in _blob_files(settings)} == files_before
    assert _count(engine, Blob) == blobs_before


def test_rerun_with_changed_views_only_does_not_touch_document(
    engine: Engine, settings: Settings, sponsr_slug: str
) -> None:
    path = settings.data_root.parent / "a.jsonl"
    import_jsonl(engine, settings, _write(path, [_sponsr(1, views=1)]), sponsr_slug)
    before = _docs(engine, sponsr_slug)[0]
    again = import_jsonl(engine, settings, _write(path, [_sponsr(1, views=999)]), sponsr_slug)
    after = _docs(engine, sponsr_slug)[0]
    assert again["unchanged"] == 1
    assert (after.id, after.updated_at, after.meta) == (before.id, before.updated_at, before.meta)


def test_same_content_under_new_post_id_is_a_new_document_sharing_the_blob(
    engine: Engine, settings: Settings, sponsr_slug: str
) -> None:
    path = settings.data_root.parent / "a.jsonl"
    rec = _sponsr(1)
    other = {**rec, "id": 2, "url": f"{SPONSR_URL}2/"}
    summary = import_jsonl(
        engine, settings, _write(path, [rec, {**other, "title": rec["title"]}]), sponsr_slug
    )
    assert summary["new"] == 2
    docs = _docs(engine, sponsr_slug)
    assert docs[0].blob_sha == docs[1].blob_sha
    assert len(_blob_files(settings)) == 1
    assert summary["blobs_written"] == 1


def test_changed_content_updates_in_place_and_keeps_revision(
    engine: Engine, settings: Settings, sponsr_slug: str
) -> None:
    path = settings.data_root.parent / "a.jsonl"
    import_jsonl(
        engine, settings, _write(path, [_sponsr(1, "<p>v1</p>", title="One")]), sponsr_slug
    )
    v1 = _docs(engine, sponsr_slug)[0]

    again = import_jsonl(
        engine, settings, _write(path, [_sponsr(1, "<p>v2</p>", title="Two")]), sponsr_slug
    )

    assert (again["new"], again["updated"], again["unchanged"]) == (0, 1, 0)
    docs = _docs(engine, sponsr_slug)
    assert len(docs) == 1  # no duplicate document
    v2 = docs[0]
    assert v2.id == v1.id
    assert v2.blob_sha != v1.blob_sha
    assert v2.title == "Two"
    assert v2.clean_text == "v2"
    assert v2.text_sha256 != v1.text_sha256
    assert [r["blob_sha"] for r in v2.meta["revisions"]] == [v1.blob_sha]
    assert v2.meta["revisions"][0]["text_sha256"] == v1.text_sha256
    # the superseded blob stays addressable
    assert len(_blob_files(settings)) == 2
    with Session(engine) as s:
        assert s.get(Blob, v1.blob_sha) is not None

    third = import_jsonl(
        engine, settings, _write(path, [_sponsr(1, "<p>v2</p>", title="Two")]), sponsr_slug
    )
    assert (third["updated"], third["unchanged"]) == (0, 1)
    assert len(_docs(engine, sponsr_slug)[0].meta["revisions"]) == 1


def test_duplicate_id_in_one_file_applies_in_file_order(
    engine: Engine, settings: Settings, sponsr_slug: str
) -> None:
    path = _write(
        settings.data_root.parent / "a.jsonl",
        [_sponsr(1, "<p>a</p>"), _sponsr(1, "<p>a</p>"), _sponsr(1, "<p>b</p>")],
    )
    summary = import_jsonl(engine, settings, path, sponsr_slug)
    assert (summary["new"], summary["unchanged"], summary["updated"]) == (1, 1, 1)
    docs = _docs(engine, sponsr_slug)
    assert len(docs) == 1
    assert docs[0].clean_text == "b"


def test_failed_run_leaves_no_partial_rows(
    engine: Engine, settings: Settings, sponsr_slug: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = custom.write_blob
    calls = []

    def flaky(root: Path, sha: str, data: bytes) -> bool:
        calls.append(sha)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(root, sha, data)

    path = _write(settings.data_root.parent / "a.jsonl", [_sponsr(1), _sponsr(2)])
    # Restore only the injected write failure; retain the fixture's admitted host clock.
    with monkeypatch.context() as writes:
        writes.setattr(custom, "write_blob", flaky)
        with pytest.raises(OSError):
            import_jsonl(engine, settings, path, sponsr_slug)
        assert _docs(engine, sponsr_slug) == []
    summary = import_jsonl(engine, settings, path, sponsr_slug)  # a retry completes the import
    assert summary["new"] == 2


# --- dates --------------------------------------------------------------------------------


def test_out_of_bounds_dates_are_not_stored(
    engine: Engine, settings: Settings, sponsr_slug: str
) -> None:
    path = _write(
        settings.data_root.parent / "a.jsonl",
        [
            _sponsr(1, date="0001-01-01T00:00:00"),
            _sponsr(2, date="2999-01-01T00:00:00"),
            _sponsr(3, date="2025-03-04T09:30:00"),
        ],
    )
    summary = import_jsonl(engine, settings, path, sponsr_slug)
    assert summary["new"] == 3
    by_id = {d.meta["external_id"]: d for d in _docs(engine, sponsr_slug)}
    for post_id in ("1", "2"):
        assert by_id[post_id].published_at is None
        assert by_id[post_id].published_at_confidence is PublishedAtConfidence.UNKNOWN
        assert "published_at_raw" in by_id[post_id].meta
    assert by_id["3"].published_at_confidence is PublishedAtConfidence.HIGH


# --- seeded sources / attribution ---------------------------------------------------------


def test_crimson_is_an_anchor_source_with_my_pick(
    engine: Engine, settings: Settings, known_clean: None
) -> None:
    summary = import_jsonl(engine, settings, FIXTURES / "sponsr.jsonl", "crimsonanalytics")
    assert summary["new"] == 3
    with Session(engine) as s:
        src = s.scalars(select(Source).where(Source.slug == "crimsonanalytics")).one()
        inst = s.get(Institution, src.institution_id)
        assert (src.tier, src.my_pick, src.enabled) == (1, True, True)
        assert src.license_class is LicenseClass.PREMIUM
        assert src.url == SPONSR_URL
        assert src.config["jsonl_format"] == "sponsr"
        assert inst is not None and inst.name == "Crimson Analytics"
    docs = _docs(engine, "crimsonanalytics")
    assert {tuple(d.authors) for d in docs} == {("Crimson Analytics",)}


def test_tg_profitking_is_seeded_not_an_anchor(
    engine: Engine, settings: Settings, known_clean: None
) -> None:
    summary = import_jsonl(engine, settings, FIXTURES / "telegram.jsonl", "tg_profitking")
    assert summary["new"] == 3
    with Session(engine) as s:
        src = s.scalars(select(Source).where(Source.slug == "tg_profitking")).one()
        assert (src.tier, src.my_pick) == (3, False)
        assert src.source_type == "telegram"
        assert src.license_class is LicenseClass.PUBLIC
    assert _docs(engine, "tg_profitking")[0].url.startswith("https://t.me/ProfitKing/")
    assert _docs(engine, "tg_profitking")[0].authors == ["Роман Дмитриев"]


def test_seeding_is_idempotent_and_restores_anchor_flags(engine: Engine) -> None:
    with Session(engine) as s, s.begin():
        seed_known_sources(s)
    with Session(engine) as s, s.begin():
        s.execute(
            text("UPDATE sources SET tier = 4, my_pick = false WHERE slug = 'crimsonanalytics'")
        )
    with Session(engine) as s, s.begin():
        seed_known_sources(s)
        seed_known_sources(s)
    with Session(engine) as s:
        src = s.scalars(select(Source).where(Source.slug == "crimsonanalytics")).one()
        assert (src.tier, src.my_pick) == (1, True)
        for slug in KNOWN_SOURCES:
            assert (
                s.scalar(select(func.count()).select_from(Source).where(Source.slug == slug)) == 1
            )
        assert (
            s.scalar(
                select(func.count())
                .select_from(Institution)
                .where(Institution.slug == "crimson-analytics")
            )
            == 1
        )


def test_authors_fall_back_to_empty_when_unconfigured(engine: Engine, settings: Settings) -> None:
    slug = make_source(engine, "sponsr", SPONSR_URL)
    path = _write(settings.data_root.parent / "a.jsonl", [_sponsr(1)])
    import_jsonl(engine, settings, path, slug)
    assert _docs(engine, slug)[0].authors == []


# --- data root safety ---------------------------------------------------------------------


def test_unguarded_data_root_is_refused_before_any_write(
    engine: Engine, tmp_path: Path, sponsr_slug: str
) -> None:
    unsafe = Settings(data_root=tmp_path / "plain-dir", allow_any_data_root=False)
    with pytest.raises(DataRootError):
        import_jsonl(engine, unsafe, FIXTURES / "sponsr.jsonl", sponsr_slug)
    assert _docs(engine, sponsr_slug) == []
    assert not (tmp_path / "plain-dir" / "blobs").exists()


def test_input_file_is_never_modified(
    engine: Engine, settings: Settings, sponsr_slug: str, tmp_path: Path
) -> None:
    copy = tmp_path / "copy.jsonl"
    shutil.copy(FIXTURES / "sponsr.jsonl", copy)
    before = (copy.read_bytes(), copy.stat().st_mtime_ns)
    import_jsonl(engine, settings, copy, sponsr_slug)
    assert (copy.read_bytes(), copy.stat().st_mtime_ns) == before
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == ["copy.jsonl"]
