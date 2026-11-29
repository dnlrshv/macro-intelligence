"""Q11a: language detection at ingestion (web PDF adapter) and the documents.lang backfill."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import Engine, select, text
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.cli import app
from mi.collectors.lang import backfill_document_lang, detect_text_lang, ingestion_lang
from mi.collectors.parse import parse_pdf
from mi.core.settings import Settings
from mi.db.engine import session_factory
from mi.db.models import Document, Event, Source

from .conftest import Site, add_source, make_pdf, visit

NOW = datetime(2026, 11, 24, tzinfo=UTC)
RUSSIAN = (
    "Мониторинг отраслевых финансовых потоков. Платежи экспортеров снизились на 13,7% "
    "относительно нормы, а поступления в добыче угля достигли рекордного отставания."
)
ENGLISH = "Monitoring of sector financial flows. Exporters' payments fell 13.7% below normal."
UKRAINIAN = "Національний банк України підвищив облікову ставку. Інфляція прискорилася у жовтні."


def make_cyrillic_pdf(body: str) -> bytes:
    """A one-page PDF whose font maps single-byte codes to Cyrillic through a /ToUnicode CMap,
    so text extraction yields ``body`` (as a Bank of Russia PDF would)."""
    codes: dict[str, int] = {}
    for char in body:
        if char not in codes:
            codes[char] = 0x21 + len(codes)
    assert len(codes) < 0xDE
    shown = "".join(f"{codes[c]:02X}" for c in body)
    stream = f"BT /F1 12 Tf 72 720 Td <{shown}> Tj ET".encode()
    pairs = "\n".join(f"<{code:02X}> <{ord(char):04X}>" for char, code in codes.items())
    cmap = (
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
        "1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
        f"{len(codes)} beginbfchar\n{pairs}\nendbfchar\n"
        "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    ).encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(cmap) + cmap + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


# --- detection -----------------------------------------------------------------------------------


def test_detect_text_lang_recognises_cyrillic_script_only() -> None:
    assert detect_text_lang(RUSSIAN) == "ru"
    assert detect_text_lang(UKRAINIAN) == "uk"
    assert detect_text_lang(ENGLISH) is None  # Latin script: the configured language decides
    assert detect_text_lang("Сбер") is None  # too few letters to judge
    assert detect_text_lang(None) is None
    # Mostly English with a Russian name inside stays undecided.
    assert detect_text_lang(ENGLISH * 3 + " ЦБ РФ") is None
    assert ingestion_lang("en", RUSSIAN, "en") == "en"  # a declared language wins
    assert ingestion_lang(None, RUSSIAN, "en") == "ru"
    assert ingestion_lang(None, ENGLISH, "en") == "en"


def test_a_russian_pdf_parses_with_lang_ru_and_an_english_one_without_a_guess() -> None:
    russian = parse_pdf(make_cyrillic_pdf(RUSSIAN), now=NOW)
    assert "Платежи экспортеров" in (russian.text or "")
    assert russian.lang == "ru"
    assert parse_pdf(make_pdf(ENGLISH), now=NOW).lang is None


# --- ingestion (web PDF adapter) -----------------------------------------------------------------


@pytest.mark.db
def test_web_pdf_adapter_stores_russian_pdfs_as_ru_despite_a_configured_en(
    engine: Engine, site: Site, settings: Settings
) -> None:
    site.page("/analytics/", "/File/1/finflows.pdf", "/File/2/report.pdf")
    site.add("/File/1/finflows.pdf", make_cyrillic_pdf(RUSSIAN), content_type="application/pdf")
    site.add("/File/2/report.pdf", make_pdf(ENGLISH), content_type="application/pdf")
    ref = add_source(engine, "cbr_like", site.url("/analytics/"), config={"language": "en"})
    result = visit(engine, ref, settings)
    assert result.status == "ok", result.error
    with Session(engine) as session:
        stored = {
            d.url.rsplit("/", 1)[1]: d
            for d in session.scalars(select(Document).where(Document.source_id == ref.id))
        }
    assert stored["finflows.pdf"].lang == "ru"
    assert stored["report.pdf"].lang == "en"


# --- backfill --------------------------------------------------------------------------------------


def _seed(engine: Engine) -> dict[str, object]:
    with session_factory(engine)() as session, session.begin():
        src = Source(
            slug="cbr_analytics_q11a", name="CBR", source_type="web", config={"language": "en"}
        )
        other = Source(slug="other_q11a", name="Other", source_type="web")
        session.add_all([src, other])
        session.flush()

        def doc(source: Source, body: str, lang: str | None, doc_type: str) -> Document:
            row = Document(
                source_id=source.id,
                title="Мониторинг" if body is RUSSIAN else "Report",
                clean_text=body,
                text_sha256=hashlib.sha256(body.encode()).hexdigest(),
                lang=lang,
                doc_type=doc_type,
                content_version=1,
            )
            session.add(row)
            return row

        rows = {
            "ru_pdf_en": doc(src, RUSSIAN, "en", "pdf"),
            "ru_pdf_none": doc(src, RUSSIAN, None, "pdf"),
            "en_pdf_en": doc(src, ENGLISH, "en", "pdf"),
            "ru_pdf_ok": doc(src, RUSSIAN, "ru-RU", "pdf"),
            "ru_html_en": doc(src, RUSSIAN, "en", "html"),
            "other_ru_pdf_en": doc(other, RUSSIAN, "en", "pdf"),
        }
        session.flush()
        return {name: row.id for name, row in rows.items()}


def _lang(engine: Engine, doc_id: object) -> str | None:
    with Session(engine) as session:
        return session.get(Document, doc_id).lang


def _russian_fts_match(engine: Engine, doc_id: object) -> bool:
    # "платежом" stems to "платеж" only under the russian configuration.
    with engine.connect() as conn:
        return bool(
            conn.scalar(
                text(
                    "SELECT tsv @@ to_tsquery('russian', 'платежом') FROM documents WHERE id = :id"
                ),
                {"id": doc_id},
            )
        )


@pytest.mark.db
def test_backfill_is_a_dry_run_by_default_and_apply_fixes_lang_fts_and_audit(
    engine: Engine,
) -> None:
    ids = _seed(engine)
    assert not _russian_fts_match(engine, ids["ru_pdf_en"])

    dry = backfill_document_lang(engine, sources=["cbr_analytics_q11a"])
    assert not dry.applied
    assert {c.document_id for c in dry.changes} == {str(ids["ru_pdf_en"]), str(ids["ru_pdf_none"])}
    assert all(c.new == "ru" for c in dry.changes)
    assert _lang(engine, ids["ru_pdf_en"]) == "en"  # nothing written

    applied = backfill_document_lang(engine, sources=["cbr_analytics_q11a"], apply=True)
    assert applied.applied and len(applied.changes) == 2
    assert _lang(engine, ids["ru_pdf_en"]) == "ru" and _lang(engine, ids["ru_pdf_none"]) == "ru"
    # Untouched: English text, already-Russian, another doc type, another source.
    assert _lang(engine, ids["en_pdf_en"]) == "en"
    assert _lang(engine, ids["ru_pdf_ok"]) == "ru-RU"
    assert _lang(engine, ids["ru_html_en"]) == "en"
    assert _lang(engine, ids["other_ru_pdf_en"]) == "en"
    # Language drives the full-text configuration: the generated vector follows.
    assert _russian_fts_match(engine, ids["ru_pdf_en"])
    with Session(engine) as session:
        events = list(
            session.scalars(
                select(Event).where(
                    Event.kind == "document.lang_corrected",
                    Event.entity_id.in_([str(ids["ru_pdf_en"]), str(ids["ru_pdf_none"])]),
                )
            )
        )
    assert sorted((e.payload["old"] or "", e.payload["new"]) for e in events) == [
        ("", "ru"),
        ("en", "ru"),
    ]
    # Idempotent.
    assert backfill_document_lang(engine, sources=["cbr_analytics_q11a"], apply=True).changes == []


@pytest.mark.db
def test_backfill_cli_dry_run_then_apply(
    engine: Engine, scratch_dsn: str, data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = _seed(engine)
    monkeypatch.setenv("MI_PG_DSN", scratch_dsn)
    runner = CliRunner()
    dry = runner.invoke(app, ["collect", "backfill-lang", "--source", "cbr_analytics_q11a"])
    assert dry.exit_code == 0, dry.output
    report = json.loads(dry.output[dry.output.index("{") :])
    assert report["applied"] is False and report["changes"] == 2
    assert _lang(engine, ids["ru_pdf_en"]) == "en"
    wide = runner.invoke(app, ["collect", "backfill-lang", "--all-doc-types"])
    assert json.loads(wide.output[wide.output.index("{") :])["changes"] == 4
    done = runner.invoke(
        app, ["collect", "backfill-lang", "--source", "cbr_analytics_q11a", "--apply"]
    )
    assert done.exit_code == 0, done.output
    assert json.loads(done.output[done.output.index("{") :])["applied"] is True
    assert _lang(engine, ids["ru_pdf_en"]) == "ru"
