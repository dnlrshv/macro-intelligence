"""Text-based language detection at ingestion and the ``documents.lang`` backfill (Q11a).

The 2026-11-24 paid-seat trial found all eight Bank of Russia analytics reports (``cbr_analytics``,
Russian PDFs found by the web collector's PDF adapter) stored with ``lang = 'en'``. A PDF declares
no language (``mi.collectors.parse.parse_pdf`` had none), so the collector fell back to the
source's configured language. ``documents.lang`` drives the full-text configuration
(``documents.tsv``: ``russian`` vs ``english`` stemming), the prompt metadata of every model call,
and market-context labels (``docs/labels.md``: Russian-language documents get IMOEX, USD/RUB and
OFZ).

:func:`detect_text_lang` is deliberately narrow: it only recognises Cyrillic-script text (Russian,
or Ukrainian by its own letters) and returns None for anything else, so a declared language or the
source's configured language still applies to Latin-script text (English vs German cannot be told
apart by script).

:func:`backfill_document_lang` corrects stored rows. It is a dry run unless ``apply=True``; each
applied change is an ``events`` row (``document.lang_corrected``) with the old and new value.
Applying it to a deployment is an owner operation, not part of Q11a.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Engine, func, select, update
from sqlalchemy.orm import Session

from mi.db.events import record_event
from mi.db.models import Document, Source

DETECTOR_VERSION = "script-v1"
_SAMPLE_CHARS = 20000
_MIN_LETTERS = 40
_CYRILLIC_SHARE = 0.6
_UKRAINIAN = frozenset("іїєґІЇЄҐ")
_UKRAINIAN_SHARE = 0.005


def detect_text_lang(text: str | None) -> str | None:
    """``ru`` (or ``uk``) when the text is predominantly Cyrillic, else None."""
    if not text:
        return None
    cyrillic = latin = ukrainian = 0
    for char in text[:_SAMPLE_CHARS]:
        if "Ѐ" <= char <= "ӿ":
            cyrillic += 1
            if char in _UKRAINIAN:
                ukrainian += 1
        elif ("a" <= char <= "z") or ("A" <= char <= "Z"):
            latin += 1
    letters = cyrillic + latin
    if letters < _MIN_LETTERS or cyrillic / letters < _CYRILLIC_SHARE:
        return None
    return "uk" if ukrainian / cyrillic >= _UKRAINIAN_SHARE else "ru"


def ingestion_lang(declared: str | None, text: str | None, configured: str | None) -> str | None:
    """The language stored at ingestion: a declared language (``<html lang>``) wins, then the
    text's script (:func:`detect_text_lang`), then the source's configured language."""
    return declared or detect_text_lang(text) or configured


@dataclass
class LangChange:
    document_id: str
    source: str
    doc_type: str | None
    old: str | None
    new: str


@dataclass
class LangBackfillReport:
    applied: bool
    scanned: int = 0
    changes: list[LangChange] = field(default_factory=list)

    def as_dict(self, *, sample: int = 20) -> dict[str, Any]:
        by_source: dict[str, int] = {}
        for change in self.changes:
            by_source[change.source] = by_source.get(change.source, 0) + 1
        return {
            "applied": self.applied,
            "detector": DETECTOR_VERSION,
            "scanned": self.scanned,
            "changes": len(self.changes),
            "changes_by_source": dict(sorted(by_source.items())),
            "sample": [vars(c) for c in self.changes[:sample]],
        }


def _primary(lang: str | None) -> str:
    return (lang or "").split("-", 1)[0].strip().lower()


def backfill_document_lang(
    engine: Engine,
    *,
    sources: Sequence[str] | None = None,
    doc_types: Sequence[str] | None = ("pdf",),
    apply: bool = False,
    limit: int | None = None,
    actor: str = "mi collect backfill-lang",
) -> LangBackfillReport:
    """Find (and with ``apply`` correct) documents whose stored ``lang`` contradicts their text.

    Candidates are documents with Cyrillic text whose primary language subtag is not the detected
    one, restricted to ``sources`` (slugs) and ``doc_types`` (default ``pdf``: the source class
    whose PDFs declare no language; None for every type). Only :func:`detect_text_lang` results
    are written. An applied change also re-derives ``documents.tsv`` (a generated column) and
    bumps ``updated_at``; ``content_version`` and every stored annotation stay unchanged.
    """
    report = LangBackfillReport(applied=apply)
    query = (
        select(Document.id, Document.lang, Document.clean_text, Document.doc_type, Source.slug)
        .join(Source, Source.id == Document.source_id)
        .where(
            Document.clean_text.is_not(None),
            Document.clean_text.op("~")("[А-Яа-яЁёІіЇїЄєҐґ]"),
        )
        .order_by(Document.id)
    )
    if sources:
        query = query.where(Source.slug.in_(list(sources)))
    if doc_types:
        query = query.where(Document.doc_type.in_(list(doc_types)))
    with Session(engine) as session:
        for doc_id, lang, text, doc_type, slug in session.execute(
            query.execution_options(yield_per=200)
        ):
            report.scanned += 1
            detected = detect_text_lang(text)
            if detected is None or _primary(lang) == detected:
                continue
            report.changes.append(LangChange(str(doc_id), slug, doc_type, lang, detected))
            if limit is not None and len(report.changes) >= limit:
                break
    if not apply or not report.changes:
        return report
    with Session(engine) as session, session.begin():
        for change in report.changes:
            doc_id = uuid.UUID(change.document_id)
            result = session.execute(
                update(Document)
                .where(
                    Document.id == doc_id,
                    Document.lang.is_(None) if change.old is None else Document.lang == change.old,
                )
                .values(lang=change.new, updated_at=func.now())
            )
            if result.rowcount != 1:  # changed concurrently: leave it for the next run
                continue
            record_event(
                session,
                "document.lang_corrected",
                entity_type="document",
                entity_id=doc_id,
                actor=actor,
                payload={"old": change.old, "new": change.new, "detector": DETECTOR_VERSION},
            )
    return report
