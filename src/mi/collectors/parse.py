"""Parse fetched bytes into text documents.

HTML goes through readability (main-content extraction); PDFs through pdfplumber with pypdf as
the fallback. Everything fetched is untrusted: it is reduced to plain text and metadata, never
executed, and instructions inside it are just text. Nothing here follows links or runs scripts.
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import UTC, datetime, tzinfo
from typing import Any

from bs4 import BeautifulSoup
from readability import Document as ReadabilityDocument

from mi.core.doc_time import ParsedTimestamp, parse_timestamp_with_provenance
from mi.db.models import PublishedAtConfidence
from mi.ops.window import heavy

log = logging.getLogger(__name__)

EARLIEST_PUBLISHED = datetime(1900, 1, 1, tzinfo=UTC)
_DROP_TAGS = ("script", "style", "noscript", "template", "iframe", "object", "embed", "svg")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f​-‏‪-‮﻿]")
_PDF_GLYPH_BULLET_RE = re.compile(r"[\uf000-\uf0ff]")
_BLANKS_RE = re.compile(r"\n{3,}")
_URL_DATE_RE = re.compile(
    r"/((?:19|20)\d{2})[/-](0[1-9]|1[0-2])(?:[/-](0[1-9]|[12]\d|3[01]))?(?:/|$|-)"
)
_CHARSET_RE = re.compile(rb"""<meta[^>]+charset=["']?\s*([A-Za-z0-9_\-]+)""", re.IGNORECASE)
_COMPACT_ISO_MINUTE_RE = re.compile(r"^\d{8}T\d{4}[+-]\d{4}$")
MIN_READABILITY_CHARS = 200
PDF_LAYOUT_MAX_PAGES = 150
PDF_LAYOUT_PAGE_SECONDS = 20.0
PDF_LAYOUT_MAX_OBJECTS = 5000


@dataclass(frozen=True)
class ParsedDocument:
    text: str | None
    title: str | None = None
    lang: str | None = None
    authors: list[str] = field(default_factory=list)
    published_at: datetime | None = None
    published_at_confidence: PublishedAtConfidence = PublishedAtConfidence.UNKNOWN
    published_at_tz: str | None = None
    published_at_date_only: bool = False
    edited_at: datetime | None = None
    parser: str = "none"
    error: str | None = None
    published_at_raw: str | None = None
    tags: list[str] = field(default_factory=list)
    rubric: list[str] = field(default_factory=list)
    lead: str | None = None
    paywalled: bool | None = None
    layout_skipped: int = 0
    layout_timeout: bool = False


def clean_text(text: str, *, pdf: bool = False) -> str:
    """Normalise to NFC, drop control and zero-width characters (Postgres rejects NUL), and
    collapse runs of blank lines and spaces. PDF text also drops private-use glyph bullets."""
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = _CONTROL_RE.sub("", text)
    if pdf:
        text = _PDF_GLYPH_BULLET_RE.sub("", text)
    lines = [re.sub(r"[ \t\xa0]+", " ", line).strip() for line in text.split("\n")]
    return _BLANKS_RE.sub("\n\n", "\n".join(lines)).strip()


def clean_line(value: str | None) -> str | None:
    if not value:
        return None
    return clean_text(value).replace("\n", " ").strip() or None


def clamp_published(value: datetime | None, *, now: datetime) -> datetime | None:
    """None unless ``value`` is within the schema's sanity bounds (>= 1900, not > now + 2 days)."""
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    if value < EARLIEST_PUBLISHED or value > now:
        return None
    return value


def _parse_date(value: Any, *, default_tz: str | tzinfo | None = None) -> ParsedTimestamp | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        if _COMPACT_ISO_MINUTE_RE.fullmatch(value):
            try:
                value = datetime.strptime(value, "%Y%m%dT%H%M%z")
            except ValueError:
                return None
    return parse_timestamp_with_provenance(value, default_tz=default_tz)


def decode_html(content: bytes, header_charset: str | None = None) -> str:
    candidates: list[str] = []
    if header_charset:
        candidates.append(header_charset)
    if match := _CHARSET_RE.search(content[:4096]):
        candidates.append(match.group(1).decode("ascii", errors="ignore"))
    candidates.append("utf-8")
    for charset in candidates:
        try:
            return content.decode(charset)
        except (LookupError, UnicodeDecodeError):
            continue
    return content.decode("utf-8", errors="replace")


def _meta(soup: BeautifulSoup, *names: str) -> str | None:
    for name in names:
        tag = soup.find("meta", attrs={"property": name}) or soup.find("meta", attrs={"name": name})
        content = tag.get("content") if tag else None
        if isinstance(content, str) and content.strip():
            return content.strip()
    return None


def _json_ld(soup: BeautifulSoup) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            data = json.loads(tag.string or "")
        except (TypeError, ValueError):
            continue
        for node in data if isinstance(data, list) else [data]:
            if isinstance(node, dict):
                items.extend(node["@graph"] if isinstance(node.get("@graph"), list) else [node])
    return [i for i in items if isinstance(i, dict)]


def _authors(soup: BeautifulSoup, ld: list[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    for tag in soup.find_all("meta", attrs={"name": "author"}):
        if isinstance(tag.get("content"), str):
            names.append(tag["content"])
    for node in ld:
        author = node.get("author")
        for a in author if isinstance(author, list) else [author]:
            if isinstance(a, dict) and isinstance(a.get("name"), str):
                names.append(a["name"])
            elif isinstance(a, str):
                names.append(a)
    out: list[str] = []
    for name in names:
        cleaned = clean_line(name)
        if cleaned and cleaned not in out:
            out.append(cleaned)
    return out


def _publication(
    soup: BeautifulSoup,
    ld: list[dict[str, Any]],
    url: str,
    now: datetime,
    *,
    default_tz: str | tzinfo | None = None,
    metadata_only: bool = False,
) -> tuple[datetime | None, PublishedAtConfidence, str | None, bool, str | None]:
    meta_names = ("article:published_time", "og:article:published_time", "datePublished")
    if not metadata_only:
        meta_names += (
            "pubdate",
            "date",
            "DC.date.issued",
            "citation_publication_date",
        )
    raw: list[Any] = [_meta(soup, *meta_names)]
    if metadata_only:
        tag = soup.select_one('meta[itemprop="datePublished"]')
        if tag is not None:
            raw.append(tag.get("content"))
    raw.extend(node.get("datePublished") for node in ld)
    time_tag = soup.find("time", attrs={"datetime": True})
    if time_tag is not None and not metadata_only:
        raw.append(time_tag.get("datetime"))
    for value in raw:
        parsed_ts = _parse_date(value, default_tz=default_tz)
        if parsed_ts is not None:
            clamped = clamp_published(parsed_ts.value, now=now)
            if clamped is not None:
                return (
                    clamped,
                    PublishedAtConfidence.HIGH,
                    parsed_ts.tz_provenance,
                    parsed_ts.date_only,
                    str(value),
                )
    match = _URL_DATE_RE.search(url)
    if match and not metadata_only:
        try:
            guess = datetime(
                int(match.group(1)), int(match.group(2)), int(match.group(3) or 1), tzinfo=UTC
            )
        except ValueError:
            guess = None
        guess = clamp_published(guess, now=now)
        if guess is not None:
            return guess, PublishedAtConfidence.MEDIUM, "date_only", True, match.group(0)
    return None, PublishedAtConfidence.UNKNOWN, None, False, None


def _modified_at(
    soup: BeautifulSoup,
    ld: list[dict[str, Any]],
    now: datetime,
    *,
    default_tz: str | tzinfo | None = None,
    include_itemprop: bool = False,
) -> datetime | None:
    raw: list[Any] = [
        _meta(
            soup,
            "article:modified_time",
            "og:article:modified_time",
            "og:updated_time",
            "dateModified",
            "last-modified",
        )
    ]
    if include_itemprop:
        tag = soup.select_one('meta[itemprop="dateModified"]')
        if tag is not None:
            raw.append(tag.get("content"))
    raw.extend(node.get("dateModified") for node in ld)
    for value in raw:
        parsed_ts = _parse_date(value, default_tz=default_tz)
        if parsed_ts is not None:
            clamped = clamp_published(parsed_ts.value, now=now)
            if clamped is not None:
                return clamped
    return None


def _visible_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(_DROP_TAGS):
        tag.decompose()
    return soup.get_text("\n")


def html_title(content: bytes, *, fallback: str | None = None) -> str | None:
    """Cheap page title (``<title>`` / og:title) without running readability."""
    soup = BeautifulSoup(decode_html(content), "html.parser")
    return (
        clean_line(_meta(soup, "og:title", "twitter:title"))
        or clean_line(soup.title.get_text() if soup.title else None)
        or clean_line(fallback)
    )


@heavy
def parse_html(
    content: bytes,
    *,
    url: str,
    now: datetime,
    header_charset: str | None = None,
    fallback_title: str | None = None,
    default_lang: str | None = None,
    default_tz: str | tzinfo | None = None,
    body_selector: str | None = None,
    capture_article_metadata: bool = False,
    publication_metadata_only: bool = False,
) -> ParsedDocument:
    """Main text via readability; falls back to all visible text for pages it cannot score."""
    html = decode_html(content, header_charset)
    soup = BeautifulSoup(html, "html.parser")
    ld = _json_ld(soup)
    title = (
        clean_line(_meta(soup, "og:title", "twitter:title"))
        or clean_line(soup.title.get_text() if soup.title else None)
        or clean_line(fallback_title)
    )
    html_tag = soup.find("html")
    lang = (
        clean_line(
            html_tag.get("lang") if html_tag and isinstance(html_tag.get("lang"), str) else None
        )
        or default_lang
    )
    published_at, confidence, published_tz, date_only, published_raw = _publication(
        soup, ld, url, now, default_tz=default_tz, metadata_only=publication_metadata_only
    )
    edited_at = _modified_at(
        soup, ld, now, default_tz=default_tz, include_itemprop=publication_metadata_only
    )
    selected = soup.select_one(body_selector) if body_selector else None
    if selected is not None:
        body = selected.get("content") if selected.name == "meta" else _visible_text(str(selected))
        text = clean_text(body) if isinstance(body, str) else ""
    else:
        text = ""
    tags: list[str] = []
    rubric: list[str] = []
    lead = None
    paywalled = None
    if capture_article_metadata:
        tags = list(
            dict.fromkeys(
                tag
                for value in [
                    *(node.get("content") for node in soup.select('meta[property="article:tag"]')),
                    *(_meta(soup, "analytics:tags") or "").split(","),
                ]
                if isinstance(value, str) and (tag := clean_line(value))
            )
        )
        if section := clean_line(_meta(soup, "article:section")):
            rubric = [section]
        lead = clean_line(_meta(soup, "description", "og:description"))
        for node in ld:
            is_free = node.get("isAccessibleForFree")
            if isinstance(is_free, bool):
                paywalled = not is_free
                break
            if isinstance(is_free, str) and is_free.lower() in {"true", "false"}:
                paywalled = is_free.lower() == "false"
                break
    if text:
        parser = "article-selector"
    else:
        text, title, parser = _infer_html_text(html, title, url)
    return ParsedDocument(
        text=text or None,
        title=title,
        lang=lang,
        authors=_authors(soup, ld),
        published_at=published_at,
        published_at_confidence=confidence,
        published_at_tz=published_tz,
        published_at_date_only=date_only,
        edited_at=edited_at,
        parser=parser,
        published_at_raw=published_raw,
        tags=tags,
        rubric=rubric,
        lead=lead,
        paywalled=paywalled,
    )


def _infer_html_text(html: str, title: str | None, url: str) -> tuple[str, str | None, str]:
    parser = "readability"
    try:
        article = ReadabilityDocument(html)
        text = clean_text(_visible_text(article.summary(html_partial=True)))
        if title is None:
            title = clean_line(article.short_title())
    except Exception as exc:  # readability raises on malformed/empty documents
        log.warning("readability failed for %s: %s", url, exc)
        text = ""
    if len(text) < MIN_READABILITY_CHARS:
        fallback = clean_text(_visible_text(html))
        if len(fallback) > len(text):
            text, parser = fallback, "visible-text"
    return text, title, parser


def _pdf_layout_limits() -> tuple[int, float, int]:
    try:
        max_pages = int(os.environ.get("MI_PDF_LAYOUT_MAX_PAGES", PDF_LAYOUT_MAX_PAGES))
    except ValueError:
        max_pages = PDF_LAYOUT_MAX_PAGES
    try:
        page_seconds = float(os.environ.get("MI_PDF_LAYOUT_PAGE_SECONDS", PDF_LAYOUT_PAGE_SECONDS))
    except ValueError:
        page_seconds = PDF_LAYOUT_PAGE_SECONDS
    if not math.isfinite(page_seconds):
        page_seconds = PDF_LAYOUT_PAGE_SECONDS
    try:
        max_objects = int(os.environ.get("MI_PDF_LAYOUT_MAX_OBJECTS", PDF_LAYOUT_MAX_OBJECTS))
    except ValueError:
        max_objects = PDF_LAYOUT_MAX_OBJECTS
    return max(0, max_pages), max(0.0, page_seconds), max(0, max_objects)


@heavy
def parse_pdf(
    content: bytes,
    *,
    now: datetime,
    fallback_title: str | None = None,
    default_tz: str | tzinfo | None = None,
) -> ParsedDocument:
    """Text via pdfplumber; pypdf when pdfplumber fails or finds no text."""
    errors: list[str] = []
    text, parser = "", "none"
    layout_skipped = 0
    layout_timeout = False
    try:
        import pdfplumber

        from mi.collectors.pdf_layout import (
            LayoutTimeout,
            column_page_text,
            page_layout_budget,
            page_text,
        )

        max_pages, page_seconds, max_objects = _pdf_layout_limits()
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            pages = []
            for index, page in enumerate(pdf.pages):
                skip_layout = index >= max_pages
                if not skip_layout:
                    try:
                        with page_layout_budget(page_seconds):
                            skip_layout = len(page.chars) + len(page.edges) > max_objects
                            if not skip_layout:
                                page_content = page_text(page)
                            elif len(page.chars) <= max_objects and len(page.edges) <= max_objects:
                                page_content = column_page_text(page)
                                skip_layout = False
                                layout_skipped += 1
                    except LayoutTimeout:
                        layout_timeout = True
                        skip_layout = True
                if skip_layout:
                    layout_skipped += 1
                    page_content = page.extract_text() or ""
                pages.append(page_content)
                page.close()  # release each page's cached layout and objects
        text, parser = clean_text("\n\n".join(pages), pdf=True), "pdfplumber"
    except Exception as exc:
        errors.append(f"pdfplumber: {exc}")
    title: str | None = None
    published: datetime | None = None
    published_tz: str | None = None
    date_only = False
    authors: list[str] = []
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        if not text:
            text, parser = (
                clean_text("\n\n".join(p.extract_text() or "" for p in reader.pages), pdf=True),
                "pypdf",
            )
        meta = reader.metadata
        if meta is not None:
            title = clean_line(meta.title)
            parsed_creation = _parse_date(meta.creation_date, default_tz=default_tz)
            if parsed_creation is not None:
                published = clamp_published(parsed_creation.value, now=now)
                if published is not None:
                    published_tz = parsed_creation.tz_provenance
                    date_only = parsed_creation.date_only
            authors = [a for a in [clean_line(meta.author)] if a]
    except Exception as exc:
        errors.append(f"pypdf: {exc}")
    if title is None:
        title = clean_line(fallback_title) or clean_line(
            text.split("\n", 1)[0][:200] if text else None
        )
    from mi.collectors.lang import detect_text_lang

    return ParsedDocument(
        text=text or None,
        title=title,
        # A PDF declares no language: Cyrillic-script text is recognised (Q11a: Bank of Russia
        # PDFs were stored as the source's configured "en"); other text falls back to the source.
        lang=detect_text_lang(text),
        authors=authors,
        published_at=published,
        published_at_confidence=(
            PublishedAtConfidence.HIGH if published else PublishedAtConfidence.UNKNOWN
        ),
        published_at_tz=published_tz,
        published_at_date_only=date_only,
        parser=parser,
        layout_skipped=layout_skipped,
        layout_timeout=layout_timeout,
        error="; ".join(errors) if errors and not text else None,
    )
