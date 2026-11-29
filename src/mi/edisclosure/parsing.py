"""e-disclosure.ru HTML parser, MSK timestamp provenance, and failure diagnosis.

Ports and hardens ``ingestion/edisclosure_parsing.py`` from the read-only reference
``dnlrshv/trading-bot``:
- Reuses ``mi.core.doc_time.parse_timestamp_with_provenance(..., default_tz="Europe/Moscow")``
  so all e-disclosure timestamps carry explicit ``Europe/Moscow`` (MSK) provenance and
  ``PublishedAtConfidence`` (``HIGH`` when HH:MM is present, ``MEDIUM`` when date-only).
- Detects servicepipe rotated-image CAPTCHA and 403 REQUEST-IP blocks via
  ``mi.collectors.challenge.detect_bot_challenge`` plus e-disclosure redirect URLs.
- Supports both the legacy ``table.zebra.noBorderTbl`` selector and fallback 714-P
  table selectors (tables carrying ``Дата события`` / ``Дата публикации`` / ``Событие``
  headers or ``/portal/event.aspx?EventId=`` links) so benign CSS class drift does not
  silently drop filings into ``no_table``.
- Provides ``diagnose_unparsed_sample`` and ``diagnose_unparsed_directory`` to inspect
  saved ``*_blocked_*.html`` and ``*_no_table_*.html`` captures against the reference
  selector contract.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit, urlunsplit
from zoneinfo import ZoneInfo

import yaml
from bs4 import BeautifulSoup, Tag

from mi.collectors.challenge import detect_bot_challenge
from mi.core.doc_time import parse_timestamp_with_provenance
from mi.db.models import PublishedAtConfidence
from mi.edisclosure.taxonomy import (
    classify_filing_type,
    is_dividend_recommendation,
    is_relevant_filing,
)

EDISCLOSURE_BASE_URL = "https://e-disclosure.ru"
COMPANY_PAGE_URL_TEMPLATE = "https://e-disclosure.ru/portal/company.aspx?id={emitent_id}"
EVENT_PAGE_URL_TEMPLATE = "https://e-disclosure.ru/portal/event.aspx?EventId={event_id}"
DEFAULT_MAPPING_PATH = Path(__file__).with_name("edisclosure_mapping.yaml")
FILING_TABLE_SELECTOR = "table.zebra.noBorderTbl"
MAX_ROWS_PER_TICKER = 200
MAX_CONSECUTIVE_OLD_ROWS = 3

MSK = ZoneInfo("Europe/Moscow")
PageStatus = Literal["ok", "blocked", "no_table"]
FailureCategory = Literal[
    "challenge_interstitial",
    "markup_selector_drift",
    "incomplete_or_empty_shell",
    "unknown_dom_no_table",
    "healthy_legacy_table",
]

_EVENT_ID_RE = re.compile(r"EventId=([A-Za-z0-9\-]+)", re.IGNORECASE)
_MIN_DATE_DIGITS = 8
_MIN_TABLE_CELLS = 3
_SAMPLE_FILENAME_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})_(?P<status>blocked|no_table)_(?P<ticker>[A-Za-z0-9._-]+)\.html$"
)

# Detailed markers for diagnosing interstitials vs markup changes.
# Deliberately excludes bare "servicepipe.ru" / "servicepipe.tech" because healthy pages
# may embed passive vendor scripts or mention vendor domains in untrusted filing text.
_INTERSTITIAL_DIAGNOSTIC_MARKERS: tuple[tuple[str, str], ...] = (
    ("sp_rotated_captcha", "servicepipe rotated-image CAPTCHA asset"),
    ('id="captcha_root"', "servicepipe captcha_root DOM container"),
    ("id='captcha_root'", "servicepipe captcha_root DOM container"),
    ("разверните картинку горизонтально", "servicepipe Russian rotation prompt"),
    ("имеем дело именно с вами, а не с ботом", "servicepipe Russian anti-bot prompt"),
    ("а не с ботом", "servicepipe Russian anti-bot prompt"),
    ('id="request-ip"', "servicepipe 403/interstitial REQUEST-IP block"),
    ("id='request-ip'", "servicepipe 403/interstitial REQUEST-IP block"),
    ("__js_p_", "servicepipe JS challenge cookie/parameter"),
)

_ALLOWED_EDISCLOSURE_HOSTS: frozenset[str] = frozenset({"e-disclosure.ru", "www.e-disclosure.ru"})
_SCHEME_PREFIX_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*:")


@dataclass(slots=True)
class FilingRecord:
    """Normalized disclosure filing parsed from an e-disclosure company page."""

    id: str
    legacy_article_id: str
    canonical_external_id: str
    ticker: str
    emitent_id: int | None
    issuer_text: str | None
    event_id: str | None
    published_at: datetime
    published_at_confidence: PublishedAtConfidence
    published_at_tz: str
    published_at_date_only: bool
    pub_date_raw: str
    event_date_raw: str
    title: str
    filing_type: str
    summary: str = ""
    body: str = ""
    body_source_url: str = ""
    event_url: str = ""
    source: str = "e-disclosure.ru"
    dividend_recommendation: bool = False


@dataclass(frozen=True, slots=True)
class PageParseResult:
    """Outcome of parsing one e-disclosure company page."""

    status: PageStatus
    records: list[FilingRecord]
    reason: str = ""
    selector_mode: str = "none"
    issuer_text: str | None = None
    challenge_vendor: str | None = None


@dataclass(frozen=True, slots=True)
class SampleDiagnosis:
    """Diagnostic classification of a saved ``*_blocked_*.html`` or ``*_no_table_*.html`` file."""

    filename: str
    url: str
    failure_category: FailureCategory
    reference_status: PageStatus
    mi_status: PageStatus
    vendor: str | None
    matched_markers: tuple[str, ...] = field(default_factory=tuple)
    recovered_records_count: int = 0
    summary: str = ""


def load_issuer_mapping(path: Path | None = None) -> dict[str, int]:
    """Load ticker -> EmitentId mapping from YAML (defaults to bundled 156-ticker mapping)."""
    mapping_path = path or DEFAULT_MAPPING_PATH
    if not mapping_path.is_file():
        return {}
    raw = yaml.safe_load(mapping_path.read_text(encoding="utf-8")) or {}
    entries = raw.get("mapping") or raw.get("issuers") or {}
    if not isinstance(entries, Mapping):
        return {}
    result: dict[str, int] = {}
    for ticker, info in entries.items():
        if isinstance(info, Mapping) and "emitent_id" in info:
            result[str(ticker).strip().upper()] = int(info["emitent_id"])
        elif isinstance(info, int):
            result[str(ticker).strip().upper()] = int(info)
    return result


def group_tickers_by_emitent_id(mapping: Mapping[str, int]) -> dict[int, list[str]]:
    """Group tickers sharing an EmitentId (e.g. dual-class SBER/SBERP -> 3043)."""
    grouped: dict[int, list[str]] = {}
    for ticker, emitent_id in mapping.items():
        grouped.setdefault(int(emitent_id), []).append(str(ticker).strip().upper())
    return grouped


def make_filing_id(
    ticker: str,
    event_id: str | None,
    pub_date: str,
    event_date: str,
    title: str,
) -> str:
    """Return a deterministic per-ticker filing ID."""
    normalized_ticker = ticker.strip().upper()
    if event_id:
        return f"{normalized_ticker}_{event_id}"
    digest = hashlib.sha256(
        f"{normalized_ticker}|{pub_date}|{event_date}|{title}".encode()
    ).hexdigest()[:12]
    return f"edisclosure_{digest}"


def make_legacy_article_id(ticker: str, url_or_title: str, pub_date_str: str) -> str:
    """Return the 64-hex SHA256 article ID used by trading-bot's ``edisclosure_parsing.py``."""
    base_id = f"{ticker.strip().upper()}|{url_or_title}|{pub_date_str}"
    return hashlib.sha256(base_id.encode("utf-8")).hexdigest()


def make_canonical_external_id(
    emitent_id: int | None,
    ticker: str,
    event_id: str | None,
    pub_date: str,
    event_date: str,
    title: str,
) -> str:
    """Return a canonical issuer-level filing ID for ``documents.external_id``.

    Dual-class shares (e.g. ``SBER`` and ``SBERP`` sharing ``emitent_id=3043``) resolve to
    the same canonical ``Document`` while retaining distinct per-ticker ``FilingRecord.id``
    and ``DisclosureScore`` rows.
    """
    scope = (
        f"emitent:{emitent_id}" if emitent_id is not None else f"ticker:{ticker.strip().upper()}"
    )
    if event_id:
        return f"edisclosure:{scope}:{event_id}"
    digest = hashlib.sha256(f"{scope}|{pub_date}|{event_date}|{title}".encode()).hexdigest()[:16]
    return f"edisclosure:{scope}:{digest}"


def normalize_edisclosure_event_url(href: str) -> str:
    """Validate and normalize an ``event_url`` from untrusted e-disclosure HTML.

    Only permits ``https://`` URLs on ``e-disclosure.ru`` or ``www.e-disclosure.ru``
    (port 443, no userinfo) or relative paths resolved against ``https://e-disclosure.ru``.
    Rejects ``http://``, localhost/internal IPs, off-origin hosts, protocol-relative
    ``//...`` links, and non-HTTPS schemes by returning ``""``.
    """
    raw = href.strip()
    if not raw or raw.startswith(("//", "\\")):
        return ""
    if "://" in raw or _SCHEME_PREFIX_RE.match(raw):
        try:
            parts = urlsplit(raw)
            port = parts.port
        except ValueError:
            return ""
        if parts.scheme.lower() != "https":
            return ""
        if parts.username is not None or parts.password is not None:
            return ""
        if port not in (None, 443):
            return ""
        host = (parts.hostname or "").lower()
        if host not in _ALLOWED_EDISCLOSURE_HOSTS:
            return ""
        path = parts.path or "/"
        if not path.startswith("/") or "\\" in path:
            return ""
        return urlunsplit(("https", host, path, parts.query, ""))

    try:
        rel_parts = urlsplit(raw)
    except ValueError:
        return ""
    if rel_parts.scheme or rel_parts.netloc:
        return ""
    rel_path = "/" + rel_parts.path.lstrip("/")
    if "\\" in rel_path:
        return ""
    return urlunsplit(("https", "e-disclosure.ru", rel_path, rel_parts.query, ""))


def parse_msk_publication_date(
    date_str: str,
) -> tuple[datetime, PublishedAtConfidence, str, bool] | None:
    """Parse an e-disclosure timestamp (``DD.MM.YYYY HH:MM`` or ``DD.MM.YYYY``) via Q1a.

    Intraday timestamps are interpreted in ``Europe/Moscow`` (MSK) and converted to UTC
    with ``PublishedAtConfidence.HIGH``. Date-only strings retain their Q1a calendar date
    at ``00:00:00+00:00`` with ``tz_provenance='date_only:Europe/Moscow'`` and
    ``PublishedAtConfidence.MEDIUM`` so ``effective_availability`` and ``compute_trading_date``
    anchor to the next trading session open without shifting back one UTC calendar day.
    """
    cleaned = date_str.strip()
    if not cleaned or len(cleaned) < _MIN_DATE_DIGITS:
        return None
    parsed = parse_timestamp_with_provenance(cleaned, default_tz="Europe/Moscow")
    if parsed is None:
        return None
    confidence = PublishedAtConfidence.MEDIUM if parsed.date_only else PublishedAtConfidence.HIGH
    tz_provenance = parsed.tz_provenance or "Europe/Moscow"
    return parsed.value, confidence, tz_provenance, parsed.date_only


def detect_interstitial(
    html: str,
    final_url: str = "",
    *,
    status_code: int = 200,
    headers: Mapping[str, str] | None = None,
) -> tuple[str, str] | None:
    """Return ``(vendor, reason)`` if the response is a bot challenge or interstitial."""
    if "back_location=" in final_url:
        return ("servicepipe", "servicepipe_captcha")
    lower = html.lower()
    for marker, description in _INTERSTITIAL_DIAGNOSTIC_MARKERS:
        if marker in lower:
            reason = (
                "forbidden"
                if "request-ip" in marker and "sp_rotated_captcha" not in lower
                else "servicepipe_captcha"
            )
            return ("servicepipe", f"{reason} ({description})")
    vendor = detect_bot_challenge(status_code, html, headers)
    if vendor is not None:
        return (vendor, f"bot challenge ({vendor})")
    return None


def _extract_issuer_text(soup: BeautifulSoup) -> str | None:
    for selector in (
        "div#cont_wrap h1",
        "div#cont_wrap h2",
        "section.issuer-card h1",
        "div.company-header h1",
        "div.company-header h2",
    ):
        node = soup.select_one(selector)
        if node is not None:
            text = " ".join(node.get_text(" ").split()).strip()
            if text and text.lower() not in {"карточка компании", "раскрытие информации"}:
                return text
    title_node = soup.find("title")
    if title_node is not None:
        raw_title = " ".join(title_node.get_text(" ").split()).strip()
        if " - " in raw_title:
            candidate = raw_title.split(" - ", 1)[0].strip()
            if candidate and candidate.lower() not in {
                "карточка компании",
                "раскрытие информации",
            }:
                return candidate
    return None


def _find_legacy_table(soup: BeautifulSoup) -> Tag | None:
    return (
        soup.select_one("div#cont_wrap table.zebra.noBorderTbl")
        or soup.select_one(FILING_TABLE_SELECTOR)
        or soup.select_one("#events-list table")
    )


def _is_714p_filings_table(table: Tag) -> bool:
    """True if ``table`` has 714-P event headers or ``/portal/event.aspx?EventId=`` links."""
    if table.find("a", href=_EVENT_ID_RE) is not None:
        return True
    header_text = " ".join(
        th.get_text(" ").strip().lower() for th in table.find_all(["th", "td"])[:6]
    )
    return (
        "дата события" in header_text
        and "дата публикации" in header_text
        and "событие" in header_text
    )


def _find_fallback_table(soup: BeautifulSoup) -> Tag | None:
    for selector in ("div#cont_wrap table.noBorderTbl", "div#cont_wrap table.zebra", "table"):
        for candidate in soup.select(selector):
            if _is_714p_filings_table(candidate):
                return candidate
    return None


def _cell_text(cell: Tag) -> str:
    return " ".join(cell.get_text(" ").split())


def parse_company_page(
    html: str,
    ticker: str,
    *,
    emitent_id: int | None = None,
    final_url: str = "",
    status_code: int = 200,
    since_date: date | None = None,
    cutoff_utc: datetime | None = None,
    allow_fallback_selectors: bool = True,
) -> PageParseResult:
    """Parse an e-disclosure company page HTML into normalized :class:`FilingRecord` items."""
    soup = BeautifulSoup(html, "html.parser")
    issuer_text = _extract_issuer_text(soup)
    table = _find_legacy_table(soup)
    selector_mode = "legacy_zebra_nobordertbl" if table is not None else "none"

    if table is None and allow_fallback_selectors:
        table = _find_fallback_table(soup)
        if table is not None:
            selector_mode = "fallback_714p_table"

    if table is None:
        interstitial = detect_interstitial(html, final_url, status_code=status_code)
        if interstitial is not None:
            vendor, reason = interstitial
            return PageParseResult(
                status="blocked",
                records=[],
                reason=reason,
                selector_mode="none",
                challenge_vendor=vendor,
            )
        return PageParseResult(
            status="no_table",
            records=[],
            reason="filings table not found",
            selector_mode="none",
            issuer_text=issuer_text,
        )

    if since_date is not None and cutoff_utc is None:
        cutoff_utc = datetime(
            since_date.year, since_date.month, since_date.day, tzinfo=MSK
        ).astimezone(UTC)

    normalized_ticker = ticker.strip().upper()
    records: list[FilingRecord] = []
    skipped_old = 0
    for row in table.select("tr")[:MAX_ROWS_PER_TICKER]:
        cells = row.find_all("td")
        if len(cells) < _MIN_TABLE_CELLS:
            continue

        event_date_raw = _cell_text(cells[0])
        pub_date_raw = _cell_text(cells[1])
        event_cell = cells[2]
        title = _cell_text(event_cell)
        if not title or len(pub_date_raw) < _MIN_DATE_DIGITS:
            continue

        parsed_dt = parse_msk_publication_date(pub_date_raw)
        if parsed_dt is None:
            continue
        published_at, confidence, tz_provenance, date_only = parsed_dt
        if cutoff_utc is not None and published_at < cutoff_utc:
            skipped_old += 1
            if skipped_old >= MAX_CONSECUTIVE_OLD_ROWS:
                break
            continue

        link = event_cell.find("a")
        href = str(link.get("href") or "") if link is not None else ""

        filing_type = classify_filing_type(title)
        if not is_relevant_filing(filing_type):
            continue

        event_url = normalize_edisclosure_event_url(href)
        event_id_match = _EVENT_ID_RE.search(event_url) if event_url else None
        event_id = event_id_match.group(1) if event_id_match else None
        filing_id = make_filing_id(normalized_ticker, event_id, pub_date_raw, event_date_raw, title)
        legacy_id = make_legacy_article_id(normalized_ticker, event_url or title, pub_date_raw)
        canonical_ext_id = make_canonical_external_id(
            emitent_id, normalized_ticker, event_id, pub_date_raw, event_date_raw, title
        )
        records.append(
            FilingRecord(
                id=filing_id,
                legacy_article_id=legacy_id,
                canonical_external_id=canonical_ext_id,
                ticker=normalized_ticker,
                emitent_id=emitent_id,
                issuer_text=issuer_text,
                event_id=event_id,
                published_at=published_at,
                published_at_confidence=confidence,
                published_at_tz=tz_provenance,
                published_at_date_only=date_only,
                pub_date_raw=pub_date_raw,
                event_date_raw=event_date_raw,
                title=title,
                filing_type=filing_type,
                summary="",
                body="",
                body_source_url="",
                event_url=event_url,
                source="e-disclosure.ru",
                dividend_recommendation=is_dividend_recommendation(filing_type, ""),
            )
        )

    return PageParseResult(
        status="ok",
        records=records,
        selector_mode=selector_mode,
        issuer_text=issuer_text,
    )


def diagnose_unparsed_sample(
    html: str,
    *,
    url: str = "",
    filename: str = "",
    ticker: str = "DIAG",
) -> SampleDiagnosis:
    """Diagnose a saved ``*_blocked_*.html`` or ``*_no_table_*.html`` sample against the parser."""
    inferred_ticker = ticker
    match = _SAMPLE_FILENAME_RE.match(Path(filename).name) if filename else None
    if match is not None:
        inferred_ticker = match.group("ticker").upper()

    lower = html.lower()
    matched_markers: list[str] = []
    if "back_location=" in url:
        matched_markers.append("back_location=")
    for marker, _desc in _INTERSTITIAL_DIAGNOSTIC_MARKERS:
        if marker in lower:
            matched_markers.append(marker)

    ref_result = parse_company_page(
        html,
        inferred_ticker,
        final_url=url,
        allow_fallback_selectors=False,
    )
    mi_result = parse_company_page(
        html,
        inferred_ticker,
        final_url=url,
        allow_fallback_selectors=True,
    )

    if mi_result.status == "blocked":
        return SampleDiagnosis(
            filename=filename,
            url=url,
            failure_category="challenge_interstitial",
            reference_status=ref_result.status,
            mi_status="blocked",
            vendor=mi_result.challenge_vendor or "servicepipe",
            matched_markers=tuple(matched_markers),
            recovered_records_count=0,
            summary=(
                "Anti-bot challenge interstitial (servicepipe rotated-image CAPTCHA or 403 "
                "REQUEST-IP block) served before the ASP.NET company page; collector must "
                "stop immediately without solving or bypassing the challenge."
            ),
        )

    if ref_result.status == "no_table" and mi_result.status == "ok":
        return SampleDiagnosis(
            filename=filename,
            url=url,
            failure_category="markup_selector_drift",
            reference_status="no_table",
            mi_status="ok",
            vendor=None,
            matched_markers=tuple(matched_markers),
            recovered_records_count=len(mi_result.records),
            summary=(
                f"714-P filings table present in HTML without legacy 'table.zebra.noBorderTbl' "
                f"selector; MI fallback table selector recovered {len(mi_result.records)} "
                "relevant filing(s)."
            ),
        )

    if ref_result.status == "ok":
        return SampleDiagnosis(
            filename=filename,
            url=url,
            failure_category="healthy_legacy_table",
            reference_status="ok",
            mi_status="ok",
            vendor=None,
            matched_markers=tuple(matched_markers),
            recovered_records_count=len(mi_result.records),
            summary=(
                f"Healthy legacy 'table.zebra.noBorderTbl' company page with "
                f"{len(mi_result.records)} relevant filing(s)."
            ),
        )

    visible_text = " ".join(BeautifulSoup(html, "html.parser").get_text(" ").split()).strip()
    if len(visible_text) < 40:
        return SampleDiagnosis(
            filename=filename,
            url=url,
            failure_category="incomplete_or_empty_shell",
            reference_status="no_table",
            mi_status="no_table",
            vendor=None,
            matched_markers=tuple(matched_markers),
            recovered_records_count=0,
            summary=(
                "Empty or incomplete navigation shell captured before DOM settled; "
                "no challenge markers and no 714-P table present."
            ),
        )

    return SampleDiagnosis(
        filename=filename,
        url=url,
        failure_category="unknown_dom_no_table",
        reference_status="no_table",
        mi_status="no_table",
        vendor=None,
        matched_markers=tuple(matched_markers),
        recovered_records_count=0,
        summary=(
            "Non-challenge HTML shell without a 714-P filings table or event links "
            "(unknown DOM layout or placeholder page)."
        ),
    )


def diagnose_unparsed_directory(directory: Path) -> list[SampleDiagnosis]:
    """Diagnose all ``*.html`` files in ``directory`` sorted by filename."""
    if not directory.is_dir():
        return []
    results: list[SampleDiagnosis] = []
    for path in sorted(directory.glob("*.html")):
        html = path.read_text(encoding="utf-8", errors="replace")
        results.append(diagnose_unparsed_sample(html, filename=path.name))
    return results


__all__ = [
    "COMPANY_PAGE_URL_TEMPLATE",
    "DEFAULT_MAPPING_PATH",
    "EDISCLOSURE_BASE_URL",
    "EVENT_PAGE_URL_TEMPLATE",
    "FILING_TABLE_SELECTOR",
    "MAX_CONSECUTIVE_OLD_ROWS",
    "MAX_ROWS_PER_TICKER",
    "MSK",
    "FailureCategory",
    "FilingRecord",
    "PageParseResult",
    "PageStatus",
    "SampleDiagnosis",
    "detect_interstitial",
    "diagnose_unparsed_directory",
    "diagnose_unparsed_sample",
    "group_tickers_by_emitent_id",
    "load_issuer_mapping",
    "make_canonical_external_id",
    "make_filing_id",
    "make_legacy_article_id",
    "normalize_edisclosure_event_url",
    "parse_company_page",
    "parse_msk_publication_date",
]
