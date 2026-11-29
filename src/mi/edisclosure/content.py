"""Section-2 disclosure body extraction and summary helpers.

Ported from the read-only reference ``dnlrshv/trading-bot``
(``ingestion/edisclosure_content.py``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from bs4 import BeautifulSoup

SUMMARY_MAX_CHARS = 600
_MIN_BODY_LINE_CHARS = 8
_SECTION_LINE_RE = re.compile(r"^[23]\.(?:\s|\d|$)")
_SECTION2_START_RE = re.compile(
    r"^2\.?\s*(?:Содержание|Сведения|Информация)\b",
    re.IGNORECASE,
)
_SECTION2_ITEM_RE = re.compile(r"^2\.\d+")
_SECTION3_START_RE = re.compile(
    r"^(?:3\.(?:\s|\d|$)|3\.?\s*Подпис[ьи]\b)",
    re.IGNORECASE,
)
_FOOTER_BOILERPLATE_RE = re.compile(
    r"настоящее\s+сообщение\s+предоставлено"
    r"|служба\s+раскрытия\s+информации"
    r"|информационное\s+агентство\s+[«\"']?интерфакс"
    r"|©\s*\d{4}"
    r"|©\s*интерфакс"
    r"|все\s+права\s+защищены"
    r"|версия\s+для\s+печати",
    re.IGNORECASE,
)
_SIGNATURE_TITLE_RE = re.compile(
    r"^\s*(?:генеральный\s+директор|президент|председатель\s+правлени|"
    r"управляющий\s+директор|директор|представитель\s+по\s+доверенности|"
    r"уполномоченное\s+лицо|главный\s+бухгалтер)\b.*\b[А-ЯЁ]\.\s*[А-ЯЁ]\.\s*[А-ЯЁ][а-яё]+",
    re.IGNORECASE,
)


def page_text_lines(html_text: str) -> list[str]:
    """Extract stripped text lines from an event page HTML or plain-text fragment."""
    soup = BeautifulSoup(html_text, "html.parser")
    container = (
        soup.select_one("div#cont_wrap")
        or soup.select_one("div.WordSection1")
        or soup.find("body")
        or soup
    )
    raw_text = container.get_text("\n")
    out: list[str] = []
    for raw_line in raw_text.splitlines():
        ln = raw_line.strip()
        if not ln:
            continue
        if len(ln) > _MIN_BODY_LINE_CHARS or _SECTION_LINE_RE.match(ln):
            out.append(ln)
    return out


def extract_section2_body(lines: Sequence[str], title: str = "") -> str:
    """Return the full Section-2 text of a Russian 714-P disclosure filing, or ``""``.

    Section 2 starts at ``2. Содержание/Сведения/Информация...`` (or the first ``2.N``
    item line) and ends before Section 3 (the signature block). Returns ``""`` when
    Section 2 is absent so boilerplate/error HTML is never fabricated into a body.
    """
    section2: list[str] = []
    in_section2 = False
    clean_title = title.strip()

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if not in_section2:
            if _SECTION2_START_RE.match(line) or (
                _SECTION2_ITEM_RE.match(line) and not in_section2
            ):
                in_section2 = True
            else:
                continue

        if (_SECTION3_START_RE.match(line) or _SIGNATURE_TITLE_RE.match(line)) and section2:
            break
        if _FOOTER_BOILERPLATE_RE.search(line):
            continue
        if clean_title and line == clean_title and not _SECTION2_START_RE.match(line):
            continue
        section2.append(line)

    # Require substantive Section-2 content beyond a bare "2. Содержание сообщения" header.
    if not section2:
        return ""
    if len(section2) == 1 and re.fullmatch(
        r"2\.?\s*(?:Содержание|Сведения|Информация)(?:\s+сообщения)?\.?",
        section2[0],
        flags=re.IGNORECASE,
    ):
        return ""
    return "\n".join(section2).strip()


def extract_section2_from_html(html_text: str, title: str = "") -> str:
    """Extract Section-2 disclosure body text from an HTML or text document."""
    return extract_section2_body(page_text_lines(html_text), title)


def summary_from_body(body: str, max_chars: int = SUMMARY_MAX_CHARS) -> str:
    """Return the first ``max_chars`` characters of ``body`` stripped, preserving line structure."""
    return body[:max_chars].strip()


__all__ = [
    "SUMMARY_MAX_CHARS",
    "extract_section2_body",
    "extract_section2_from_html",
    "page_text_lines",
    "summary_from_body",
]
