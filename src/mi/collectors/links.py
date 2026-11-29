"""Link extraction from HTML, JSON, RSS/Atom feeds and sitemaps, and document classification.

Ported from trading-bot ``extractors/links.py``. One malformed href never aborts a page:
it is repaired once (IDNA host, percent-encoded path/query) and dropped if still invalid.
"""

from __future__ import annotations

import html
import json
import logging
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import quote, unquote, urldefrag, urljoin, urlparse, urlsplit

import httpx
from bs4 import BeautifulSoup

log = logging.getLogger(__name__)

DOCUMENT_EXTENSIONS = {".pdf": "pdf", ".docx": "docx", ".xlsx": "xlsx", ".zip": "zip"}
DOCUMENT_CONTENT_TYPES = {
    "application/pdf": "pdf",
    "application/zip": "zip",
    "application/x-zip-compressed": "zip",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
}
# Page URLs worth fetching as hop-1 articles (anything else is a binary or an asset).
ARTICLE_EXTENSIONS = frozenset(
    {"", ".html", ".htm", ".json", ".cfm", ".do", ".aspx", ".php", ".xml"}
)

_URL_RE = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
# JSON APIs sometimes return document links as /-rooted relative paths.
_RELATIVE_DOC_PATH_RE = re.compile(
    r"/[^\s\"'<>,]*\.(?:pdf|docx?|xlsx?|zip)(?:[?#][^\s\"'<>,]*)?", re.IGNORECASE
)
_FEED_HINT_RE = re.compile(r"<(rss|feed|urlset|sitemapindex)\b", re.IGNORECASE)
_LOC_RE = re.compile(r"<loc>\s*([^<\s]+)\s*</loc>", re.IGNORECASE)
_RSS_LINK_RE = re.compile(r"<link>\s*(https?://[^<\s]+?)\s*</link>", re.IGNORECASE)
_ATOM_LINK_RE = re.compile(r"""<link\b[^>]*\bhref=["'](https?://[^"']+)["']""", re.IGNORECASE)
_GUID_RE = re.compile(r"<guid[^>]*>\s*(https?://[^<\s]+?)\s*</guid>", re.IGNORECASE)
# Control characters embedded in scraped hrefs (CRLF etc.).
_CTRL_CHARS = str.maketrans("", "", "".join(chr(i) for i in range(0x20)) + "\x7f")
_PATH_SAFE = "/%:@!$&'()*+,;=-._~"
_QUERY_SAFE = _PATH_SAFE + "?[]"
_HOST_LABEL_RE = re.compile(r"[a-z0-9_]([a-z0-9_-]*[a-z0-9_])?")


@dataclass(frozen=True)
class DocumentLink:
    """One link discovered on a catalog or article page."""

    url: str
    text: str | None = None


def media_type(content_type: str | None) -> str:
    return (content_type or "").split(";", 1)[0].strip().lower()


def document_kind(url: str, content_type: str | None = None) -> str:
    """``pdf``/``docx``/``xlsx``/``zip``/``html``/``unknown``: MIME type first, then extension."""
    mtype = media_type(content_type)
    if mtype in DOCUMENT_CONTENT_TYPES:
        return DOCUMENT_CONTENT_TYPES[mtype]
    path = urlparse(url).path.lower()
    for extension, kind in DOCUMENT_EXTENSIONS.items():
        if path.endswith(extension):
            return kind
    if mtype in {"text/html", "application/xhtml+xml"}:
        return "html"
    return "unknown"


def is_document_url(url: str, content_type: str | None = None) -> bool:
    """True for a downloadable document (PDF, DOCX, XLSX, ZIP); HTML is never a document."""
    if media_type(content_type) in {"text/html", "application/xhtml+xml"}:
        return False
    return document_kind(url, content_type) in set(DOCUMENT_EXTENSIONS.values())


def is_fetchable_page_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    return PurePosixPath(parsed.path.lower().rstrip("/")).suffix in ARTICLE_EXTENSIONS


# Q11a: footer links to legal boilerplate (privacy policies, personal-data consent forms, cookie
# notices, terms, disclaimers) are not documents. The bcs_express scrape stored two such pages
# (titles from their link text, "Политикой обработки персональных данных" and "обработку
# персональных данных"); routed to the tier-1 paid seats they consumed 4 of 35 trial calls.
# Only the WHOLE link text or the WHOLE last path segment counts, so a news headline about
# privacy ("EU fines Meta over personal data") or a "politika" (politics) section is followed.
_LEGAL_LINK_TEXT = re.compile(
    r"(?:(?:наш[аеи]?|с) )?(?:"
    r"политик\w* (?:в отношении )?(?:обработки )?(?:персональных данных|конфиденциальности)"
    r"|политик\w* (?:использования )?(?:файлов )?(?:cookie|куки)\w*"
    r"|(?:согласи\w* на )?обработк\w* персональных данных"
    r"|согласи\w* на обработку"
    r"|пользовательск\w* соглашени\w*"
    r"|услови\w* использования(?: сайта)?"
    r"|правила использования(?: сайта)?"
    r"|отказ от ответственности"
    r"|(?:our )?privacy(?: policy| notice| statement| center)?"
    r"|cookies?(?: policy| notice| settings| preferences)?"
    r"|(?:manage )?consent(?: preferences| settings)?"
    r"|terms(?: of (?:use|service)| and conditions| & conditions)?"
    r"|legal(?: notice| information)?|disclaimer|imprint"
    r"|do not sell(?: or share)? my personal information"
    r")",
    re.IGNORECASE,
)
_LEGAL_PATH_SEGMENT = re.compile(
    r"(?:privacy(?:[-_]?(?:policy|notice|statement))?|cookies?(?:[-_]?(?:policy|notice|settings))?"
    r"|consent|soglasie(?:[-_][\w-]*)?|personal[-_]data(?:[-_][\w-]*)?"
    r"|terms(?:[-_](?:of[-_](?:use|service)|and[-_]conditions|conditions))?|tos|disclaimer"
    r"|legal(?:[-_]notice)?|politika[-_](?:konfiden\w*|obrabotki[-_][\w-]*)"
    r"|polzovatelskoe[-_]soglashenie)",
    re.IGNORECASE,
)


def is_legal_boilerplate_link(url: str, text: str | None = None) -> bool:
    """A link to a legal boilerplate page: its whole text or whole last path segment (without a
    file extension) names a privacy policy, consent form, cookie notice, terms or disclaimer."""
    if text:
        words = re.sub(r"[\s\u00a0]+", " ", re.sub(r"[«»\"“”.,:;!?()]", " ", text)).strip()
        if words and _LEGAL_LINK_TEXT.fullmatch(words):
            return True
    path = urlsplit(url).path.rstrip("/")
    segment = path.rsplit("/", 1)[-1] if path else ""
    stem = segment.rsplit(".", 1)[0] if "." in segment else segment
    return bool(stem) and _LEGAL_PATH_SEGMENT.fullmatch(unquote(stem)) is not None


def extract_links(
    content: str, base_url: str, *, content_type: str = "text/html"
) -> list[DocumentLink]:
    """Absolute, fragment-free links from HTML, JSON, a feed or a sitemap, in page order."""
    if "json" in content_type:
        return _json_links(content, base_url)
    if _is_feed(content, content_type):
        return _feed_links(content, base_url)
    return _html_links(content, base_url)


def _is_feed(content: str, content_type: str) -> bool:
    ct = content_type.lower()
    if "rss" in ct or "atom" in ct:
        return True
    if "xml" in ct and "xhtml" not in ct:
        return True
    return bool(_FEED_HINT_RE.search(content[:1024]))


def _feed_links(content: str, base_url: str) -> list[DocumentLink]:
    urls: list[str] = []
    for pattern in (_LOC_RE, _RSS_LINK_RE, _ATOM_LINK_RE, _GUID_RE):
        urls.extend(pattern.findall(content))
    return _dedupe(
        [
            DocumentLink(url=n)
            for u in urls
            if (n := normalize_url(html.unescape(u), base_url)) is not None
        ]
    )


def _html_links(html: str, base_url: str) -> list[DocumentLink]:
    soup = BeautifulSoup(html, "html.parser")
    links: list[DocumentLink] = []
    for tag in soup.find_all(["a", "area", "link"]):
        href = tag.get("href")
        if not href:
            continue
        url = normalize_url(str(href), base_url)
        if url is not None:
            links.append(DocumentLink(url=url, text=tag.get_text(" ", strip=True) or None))
    for tag in soup.find_all(["iframe", "embed", "source"]):
        src = tag.get("src")
        if src and (url := normalize_url(str(src), base_url)) is not None:
            links.append(DocumentLink(url=url))
    return _dedupe(links)


def _json_links(content: str, base_url: str) -> list[DocumentLink]:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return _absolute_json_links(content, base_url)
    links: list[DocumentLink] = []
    for value in _walk_json(parsed):
        if isinstance(value, str):
            links.extend(_absolute_json_links(value, base_url))
            if base_url:
                links.extend(
                    DocumentLink(url=u)
                    for m in _RELATIVE_DOC_PATH_RE.findall(value)
                    if (u := normalize_url(m, base_url)) is not None
                )
    return _dedupe(links)


def _absolute_json_links(value: str, base_url: str) -> list[DocumentLink]:
    found = (normalize_url(m.rstrip("),.;"), base_url) for m in _URL_RE.findall(value))
    return [DocumentLink(url=u) for u in found if u is not None]


def _walk_json(value: Any) -> list[Any]:
    if isinstance(value, dict):
        return [n for item in value.values() for n in _walk_json(item)]
    if isinstance(value, list):
        return [n for item in value for n in _walk_json(item)]
    return [value]


def normalize_url(raw_url: str, base_url: str) -> str | None:
    """Resolve ``raw_url`` against ``base_url``; ``None`` when it cannot be a valid http(s) URL."""
    cleaned = raw_url.strip().translate(_CTRL_CHARS)
    absolute = cleaned
    try:
        absolute = urldefrag(urljoin(base_url, cleaned)).url
        try:
            url = str(httpx.URL(absolute))
        except (httpx.InvalidURL, ValueError, UnicodeError):
            url = str(httpx.URL(_repair_url(absolute)))
    except (httpx.InvalidURL, ValueError, UnicodeError) as exc:
        log.warning("skipping unparseable link %r: %s", absolute[:200], exc)
        return None
    return url if urlparse(url).scheme in {"http", "https"} else None


def _repair_url(url: str) -> str:
    parts = urlsplit(url)
    hostname = unquote(parts.hostname or "").strip().lower().rstrip(".")
    if not hostname or not parts.scheme:
        raise ValueError("URL has no host")
    if ":" in hostname:
        host = f"[{hostname}]"
    else:
        labels = [label.encode("idna").decode("ascii") for label in hostname.split(".")]
        if not all(_HOST_LABEL_RE.fullmatch(label) for label in labels):
            raise ValueError(f"invalid hostname {hostname!r}")
        host = ".".join(labels)
    userinfo = f"{parts.netloc.rpartition('@')[0]}@" if "@" in parts.netloc else ""
    port = f":{parts.port}" if parts.port is not None else ""
    path = quote(parts.path, safe=_PATH_SAFE)
    query = quote(parts.query, safe=_QUERY_SAFE)
    return f"{parts.scheme}://{userinfo}{host}{port}{path}" + (f"?{query}" if query else "")


def _dedupe(links: list[DocumentLink]) -> list[DocumentLink]:
    seen: set[str] = set()
    out: list[DocumentLink] = []
    for link in links:
        if link.url not in seen:
            seen.add(link.url)
            out.append(link)
    return out
