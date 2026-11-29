"""Newsletter body -> clean text.

HTML is reduced to its visible text: scripts, styles, the head and elements hidden with
``hidden`` / ``display:none`` / ``visibility:hidden`` are dropped (hidden text is a common
prompt-injection carrier and tracking filler), block elements become line breaks, entities are
decoded, zero-width filler characters are removed and whitespace is collapsed. The result is
plain data; nothing in it is interpreted.
"""

from __future__ import annotations

import re
from email.message import EmailMessage
from html.parser import HTMLParser

SKIP_TAGS = frozenset(
    {"script", "style", "head", "title", "noscript", "template", "svg", "math", "iframe",
     "object", "canvas", "select", "button"}
)  # fmt: skip
VOID_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param",
     "source", "track", "wbr"}
)  # fmt: skip
BLOCK_TAGS = frozenset(
    {"address", "article", "aside", "blockquote", "body", "center", "dd", "div", "dl", "dt",
     "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header",
     "hr", "html", "li", "main", "nav", "ol", "p", "pre", "section", "table", "tbody", "tfoot",
     "thead", "tr", "ul"}
)  # fmt: skip
CELL_TAGS = frozenset({"td", "th"})
_HIDDEN_STYLE_RE = re.compile(r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\b", re.I)
# Zero-width and invisible filler used in newsletter preheaders.
_INVISIBLE_RE = re.compile("[­͏؜ᅟᅠ឴឵᠎​-‏⁠-⁤﻿]")  # fmt: skip
_SPACES_RE = re.compile(r"[^\S\n]+")
_HTML_SPACE_RE = re.compile(r"[ \t\r\n\f]+")


def _hidden(attrs: list[tuple[str, str | None]]) -> bool:
    for name, value in attrs:
        if name == "hidden":
            return True
        if name == "style" and value and _HIDDEN_STYLE_RE.search(value):
            return True
    return False


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        # Open non-void elements as (tag, suppresses_text).
        self._stack: list[tuple[str, bool]] = []
        self._suppressed = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "body":  # an unclosed <head> ends where the body starts
            self._close("head")
        if tag in VOID_TAGS:
            if tag in ("br", "hr") and not self._suppressed:
                self.parts.append("\n")
            return
        hides = tag in SKIP_TAGS or _hidden(attrs)
        self._stack.append((tag, hides))
        self._suppressed += hides
        if not self._suppressed:
            self._break(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag not in VOID_TAGS:
            self._close(tag)
            if not self._suppressed:
                self._break(tag)

    def handle_data(self, data: str) -> None:
        if self._suppressed:
            return
        # Source line breaks are plain whitespace in HTML, except inside <pre>.
        in_pre = any(tag == "pre" for tag, _ in self._stack)
        self.parts.append(data if in_pre else _HTML_SPACE_RE.sub(" ", data))

    def _close(self, tag: str) -> None:
        for i in range(len(self._stack) - 1, -1, -1):
            if self._stack[i][0] == tag:
                self._suppressed -= sum(h for _, h in self._stack[i:])
                del self._stack[i:]
                return

    def _break(self, tag: str) -> None:
        if tag in BLOCK_TAGS:
            self.parts.append("\n")
        elif tag in CELL_TAGS:
            self.parts.append(" ")


def normalize_text(text: str, *, blank_lines: bool = True) -> str:
    """Collapse whitespace per line and drop invisible filler; keep at most one blank line
    between paragraphs (none when ``blank_lines`` is false)."""
    text = _INVISIBLE_RE.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    lines = [_SPACES_RE.sub(" ", line).strip() for line in text.split("\n")]
    out: list[str] = []
    for line in lines:
        if line or (blank_lines and out and out[-1]):
            out.append(line)
    return "\n".join(out).strip()


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    # Every block element is its own line; markup-driven blank lines carry no meaning.
    return normalize_text("".join(parser.parts), blank_lines=False)


def _part_text(part: EmailMessage) -> str:
    try:
        return str(part.get_content())
    except (LookupError, UnicodeError, KeyError, AssertionError):  # bad/unknown charset
        payload = part.get_payload(decode=True)
        raw = payload if isinstance(payload, bytes) else b""
        return raw.decode("utf-8", errors="replace")


def message_text(message: EmailMessage) -> tuple[str, str | None]:
    """Clean text of the message body and its source format (``html``/``plain``/None).

    The sender's preferred alternative is used: HTML when present, else plain text.
    """
    body = message.get_body(preferencelist=("html", "plain"))
    if body is None:
        return "", None
    content = _part_text(body)  # type: ignore[arg-type]
    if body.get_content_subtype() == "html":
        return html_to_text(content), "html"
    return normalize_text(content), "plain"
