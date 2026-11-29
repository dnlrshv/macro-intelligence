"""Bot-challenge detection.

A bot wall (Cloudflare, DataDome, PerimeterX, Akamai, Imperva, servicepipe) answers a fetch with a
challenge shell instead of the page. Storing that shell would put a stub in the archive as if it
were the document, so the browser and curl_cffi fetchers check every HTML response and raise
:class:`BotChallengeError`, which the collector records as a fetch error (the visit is retried).

Markers are vendor-specific strings that only appear on the challenge page itself. Scripts that
vendors also inject into healthy pages (Cloudflare's ``/cdn-cgi/challenge-platform``, DataDome's
``tags.js``) are deliberately not markers. The generic fallback needs a challenge phrase in a tiny
page, so an article that merely mentions captchas never matches.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

import httpx

from mi.collectors.redact import redact_url

REFUSAL_STATUSES = frozenset({401, 403, 429, 503})
# A page with at most this many visible characters can be a generic challenge stub.
STUB_TEXT_CHARS = 800
_TAG_RE = re.compile(r"(?is)<(script|style)\b.*?</\1\s*>|<[^>]+>")
_TITLE_RE = re.compile(r"(?is)<title[^>]*>(.*?)</title>")
_SPACE_RE = re.compile(r"\s+")

# (vendor, title regex, body substrings) — any one hit is enough.
_SIGNATURES: tuple[tuple[str, re.Pattern[str] | None, tuple[str, ...]], ...] = (
    (
        "cloudflare",
        re.compile(r"(?i)^(just a moment\.{0,3}|attention required! \| cloudflare)$"),
        ("cf_chl_opt", "cf-challenge-running", "cf-browser-verification", "challenge-error-text"),
    ),
    ("datadome", None, ("captcha-delivery.com", "datadome captcha")),
    ("perimeterx", None, ("px-captcha", "_pxcaptcha")),
    (
        "servicepipe",
        None,
        (
            "__js_p_",
            "sp_rotated_captcha",
            'id="captcha_root"',
            "id='captcha_root'",
            "разверните картинку горизонтально",
            "имеем дело именно с вами, а не с ботом",
            'id="request-ip"',
            "id='request-ip'",
        ),
    ),
    ("imperva", None, ("_incapsula_resource", "incapsula incident id")),
    ("akamai", re.compile(r"(?i)^access denied$"), ("errors.edgesuite.net", "bm-verify")),
)
_GENERIC_PHRASES = (
    "verify you are human",
    "verify that you are not a robot",
    "unusual traffic",
    "enable javascript and cookies to continue",
    "checking your browser before accessing",
    "are you a robot",
    "press & hold",
)


class BotChallengeError(httpx.HTTPError):
    """The server answered with a bot-challenge page instead of the content."""

    def __init__(self, vendor: str, url: str, status_code: int | None = None) -> None:
        self.vendor = vendor
        self.url = redact_url(url)  # it ends up in error text
        self.status_code = status_code
        suffix = f" (HTTP {status_code})" if status_code else ""
        super().__init__(f"bot challenge ({vendor}) at {self.url}{suffix}")


def _visible_text(html: str) -> str:
    return _SPACE_RE.sub(" ", _TAG_RE.sub(" ", html)).strip()


def detect_bot_challenge(
    status_code: int,
    body: str,
    headers: Mapping[str, str] | None = None,
) -> str | None:
    """The vendor (or ``"generic"``) when the response is a bot challenge, else ``None``."""
    lowered_headers = {k.lower(): v for k, v in (headers or {}).items()}
    if lowered_headers.get("cf-mitigated", "").lower() == "challenge":
        return "cloudflare"
    datadome_header = lowered_headers.get("x-datadome") or lowered_headers.get("x-dd-b")
    if datadome_header and status_code in REFUSAL_STATUSES:
        return "datadome"
    title_match = _TITLE_RE.search(body)
    title = _SPACE_RE.sub(" ", title_match.group(1)).strip() if title_match else ""
    lowered = body.lower()
    for vendor, title_re, markers in _SIGNATURES:
        if title_re is not None and title and title_re.match(title):
            return vendor
        if any(marker in lowered for marker in markers):
            return vendor
    text = _visible_text(body)
    if len(text) <= STUB_TEXT_CHARS and any(p in text.lower() for p in _GENERIC_PHRASES):
        return "generic"
    return None
