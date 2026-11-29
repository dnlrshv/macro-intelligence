"""URL identity and link filters.

``canonical_url`` is the identity of a page for deduplication and fetch state.
``UrlFilter`` implements the registry's ``link_allow`` / ``link_deny`` semantics: regexes
matched with ``re.fullmatch`` against the whole URL, failing closed.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

MAX_FILTER_PATTERN_LENGTH = 256
MAX_FILTER_URL_LENGTH = 2048
_DEFAULT_PORTS = {("http", 80), ("https", 443)}
_TRACKING_PREFIXES = ("utm_",)
_TRACKING_PARAMS = frozenset({"fbclid", "gclid", "mc_cid", "mc_eid", "igshid"})


class UrlFilterError(ValueError):
    """A link_allow / link_deny pattern is malformed, overlong or not a string."""


def canonical_url(url: str) -> str:
    """Normalise ``url`` for identity.

    Case-folds scheme and host, drops the fragment, userinfo, default port, trailing path
    slash and tracking query parameters (``utm_*``, ``fbclid``, ...). Other query
    parameters keep their order and value. An unparseable URL is returned stripped.
    """
    raw = url.strip()
    try:
        parts = urlsplit(raw)
        port = parts.port
    except ValueError:
        return raw
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    netloc = host if port is None or (scheme, port) in _DEFAULT_PORTS else f"{host}:{port}"
    path = parts.path.rstrip("/") or "/"
    pairs = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not (k.lower() in _TRACKING_PARAMS or k.lower().startswith(_TRACKING_PREFIXES))
    ]
    query = urlencode(pairs) if pairs else ""
    return urlunsplit((scheme, netloc, path, query, ""))


def compile_patterns(patterns: Sequence[object], *, field: str) -> list[re.Pattern[str]]:
    """Compile every pattern or raise :class:`UrlFilterError` naming all failures."""
    compiled: list[re.Pattern[str]] = []
    errors: list[str] = []
    for index, pattern in enumerate(patterns):
        where = f"{field}[{index}]"
        if not isinstance(pattern, str):
            errors.append(f"{where}: pattern must be a string, got {pattern!r:.80}")
        elif len(pattern) > MAX_FILTER_PATTERN_LENGTH:
            errors.append(
                f"{where}: pattern is {len(pattern)} chars, max {MAX_FILTER_PATTERN_LENGTH}"
            )
        else:
            try:
                compiled.append(re.compile(pattern))
            except re.error as exc:
                errors.append(f"{where}: invalid regex {pattern!r:.80}: {exc}")
    if errors:
        raise UrlFilterError("; ".join(errors))
    return compiled


class UrlFilter:
    """``link_allow`` / ``link_deny`` as the registry defines them.

    Patterns are full-match regexes over the whole URL (never a substring search). A URL
    longer than ``MAX_FILTER_URL_LENGTH`` is never regex-matched: it counts as denied by a
    non-empty deny list and as not allowed by a non-empty allow list. An empty allow list
    allows everything.
    """

    def __init__(self, allow: Sequence[object] = (), deny: Sequence[object] = ()) -> None:
        self.allow = compile_patterns(allow, field="link_allow")
        self.deny = compile_patterns(deny, field="link_deny")

    def allowed(self, url: str) -> bool:
        if self.deny and (
            len(url) > MAX_FILTER_URL_LENGTH or any(p.fullmatch(url) for p in self.deny)
        ):
            return False
        if not self.allow:
            return True
        if len(url) > MAX_FILTER_URL_LENGTH:
            return False
        return any(p.fullmatch(url) for p in self.allow)
