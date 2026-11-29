"""Where a source's configured request headers may go, for every client.

``request_headers`` are often credentials (``Authorization``, ``X-Api-Key``, a session cookie) and
nothing says which ones are, so every configured header is scoped the same way:

* it goes only to the source URL's own origin (scheme, host and port): never to another host or
  port, and never to the same host over plain HTTP (an HTTPS downgrade is another origin);
* a request and its redirects are one chain: each hop gets the headers while every hop so far
  stayed on that origin. Once a redirect leaves it, no later hop of the chain gets them, even
  one that comes back (the hop that sent it there chose where it lands).

A link found on any page is a new chain: it gets the headers if it points at the source origin,
and a link pointing anywhere else (or redirecting into the source origin) never does.
"""

from __future__ import annotations

from collections.abc import Mapping

import httpx

Origin = tuple[str, str, int]

REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


def origin_of(url: str | httpx.URL | None) -> Origin | None:
    """``(scheme, host, port)`` of an http(s) URL (IDNA host, default port filled in), or
    ``None`` for anything else."""
    if url is None:
        return None
    try:
        parsed = url if isinstance(url, httpx.URL) else httpx.URL(url)
        scheme = parsed.scheme.lower()
        host = parsed.raw_host.decode("ascii").lower()
        port = parsed.port
    except (httpx.InvalidURL, TypeError, UnicodeError, ValueError):
        return None
    if scheme not in {"http", "https"} or not host:
        return None
    return scheme, host, port or (443 if scheme == "https" else 80)


def redirect_target(url: str, status: int, location: str | None) -> str | None:
    """The absolute http(s) URL a redirect response points at, or ``None`` when ``status`` is not
    a redirect or its ``Location`` is missing or unusable."""
    if status not in REDIRECT_STATUSES or not location:
        return None
    try:
        target = str(httpx.URL(url).join(location.strip()).copy_with(fragment=None))
    except (httpx.InvalidURL, TypeError, ValueError):
        return None
    return target if origin_of(target) is not None else None


class HeaderScope:
    """Configured headers bound to one origin (inactive without headers or a usable origin)."""

    def __init__(self, headers: Mapping[str, str] | None, origin_url: str | None) -> None:
        self.headers = {str(k): str(v) for k, v in (headers or {}).items()}
        self.origin = origin_of(origin_url)

    def __bool__(self) -> bool:
        return bool(self.headers) and self.origin is not None

    def covers(self, url: str | httpx.URL) -> bool:
        return bool(self) and origin_of(url) == self.origin

    @property
    def names(self) -> frozenset[str]:
        return frozenset(name.lower() for name in self.headers)

    @property
    def secrets(self) -> tuple[str, ...]:
        """The configured values, for redaction."""
        return tuple(value for value in self.headers.values() if value)

    def chain(self) -> HeaderChain:
        return HeaderChain(self)


class HeaderChain:
    """The configured headers for the hops of one request chain, in order."""

    def __init__(self, scope: HeaderScope) -> None:
        self._scope = scope
        self._left = False

    def headers_for(self, url: str | httpx.URL) -> dict[str, str]:
        """Headers for the next hop (call once per hop, first hop first)."""
        if self._left or not self._scope:
            return {}
        if not self._scope.covers(url):
            self._left = True
            return {}
        return dict(self._scope.headers)
