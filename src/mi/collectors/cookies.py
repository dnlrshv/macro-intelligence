"""Cookies for the requests the collector sends itself on behalf of a browser context.

Direct document downloads use httpx and select cookies from the browser context (see
:mod:`mi.collectors.browser`). Pinned page requests instead preserve Chromium's native Cookie
header, which already accounts for credentials mode and SameSite. Direct downloads need the
cookies a browser would send, and their ``Set-Cookie`` answers must reach the browser context
with the identity a browser would give them. Playwright's ``context.cookies(urls)`` filter is
looser than a browser (a host-only cookie also matches subdomains, path ``/a`` matches ``/ab``,
expiry is not checked), so cookies are matched here against the context's full list by RFC 6265
rules:

* domain: a host-only cookie (domain without a leading dot) matches exactly its host; a domain
  cookie (``.example.com``) matches the domain and its subdomains (never another IP address);
* path: RFC 6265 path-match; Secure cookies only to HTTPS (or loopback, as Chromium does);
* expired and partitioned (CHIPS) cookies are never sent;
* SameSite: the caller says which values a request may carry (a missing value counts as
  ``Lax``, Chromium's default).

A ``Set-Cookie`` becomes a Playwright cookie whose identity (name, domain, path) is the one a
browser stores, so adding it replaces exactly the cookie a browser would replace; one that has
already expired becomes a deletion of that cookie. Cookies a browser rejects (a domain that does
not cover the host, Secure from plain HTTP, ``SameSite=None`` without Secure, broken
``__Secure-``/``__Host-`` prefixes, control characters, oversized) are dropped.
"""

from __future__ import annotations

import ipaddress
import re
import time
from collections.abc import Iterable, Mapping
from http.cookiejar import http2time
from typing import Any
from urllib.parse import urlsplit

ALL_SAME_SITE = frozenset({"Strict", "Lax", "None"})
CROSS_SITE_NAVIGATION = frozenset({"Lax", "None"})
MAX_COOKIE_BYTES = 4096
MAX_EXPIRY_SECONDS = 400 * 86_400  # Chromium caps cookie lifetimes at 400 days
EXPIRED = 1.0  # a positive past timestamp: adding the cookie deletes its equivalent
_CONTROL = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")


def _host_and_scheme(url: str) -> tuple[str, str, str] | None:
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"} or not host:
        return None
    return scheme, host, parts.path or "/"


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def _trustworthy(scheme: str, host: str) -> bool:
    if scheme == "https" or host == "localhost" or host.endswith(".localhost"):
        return True
    return _is_ip(host) and ipaddress.ip_address(host).is_loopback


def path_matches(cookie_path: str, request_path: str) -> bool:
    """RFC 6265 section 5.1.4."""
    if request_path == cookie_path:
        return True
    if not request_path.startswith(cookie_path):
        return False
    return cookie_path.endswith("/") or request_path[len(cookie_path)] == "/"


def domain_matches(cookie_domain: str, host: str) -> bool:
    """Host-only (``example.com``) or domain (``.example.com``) cookie against a request host."""
    domain = cookie_domain.lower()
    if not domain.startswith("."):
        return host == domain
    bare = domain[1:]
    if host == bare:
        return True
    return not _is_ip(host) and host.endswith(domain)


def same_site(cookie: Mapping[str, Any]) -> str:
    value = str(cookie.get("sameSite") or "Lax")
    return value if value in ALL_SAME_SITE else "Lax"


def sendable(
    cookie: Mapping[str, Any],
    url: str,
    *,
    allowed: frozenset[str] = ALL_SAME_SITE,
    now: float | None = None,
) -> bool:
    """True when a browser would send ``cookie`` to ``url`` (given the SameSite values the
    request may carry)."""
    target = _host_and_scheme(url)
    if target is None or not cookie.get("name"):
        return False
    scheme, host, path = target
    if cookie.get("partitionKey"):
        return False
    expires = cookie.get("expires")
    current = time.time() if now is None else now
    if isinstance(expires, int | float) and 0 < expires <= current:
        return False
    if not domain_matches(str(cookie.get("domain") or ""), host):
        return False
    if not path_matches(str(cookie.get("path") or "/"), path):
        return False
    if cookie.get("secure") and not _trustworthy(scheme, host):
        return False
    return same_site(cookie) in allowed


def cookie_header(
    cookies: Iterable[Mapping[str, Any]],
    url: str,
    *,
    allowed: frozenset[str] = ALL_SAME_SITE,
    now: float | None = None,
) -> str | None:
    """The ``Cookie`` header a browser would send to ``url`` (longer paths first)."""
    chosen = [c for c in cookies if sendable(c, url, allowed=allowed, now=now)]
    chosen.sort(key=lambda c: len(str(c.get("path") or "/")), reverse=True)  # stable
    return "; ".join(f"{c['name']}={c.get('value') or ''}" for c in chosen) or None


def _default_path(path: str) -> str:
    if not path.startswith("/") or path.count("/") <= 1:
        return "/"
    return path[: path.rindex("/")]


def parse_set_cookie(header: str, url: str, *, now: float | None = None) -> dict[str, Any] | None:
    """One ``Set-Cookie`` header from a response to ``url`` as a Playwright cookie (expired ones
    with ``expires`` in the past, so adding it deletes the stored cookie), or ``None`` when a
    browser would ignore it."""
    target = _host_and_scheme(url)
    if target is None:
        return None
    scheme, host, request_path = target
    now = time.time() if now is None else now
    pair, *attributes = header.split(";")
    name, separator, value = pair.partition("=")
    name, value = name.strip(), value.strip()
    if not separator or not name or _CONTROL.search(name + value) or ";" in name:
        return None
    if len((name + value).encode()) > MAX_COOKIE_BYTES:
        return None
    domain_attr: str | None = None
    path: str | None = None
    expires: float | None = None
    max_age: float | None = None
    secure = http_only = False
    site: str | None = None
    for attribute in attributes:
        key, _, raw = attribute.partition("=")
        key, raw = key.strip().lower(), raw.strip()
        if key == "domain" and raw:
            domain_attr = raw.lstrip(".").lower()
        elif key == "path":
            path = raw if raw.startswith("/") else None
        elif key == "expires":
            parsed = http2time(raw)
            if parsed is not None:
                expires = float(parsed)
        elif key == "max-age" and re.fullmatch(r"-?\d+", raw):
            max_age = float(raw)
        elif key == "secure":
            secure = True
        elif key == "httponly":
            http_only = True
        elif key == "samesite":
            site = {"strict": "Strict", "lax": "Lax", "none": "None"}.get(raw.lower())
    no_registrable_domain = _is_ip(host) or "." not in host
    if domain_attr is None:
        domain = host  # host-only
    elif no_registrable_domain:
        if domain_attr != host:  # an IP or intranet host can only name itself
            return None
        domain = host
    elif "." in domain_attr and (host == domain_attr or host.endswith("." + domain_attr)):
        domain = "." + domain_attr  # a domain cookie, as RFC 6265 and Chromium make it
    else:
        return None
    if secure and not _trustworthy(scheme, host):
        return None
    if site == "None" and not secure:
        return None
    path = path or _default_path(request_path)
    if name.startswith(("__Secure-", "__Host-")) and not secure:
        return None
    if name.startswith("__Host-") and (domain != host or path != "/"):
        return None
    cookie: dict[str, Any] = {
        "name": name,
        "value": value,
        "domain": domain,
        "path": path,
        "secure": secure,
        "httpOnly": http_only,
        "expires": -1,
    }
    if site is not None:
        cookie["sameSite"] = site
    lifetime = max_age if max_age is not None else (None if expires is None else expires - now)
    if lifetime is not None:
        cookie["expires"] = EXPIRED if lifetime <= 0 else now + min(lifetime, MAX_EXPIRY_SECONDS)
    return cookie


def set_cookies(
    headers: Iterable[str], url: str, *, now: float | None = None
) -> list[dict[str, Any]]:
    """The Playwright cookies (and deletions) of a response's ``Set-Cookie`` headers."""
    out = []
    for header in headers:
        cookie = parse_set_cookie(header, url, now=now)
        if cookie is not None:
            out.append(cookie)
    return out
