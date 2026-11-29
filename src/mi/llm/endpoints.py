"""Endpoint policy for API routes that carry file-backed credentials."""

from __future__ import annotations

import ipaddress

import httpx

_HTTPS_REQUIRED = "base_url must be an https URL without credentials, query or fragment"


def validate_base_url(value: object) -> str:
    """Normalize a credential-safe endpoint, allowing plain HTTP only on loopback."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("base_url must be a URL")
    url = value.strip()
    authority = url.partition("://")[2].partition("/")[0]
    if (
        "@" in authority
        or any(c in url for c in "\\?#")
        or any(ord(c) <= 32 or ord(c) == 127 for c in url)
    ):
        raise ValueError(_HTTPS_REQUIRED)
    try:
        endpoint = httpx.URL(url)
        host = endpoint.raw_host.decode("ascii")
    except (httpx.InvalidURL, UnicodeError):
        raise ValueError(_HTTPS_REQUIRED) from None
    if (
        endpoint.scheme not in ("http", "https")
        or not host
        or (endpoint.port is not None and not 0 < endpoint.port <= 65535)
        or endpoint.userinfo
    ):
        raise ValueError(_HTTPS_REQUIRED)
    if endpoint.scheme == "http" and not _is_loopback(host):
        raise ValueError("base_url may use plain http only for a loopback host")
    return url.rstrip("/")


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
