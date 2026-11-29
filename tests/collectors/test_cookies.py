"""Cookies of the hops the collector sends on a browser context's behalf (RFC 6265)."""

from __future__ import annotations

import pytest

from mi.collectors.cookies import (
    ALL_SAME_SITE,
    CROSS_SITE_NAVIGATION,
    EXPIRED,
    cookie_header,
    parse_set_cookie,
    path_matches,
    sendable,
    set_cookies,
)

NOW = 1_800_000_000.0
URL = "https://www.example.com/docs/a.pdf"


def c(name: str, **kw: object) -> dict:
    return {"name": name, "value": "v", "domain": "www.example.com", "path": "/", **kw}


@pytest.mark.parametrize(
    ("cookie_path", "request_path", "ok"),
    [
        ("/", "/anything", True),
        ("/docs", "/docs", True),
        ("/docs", "/docs/a.pdf", True),
        ("/docs/", "/docs/a.pdf", True),
        ("/docs", "/docsx", False),  # Playwright's own filter would say yes
        ("/docs/a", "/docs/a.pdf", False),
    ],
)
def test_path_matching(cookie_path: str, request_path: str, ok: bool) -> None:
    assert path_matches(cookie_path, request_path) is ok


def test_domain_identity_follows_the_host_only_flag() -> None:
    assert sendable(c("host"), URL, now=NOW)
    assert not sendable(c("host"), "https://sub.www.example.com/", now=NOW)
    assert not sendable(c("parent", domain="example.com"), URL, now=NOW)  # host-only elsewhere
    assert sendable(c("dom", domain=".example.com"), URL, now=NOW)
    assert sendable(c("dom", domain=".example.com"), "https://example.com/", now=NOW)
    assert not sendable(c("dom", domain=".example.com"), "https://example.com.evil.test/", now=NOW)


def test_expired_secure_partitioned_and_same_site_rules() -> None:
    assert not sendable(c("old", expires=NOW - 1), URL, now=NOW)
    assert sendable(c("session", expires=-1), URL, now=NOW)
    assert sendable(c("later", expires=NOW + 60), URL, now=NOW)
    assert not sendable(c("safe", secure=True), "http://www.example.com/", now=NOW)
    assert sendable(c("safe", secure=True, domain="localhost"), "http://localhost:8/", now=NOW)
    assert not sendable(c("chips", partitionKey="https://top.example"), URL, now=NOW)
    strict, lax, unset, none = (
        c("s", sameSite="Strict"), c("l", sameSite="Lax"), c("u"), c("n", sameSite="None")
    )  # fmt: skip
    cross = [
        sendable(x, URL, allowed=CROSS_SITE_NAVIGATION, now=NOW) for x in (strict, lax, unset, none)
    ]
    assert cross == [False, True, True, True]
    assert all(sendable(x, URL, allowed=ALL_SAME_SITE, now=NOW) for x in (strict, lax, unset, none))
    assert not sendable(lax, URL, allowed=frozenset(), now=NOW)


def test_the_header_lists_longer_paths_first_and_skips_the_rest() -> None:
    jar = [
        c("a", path="/"),
        c("b", path="/docs"),
        c("x", domain="other.example"),
        c("a", path="/docs", value="deep"),
    ]
    assert cookie_header(jar, URL, now=NOW) == "b=v; a=deep; a=v"
    assert cookie_header(jar, "https://other.example/", now=NOW) == "x=v"
    assert cookie_header([], URL, now=NOW) is None


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("sid=1", {"domain": "www.example.com", "path": "/docs", "expires": -1}),
        ("sid=1; Path=/", {"path": "/"}),
        ("sid=1; Path=relative", {"path": "/docs"}),
        ("sid=1; Domain=example.com", {"domain": ".example.com"}),
        ("sid=1; Domain=.www.example.com", {"domain": ".www.example.com"}),
        ("sid=1; Max-Age=60", {"expires": NOW + 60}),
        ("sid=1; Max-Age=0", {"expires": EXPIRED}),
        ("sid=1; Expires=Thu, 01 Jan 1970 00:00:00 GMT", {"expires": EXPIRED}),
        ("sid=1; Max-Age=99999999999", {"expires": NOW + 400 * 86400}),
        (
            "sid=1; Secure; HttpOnly; SameSite=Strict",
            {"secure": True, "httpOnly": True, "sameSite": "Strict"},
        ),
        ("sid=1; SameSite=None; Secure", {"sameSite": "None"}),
        ("__Host-sid=1; Secure; Path=/", {"name": "__Host-sid"}),
    ],
)
def test_set_cookie_becomes_the_cookie_a_browser_stores(header: str, expected: dict) -> None:
    cookie = parse_set_cookie(header, URL, now=NOW)
    assert cookie is not None
    assert {k: cookie[k] for k in expected} == expected


@pytest.mark.parametrize(
    ("header", "url"),
    [
        ("sid=1; Domain=evil.test", URL),  # another site
        ("sid=1; Domain=com", URL),  # a bare TLD
        ("sid=1; Domain=sub.www.example.com", URL),  # a subdomain of the host
        ("sid=1; Domain=127.0.0.2", "http://127.0.0.1/"),
        ("sid=1; Secure", "http://www.example.com/"),  # Secure from plain HTTP
        ("sid=1; SameSite=None", URL),  # None without Secure
        ("__Secure-sid=1", URL),
        ("__Host-sid=1; Secure; Domain=example.com; Path=/", URL),
        ("__Host-sid=1; Secure; Path=/docs", URL),
        ("noequals", URL),
        ("=nameless", URL),
        ("sid=a\x01b", URL),
        ("sid=" + "x" * 5000, URL),
    ],
)
def test_cookies_a_browser_rejects_are_dropped(header: str, url: str) -> None:
    assert parse_set_cookie(header, url, now=NOW) is None


def test_ip_and_intranet_hosts_only_ever_get_host_cookies() -> None:
    by_ip = parse_set_cookie("sid=1; Domain=127.0.0.1", "http://127.0.0.1:8080/", now=NOW)
    intranet = parse_set_cookie("sid=1; Domain=localhost", "http://localhost/", now=NOW)
    assert by_ip is not None and by_ip["domain"] == "127.0.0.1"
    assert intranet is not None and intranet["domain"] == "localhost"


def test_set_cookies_keeps_each_header_apart() -> None:
    out = set_cookies(["a=1; Path=/", "bad; nothing", "b=2; Max-Age=0"], URL, now=NOW)
    assert [(x["name"], x["expires"]) for x in out] == [("a", -1), ("b", EXPIRED)]
