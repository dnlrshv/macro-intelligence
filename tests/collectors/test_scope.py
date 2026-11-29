"""Where configured request headers may go (shared by every client)."""

from __future__ import annotations

import pytest

from mi.collectors.scope import HeaderScope, origin_of, redirect_target

SOURCE = "https://news.example.com/catalog"
HEADERS = {"X-Api-Key": "SYNTHETIC-KEY"}


@pytest.mark.parametrize(
    ("url", "origin"),
    [
        ("https://News.Example.com/x", ("https", "news.example.com", 443)),
        ("https://news.example.com:443/x", ("https", "news.example.com", 443)),
        ("http://news.example.com/x", ("http", "news.example.com", 80)),
        ("https://[2001:db8::1]:8443/x", ("https", "2001:db8::1", 8443)),
        ("https://bücher.de/", ("https", "xn--bcher-kva.de", 443)),
        ("ftp://news.example.com/", None),
        ("javascript:alert(1)", None),
        ("http://[::1", None),
        (None, None),
    ],
)
def test_origin_of(url: str | None, origin: tuple | None) -> None:
    assert origin_of(url) == origin


def test_the_source_origin_gets_the_headers_and_nothing_else_does() -> None:
    scope = HeaderScope(HEADERS, SOURCE)
    assert scope.covers("https://news.example.com/other?page=2")
    for elsewhere in (
        "http://news.example.com/catalog",  # downgrade
        "https://news.example.com:8443/catalog",  # another port
        "https://api.news.example.com/catalog",  # a subdomain
        "https://news.example.com.evil.test/catalog",
        "https://evil.test/?u=https://news.example.com/",
    ):
        assert not scope.covers(elsewhere), elsewhere
    assert scope.secrets == ("SYNTHETIC-KEY",) and scope.names == {"x-api-key"}


def test_a_chain_keeps_the_headers_on_its_origin_and_never_regains_them() -> None:
    chain = HeaderScope(HEADERS, SOURCE).chain()
    assert chain.headers_for("https://news.example.com/a") == HEADERS
    assert chain.headers_for("https://news.example.com/b") == HEADERS  # same-origin redirect
    assert chain.headers_for("https://cdn.example.net/c") == {}
    assert chain.headers_for("https://news.example.com/d") == {}  # back home: still nothing


def test_a_chain_that_starts_elsewhere_never_gets_them() -> None:
    chain = HeaderScope(HEADERS, SOURCE).chain()
    assert chain.headers_for("https://evil.test/redirect") == {}
    assert chain.headers_for("https://news.example.com/target") == {}


def test_without_headers_or_a_usable_origin_the_scope_is_inactive() -> None:
    assert not HeaderScope({}, SOURCE) and not HeaderScope(HEADERS, None)
    assert not HeaderScope(HEADERS, "not a url").covers(SOURCE)
    assert HeaderScope(HEADERS, None).chain().headers_for(SOURCE) == {}


@pytest.mark.parametrize(
    ("status", "location", "target"),
    [
        (302, "/next", "https://news.example.com/next"),
        (301, "https://cdn.example.net/a#frag", "https://cdn.example.net/a"),
        (307, "../up", "https://news.example.com/up"),
        (308, "http://news.example.com/plain", "http://news.example.com/plain"),
        (303, "?page=2", "https://news.example.com/dir/x?page=2"),
        (200, "/next", None),
        (304, "/next", None),
        (302, None, None),
        (302, "javascript:alert(1)", None),
        (302, "ftp://files.example.com/a", None),
    ],
)
def test_redirect_target(status: int, location: str | None, target: str | None) -> None:
    assert redirect_target("https://news.example.com/dir/x", status, location) == target
