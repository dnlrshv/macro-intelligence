"""URL identity and link_allow / link_deny semantics."""

from __future__ import annotations

import pytest

from mi.collectors.urls import (
    MAX_FILTER_PATTERN_LENGTH,
    MAX_FILTER_URL_LENGTH,
    UrlFilter,
    UrlFilterError,
    canonical_url,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("HTTP://Example.COM/a/b", "http://example.com/a/b"),
        ("https://example.com:443/a", "https://example.com/a"),
        ("http://example.com:80/a", "http://example.com/a"),
        ("https://example.com:8443/a", "https://example.com:8443/a"),
        ("https://example.com/a/#section", "https://example.com/a"),
        ("https://example.com/a/", "https://example.com/a"),
        ("https://example.com", "https://example.com/"),
        ("https://example.com/", "https://example.com/"),
        ("https://example.com/a?utm_source=x&id=7&utm_medium=y", "https://example.com/a?id=7"),
        ("https://example.com/a?fbclid=abc", "https://example.com/a"),
        ("https://example.com/a?b=2&a=1", "https://example.com/a?b=2&a=1"),
        ("  https://example.com/a  ", "https://example.com/a"),
    ],
)
def test_canonical_url(raw: str, expected: str) -> None:
    assert canonical_url(raw) == expected


def test_variants_of_one_page_share_one_key() -> None:
    variants = [
        "https://Example.com/report",
        "https://example.com/report/",
        "https://example.com:443/report#top",
        "https://example.com/report?utm_campaign=daily",
    ]
    assert len({canonical_url(v) for v in variants}) == 1


def test_different_query_is_a_different_page() -> None:
    assert canonical_url("https://e.com/a?id=1") != canonical_url("https://e.com/a?id=2")


def test_allow_is_a_full_match_not_a_prefix_or_search() -> None:
    f = UrlFilter(allow=[r"https://e\.com/files/one"])
    assert f.allowed("https://e.com/files/one")
    assert not f.allowed("https://e.com/files/one.pdf")  # re.match / startswith would allow it
    assert not f.allowed("https://e.com/files/one/extra")
    assert not f.allowed("https://mirror.example/?next=https://e.com/files/one")  # re.search would


def test_allow_pattern_must_cover_the_whole_url() -> None:
    f = UrlFilter(allow=[r".*\.pdf"])
    assert f.allowed("https://e.com/a/b.pdf")
    assert not f.allowed("https://e.com/a/b.pdf?download=1")
    assert UrlFilter(allow=[r".*\.pdf([?#].*)?"]).allowed("https://e.com/a/b.pdf?download=1")


def test_deny_is_a_full_match_and_beats_allow() -> None:
    f = UrlFilter(allow=[r"https://e\.com/.*"], deny=[r"https://e\.com/private"])
    assert not f.allowed("https://e.com/private")
    assert f.allowed("https://e.com/private/report")  # a prefix deny would block this
    f2 = UrlFilter(allow=[r"https://e\.com/.*"], deny=[r".*/private/.*"])
    assert not f2.allowed("https://e.com/private/report")


def test_empty_filters_allow_everything() -> None:
    assert UrlFilter().allowed("https://anything.example/x")


def test_overlong_urls_fail_closed() -> None:
    long_url = "https://e.com/" + "a" * MAX_FILTER_URL_LENGTH
    assert UrlFilter().allowed(long_url)  # no filter, nothing to bypass
    assert not UrlFilter(allow=[".*"]).allowed(long_url)  # not matched on a truncated prefix
    assert not UrlFilter(deny=["nomatch"]).allowed(long_url)  # a deny list treats it as denied


@pytest.mark.parametrize("bad", ["(unclosed", "[", "*x", 5, None])
def test_invalid_patterns_are_rejected_not_degraded_to_substrings(bad: object) -> None:
    with pytest.raises(UrlFilterError):
        UrlFilter(allow=[bad])
    with pytest.raises(UrlFilterError):
        UrlFilter(deny=[bad])


def test_overlong_pattern_is_rejected() -> None:
    with pytest.raises(UrlFilterError, match="max"):
        UrlFilter(allow=["a" * (MAX_FILTER_PATTERN_LENGTH + 1)])
