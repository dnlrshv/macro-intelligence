"""Link extraction and document classification."""

from __future__ import annotations

import json

import pytest

from mi.collectors.links import (
    document_kind,
    extract_links,
    is_document_url,
    is_fetchable_page_url,
    normalize_url,
)

BASE = "https://e.com/research/"


def urls(content: str, **kw: str) -> list[str]:
    return [link.url for link in extract_links(content, BASE, **kw)]


def test_html_links_are_absolute_fragment_free_and_deduplicated() -> None:
    html = """<a href="a.pdf">A</a> <a href="/x/b.html#top">B</a> <a href="a.pdf">again</a>
    <a href="https://other.org/c">C</a> <a href="mailto:me@e.com">m</a>
    <a href="javascript:void(0)">js</a> <a href="tel:123">t</a>"""
    assert urls(html) == [
        "https://e.com/research/a.pdf",
        "https://e.com/x/b.html",
        "https://other.org/c",
    ]


def test_html_link_text_and_embedded_documents() -> None:
    html = '<a href="r.pdf"> Q3  <b>Outlook</b> </a><iframe src="/viewer/doc.pdf"></iframe>'
    links = extract_links(html, BASE)
    assert [(lk.url, lk.text) for lk in links] == [
        ("https://e.com/research/r.pdf", "Q3 Outlook"),
        ("https://e.com/viewer/doc.pdf", None),
    ]


def test_malformed_href_does_not_abort_the_page() -> None:
    html = '<a href="https://Финансовые%20институты">bad</a><a href="/ok.pdf">ok</a>'
    assert "https://e.com/ok.pdf" in urls(html)


def test_json_links_absolute_and_relative_documents() -> None:
    body = json.dumps(
        {"items": [{"u": "https://e.com/api/doc.pdf"}, {"f": "/files/r.pdf?x=1"}, {"n": "plain"}]}
    )
    assert urls(body, content_type="application/json") == [
        "https://e.com/api/doc.pdf",
        "https://e.com/files/r.pdf?x=1",
    ]


def test_feed_and_sitemap_links() -> None:
    rss = "<rss><channel><item><link>https://e.com/p/1</link></item></channel></rss>"
    sitemap = "<urlset><url><loc>https://e.com/p/2</loc></url></urlset>"
    assert urls(rss, content_type="application/rss+xml") == ["https://e.com/p/1"]
    assert urls(sitemap) == ["https://e.com/p/2"]  # detected from the body, not the header


@pytest.mark.parametrize(
    ("url", "ctype", "expected"),
    [
        ("https://e.com/a.pdf", None, True),
        ("https://e.com/a.PDF?x=1", None, True),
        ("https://e.com/download?id=1", "application/pdf", True),
        ("https://e.com/a.docx", None, True),
        ("https://e.com/a.zip", "application/zip", True),
        ("https://e.com/a.pdf", "text/html; charset=utf-8", False),  # an HTML page, not a PDF
        ("https://e.com/article", "text/html", False),
        ("https://e.com/article", None, False),
    ],
)
def test_is_document_url(url: str, ctype: str | None, expected: bool) -> None:
    assert is_document_url(url, ctype) is expected


def test_document_kind() -> None:
    assert document_kind("https://e.com/x", "application/pdf") == "pdf"
    assert document_kind("https://e.com/x.xlsx") == "xlsx"
    assert document_kind("https://e.com/x", "text/html") == "html"
    assert document_kind("https://e.com/x") == "unknown"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://e.com/article", True),
        ("https://e.com/article/", True),
        ("https://e.com/a.html", True),
        ("https://e.com/feed.json", True),
        ("https://e.com/logo.png", False),
        ("https://e.com/a.pdf", False),
        ("ftp://e.com/a", False),
    ],
)
def test_is_fetchable_page_url(url: str, expected: bool) -> None:
    assert is_fetchable_page_url(url) is expected


def test_normalize_url_rejects_non_http() -> None:
    assert normalize_url("mailto:a@b.c", BASE) is None
    assert normalize_url("ftp://e.com/x", BASE) is None
    assert normalize_url("../x", BASE) == "https://e.com/x"


def test_sitemap_query_parameters_are_xml_unescaped_before_fetching() -> None:
    content = "<sitemapindex><sitemap><loc>https://example.org/sitemap.xml?yyyy=2026&amp;mm=11&amp;dd=15</loc></sitemap></sitemapindex>"
    links = extract_links(
        content, "https://example.org/sitemap.xml", content_type="application/xml"
    )
    assert [link.url for link in links] == ["https://example.org/sitemap.xml?yyyy=2026&mm=11&dd=15"]
