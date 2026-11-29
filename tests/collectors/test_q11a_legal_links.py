"""Q11a: the web collector does not follow footer links to legal boilerplate pages."""

from __future__ import annotations

import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.collectors.links import is_legal_boilerplate_link
from mi.collectors.sources import CrawlConfig
from mi.core.settings import Settings
from mi.db.models import Document

from .conftest import Site, add_source, make_pdf, visit


@pytest.mark.parametrize(
    ("url", "text"),
    [
        # The two bcs_express pages of the 2026-11-24 trial (titles came from their link text).
        ("https://bcs-express.ru/f/123.pdf", "Политикой обработки персональных данных"),
        ("https://bcs-express.ru/f/124.pdf", "обработку персональных данных"),
        ("https://example.ru/docs/a.pdf", "Согласие на обработку персональных данных"),
        ("https://example.ru/x", "Политика конфиденциальности"),
        ("https://example.ru/x", "Пользовательское соглашение"),
        ("https://example.com/x", "Privacy Policy"),
        ("https://example.com/x", "Terms of Use"),
        ("https://example.com/x", "Cookie settings"),
        ("https://example.com/x", "Disclaimer"),
        ("https://example.com/legal/privacy-policy", None),
        ("https://example.com/about/cookies.html", "here"),
        ("https://example.ru/upload/soglasie-na-obrabotku.pdf", None),
        ("https://example.ru/politika-konfidencialnosti/", None),
    ],
)
def test_legal_boilerplate_links_are_recognised(url: str, text: str | None) -> None:
    assert is_legal_boilerplate_link(url, text)


@pytest.mark.parametrize(
    ("url", "text"),
    [
        ("https://example.ru/news/1", "ЕС оштрафовал Meta за нарушение защиты персональных данных"),
        (
            "https://example.com/news/privacy-fine-for-bank",
            "Regulator fines bank over privacy breach",
        ),
        ("https://example.ru/politika/", "Политика"),  # politics section
        ("https://example.ru/analytics/finflows_20261112.pdf", "Мониторинг финансовых потоков"),
        ("https://example.com/research/terms-of-trade-outlook.pdf", "Terms of trade outlook"),
        ("https://example.com/insights/consent-solicitation-results", None),
    ],
)
def test_news_about_privacy_and_ordinary_documents_are_followed(url: str, text: str | None) -> None:
    assert not is_legal_boilerplate_link(url, text)


def _catalog(site: Site) -> None:
    site.add(
        "/news/",
        "<html><head><title>News</title></head><body>"
        '<a href="/files/weekly.pdf">Еженедельный обзор рынка</a>'
        '<a href="/f/123.pdf">Политикой обработки персональных данных</a>'
        '<a href="/f/124.pdf">обработку персональных данных</a>'
        '<a href="/legal/privacy-policy.pdf">Privacy</a>'
        "</body></html>",
    )
    for path in ("/files/weekly.pdf", "/f/123.pdf", "/f/124.pdf", "/legal/privacy-policy.pdf"):
        site.add(path, make_pdf(f"Document at {path}"), content_type="application/pdf")


@pytest.mark.db
def test_the_web_collector_skips_legal_footer_links(
    engine: Engine, site: Site, settings: Settings
) -> None:
    _catalog(site)
    ref = add_source(engine, "bcs_like", site.url("/news/"))
    assert visit(engine, ref, settings).status == "ok"
    with Session(engine) as session:
        urls = set(session.scalars(select(Document.url).where(Document.source_id == ref.id)))
    assert urls == {site.url("/files/weekly.pdf")}
    assert not {"/f/123.pdf", "/f/124.pdf", "/legal/privacy-policy.pdf"} & set(site.paths())


@pytest.mark.db
def test_a_source_can_opt_in_to_legal_pages(engine: Engine, site: Site, settings: Settings) -> None:
    _catalog(site)
    ref = add_source(
        engine,
        "legal_archive",
        site.url("/news/"),
        config={"extract": {"follow_legal_pages": True}},
    )
    assert CrawlConfig.from_config({"extract": {"follow_legal_pages": True}}).follow_legal_pages
    assert visit(engine, ref, settings).status == "ok"
    with Session(engine) as session:
        assert (
            len(session.scalars(select(Document.url).where(Document.source_id == ref.id)).all())
            == 4
        )
