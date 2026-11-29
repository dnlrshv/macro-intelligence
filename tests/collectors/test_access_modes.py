"""public_cffi, public_browser, authenticated_manual and TLS trust through the web collector.

Real curl_cffi and httpx talk to the local test site; the browser is the fake Playwright of
``fake_playwright`` (real Chromium lives in ``test_browser_network``).
"""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.collectors import browser as browser_mod
from mi.collectors.fetchers import build_fetcher
from mi.collectors.scheduler import schedule_day, work
from mi.collectors.sessions import save_session
from mi.core.settings import Settings
from mi.db.models import Document, Job, LicenseClass, SourceCoverage

from .certs import Authority
from .conftest import Site, add_source, make_pdf, visit
from .fake_playwright import Download, World
from .test_web_collector import article_html, docs, urls_of

pytestmark = pytest.mark.db

DATA = Path(__file__).parent / "data" / "challenges"
FT = "https://www.ft.com/markets"
NOW = time.time()


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = World()
    monkeypatch.setattr(browser_mod, "default_playwright", w.factory)
    monkeypatch.setattr(browser_mod, "CHALLENGE_GRACE_SECONDS", 0.0)  # do not wait out challenges
    monkeypatch.setattr(browser_mod.time, "sleep", lambda _s: None)
    return w


def ft_session(settings: Settings, expires: float = NOW + 30 * 86400) -> Path:
    state = {
        "cookies": [
            {"name": "FTSession_s", "value": "SECRET", "domain": ".ft.com", "path": "/", "expires": expires}
        ],
        "origins": [],
    }  # fmt: skip
    return save_session(settings.data_root, "ft", state)


def pdf_site(site: Site) -> None:
    site.add("/files/a.pdf", make_pdf("Report A"), content_type="application/pdf")


# -- public_cffi ---------------------------------------------------------------------------------------


def test_cffi_source_is_crawled_with_an_impersonated_client(
    engine: Engine, site: Site, settings: Settings
) -> None:
    site.page("/cat/", "/files/a.pdf", "/articles/one", etag='"cat"')
    pdf_site(site)
    site.add("/articles/one", article_html("Article one", "/files/b.pdf"))
    site.add("/files/b.pdf", make_pdf("Report B"), content_type="application/pdf")
    ref = add_source(engine, "cffi", site.url("/cat/"), config={"access_mode": "public_cffi"})
    result = visit(engine, ref, settings)
    assert result.status == "ok", result.error
    assert urls_of(engine, ref.id) == {site.url("/files/a.pdf"), site.url("/files/b.pdf")}
    assert all(d.meta["access_mode"] == "public_cffi" for d in docs(engine, ref.id))
    assert all("Chrome/" in r.headers["user-agent"] for r in site.requests)


def test_cffi_second_visit_uses_conditional_gets(
    engine: Engine, site: Site, settings: Settings
) -> None:
    site.page("/cat/", "/files/a.pdf", etag='"cat"')
    site.add("/files/a.pdf", make_pdf("Report A"), content_type="application/pdf", etag='"a"')
    ref = add_source(engine, "cffi", site.url("/cat/"), config={"access_mode": "public_cffi"})
    visit(engine, ref, settings)
    second = visit(engine, ref, settings)
    assert second.status == "ok" and second.stats.not_modified == 1
    assert site.hits("/cat/")[1].headers["if-none-match"] == '"cat"'
    assert len(docs(engine, ref.id)) == 1


def test_cffi_impersonate_target_comes_from_the_source_config(
    engine: Engine, site: Site, settings: Settings
) -> None:
    site.page("/cat/", "/files/a.pdf")
    pdf_site(site)
    ref = add_source(
        engine, "cffi", site.url("/cat/"),
        config={"access_mode": "public_cffi", "impersonate": "safari"},
    )  # fmt: skip
    visit(engine, ref, settings)
    ua = site.hits("/cat/")[0].headers["user-agent"]
    assert "Safari/" in ua and "Chrome/" not in ua


def test_cffi_bot_challenge_is_an_error_and_nothing_is_stored(
    engine: Engine, site: Site, settings: Settings
) -> None:
    site.add("/cat/", (DATA / "cloudflare.html").read_text())
    ref = add_source(engine, "walled", site.url("/cat/"), config={"access_mode": "public_cffi"})
    result = visit(engine, ref, settings)
    assert result.status == "error" and "bot challenge (cloudflare)" in (result.error or "")
    assert docs(engine, ref.id) == []
    with Session(engine) as s:
        cov = s.get(SourceCoverage, ref.id)
    assert cov.last_status == "error" and cov.last_success_at is None


@pytest.mark.parametrize("mode", ["public_http", "public_cffi"])
def test_configured_headers_never_follow_a_redirect_to_another_host(
    engine: Engine, settings: Settings, mode: str
) -> None:
    """The review's reproducer through the collector: the catalog on localhost redirects to
    127.0.0.1 (another origin), and a discovered link points there too."""
    source, other = Site(host="localhost"), Site()
    try:
        source.page("/cat/", "/files/a.pdf", other.url("/files/b.pdf"))
        source.add("/files/a.pdf", status=302, headers={"Location": other.url("/files/a.pdf")})
        other.add("/files/a.pdf", make_pdf("Report A"), content_type="application/pdf")
        other.add("/files/b.pdf", make_pdf("Report B"), content_type="application/pdf")
        secret = {"X-API-Key": "SYNTHETIC-API-KEY", "Authorization": "Bearer SYNTHETIC-AUTH"}
        ref = add_source(
            engine, "hdr", source.url("/cat/"),
            config={"access_mode": mode, "request_headers": secret},
        )  # fmt: skip
        result = visit(engine, ref, settings)
        assert result.status == "ok", result.error
        assert source.hits("/cat/")[0].headers["x-api-key"] == "SYNTHETIC-API-KEY"
        assert source.hits("/files/a.pdf")[0].headers["x-api-key"] == "SYNTHETIC-API-KEY"
        assert sorted(other.paths()) == ["/files/a.pdf", "/files/b.pdf"]
        for request in other.requests:
            assert "x-api-key" not in request.headers and "authorization" not in request.headers
    finally:
        source.close()
        other.close()


# -- public_browser ------------------------------------------------------------------------------------


def test_browser_source_crawls_the_rendered_dom_not_the_raw_html(
    engine: Engine, site: Site, settings: Settings, world: World
) -> None:
    catalog, article = site.url("/cat/"), site.url("/articles/js-only")
    site.page("/cat/", title="raw shell without links")  # what plain HTTP would see
    pdf_site(site)
    world.page(catalog, f'<html><body><a href="{article}">JS-rendered link</a>'
                        f'<a href="{site.url("/files/a.pdf")}">pdf</a></body></html>')  # fmt: skip
    world.page(article, article_html("Rendered article"))
    ref = add_source(
        engine, "spa", catalog,
        config={"access_mode": "public_browser", "extract": {"capture_articles": True}},
    )  # fmt: skip
    result = visit(engine, ref, settings)
    assert result.status == "ok", result.error
    assert urls_of(engine, ref.id) == {article, site.url("/files/a.pdf")}
    assert world.urls == [catalog, article]  # pages went through the browser...
    assert site.hits("/cat/") == [] and site.hits("/articles/js-only") == []
    pdf_req = site.hits("/files/a.pdf")  # ...documents over plain HTTP
    assert len(pdf_req) == 1 and pdf_req[0].headers["user-agent"].startswith("market-intelligence")
    html_doc = next(d for d in docs(engine, ref.id) if d.doc_type == "html")
    assert (
        html_doc.meta["access_mode"] == "public_browser" and "policy outlook" in html_doc.clean_text
    )
    assert world.browsers[0].closed and world.stopped == 1  # released after the visit


def test_browser_source_without_session_runs_headless_and_anonymous(
    engine: Engine, site: Site, settings: Settings, world: World
) -> None:
    world.page(site.url("/cat/"), "<html><body>nothing</body></html>")
    ref = add_source(engine, "spa", site.url("/cat/"), config={"access_mode": "public_browser"})
    visit(engine, ref, settings)
    assert world.launch_attempts[0]["headless"] is True
    assert world.browsers[0].contexts[0].kwargs == {}


def test_xhr_discovered_links_are_crawled_only_when_the_source_asks_for_it(
    engine: Engine, site: Site, settings: Settings, world: World
) -> None:
    catalog = site.url("/cat/")
    pdf_site(site)
    api = json.dumps({"reports": [{"url": site.url("/files/a.pdf")}]})
    world.page(catalog, "<html><body>loading...</body></html>", xhr=[("application/json", api)])
    on = add_source(
        engine, "xhr_on", catalog,
        config={"access_mode": "public_browser", "extract": {"discover_xhr": True}},
    )  # fmt: skip
    off = add_source(engine, "xhr_off", catalog, config={"access_mode": "public_browser"})
    assert visit(engine, on, settings).status == "ok"
    visit(engine, off, settings)
    assert urls_of(engine, on.id) == {site.url("/files/a.pdf")}
    assert urls_of(engine, off.id) == set()


def test_bot_challenge_on_the_catalog_fails_the_visit(
    engine: Engine, site: Site, settings: Settings, world: World
) -> None:
    world.page(site.url("/cat/"), (DATA / "datadome.html").read_text(), status=403)
    ref = add_source(engine, "walled", site.url("/cat/"), config={"access_mode": "public_browser"})
    result = visit(engine, ref, settings)
    assert result.status == "error" and "bot challenge (datadome)" in (result.error or "")
    assert docs(engine, ref.id) == []


def test_bot_challenge_on_one_article_is_partial_and_the_stub_is_not_stored(
    engine: Engine, site: Site, settings: Settings, world: World
) -> None:
    good, walled = site.url("/articles/good"), site.url("/articles/walled")
    world.page(
        site.url("/cat/"),
        f'<html><body><a href="{good}">g</a><a href="{walled}">w</a></body></html>',
    )
    world.page(good, article_html("Good article"))
    world.page(walled, (DATA / "cloudflare.html").read_text(), status=403)
    ref = add_source(
        engine, "partial", site.url("/cat/"),
        config={"access_mode": "public_browser", "extract": {"capture_articles": True}},
    )  # fmt: skip
    result = visit(engine, ref, settings)
    assert result.status == "partial" and "bot challenge (cloudflare)" in (result.error or "")
    assert urls_of(engine, ref.id) == {good}
    with Session(engine) as s:
        assert s.get(SourceCoverage, ref.id).last_status == "partial"


def test_unavailable_browser_is_a_retryable_visit_error(
    engine: Engine, site: Site, settings: Settings, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.launch_failures = 99
    ref = add_source(engine, "spa", site.url("/cat/"), config={"access_mode": "public_browser"})
    result = visit(engine, ref, settings)
    assert result.status == "error" and "BrowserUnavailableError" in (result.error or "")
    assert not (result.error or "").startswith("config:")


# -- authenticated_manual ------------------------------------------------------------------------------


def test_authenticated_source_replays_the_stored_session_in_a_headed_browser(
    engine: Engine, settings: Settings, world: World
) -> None:
    session = ft_session(settings)
    article = "https://www.ft.com/content/abc"
    world.page(FT, f'<html><body><a href="{article}">story</a></body></html>')
    world.page(article, article_html("Paywalled story"))
    ref = add_source(
        engine, "ft", FT, license_class=LicenseClass.PREMIUM,
        config={"access_mode": "authenticated_manual", "extract": {"capture_articles": True}},
    )  # fmt: skip
    result = visit(engine, ref, settings)
    assert result.status == "ok", result.error
    launch = world.launch_attempts[0]
    assert launch["headless"] is False and "--window-position=-3000,-3000" in launch["args"]
    # the session read and checked once, handed over as data (never a path to re-read)
    assert world.browsers[0].contexts[0].kwargs["storage_state"] == json.loads(session.read_text())
    [doc] = docs(engine, ref.id)
    assert doc.url == article and doc.meta["license_class"] == "premium"
    assert doc.meta["access_mode"] == "authenticated_manual"
    assert "SECRET" not in json.dumps(doc.meta) and "SECRET" not in (doc.clean_text or "")


@pytest.mark.parametrize(
    ("setup", "message"),
    [
        ("missing", "no stored session"),
        ("expired", "expired"),
        ("corrupt", "unreadable"),
    ],
)
def test_authenticated_source_without_a_usable_session_is_a_config_error_before_any_fetch(
    engine: Engine, settings: Settings, world: World, setup: str, message: str
) -> None:
    if setup == "expired":
        ft_session(settings, expires=NOW - 3600)
    elif setup == "corrupt":
        path = ft_session(settings)
        path.write_text("{ not json")
    ref = add_source(engine, "ft", FT, config={"access_mode": "authenticated_manual"})
    result = visit(engine, ref, settings)
    assert result.status == "error" and (result.error or "").startswith("config: session:")
    assert message in (result.error or "")
    assert world.started == 0 and world.navigations == []  # never rendered anonymously


def test_session_override_path_is_confined_to_the_data_root(
    engine: Engine, settings: Settings, world: World, tmp_path: Path
) -> None:
    outside = tmp_path / "elsewhere.json"
    outside.write_text(json.dumps({"cookies": []}))
    ref = add_source(
        engine, "ft", FT,
        config={"access_mode": "authenticated_manual", "metadata": {"storage_state_path": str(outside)}},
    )  # fmt: skip
    result = visit(engine, ref, settings)
    assert result.status == "error" and "outside the data root" in (result.error or "")
    assert world.started == 0


def test_session_override_path_inside_the_data_root_is_used(
    engine: Engine, settings: Settings, world: World
) -> None:
    custom = settings.data_root / "secrets" / "custom_state.json"
    custom.parent.mkdir(parents=True, exist_ok=True)
    custom.write_text(json.dumps({"cookies": [], "origins": []}))
    url = "https://research.example.com/home"
    world.page(url, "<html><body>nothing</body></html>")
    ref = add_source(
        engine, "custom", url,
        config={"access_mode": "authenticated_manual", "metadata": {"storage_state_path": str(custom)}},
    )  # fmt: skip
    visit(engine, ref, settings)
    assert world.browsers[0].contexts[0].kwargs["storage_state"] == {"cookies": [], "origins": []}


def test_authenticated_source_on_an_unknown_host_is_a_config_error(
    engine: Engine, settings: Settings, world: World
) -> None:
    ref = add_source(
        engine, "x", "https://example.com/", config={"access_mode": "authenticated_manual"}
    )
    result = visit(engine, ref, settings)
    assert result.status == "error" and "no known premium host" in (result.error or "")
    assert world.started == 0


def test_a_visit_writes_only_under_the_data_root(
    engine: Engine, settings: Settings, world: World, tmp_path: Path
) -> None:
    ft_session(settings)
    world.page(FT, "<html><body>nothing</body></html>")
    ref = add_source(engine, "ft", FT, config={"access_mode": "authenticated_manual"})
    visit(engine, ref, settings)
    assert (settings.data_root / "browser-tmp").is_dir()
    assert world.env_at_start["TMPDIR"].startswith(str(settings.data_root))
    assert world.launch_attempts[0]["downloads_path"].startswith(str(settings.data_root))


# -- TLS trust -----------------------------------------------------------------------------------------


def pin(
    ca: Authority, bundle: str = "test_root", domains: tuple[str, ...] = ("localhost",)
) -> dict:
    return {
        "ca_bundle": bundle,
        "domains": list(domains),
        "fingerprints_sha256": [ca.fingerprint],
        "provenance": "generated by the test run",
    }


def install_bundle(settings: Settings, ca: Authority) -> None:
    directory = settings.data_root / "tls_ca"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "test_root.pem").write_text(ca.pem)


def tls_catalog(tls_site: Site) -> None:
    tls_site.page("/cat/", "/files/a.pdf")
    tls_site.add("/files/a.pdf", make_pdf("TLS report"), content_type="application/pdf")


def test_pinned_ca_lets_a_public_http_source_reach_a_private_root_host(
    engine: Engine, tls_site: Site, settings: Settings, ca: Authority
) -> None:
    tls_catalog(tls_site)
    install_bundle(settings, ca)
    ref = add_source(engine, "pinned", tls_site.url("/cat/"), config={"tls_trust": pin(ca)})
    result = visit(engine, ref, settings)
    assert result.status == "ok", result.error
    assert urls_of(engine, ref.id) == {tls_site.url("/files/a.pdf")}


def test_without_a_pin_the_private_root_is_rejected(
    engine: Engine, tls_site: Site, settings: Settings
) -> None:
    tls_catalog(tls_site)
    ref = add_source(engine, "unpinned", tls_site.url("/cat/"))
    result = visit(engine, ref, settings)
    assert result.status == "error" and "CERTIFICATE_VERIFY_FAILED" in (result.error or "")
    assert tls_site.requests == []


@pytest.mark.parametrize("problem", ["missing", "tampered"])
def test_a_missing_or_tampered_bundle_blocks_the_source_before_any_request(
    engine: Engine, tls_site: Site, settings: Settings, ca: Authority, problem: str
) -> None:
    from .certs import make_ca

    tls_catalog(tls_site)
    if problem == "tampered":
        install_bundle(settings, make_ca("evil"))
    ref = add_source(engine, "pinned", tls_site.url("/cat/"), config={"tls_trust": pin(ca)})
    result = visit(engine, ref, settings)
    assert result.status == "error" and (result.error or "").startswith("config: tls_trust:")
    assert tls_site.requests == []


def test_pin_covering_only_other_hosts_is_a_config_error(
    engine: Engine, tls_site: Site, settings: Settings, ca: Authority
) -> None:
    install_bundle(settings, ca)
    ref = add_source(
        engine,
        "pinned",
        tls_site.url("/cat/"),
        config={"tls_trust": pin(ca, domains=("example.org",))},
    )
    result = visit(engine, ref, settings)
    assert result.status == "error" and "does not cover" in (result.error or "")


def test_pinned_ca_reaches_a_public_browser_source_on_scoped_hops_only(
    engine: Engine, tls_site: Site, settings: Settings, ca: Authority, world: World
) -> None:
    """The fake browser routes the catalog to the client's scoped hop, which talks real TLS to
    the private-root site; Chromium itself is never told to bypass certificate errors."""
    tls_catalog(tls_site)
    install_bundle(settings, ca)
    ref = add_source(
        engine, "pinned", tls_site.url("/cat/"),
        config={"access_mode": "public_browser", "tls_trust": pin(ca)},
    )  # fmt: skip
    result = visit(engine, ref, settings)
    assert result.status == "ok", result.error
    assert urls_of(engine, ref.id) == {tls_site.url("/files/a.pdf")}
    args = world.launch_attempts[0]["args"]
    assert not any(a.startswith("--ignore-certificate-errors") for a in args)
    assert world.native_requests == [] and world.paused[0]["decision"] == "fulfill"


def test_public_browser_documents_send_configured_headers_to_the_source_origin_only(
    engine: Engine, site: Site, settings: Settings, world: World
) -> None:
    pdf_site(site)
    catalog = site.url("/cat/")
    other_origin_pdf = site.url("/files/a.pdf").replace("127.0.0.1", "localhost")
    world.downloads[catalog] = Download(
        f'<html><body><a href="/files/a.pdf">same</a><a href="{other_origin_pdf}">other</a>'
        "</body></html>".encode(),
        headers={"content-type": "text/html"},
    )
    ref = add_source(
        engine, "hdr", catalog,
        config={"access_mode": "public_browser", "request_headers": {"X-Api-Key": "SYNTHETIC-KEY"}},
    )  # fmt: skip
    client = build_fetcher(ref.crawl_config(), ref, settings.data_root)
    assert isinstance(client, browser_mod.BrowserClient)
    result = visit(engine, ref, settings, client=client)
    client.close()
    assert result.status == "ok", result.error
    # the catalog: continued by Chromium itself, with the header added
    assert world.paused[0]["url"] == catalog and world.paused[0]["sent"]["X-Api-Key"] == (
        "SYNTHETIC-KEY"
    )
    same, other = site.hits("/files/a.pdf")  # via 127.0.0.1 (source origin), then localhost
    assert same.headers.get("x-api-key") == "SYNTHETIC-KEY"
    assert "x-api-key" not in other.headers


# -- credentials never reach coverage, logs or job errors ---------------------------------------------


SYNTHETIC_COOKIE = "SYNTHETIC-REVIEW-COOKIE"


def test_session_cookies_in_library_errors_never_reach_coverage_or_logs(
    engine: Engine, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    from mi.collectors.browser import BrowserClient, BrowserSettings

    world = World(
        cookies=[{"name": "review_cookie", "value": SYNTHETIC_COOKIE, "domain": ".ft.com", "path": "/"}],
        hop_error=(
            "socket hang up\nCall log:\n  - → GET https://www.ft.com/r/broken.pdf\n"
            f"  -   cookie: review_cookie={SYNTHETIC_COOKIE}"
        ),
    )  # fmt: skip
    world.page(FT, '<html><body><a href="https://www.ft.com/r/broken.pdf">pdf</a></body></html>')
    client = BrowserClient(
        BrowserSettings(data_root=settings.data_root, delay_seconds=0, headed=True),
        playwright_factory=world.factory,
        sleep=lambda _s: None,
        challenge_grace_seconds=0,
        hop_transport=world.hop_transport(),
    )
    ref = add_source(
        engine, "ft-cookie", FT, license_class=LicenseClass.PREMIUM,
        config={"access_mode": "authenticated_manual"},
    )  # fmt: skip
    try:
        result = visit(engine, ref, settings, client=client)
    finally:
        client.close()
    assert result.status == "error" and "socket hang up" in (result.error or "")
    assert world.hops[0]["headers"]["cookie"] == f"review_cookie={SYNTHETIC_COOKIE}"  # it was sent
    with Session(engine) as session:
        coverage = session.get(SourceCoverage, ref.id)
        assert coverage is not None and coverage.last_error
        assert SYNTHETIC_COOKIE not in coverage.last_error
    assert SYNTHETIC_COOKIE not in (result.error or "") and SYNTHETIC_COOKIE not in caplog.text
    assert SYNTHETIC_COOKIE not in " ".join(result.stats.errors)


def test_url_credentials_never_reach_coverage_logs_or_job_errors(
    engine: Engine, settings: Settings, world: World, caplog: pytest.LogCaptureFixture
) -> None:
    url = "https://reader:SYNTHETIC-PASSWORD@news.example.com/catalog?token=SYNTHETIC-TOKEN"
    world.page(
        url,
        error=f"net::ERR_CONNECTION_REFUSED at {url}\nCall log:\n  - navigating to {url}",
    )
    ref = add_source(engine, "userinfo", url, config={"access_mode": "public_browser"})
    schedule_day(engine, date(2026, 10, 28))
    work(engine, settings=settings)
    with Session(engine) as session:
        coverage = session.get(SourceCoverage, ref.id)
        jobs = session.scalars(select(Job)).all()
    assert coverage is not None and "ERR_CONNECTION_REFUSED" in (coverage.last_error or "")
    texts = [coverage.last_error or "", caplog.text] + [j.last_error or "" for j in jobs]
    for text in texts:
        assert "SYNTHETIC-PASSWORD" not in text and "SYNTHETIC-TOKEN" not in text


def test_pinned_ca_lets_a_public_cffi_source_reach_a_private_root_host(
    engine: Engine, tls_site: Site, settings: Settings, ca: Authority
) -> None:
    tls_catalog(tls_site)
    install_bundle(settings, ca)
    ref = add_source(
        engine, "pinned", tls_site.url("/cat/"),
        config={"access_mode": "public_cffi", "tls_trust": pin(ca)},
    )  # fmt: skip
    result = visit(engine, ref, settings)
    assert result.status == "ok", result.error
    assert urls_of(engine, ref.id) == {tls_site.url("/files/a.pdf")}
    assert all("Chrome/" in r.headers["user-agent"] for r in tls_site.requests)
    assert list((settings.data_root / "tmp" / "tls").iterdir()) == []  # CA file cleaned up


@pytest.mark.parametrize("problem", ["missing", "tampered"])
def test_a_missing_or_tampered_bundle_blocks_a_cffi_source_before_any_request(
    engine: Engine, tls_site: Site, settings: Settings, ca: Authority, problem: str
) -> None:
    from .certs import make_ca

    tls_catalog(tls_site)
    if problem == "tampered":
        install_bundle(settings, make_ca("evil"))
    ref = add_source(
        engine, "pinned", tls_site.url("/cat/"),
        config={"access_mode": "public_cffi", "tls_trust": pin(ca)},
    )  # fmt: skip
    result = visit(engine, ref, settings)
    assert result.status == "error" and (result.error or "").startswith("config: tls_trust:")
    assert tls_site.requests == []


def test_ipv6_url_credentials_never_reach_coverage_logs_or_job_errors(
    engine: Engine, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    url = "http://[::1]:1/feed?token=SYNTHETIC-IPV6-TOKEN#access_token=SYNTHETIC-IPV6-FRAGMENT"
    ref = add_source(engine, "ipv6", url, config={"request_timeout_seconds": 2})
    schedule_day(engine, date(2026, 10, 28))
    work(engine, settings=settings)
    with Session(engine) as session:
        coverage = session.get(SourceCoverage, ref.id)
        jobs = session.scalars(select(Job)).all()
    assert coverage is not None and "[::1]" in (coverage.last_error or "")
    texts = [coverage.last_error or "", caplog.text] + [j.last_error or "" for j in jobs]
    for text in texts:
        assert "SYNTHETIC-IPV6-TOKEN" not in text and "SYNTHETIC-IPV6-FRAGMENT" not in text


# -- scheduling ----------------------------------------------------------------------------------------

DAY = date(2026, 10, 28)


def jobs(engine: Engine) -> dict[str, Job]:
    with Session(engine) as s:
        return {j.payload["slug"]: j for j in s.scalars(select(Job))}


def test_scheduler_enqueues_and_runs_every_supported_mode(
    engine: Engine, site: Site, settings: Settings, world: World
) -> None:
    site.page("/cat/", "/files/a.pdf")
    pdf_site(site)
    world.page(site.url("/cat/"), f'<html><a href="{site.url("/files/a.pdf")}">pdf</a></html>')
    ft_session(settings)
    world.page(FT, "<html><body>ok</body></html>")
    add_source(engine, "http", site.url("/cat/"))
    add_source(engine, "cffi", site.url("/cat/"), config={"access_mode": "public_cffi"})
    add_source(engine, "browser", site.url("/cat/"), config={"access_mode": "public_browser"})
    add_source(engine, "auth", FT, config={"access_mode": "authenticated_manual"})
    add_source(engine, "imap", None, source_type="email", config={"access_mode": "imap"})
    scheduled = schedule_day(engine, DAY)
    assert sorted(scheduled.enqueued) == ["auth", "browser", "cffi", "http"]
    assert scheduled.unsupported == ["imap"]
    out = work(engine, settings=settings)
    assert sorted(r.slug for r in out.results) == ["auth", "browser", "cffi", "http"]
    assert {r.status for r in out.results} == {"ok"}
    assert {j.state.value for j in jobs(engine).values()} == {"done"}
    with Session(engine) as s:
        assert len(list(s.scalars(select(Document)))) >= 3


def test_missing_session_blocks_the_job_instead_of_retrying(
    engine: Engine, settings: Settings, world: World
) -> None:
    add_source(engine, "auth", FT, config={"access_mode": "authenticated_manual"})
    schedule_day(engine, DAY)
    work(engine, settings=settings)
    job = jobs(engine)["auth"]
    assert job.state.value == "blocked" and "no stored session" in job.last_error
    assert world.started == 0


def test_bot_challenge_fails_the_job_for_a_later_retry(
    engine: Engine, site: Site, settings: Settings
) -> None:
    site.add("/cat/", (DATA / "cloudflare.html").read_text())
    add_source(engine, "walled", site.url("/cat/"), config={"access_mode": "public_cffi"})
    schedule_day(engine, DAY)
    work(engine, settings=settings)
    job: Any = jobs(engine)["walled"]
    assert job.state.value == "queued" and "bot challenge" in job.last_error and job.attempts == 1


def test_authenticated_bot_challenge_stops_whole_source_at_first_challenge_and_records_blocked(
    engine: Engine, settings: Settings, world: World
) -> None:
    ft_session(settings)
    a1 = "https://www.ft.com/content/one"
    walled = "https://www.ft.com/content/walled"
    a2 = "https://www.ft.com/content/two"
    a3 = "https://www.ft.com/content/three"
    world.page(
        FT,
        f'<html><body><a href="{a1}">1</a><a href="{walled}">w</a>'
        f'<a href="{a2}">2</a><a href="{a3}">3</a></body></html>',
    )
    world.page(a1, article_html("Story one"))
    world.page(walled, (DATA / "datadome.html").read_text(), status=403)
    world.page(a2, article_html("Story two"))
    world.page(a3, article_html("Story three"))
    ref = add_source(
        engine,
        "ft_stop",
        FT,
        license_class=LicenseClass.PREMIUM,
        config={"access_mode": "authenticated_manual", "extract": {"capture_articles": True}},
    )
    result = visit(engine, ref, settings)
    assert result.status == "blocked"
    assert "bot challenge (datadome)" in (result.error or "")
    # Stopped immediately at the first challenge: later links were never requested.
    assert world.urls == [FT, a1, walled]
    assert urls_of(engine, ref.id) == {a1}
    with Session(engine) as s:
        cov = s.get(SourceCoverage, ref.id)
        assert cov is not None
        assert cov.last_status == "blocked"
        assert cov.last_success_at is None
        assert cov.consecutive_failures == 1


def test_authenticated_catalog_bot_challenge_records_blocked(
    engine: Engine, settings: Settings, world: World
) -> None:
    ft_session(settings)
    world.page(FT, (DATA / "datadome.html").read_text(), status=403)
    ref = add_source(
        engine,
        "ft_cat_walled",
        FT,
        license_class=LicenseClass.PREMIUM,
        config={"access_mode": "authenticated_manual"},
    )
    result = visit(engine, ref, settings)
    assert result.status == "blocked"
    assert "bot challenge (datadome)" in (result.error or "")
    with Session(engine) as s:
        cov = s.get(SourceCoverage, ref.id)
        assert cov is not None and cov.last_status == "blocked"


def test_scheduler_blocks_authenticated_challenge_and_does_not_retry_same_day(
    engine: Engine, settings: Settings, world: World
) -> None:
    from datetime import UTC, datetime, timedelta

    from mi.collectors.scheduler import collect_now

    ft_session(settings)
    save_session(
        settings.data_root,
        "wsj",
        {
            "cookies": [
                {
                    "name": "sso",
                    "value": "SECRET",
                    "domain": ".wsj.com",
                    "path": "/",
                    "expires": NOW + 10 * 86400,
                }
            ],
            "origins": [],
        },
    )
    a1 = "https://www.ft.com/content/one"
    walled = "https://www.ft.com/content/walled"
    a2 = "https://www.ft.com/content/two"
    world.page(
        FT,
        f'<html><body><a href="{a1}">1</a><a href="{walled}">w</a><a href="{a2}">2</a></body></html>',
    )
    world.page(a1, article_html("One"))
    world.page(walled, (DATA / "datadome.html").read_text(), status=403)
    world.page(a2, article_html("Two"))
    wsj_url = "https://www.wsj.com/news/markets"
    world.page(wsj_url, (DATA / "datadome.html").read_text(), status=403)

    add_source(
        engine,
        "ft_sched",
        FT,
        config={"access_mode": "authenticated_manual", "extract": {"capture_articles": True}},
    )
    add_source(engine, "wsj_direct", wsj_url, config={"access_mode": "authenticated_manual"})

    # Source 2 blocked directly on DAY before schedule_day runs:
    def day_clock() -> datetime:
        return datetime(DAY.year, DAY.month, DAY.day, 8, 0, tzinfo=UTC)

    [direct_res] = collect_now(engine, ["wsj_direct"], settings=settings, now=day_clock)
    assert direct_res.status == "blocked"

    scheduled = schedule_day(engine, DAY)
    assert scheduled.enqueued == ["ft_sched"]
    assert scheduled.blocked == ["wsj_direct"]
    assert "wsj_direct" not in scheduled.enqueued

    out = work(engine, settings=settings, now=day_clock)
    assert len(out.results) == 1 and out.results[0].status == "blocked"
    job = jobs(engine)["ft_sched"]
    assert job.state.value == "blocked" and job.attempts == 1
    assert a2 not in world.urls

    # Neither worker nor scheduler retries on the same day:
    urls_before = list(world.urls)
    again_work = work(engine, settings=settings, now=day_clock)
    assert again_work.results == []
    again_sched = schedule_day(engine, DAY)
    assert again_sched.enqueued == []
    assert sorted(again_sched.blocked) == ["ft_sched", "wsj_direct"]
    assert world.urls == urls_before

    # Next UTC day schedules normally again:
    next_sched = schedule_day(engine, DAY + timedelta(days=1))
    assert sorted(next_sched.enqueued) == ["ft_sched", "wsj_direct"]


def test_queued_job_skips_fetch_when_source_blocked_earlier_same_day(
    engine: Engine, settings: Settings, world: World
) -> None:
    """Regression: enqueue first -> manual/earlier run hits challenge and records blocked ->
    worker leasing the already-queued job on the same UTC day must NOT fetch the source again."""
    from datetime import UTC, datetime, timedelta

    from mi.collectors.scheduler import collect_now

    ft_session(settings)
    a1 = "https://www.ft.com/content/next-day-ok"
    world.page(FT, (DATA / "datadome.html").read_text(), status=403)
    world.page(a1, article_html("Recovered next day"))

    ref = add_source(
        engine,
        "ft_prequeued",
        FT,
        license_class=LicenseClass.PREMIUM,
        config={"access_mode": "authenticated_manual", "extract": {"capture_articles": True}},
    )

    # 1. Enqueue the daily job BEFORE any block exists:
    scheduled = schedule_day(engine, DAY)
    assert scheduled.enqueued == ["ft_prequeued"]

    # 2. Manual collection on the same UTC day hits a challenge and records `blocked`:
    def morning_clock() -> datetime:
        return datetime(DAY.year, DAY.month, DAY.day, 8, 0, tzinfo=UTC)

    [manual_res] = collect_now(engine, ["ft_prequeued"], settings=settings, now=morning_clock)
    assert manual_res.status == "blocked"
    assert world.urls == [FT]

    # 3. Worker leases the pre-queued job later that same UTC day -> must NOT fetch FT again:
    def afternoon_clock() -> datetime:
        return datetime(DAY.year, DAY.month, DAY.day, 14, 0, tzinfo=UTC)

    out = work(engine, settings=settings, now=afternoon_clock)
    assert world.urls == [FT]  # zero extra requests after the morning block
    assert out.results == []
    assert out.skipped == ["ft_prequeued"]
    job = jobs(engine)["ft_prequeued"]
    assert job.state.value == "blocked"
    with Session(engine) as s:
        cov = s.get(SourceCoverage, ref.id)
        assert cov is not None and cov.last_status == "blocked" and cov.runs == 1

    # 4. Next UTC day can schedule and run normally once challenge clears:
    world.page(FT, f'<html><body><a href="{a1}">ok</a></body></html>')
    next_day = DAY + timedelta(days=1)

    def next_day_clock() -> datetime:
        return datetime(next_day.year, next_day.month, next_day.day, 8, 0, tzinfo=UTC)

    assert schedule_day(engine, next_day).enqueued == ["ft_prequeued"]
    next_out = work(engine, settings=settings, now=next_day_clock)
    assert len(next_out.results) == 1 and next_out.results[0].status == "ok"
    assert urls_of(engine, ref.id) == {a1}


def test_build_fetcher_enables_authenticated_jitter_when_delay_positive(
    engine: Engine, settings: Settings, world: World
) -> None:
    from mi.collectors.browser import AUTHENTICATED_JITTER_SECONDS, BrowserClient

    ft_session(settings)
    auth_ref = add_source(
        engine,
        "ft_jitter",
        FT,
        config={"access_mode": "authenticated_manual", "request_delay_seconds": 2.0},
    )
    pub_ref = add_source(
        engine,
        "pub_no_jitter",
        FT,
        config={"access_mode": "public_browser", "request_delay_seconds": 2.0},
    )
    auth_client = build_fetcher(
        auth_ref.crawl_config(),
        auth_ref,
        settings.data_root,
        playwright_factory=world.factory,
    )
    pub_client = build_fetcher(
        pub_ref.crawl_config(),
        pub_ref,
        settings.data_root,
        playwright_factory=world.factory,
    )
    try:
        assert isinstance(auth_client, BrowserClient)
        assert auth_client.settings.jitter_seconds == AUTHENTICATED_JITTER_SECONDS
        assert isinstance(pub_client, BrowserClient)
        assert pub_client.settings.jitter_seconds is None
    finally:
        auth_client.close()
        pub_client.close()


def test_authenticated_pdf_download_challenge_blocks_the_whole_source_and_daily_job(
    engine: Engine, settings: Settings, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import UTC, datetime

    import httpx

    from mi.collectors.redact import redact_url

    ft_session(settings)
    first = "https://www.ft.com/files/first.pdf"
    later = "https://www.ft.com/files/later.pdf"
    final = "https://www.ft.com/check?token=SYNTHETIC-DOWNLOAD-SECRET"
    world.page(
        FT, f'<html><body><a href="{first}">First</a><a href="{later}">Later</a></body></html>'
    )
    world.downloads[first] = Download(status=302, headers={"location": final})
    world.downloads[final] = Download(
        (DATA / "datadome.html").read_bytes(),
        status=403,
        headers={"content-type": "text/html"},
    )
    transport = world.hop_transport()
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda _, req: transport.handle_request(req)
    )
    ref = add_source(
        engine,
        "ft_pdf_challenge",
        FT,
        license_class=LicenseClass.PREMIUM,
        config={"access_mode": "authenticated_manual"},
    )
    today = datetime.now(UTC).date()
    assert schedule_day(engine, today).enqueued == [ref.slug]
    [result] = work(engine, settings=settings).results
    assert result.status == "blocked"
    assert "bot challenge (datadome)" in result.error
    assert redact_url(final) in result.error
    assert "SYNTHETIC-DOWNLOAD-SECRET" not in result.error
    assert [hop["url"] for hop in world.hops] == [first, final]
    assert later not in world.urls
    assert docs(engine, ref.id) == []
    with Session(engine) as session:
        coverage = session.get(SourceCoverage, ref.id)
        job = session.scalar(select(Job).where(Job.kind == "collect.web"))
        assert coverage.last_status == "blocked" and coverage.last_error == result.error
        assert job.state.value == "blocked" and job.attempts == 1
        assert "bot challenge (datadome)" in job.last_error
        assert "SYNTHETIC-DOWNLOAD-SECRET" not in job.last_error
    assert schedule_day(engine, today).blocked == [ref.slug]
    assert work(engine, settings=settings).results == []
    assert [hop["url"] for hop in world.hops] == [first, final]
