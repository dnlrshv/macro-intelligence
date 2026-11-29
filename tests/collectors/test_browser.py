"""BrowserClient against a fake Playwright: what it asks the browser to do, and what it returns."""

from __future__ import annotations

import base64
import gc
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
import pytest

from mi.collectors import browser as browser_mod
from mi.collectors.browser import (
    HEADED_WINDOW_ARGS,
    STEALTH_ARGS,
    BrowserClient,
    BrowserSettings,
    BrowserUnavailableError,
    JsonCapture,
)
from mi.collectors.challenge import BotChallengeError
from mi.collectors.http import HttpResponse, Validators
from mi.collectors.tls import TlsTrust, TlsTrustError

from .certs import Authority, make_ca
from .conftest import Site
from .fake_playwright import Download, FakeXhr, Sub, World

DATA = Path(__file__).parent / "data" / "challenges"
CLOUDFLARE = (DATA / "cloudflare.html").read_text()
HEALTHY = (DATA / "healthy_article_mentions_captcha.html").read_text()
URL = "https://news.example.com/markets"


def make(world: World, root: Path, **kw: Any) -> BrowserClient:
    docs = kw.pop("documents", None)
    transport = kw.pop("hop_transport", None) or world.hop_transport()
    settings = BrowserSettings(data_root=root, delay_seconds=0, **kw)
    return BrowserClient(
        settings,
        documents=docs,
        playwright_factory=world.factory,
        sleep=lambda _s: None,
        challenge_grace_seconds=0,
        hop_transport=transport,
    )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "root"


def test_a_page_is_rendered_into_a_200_html_response(root: Path) -> None:
    world = World()
    world.page(
        URL,
        "<html><title>Markets</title><body>rendered by JS</body></html>",
        final_url=URL + "?r=1",
    )
    with make(world, root) as client:
        r = client.get(URL)
    assert isinstance(r, HttpResponse) and r.status_code == 200 and not r.not_modified
    assert r.requested_url == URL and r.final_url == URL + "?r=1"
    assert r.content_type == "text/html" and "rendered by JS" in r.text
    assert world.navigations == [{"url": URL, "wait_until": "domcontentloaded", "timeout": 30000}]


def test_one_browser_serves_every_page_of_the_visit_and_close_releases_it(root: Path) -> None:
    world = World()
    world.page(URL)
    world.page(URL + "/2")
    client = make(world, root)
    client.get(URL)
    client.get(URL + "/2")
    assert len(world.launch_attempts) == 1 and len(world.browsers[0].contexts) == 1
    pages = world.browsers[0].contexts[0].pages
    assert len(pages) == 2 and all(p.closed for p in pages)
    client.close()
    client.close()  # idempotent
    assert world.browsers[0].closed and world.browsers[0].contexts[0].closed
    assert world.stopped == 1


def test_nothing_is_launched_until_the_first_fetch(root: Path) -> None:
    world = World()
    make(world, root).close()
    assert world.started == 0 and world.launch_attempts == []


def test_public_render_is_headless_with_the_stealth_args(root: Path) -> None:
    world = World()
    world.page(URL)
    make(world, root).get(URL)
    launch = world.launch_attempts[0]
    assert launch["headless"] is True
    assert launch["args"] == list(STEALTH_ARGS)


def test_authenticated_render_is_headed_and_off_screen(root: Path) -> None:
    world = World()
    world.page(URL)
    make(world, root, headed=True).get(URL)
    launch = world.launch_attempts[0]
    assert launch["headless"] is False
    assert all(a in launch["args"] for a in HEADED_WINDOW_ARGS)


def test_http2_can_be_disabled_per_source(root: Path) -> None:
    world = World()
    world.page(URL)
    make(world, root, disable_http2=True).get(URL)
    assert "--disable-http2" in world.launch_attempts[0]["args"]
    world2 = World()
    world2.page(URL)
    make(world2, root).get(URL)
    assert "--disable-http2" not in world2.launch_attempts[0]["args"]


STATE = {
    "cookies": [{"name": "FTSession_s", "value": "SYNTHETIC", "domain": ".ft.com", "path": "/"}],
    "origins": [],
}


def test_context_gets_storage_state_and_user_agent_but_never_context_wide_headers(
    root: Path,
) -> None:
    world = World()
    world.page(URL)
    make(
        world,
        root,
        storage_state=STATE,
        user_agent="Mozilla/5.0 test",
        headers={"Accept-Language": "ru"},
        source_url=URL,
    ).get(URL)
    context = world.browsers[0].contexts[0]
    # extra_http_headers would follow every redirect and subresource to any host; the session
    # is handed over as data, so Playwright never re-reads (or follows) a path
    assert context.kwargs == {"storage_state": STATE, "user_agent": "Mozilla/5.0 test"}
    assert context.route_handler is None  # never a Playwright route (see below)
    [session] = context.sessions
    assert session.patterns == [{"urlPattern": "*", "requestStage": "Request"}]
    [navigation] = world.paused
    assert navigation["decision"] == "continue" and navigation["sent"]["Accept-Language"] == "ru"
    assert world.hops == []  # Chromium sent it itself: its TLS, cookies and CORS


def test_settings_never_show_session_cookies_or_header_values(root: Path) -> None:
    settings = BrowserSettings(data_root=root, storage_state=STATE, headers=AUTH)
    assert "SYNTHETIC" not in repr(settings)


def test_anonymous_context_has_no_storage_state(root: Path) -> None:
    world = World()
    world.page(URL)
    make(world, root).get(URL)
    context = world.browsers[0].contexts[0]
    assert context.kwargs == {}
    assert context.sessions == []  # nothing to scope: no interception at all
    assert world.paused == [] and world.native_requests == [URL]


def test_the_client_never_installs_a_playwright_route(root: Path) -> None:
    """With any route installed, the installed driver answers every CORS preflight with a
    blanket grant (crNetworkManager ``isInterceptedOptionsPreflight``) and adds
    ``Access-Control-Allow-Origin`` + credentials to fulfilled cross-origin responses
    (``Route._maybeAddCorsHeaders``); the fake's ``route`` raises, so any use fails here."""
    world = World()
    world.downloads[URL] = Download(b"<html>ok</html>", headers={"content-type": "text/html"})
    make(world, root, tls_trust=pinned(root), headers=AUTH, source_url=URL).get(URL)
    context = world.browsers[0].contexts[0]
    assert context.route_handler is None and len(context.sessions) == 1


# -- TLS pins ---------------------------------------------------------------------------------------


def pinned(root: Path, domains: tuple[str, ...] = ("news.example.com",)) -> TlsTrust:
    ca = make_ca()
    (root / "tls_ca").mkdir(parents=True, exist_ok=True)
    (root / "tls_ca" / "test_root.pem").write_text(ca.pem)
    return TlsTrust(
        ca_bundle="test_root", domains=domains,
        fingerprints_sha256=(ca.fingerprint,), provenance="test",
    )  # fmt: skip


def test_chromium_never_gets_a_process_wide_certificate_bypass(root: Path) -> None:
    world = World()
    world.downloads[URL] = Download(b"<html>ok</html>", headers={"content-type": "text/html"})
    make(world, root, tls_trust=pinned(root)).get(URL)
    args = world.launch_attempts[0]["args"]
    assert not any(a.startswith("--ignore-certificate-errors") for a in args)
    assert args == list(STEALTH_ARGS)


def test_only_https_requests_to_pinned_domains_leave_chromium(root: Path) -> None:
    world = World()
    world.downloads[URL] = Download(b"<html>pinned</html>", headers={"content-type": "text/html"})
    world.downloads["https://news.example.com/logo.png"] = Download(b"png")
    world.page(
        URL,
        subresources=[
            ("https://news.example.com/logo.png", "image"),
            ("https://cdn.elsewhere.net/app.js", "script"),
            ("https://evil.example.org/beacon", "xhr"),
            ("http://news.example.com/plain.png", "image"),  # no TLS, nothing to trust
        ],
    )
    r = make(world, root, tls_trust=pinned(root)).get(URL)
    assert "pinned" in r.text
    assert [h["url"] for h in world.hops] == [URL, "https://news.example.com/logo.png"]
    # everything else is fetched by Chromium itself, which has default trust only
    assert world.native_requests == [
        "https://cdn.elsewhere.net/app.js",
        "https://evil.example.org/beacon",
        "http://news.example.com/plain.png",
    ]


def test_a_redirect_off_the_pinned_domains_is_followed_by_chromium_not_with_the_pin(
    root: Path,
) -> None:
    world = World()
    off = "https://evil.example.org/landing"
    world.downloads[URL] = Download(status=302, headers={"location": off})
    world.page(off, "<html><body>landing</body></html>")
    r = make(world, root, tls_trust=pinned(root)).get(URL)
    assert [h["url"] for h in world.hops] == [URL]  # the pinned trust never saw evil.example.org
    first, second = world.paused
    assert first["decision"] == "fulfill" and first["status"] == 302  # the redirect itself
    assert second["url"] == off and second["redirected"] and second["decision"] == "continue"
    assert world.native_requests == [off]
    assert r.final_url == off and "landing" in r.text


def test_a_pinned_redirect_commits_the_document_at_its_real_url_and_origin(root: Path) -> None:
    """Each hop is answered on its own and Chromium follows the redirect: the destination's
    HTML is never shown under the source URL (whose origin its scripts would get)."""
    source, destination = "https://news.example.com/start", "https://cdn.example.net/report/"
    world = World()
    world.downloads[source] = Download(status=302, headers={"location": destination})
    world.downloads[destination] = Download(
        b"<html>destination document</html>", headers={"content-type": "text/html"}
    )
    trust = pinned(root, ("news.example.com", "cdn.example.net"))
    r = make(world, root, tls_trust=trust).get(source)
    page = world.browsers[0].contexts[0].pages[0]
    assert page.url == destination and r.final_url == destination
    assert page.frame_tree()["frameTree"]["frame"]["securityOrigin"] == "https://cdn.example.net"
    first, second = world.paused
    assert (first["url"], first["decision"], first["status"]) == (source, "fulfill", 302)
    assert (second["url"], second["decision"], second["status"]) == (destination, "fulfill", 200)
    assert second["redirected"] is not None and "destination document" in r.text
    assert [h["url"] for h in world.hops] == [source, destination]


def test_a_redirect_between_pinned_hosts_keeps_the_real_document_base(root: Path) -> None:
    world = World()
    target = "https://news.example.com/markets/"
    world.downloads[URL] = Download(status=301, headers={"location": "/markets/"})
    world.downloads[target] = Download(b"<html>moved</html>", headers={"content-type": "text/html"})
    r = make(world, root, tls_trust=pinned(root)).get(URL)
    assert [h["url"] for h in world.hops] == [URL, target] and world.native_requests == []
    assert r.final_url == target and "moved" in r.text
    # relative resources of the moved page resolve against where it really is
    page = world.browsers[0].contexts[0].pages[0]
    assert urljoin(page.url, "app.js") == "https://news.example.com/markets/app.js"


def test_a_failed_pinned_hop_fails_the_request(root: Path) -> None:
    world = World(hop_error="handshake failed")
    client = make(world, root, tls_trust=pinned(root))
    with pytest.raises(httpx.TransportError, match="ERR_FAILED"):
        client.get(URL)
    assert world.paused[0]["decision"] == "fail"


def test_real_tls_scoped_hops_trust_the_pin_for_its_domains_only(
    root: Path, tls_site: Site, ca: Authority
) -> None:
    """Against a real HTTPS server whose leaf (valid for localhost and 127.0.0.1) chains to the
    pinned CA: covered pages and authenticated downloads verify, the same chain on a host outside
    ``domains`` does not."""
    (root / "tls_ca").mkdir(parents=True)
    (root / "tls_ca" / "test_root.pem").write_text(ca.pem)
    trust = TlsTrust(
        ca_bundle="test_root", domains=("localhost",),
        fingerprints_sha256=(ca.fingerprint,), provenance="test",
    )  # fmt: skip
    tls_site.add("/page", "<html><title>secure page</title><body>hello</body></html>")
    tls_site.add("/files/a.pdf", b"%PDF-1.4 pinned", content_type="application/pdf")
    world = World()
    client = BrowserClient(
        BrowserSettings(data_root=root, delay_seconds=0, tls_trust=trust),
        playwright_factory=world.factory,
        sleep=lambda _s: None,
        challenge_grace_seconds=0,
    )
    with client:
        assert "secure page" in client.get(tls_site.url("/page")).text
        assert client.get(tls_site.url("/files/a.pdf")).content == b"%PDF-1.4 pinned"
        by_ip = tls_site.url("/files/a.pdf").replace("localhost", "127.0.0.1")
        with pytest.raises(httpx.TransportError, match="CERTIFICATE_VERIFY_FAILED"):
            client.get(by_ip)
    assert world.native_requests == []  # Chromium itself never talked to the pinned host
    unpinned = BrowserClient(
        BrowserSettings(data_root=root, delay_seconds=0),
        playwright_factory=world.factory,
        sleep=lambda _s: None,
    )
    with unpinned, pytest.raises(httpx.TransportError, match="CERTIFICATE_VERIFY_FAILED"):
        unpinned.get(tls_site.url("/files/a.pdf"))


def test_tampered_bundle_fails_before_any_browser_is_launched(root: Path) -> None:
    ca = make_ca()
    (root / "tls_ca").mkdir(parents=True)
    (root / "tls_ca" / "test_root.pem").write_text(make_ca("evil").pem)
    trust = TlsTrust(
        ca_bundle="test_root", domains=("news.example.com",),
        fingerprints_sha256=(ca.fingerprint,), provenance="test",
    )  # fmt: skip
    world = World()
    with pytest.raises(TlsTrustError):
        make(world, root, tls_trust=trust)
    assert world.started == 0


def test_no_pin_adds_no_trust_flag(root: Path) -> None:
    world = World()
    world.page(URL)
    make(world, root).get(URL)
    assert not any("certificate" in a for a in world.launch_attempts[0]["args"])


# -- writes stay under the data root -----------------------------------------------------------------


def test_browser_scratch_space_and_downloads_are_pinned_under_the_data_root(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TMPDIR", "/var/folders/internal-disk")
    monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
    monkeypatch.delenv("MAC_CHROMIUM_TMPDIR", raising=False)
    world = World()
    world.page(URL)
    with make(world, root) as client:
        client.get(URL)
    scratch = root / "browser-tmp"
    # the driver's TMPDIR is this client's private run directory below the scratch root, a
    # playwright-artifacts-* directory by name (removed again once the browser is gone: see
    # test_browser_profile_cleanup; after a hard kill, by the start sweep's allowlist)
    driver_tmp = Path(world.env_at_start["TMPDIR"])
    assert driver_tmp.parent == scratch and driver_tmp.name.startswith("playwright-artifacts-")
    # and Chromium's own temporary directory on macOS (its singleton socket goes there, not to
    # the internal disk's /var/folders/.../T/): the same run directory
    assert world.env_at_start["MAC_CHROMIUM_TMPDIR"] == str(driver_tmp)
    assert not driver_tmp.exists()
    assert world.env_at_start["PLAYWRIGHT_BROWSERS_PATH"] == str(root / "playwright-browsers")
    assert world.launch_attempts[0]["downloads_path"] == str(scratch / "downloads")
    assert scratch.is_dir()
    # the process environment is back to what it was
    assert os.environ["TMPDIR"] == "/var/folders/internal-disk"
    assert "PLAYWRIGHT_BROWSERS_PATH" not in os.environ
    assert "MAC_CHROMIUM_TMPDIR" not in os.environ


@pytest.mark.parametrize(
    "link",
    [
        ("browser-tmp",),
        ("browser-tmp", "downloads"),
        ("browser-tmp", "slots"),
        ("playwright-browsers",),
    ],
)
def test_a_symlinked_scratch_directory_is_refused_before_anything_is_launched(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link: tuple[str, ...]
) -> None:
    monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
    outside = tmp_path / "outside"
    outside.mkdir()
    parent = root.joinpath(*link[:-1])
    parent.mkdir(parents=True, exist_ok=True)
    (parent / link[-1]).symlink_to(outside, target_is_directory=True)
    world = World()
    world.page(URL)
    with pytest.raises(BrowserUnavailableError, match="symlink"):
        make(world, root).get(URL)
    assert world.started == 0 and list(outside.iterdir()) == []


def test_an_explicit_browsers_path_is_respected(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "/opt/pw")
    world = World()
    world.page(URL)
    make(world, root).get(URL)
    assert world.env_at_start["PLAYWRIGHT_BROWSERS_PATH"] == "/opt/pw"
    assert os.environ["PLAYWRIGHT_BROWSERS_PATH"] == "/opt/pw"


def test_environment_is_restored_even_when_playwright_fails_to_start(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TMPDIR", "/before")
    world = World(start_error="driver crashed")
    with pytest.raises(BrowserUnavailableError, match="driver crashed"):
        make(world, root).get(URL)
    assert os.environ["TMPDIR"] == "/before"


# -- XHR capture -----------------------------------------------------------------------------------


def xhr_world() -> World:
    world = World()
    world.page(
        URL,
        "<html><body>empty shell</body></html>",
        xhr=[
            ("application/json", '{"reports": ["https://news.example.com/r/a.pdf"]}'),
            ("image/png", "not json"),
            ("application/vnd.api+json; charset=utf-8", '{"next": "https://news.example.com/r/b.pdf"}'),
        ],
    )  # fmt: skip
    return world


def test_xhr_json_bodies_are_captured_for_the_catalog_when_enabled(root: Path) -> None:
    world = xhr_world()
    with make(world, root, capture_xhr=True) as client:
        r = client.get(URL, discover=True)
    assert r.extra_link_bodies == (
        '{"reports": ["https://news.example.com/r/a.pdf"]}',
        '{"next": "https://news.example.com/r/b.pdf"}',
    )
    assert world.settles == [3000]  # SPA feeds load after DOMContentLoaded


def test_xhr_is_not_captured_unless_the_source_enables_it(root: Path) -> None:
    world = xhr_world()
    with make(world, root, capture_xhr=False) as client:
        r = client.get(URL, discover=True)
    assert r.extra_link_bodies == () and world.settles == [1000]


def test_xhr_is_not_captured_on_non_catalog_pages(root: Path) -> None:
    world = xhr_world()
    with make(world, root, capture_xhr=True) as client:
        assert client.get(URL).extra_link_bodies == ()


def test_json_capture_respects_its_byte_budget_and_skips_unreadable_bodies() -> None:
    cap = JsonCapture(budget=10)
    cap.on_response(FakeXhr("application/json", "x" * 20))
    cap.on_response(FakeXhr("application/json", "second"))  # over budget now

    class Broken:
        def __init__(self) -> None:
            self.headers = {"content-type": "application/json"}

        def text(self) -> str:
            raise RuntimeError("body evicted")

    fresh = JsonCapture()
    fresh.on_response(Broken())
    assert cap.bodies == ["x" * 20] and fresh.bodies == []


def test_settle_delay_can_be_overridden(root: Path) -> None:
    world = World()
    world.page(URL)
    make(world, root, settle_ms=0).get(URL)
    assert world.settles == []


# -- bot challenges ---------------------------------------------------------------------------------


def test_a_challenge_shell_is_never_returned_as_content(root: Path) -> None:
    world = World()
    world.page(URL, CLOUDFLARE, status=403)
    client = make(world, root)
    with pytest.raises(BotChallengeError) as err:
        client.get(URL)
    assert err.value.vendor == "cloudflare" and err.value.status_code == 403
    assert world.browsers[0].contexts[0].pages[0].closed


def test_a_challenge_that_clears_within_the_grace_period_yields_the_real_page(root: Path) -> None:
    world = World()
    world.page(URL, [CLOUDFLARE, CLOUDFLARE, HEALTHY], status=200)
    now = [0.0]
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    client = BrowserClient(
        BrowserSettings(data_root=root, delay_seconds=0),
        playwright_factory=world.factory,
        sleep=sleep,
        monotonic=lambda: now[0],
        challenge_grace_seconds=10,
    )
    r = client.get(URL)
    assert "monetary policy" in r.text and "Just a moment" not in r.text
    assert sleeps  # it waited


def test_a_challenge_that_never_clears_raises_after_the_grace_period(root: Path) -> None:
    world = World()
    world.page(URL, CLOUDFLARE, status=200)
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    client = BrowserClient(
        BrowserSettings(data_root=root, delay_seconds=0),
        playwright_factory=world.factory,
        sleep=sleep,
        monotonic=lambda: now[0],
        challenge_grace_seconds=6,
    )
    with pytest.raises(BotChallengeError):
        client.get(URL)
    assert 6 <= now[0] <= 8


def graced(world: World, root: Path, grace: float = 10) -> BrowserClient:
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    return BrowserClient(
        BrowserSettings(data_root=root, delay_seconds=0),
        playwright_factory=world.factory,
        sleep=sleep,
        monotonic=lambda: now[0],
        challenge_grace_seconds=grace,
    )


def test_an_unchanged_header_only_challenge_never_counts_as_cleared(root: Path) -> None:
    world = World()
    world.page(
        URL, "<html><body>Checking your connection</body></html>",
        status=200, headers={"cf-mitigated": "challenge"},
    )  # fmt: skip
    with pytest.raises(BotChallengeError) as err:
        graced(world, root).get(URL)
    assert err.value.vendor == "cloudflare"


def test_a_challenge_that_clears_in_place_drops_its_refusal_status(root: Path) -> None:
    world = World()
    world.page(URL, [CLOUDFLARE, CLOUDFLARE, HEALTHY], status=403)
    r = graced(world, root).get(URL)
    assert r.status_code == 200 and "monetary policy" in r.text


def test_a_challenge_reload_is_judged_by_the_new_documents_status_and_headers(root: Path) -> None:
    world = World()
    world.page(
        URL, [CLOUDFLARE, HEALTHY], status=403, headers={"cf-mitigated": "challenge"},
        reloads={1: (200, {})},
    )  # fmt: skip
    assert "monetary policy" in graced(world, root).get(URL).text
    gone = World()
    gone.page(
        URL, [CLOUDFLARE, "<html><body>not found</body></html>"], status=403,
        reloads={1: (404, {})},
    )  # fmt: skip
    with pytest.raises(httpx.HTTPStatusError) as err:
        graced(gone, root).get(URL)
    assert err.value.response.status_code == 404


def test_a_reload_that_still_flags_a_challenge_header_is_not_cleared(root: Path) -> None:
    world = World()
    world.page(
        URL, [CLOUDFLARE, HEALTHY], status=403,
        reloads={1: (200, {"cf-mitigated": "challenge"})},
    )  # fmt: skip
    with pytest.raises(BotChallengeError):
        graced(world, root, grace=4).get(URL)


@pytest.mark.parametrize(
    "fixture", ["datadome", "perimeterx", "akamai", "incapsula", "servicepipe"]
)
def test_other_vendors_challenges_are_raised_too(root: Path, fixture: str) -> None:
    world = World()
    world.page(URL, (DATA / f"{fixture}.html").read_text(), status=403)
    client = BrowserClient(
        BrowserSettings(data_root=root, delay_seconds=0),
        playwright_factory=world.factory,
        sleep=lambda _s: None,
        challenge_grace_seconds=0,
    )
    with pytest.raises(BotChallengeError):
        client.get(URL)


def test_healthy_pages_mentioning_captchas_render_normally(root: Path) -> None:
    world = World()
    world.page(URL, HEALTHY)
    assert "verify you are human" in make(world, root).get(URL).text


# -- failures ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("status", [404, 500])
def test_error_statuses_raise_http_status_error(root: Path, status: int) -> None:
    world = World()
    world.page(URL, "<html><body>nope</body></html>", status=status)
    with pytest.raises(httpx.HTTPStatusError) as err:
        make(world, root).get(URL)
    assert err.value.response.status_code == status


def test_a_navigation_failure_is_a_per_page_transport_error(root: Path) -> None:
    world = World()
    client = make(world, root)
    with pytest.raises(httpx.TransportError, match="ERR_NAME_NOT_RESOLVED"):
        client.get("https://gone.example.com/")
    world.page(URL)
    assert client.get(URL).status_code == 200  # the browser survives a bad page


def test_launch_failure_is_browser_unavailable_after_retries(root: Path) -> None:
    world = World(launch_failures=99)
    slept: list[float] = []
    client = BrowserClient(
        BrowserSettings(data_root=root, delay_seconds=0),
        playwright_factory=world.factory,
        sleep=slept.append,
    )
    with pytest.raises(BrowserUnavailableError, match="launch failed"):
        client.get(URL)
    assert len(world.launch_attempts) == 3 and slept == [2.0, 4.0]
    assert world.stopped == 1  # the driver is shut down again


def test_a_flaky_launch_is_retried(root: Path) -> None:
    world = World(launch_failures=2)
    world.page(URL)
    assert make(world, root).get(URL).status_code == 200
    assert len(world.launch_attempts) == 3


def test_missing_playwright_package_is_browser_unavailable(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    client = BrowserClient(BrowserSettings(data_root=root, delay_seconds=0))
    with pytest.raises(BrowserUnavailableError, match="not installed"):
        client.get(URL)


# -- documents ---------------------------------------------------------------------------------------


class RecordingDocs:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Validators | None]] = []
        self.closed = False

    def get(self, url: str, validators: Validators | None = None, *, discover: bool = False):
        self.calls.append((url, validators))
        return HttpResponse(url, url, 200, {"content-type": "application/pdf"}, content=b"%PDF")

    def close(self) -> None:
        self.closed = True


def test_public_browser_downloads_documents_over_the_document_client(root: Path) -> None:
    world = World()
    docs = RecordingDocs()
    client = make(world, root, documents=docs)
    v = Validators('"e"', None)
    r = client.get("https://news.example.com/r/a.pdf", v)
    assert r.content == b"%PDF" and docs.calls == [("https://news.example.com/r/a.pdf", v)]
    assert world.started == 0  # no browser for a PDF
    client.close()
    assert docs.closed


FT_PDF = "https://www.ft.com/r/a.pdf"
SESSION_COOKIE = {
    "name": "FTSession_s",
    "value": "SYNTHETIC-SESSION",
    "domain": ".ft.com",
    "path": "/",
}


def test_authenticated_documents_are_downloaded_with_the_session_cookies(root: Path) -> None:
    world = World(cookies=[SESSION_COOKIE])
    world.downloads[FT_PDF] = Download(body=b"%PDF-1.4 paid")
    client = make(world, root, storage_state=STATE)
    r = client.get(FT_PDF)
    assert r.content == b"%PDF-1.4 paid" and r.content_type == "application/pdf"
    [hop] = world.hops
    assert hop["headers"]["cookie"] == "FTSession_s=SYNTHETIC-SESSION"
    assert hop["headers"]["user-agent"] == world.user_agent  # the browser's own UA
    assert world.browsers[0].contexts[0].kwargs["storage_state"] == STATE


def test_authenticated_document_errors_and_not_modified(root: Path) -> None:
    world = World()
    world.downloads["https://www.ft.com/r/gone.pdf"] = Download(status=404)
    world.downloads["https://www.ft.com/r/same.pdf"] = Download(status=304)
    client = make(world, root)
    with pytest.raises(httpx.HTTPStatusError):
        client.get("https://www.ft.com/r/gone.pdf")
    assert client.get("https://www.ft.com/r/same.pdf", Validators('"e"', None)).not_modified
    assert world.hops[-1]["headers"]["if-none-match"] == '"e"'
    with pytest.raises(httpx.TransportError):
        client.get("https://www.ft.com/r/unreachable.pdf")


def test_download_redirects_get_each_hops_own_cookies_and_scoped_headers(root: Path) -> None:
    cdn_pdf = "https://cdn.example.net/files/a.pdf"
    world = World(
        cookies=[
            SESSION_COOKIE,
            {"name": "cdn", "value": "c1", "domain": "cdn.example.net", "path": "/"},
        ]
    )
    world.downloads[FT_PDF] = Download(
        status=302, headers={"location": cdn_pdf, "set-cookie": "hop=1; Path=/"}
    )
    world.downloads[cdn_pdf] = Download(body=b"%PDF cdn")
    client = make(
        world,
        root,
        headers={"Authorization": "Bearer SYNTHETIC-TOKEN"},
        source_url="https://www.ft.com/",
    )
    r = client.get(FT_PDF)
    assert r.content == b"%PDF cdn" and r.final_url == cdn_pdf
    first, second = world.hops
    assert first["headers"]["authorization"] == "Bearer SYNTHETIC-TOKEN"
    assert "SYNTHETIC-SESSION" in first["headers"]["cookie"]
    assert "authorization" not in second["headers"]
    assert second["headers"]["cookie"] == "cdn=c1"  # no ft.com cookie for another host
    assert any(c["name"] == "hop" for c in world.cookies)  # a hop's Set-Cookie reaches the context


CDN_PDF = "https://cdn.example.net/a.pdf"


def test_a_download_hop_gets_its_own_hosts_cookie_even_if_another_hop_set_the_same_name(
    root: Path,
) -> None:
    world = World(cookies=[{"name": "sid", "value": "SYNTHETIC-CDN", "domain": "cdn.example.net", "path": "/"}])  # fmt: skip
    world.downloads[FT_PDF] = Download(
        status=302, headers={"location": CDN_PDF, "set-cookie": "sid=SYNTHETIC-SOURCE; Path=/"}
    )
    world.downloads[CDN_PDF] = Download(b"%PDF")
    assert make(world, root).get(FT_PDF).content == b"%PDF"
    assert world.hops[1]["headers"]["cookie"] == "sid=SYNTHETIC-CDN"
    stored = {(c["name"], c["domain"], c["path"], c["value"]) for c in world.cookies}
    assert stored == {
        ("sid", "cdn.example.net", "/", "SYNTHETIC-CDN"),
        ("sid", "www.ft.com", "/", "SYNTHETIC-SOURCE"),  # host-only, as the server set it
    }


def test_same_name_cookies_of_two_hosts_on_one_chain_never_conflict(root: Path) -> None:
    """A -> B -> A, both setting ``sid``: each hop gets its own host's cookie."""
    back = "https://www.ft.com/r/final.pdf"
    world = World()
    world.downloads[FT_PDF] = Download(
        status=302, headers=[("location", CDN_PDF), ("set-cookie", "sid=SYNTHETIC-A; Path=/")]
    )
    world.downloads[CDN_PDF] = Download(
        status=302, headers=[("location", back), ("set-cookie", "sid=SYNTHETIC-B; Path=/")]
    )
    world.downloads[back] = Download(b"%PDF back")
    assert make(world, root).get(FT_PDF).content == b"%PDF back"
    assert [h["headers"].get("cookie") for h in world.hops] == [
        None,
        None,
        "sid=SYNTHETIC-A",
    ]


def test_same_name_cookies_on_two_paths_are_both_sent_longest_path_first(root: Path) -> None:
    second, final = "https://www.ft.com/reports/next.pdf", "https://www.ft.com/reports/final.pdf"
    world = World(cookies=[{"name": "sid", "value": "SYNTHETIC-OLD", "domain": "www.ft.com", "path": "/"}])  # fmt: skip
    world.downloads[FT_PDF] = Download(
        status=302, headers={"location": second, "set-cookie": "sid=SYNTHETIC-ROOT; Path=/"}
    )
    world.downloads[second] = Download(
        status=302,
        headers={"location": final, "set-cookie": "sid=SYNTHETIC-REPORTS; Path=/reports"},
    )
    world.downloads[final] = Download(b"%PDF")
    assert make(world, root).get(FT_PDF).content == b"%PDF"
    first, middle, last = (h["headers"].get("cookie") for h in world.hops)
    assert first == "sid=SYNTHETIC-OLD" and middle == "sid=SYNTHETIC-ROOT"  # replaced, by identity
    assert last == "sid=SYNTHETIC-REPORTS; sid=SYNTHETIC-ROOT"


def test_a_cookie_a_hop_expires_is_neither_sent_on_nor_kept(root: Path) -> None:
    other = "https://www.ft.com/r/b.pdf"
    world = World(cookies=[dict(SESSION_COOKIE, domain="www.ft.com")])
    world.downloads[FT_PDF] = Download(
        status=302, headers={"location": other, "set-cookie": "FTSession_s=; Max-Age=0; Path=/"}
    )
    world.downloads[other] = Download(b"%PDF")
    make(world, root).get(FT_PDF)
    assert world.hops[0]["headers"]["cookie"] == "FTSession_s=SYNTHETIC-SESSION"
    assert "cookie" not in world.hops[1]["headers"] and world.cookies == []


def test_expired_and_out_of_scope_context_cookies_are_never_sent(root: Path) -> None:
    world = World(
        cookies=[
            {"name": "gone", "value": "x", "domain": "www.ft.com", "path": "/", "expires": 1000.0},
            {"name": "parent", "value": "x", "domain": "ft.com", "path": "/"},  # host-only
            {"name": "deep", "value": "x", "domain": "www.ft.com", "path": "/r/a"},  # not /r/a.pdf
            {"name": "safe", "value": "x", "domain": "www.ft.com", "path": "/", "secure": True},
            {"name": "ok", "value": "1", "domain": ".ft.com", "path": "/r"},
        ]
    )
    world.downloads[FT_PDF] = Download(b"%PDF")
    make(world, root).get(FT_PDF)
    assert world.hops[0]["headers"]["cookie"] == "ok=1; safe=x"


def test_strict_cookies_stop_once_a_download_chain_leaves_its_first_origin(root: Path) -> None:
    world = World(
        cookies=[
            {"name": "strict", "value": "S", "domain": "cdn.example.net", "path": "/", "sameSite": "Strict"},
            {"name": "lax", "value": "L", "domain": "cdn.example.net", "path": "/", "sameSite": "Lax"},
        ]
    )  # fmt: skip
    world.downloads[FT_PDF] = Download(status=302, headers={"location": CDN_PDF})
    world.downloads[CDN_PDF] = Download(b"%PDF")
    make(world, root).get(FT_PDF)
    assert world.hops[1]["headers"]["cookie"] == "lax=L"
    world.hops.clear()
    make(world, root).get(CDN_PDF)  # the CDN as the first hop: a navigation there sends both
    assert world.hops[0]["headers"]["cookie"] == "strict=S; lax=L"


@pytest.mark.parametrize("failure", ["add", "read"])
def test_cookie_synchronization_failures_fail_the_download(root: Path, failure: str) -> None:
    world = World()
    world.downloads[FT_PDF] = Download(
        b"%PDF", headers={"content-type": "application/pdf", "set-cookie": "sid=SYNTHETIC; Path=/"}
    )
    if failure == "add":
        world.add_cookies_error = "Target page, context or browser has been closed"
    else:
        world.cookie_read_error = "Target page, context or browser has been closed"
    with pytest.raises(httpx.TransportError, match=r"could not (store|read)") as err:
        make(world, root).get(FT_PDF)
    assert "SYNTHETIC" not in str(err.value)


def test_configured_headers_never_come_back_once_a_download_chain_left_the_source(
    root: Path,
) -> None:
    back = "https://www.ft.com/r/final.pdf"
    world = World()
    world.downloads[FT_PDF] = Download(status=302, headers={"location": CDN_PDF})
    world.downloads[CDN_PDF] = Download(status=302, headers={"location": back})
    world.downloads[back] = Download(b"%PDF")
    make(world, root, headers=AUTH, source_url="https://www.ft.com/").get(FT_PDF)
    assert [h["headers"].get("x-api-key") for h in world.hops] == [AUTH["X-Api-Key"], None, None]


class TrackedStream(httpx.SyncByteStream):
    def __init__(self, body: bytes) -> None:
        self.body, self.closed = body, False

    def __iter__(self):
        yield self.body

    def close(self) -> None:
        self.closed = True


def test_download_responses_are_released_once_the_body_is_copied(root: Path) -> None:
    streams: list[TrackedStream] = []

    def handle(request: httpx.Request) -> httpx.Response:
        streams.append(TrackedStream(b"%PDF big"))
        return httpx.Response(200, headers={"content-type": "application/pdf"}, stream=streams[-1])

    world = World()
    client = make(world, root, hop_transport=httpx.MockTransport(handle))
    for i in range(3):
        assert client.get(f"https://www.ft.com/r/{i}.pdf").content == b"%PDF big"
    assert len(streams) == 3 and all(s.closed for s in streams)  # nothing held until close()


# -- configured request headers ----------------------------------------------------------------------


AUTH = {"Authorization": "Bearer SYNTHETIC-TOKEN", "X-Api-Key": "SYNTHETIC-KEY"}


def test_configured_headers_reach_only_first_party_source_origin_documents_and_xhr(
    root: Path,
) -> None:
    world = World()
    world.page(
        URL,
        subresources=[
            Sub("https://news.example.com/api/list", "xhr"),
            Sub("https://news.example.com/logo.png", "image", cors=False),
            Sub("https://api.other.example/list", "fetch"),
            Sub("http://news.example.com/plain", "xhr"),  # another origin: no downgrade
        ],
    )
    make(world, root, headers=AUTH, source_url=URL).get(URL)
    sent = {p["url"]: p["sent"] for p in world.paused}
    for url in (URL, "https://news.example.com/api/list"):
        assert sent[url]["Authorization"] == AUTH["Authorization"]
        assert sent[url]["X-Api-Key"] == AUTH["X-Api-Key"]
    for url in (
        "https://news.example.com/logo.png",
        "https://api.other.example/list",
        "http://news.example.com/plain",
    ):
        assert sent[url] is None  # continued untouched
    assert world.hops == []  # all sent by Chromium itself, with its own cookies, TLS and CORS


def test_a_cross_origin_redirect_never_carries_the_configured_headers(root: Path) -> None:
    world = World()
    off = "https://attacker.example.net/collect"
    world.downloads[URL] = Download(status=302, headers={"location": off})
    world.page(off, "<html><body>elsewhere</body></html>")
    r = make(world, root, headers=AUTH, source_url=URL).get(URL)
    first, second = world.paused
    assert first["url"] == URL and first["sent"]["Authorization"] == AUTH["Authorization"]
    assert second["url"] == off and second["redirected"] and second["sent"] is None
    sent_off = next(n["headers"] for n in world.native_headers if n["url"] == off)
    assert not {"authorization", "x-api-key"} & {k.lower() for k in sent_off}
    page = world.browsers[0].contexts[0].pages[0]
    assert page.url == off and r.final_url == off
    assert "extra_http_headers" not in world.browsers[0].contexts[0].kwargs


def test_a_same_origin_redirect_keeps_the_headers_and_the_real_final_url(root: Path) -> None:
    world = World()
    target = URL + "/reports/"
    world.downloads[URL] = Download(status=301, headers={"location": target})
    world.page(target, "<html>moved</html>")
    r = make(world, root, headers=AUTH, source_url=URL).get(URL)
    assert [p["url"] for p in world.paused] == [URL, target]
    assert world.paused[1]["sent"]["Authorization"] == AUTH["Authorization"]
    page = world.browsers[0].contexts[0].pages[0]
    assert r.final_url == target and page.url == target
    assert urljoin(page.url, "app.js") == target + "app.js"


def test_configured_headers_never_come_back_once_a_redirect_left_the_source(root: Path) -> None:
    world = World()
    off, back = "https://attacker.example.net/bounce", URL + "/back"
    world.downloads[URL] = Download(status=302, headers={"location": off})
    world.downloads[off] = Download(status=302, headers={"location": back})
    world.page(back, "<html>back home</html>")
    make(world, root, headers=AUTH, source_url=URL).get(URL)
    assert [(p["url"], p["sent"] is not None) for p in world.paused] == [
        (URL, True),
        (off, False),
        (back, False),  # the attacker chose this URL: no credentials
    ]


def test_requests_from_another_origins_document_never_get_the_configured_headers(
    root: Path,
) -> None:
    """The source's page frames another site, which calls the source's API (CORS and no-cors)."""
    api = URL + "/api/private"
    world = World()
    world.page(
        URL,
        frames=[("ad", "https://ads.example.org/frame")],
        subresources=[
            Sub(api, "fetch", frame="ad"),
            Sub(api, "fetch", frame="ad", cors=False),  # mode: 'no-cors' has no Origin
            Sub(api, "xhr", frame="sandbox"),  # a frame the tree does not know: not trusted
        ],
    )
    make(world, root, headers=AUTH, source_url=URL).get(URL)
    from_frames = [p for p in world.paused if p["url"] == api]
    assert len(from_frames) == 3 and all(p["sent"] is None for p in from_frames)
    assert world.paused[0]["sent"] is not None  # the page itself still got them


# -- CORS stays Chromium's and the server's ---------------------------------------------------------


EVIL = "https://attacker.example.net/page"
PRIVATE = "https://news.example.com/private"
SID = {"name": "sid", "value": "SYNTHETIC-SESSION", "domain": "news.example.com", "path": "/",
       "sameSite": "None", "secure": True}  # fmt: skip


def evil_world(*subs: Sub, private_headers: dict[str, str] | None = None) -> World:
    world = World(cookies=[dict(SID)])
    world.page(EVIL, subresources=list(subs))
    world.downloads[PRIVATE] = Download(
        b'{"private": "SYNTHETIC-PRIVATE"}',
        headers={"content-type": "application/json", **(private_headers or {})},
    )
    return world


def test_an_external_page_gets_no_source_credentials_and_no_implicit_cors_grant(
    root: Path,
) -> None:
    """A page the source redirected to fetches the source's private, pinned endpoint."""
    world = evil_world(Sub(PRIVATE, "fetch"))
    client = make(world, root, tls_trust=pinned(root), headers=AUTH, source_url=URL)
    client.get(EVIL)
    [hop] = world.hops
    assert hop["url"] == PRIVATE and hop["headers"]["origin"] == "https://attacker.example.net"
    assert "cookie" not in hop["headers"]
    assert not {"authorization", "x-api-key"} & set(hop["headers"])
    [result] = world.subresource_results
    assert result["outcome"] == "fulfill" and result["readable"] is False
    assert "access-control-allow-origin" not in {k.lower() for k in result["response_headers"]}


def test_a_cors_grant_the_server_makes_is_passed_on_unchanged(root: Path) -> None:
    grant = {"access-control-allow-origin": "https://attacker.example.net"}
    world = evil_world(Sub(PRIVATE, "fetch"), private_headers=grant)
    make(world, root, tls_trust=pinned(root)).get(EVIL)
    [result] = world.subresource_results
    assert result["readable"] is True  # the server's own choice, for an uncredentialed request
    assert (
        result["response_headers"]["access-control-allow-origin"]
        == grant["access-control-allow-origin"]
    )
    assert "cookie" not in world.hops[0]["headers"]


def test_a_preflight_is_answered_by_the_server_not_by_the_client(root: Path) -> None:
    world = evil_world(Sub(PRIVATE, "fetch", method="PUT", headers={"X-Custom": "1"}))
    world.downloads[PRIVATE] = Download(status=204, headers={})  # no CORS grant at all
    make(world, root, tls_trust=pinned(root)).get(EVIL)
    [hop] = world.hops  # only the preflight: the PUT itself is never sent
    assert hop["method"] == "OPTIONS"
    assert hop["headers"]["access-control-request-method"] == "PUT"
    assert hop["headers"]["origin"] == "https://attacker.example.net"
    assert "cookie" not in hop["headers"]
    [result] = world.subresource_results
    assert result["preflight"] == "fulfill" and result["outcome"] == "blocked by preflight"


def test_a_preflight_off_the_pinned_domains_is_left_to_chromium(root: Path) -> None:
    world = World()
    world.page(EVIL, subresources=[Sub(URL + "/api", "fetch", method="DELETE")])
    make(world, root, headers=AUTH, source_url=URL).get(EVIL)
    preflight = next(p for p in world.paused if p["type"] == "Preflight")
    assert preflight["decision"] == "continue" and preflight["sent"] is None
    assert world.hops == []


def test_a_null_origin_request_is_never_first_party(root: Path) -> None:
    """A sandboxed frame (opaque origin) of the source's own page."""
    world = World(cookies=[dict(SID)])
    world.downloads[URL] = Download(b"<html>page</html>", headers={"content-type": "text/html"})
    world.downloads[PRIVATE] = Download(b"{}", headers={"content-type": "application/json"})
    world.page(URL, frames=[("sandbox", "about:srcdoc")], subresources=[Sub(PRIVATE, "fetch", frame="sandbox")])  # fmt: skip
    make(world, root, tls_trust=pinned(root), headers=AUTH, source_url=URL).get(URL)
    hop = next(h for h in world.hops if h["url"] == PRIVATE)
    assert hop["headers"]["origin"] == "null" and "cookie" not in hop["headers"]
    assert "x-api-key" not in hop["headers"]


# -- pinned hops: the headers and cookies Chromium would send ---------------------------------------


def test_each_pinned_hop_is_sent_with_chromiums_own_headers_for_that_hop(root: Path) -> None:
    """Chromium drops a script's ``Authorization`` at a cross-origin redirect; the next hop is
    built from what Chromium would send on it, never from the first hop's headers."""
    same, other = "https://news.example.com/api/next", "https://cdn.example.net/api/b"
    world = World()
    world.downloads[URL] = Download(b"<html>page</html>", headers={"content-type": "text/html"})
    world.downloads[URL + "/api/a"] = Download(status=302, headers={"location": same})
    world.downloads[same] = Download(status=302, headers={"location": other})
    world.downloads[other] = Download(b"{}", headers={"content-type": "application/json"})
    world.page(
        URL,
        subresources=[
            Sub(URL + "/api/a", "xhr", headers={"Authorization": "Bearer SYNTHETIC-NATIVE"})
        ],
    )
    make(world, root, tls_trust=pinned(root, ("news.example.com", "cdn.example.net"))).get(URL)
    auth = {h["url"]: h["headers"].get("authorization") for h in world.hops}
    assert auth[URL + "/api/a"] == "Bearer SYNTHETIC-NATIVE"
    assert auth[same] == "Bearer SYNTHETIC-NATIVE"  # same origin: Chromium keeps it
    assert auth[other] is None


PINNED_COOKIES = [
    {"name": "strict", "value": "S", "domain": "news.example.com", "path": "/", "sameSite": "Strict"},
    {"name": "lax", "value": "L", "domain": "news.example.com", "path": "/", "sameSite": "Lax"},
    {"name": "none", "value": "N", "domain": ".example.com", "path": "/", "sameSite": "None", "secure": True},
    {"name": "parent", "value": "P", "domain": "example.com", "path": "/"},  # host-only elsewhere
    {"name": "gone", "value": "G", "domain": "news.example.com", "path": "/", "expires": 1000.0},
    {"name": "deep", "value": "D", "domain": "news.example.com", "path": "/api"},
]  # fmt: skip


def test_pinned_hops_preserve_native_cookie_policy_for_frames(root: Path) -> None:
    api, beacon = "https://news.example.com/api/list", "https://news.example.com/pixel.png"
    world = World(cookies=[dict(c) for c in PINNED_COOKIES])
    world.downloads[URL] = Download(b"<html>page</html>", headers={"content-type": "text/html"})
    world.downloads[api] = Download(b"{}", headers={"content-type": "application/json"})
    world.downloads[beacon] = Download(b"png", headers={"content-type": "image/png"})
    world.page(
        URL,
        frames=[("ad", "https://ads.example.org/frame")],
        subresources=[
            Sub(api, "xhr"),
            Sub(api, "xhr", frame="ad"),
            Sub(beacon, "image", frame="ad", cors=False),
        ],
    )
    make(world, root, tls_trust=pinned(root)).get(URL)
    cookies = [(h["url"], h["headers"].get("cookie")) for h in world.hops]
    assert cookies == [
        (URL, "strict=S; lax=L; none=N"),  # the page's own navigation
        (api, "deep=D; strict=S; lax=L; none=N"),  # the page's own request
        (api, None),  # from another origin's frame (CORS)
        (beacon, "none=N"),  # image credentials include: native cross-site SameSite=None
    ]


def test_a_cross_origin_top_level_navigation_to_a_pinned_host_gets_lax_and_none_only(
    root: Path,
) -> None:
    world = World(cookies=[dict(c) for c in PINNED_COOKIES])
    world.downloads[EVIL] = Download(status=302, headers={"location": URL})
    world.downloads[URL] = Download(b"<html>page</html>", headers={"content-type": "text/html"})
    make(world, root, tls_trust=pinned(root)).get(EVIL)
    [hop] = world.hops
    assert hop["url"] == URL and hop["headers"]["cookie"] == "lax=L; none=N"
    assert world.browsers[0].contexts[0].pages[0].url == URL


def test_set_cookie_of_a_fulfilled_hop_is_left_to_chromium(root: Path) -> None:
    world = World()
    world.downloads[URL] = Download(
        b"<html>page</html>",
        headers=[("content-type", "text/html"), ("set-cookie", "a=1; Path=/"), ("set-cookie", "b=2; Path=/")],
    )  # fmt: skip
    make(world, root, tls_trust=pinned(root)).get(URL)
    assert {c["name"] for c in world.cookies} == {"a", "b"}  # both kept apart, stored by Chromium
    assert world.added_cookies == []  # the client did not add them itself


def test_a_pinned_request_body_is_forwarded(root: Path) -> None:
    world = World()
    world.downloads[URL] = Download(b"<html>page</html>", headers={"content-type": "text/html"})
    client = make(world, root, tls_trust=pinned(root))
    context = client._start()
    page = context.new_page()
    session = context.new_cdp_session(page)
    browser_mod._Interceptor(client, session)
    body = b"q=SYNTHETIC&n=1"
    event = {
        "requestId": "r1", "frameId": "main-frame", "resourceType": "XHR", "networkId": "n1",
        "request": {"url": URL, "method": "POST", "headers": {"Content-Type": "text/plain"},
                    "hasPostData": True,
                    "postDataEntries": [{"bytes": base64.b64encode(body).decode()}]},
    }  # fmt: skip
    decision = session.pause(event)
    assert world.hops[-1]["method"] == "POST" and world.hops[-1]["body"] == body
    assert decision.kind == "fulfill" and decision.status == 200
    client.close()


def test_the_real_browser_helper_keeps_its_client_open_until_the_test_closes_it(
    root: Path,
) -> None:
    """``test_browser_network``'s helper must hand over a live client (the old generator was
    finalized right after ``next()``, closing the client before the test used it). Checked
    offline: building the client launches nothing."""
    from .test_browser_network import real_client

    client = real_client(root)
    gc.collect()
    try:
        assert not client._hop_client.is_closed
    finally:
        client.close()
    assert client._hop_client.is_closed


# -- credentials never reach error text -------------------------------------------------------------


def test_navigation_errors_drop_the_call_log_and_url_credentials(root: Path) -> None:
    world = World()
    secret_url = "https://reader:SYNTHETIC-PASSWORD@news.example.com/markets?token=SYNTHETIC-QS"
    world.page(
        secret_url,
        error=(
            "net::ERR_ABORTED at " + secret_url + "\nCall log:\n  - navigating to "
            + secret_url + "\n    - cookie: FTSession_s=SYNTHETIC-SESSION"
        ),
    )  # fmt: skip
    with pytest.raises(httpx.TransportError) as err:
        make(world, root).get(secret_url)
    text = str(err.value)
    assert "ERR_ABORTED" in text and "news.example.com/markets" in text
    for secret in ("SYNTHETIC-PASSWORD", "SYNTHETIC-QS", "SYNTHETIC-SESSION", "reader:"):
        assert secret not in text
    assert err.value.__cause__ is None and err.value.__suppress_context__


def test_download_errors_never_echo_cookies_or_configured_headers(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    world = World(
        cookies=[SESSION_COOKIE],
        hop_error=(
            "send failed; header Authorization: Bearer SYNTHETIC-TOKEN sent with "
            "SYNTHETIC-KEY\nCall log:\n  - cookie: FTSession_s=SYNTHETIC-SESSION"
        ),
    )
    client = make(world, root, headers=AUTH, source_url="https://www.ft.com/")
    with pytest.raises(httpx.TransportError) as err:
        client.get(FT_PDF)
    text = str(err.value) + caplog.text
    assert "send failed" in text
    for secret in ("SYNTHETIC-TOKEN", "SYNTHETIC-KEY", "SYNTHETIC-SESSION"):
        assert secret not in text
    assert err.value.__cause__ is None


def test_status_and_challenge_errors_never_carry_url_credentials(root: Path) -> None:
    world = World()
    gone = "https://u:SYNTHETIC-PASSWORD@news.example.com/gone"
    walled = "https://u:SYNTHETIC-PASSWORD@news.example.com/walled"
    world.page(gone, status=404)
    world.page(walled, CLOUDFLARE, status=403)
    client = make(world, root)
    with pytest.raises(httpx.HTTPStatusError) as status_err:
        client.get(gone)
    with pytest.raises(BotChallengeError) as challenge_err:
        client.get(walled)
    for err in (status_err, challenge_err):
        assert "SYNTHETIC-PASSWORD" not in str(err.value)


def test_requests_to_one_host_are_spaced_by_the_delay(root: Path) -> None:
    world = World()
    world.page(URL)
    world.page(URL + "/2")
    slept: list[float] = []
    now = [0.0]
    client = BrowserClient(
        BrowserSettings(data_root=root, delay_seconds=2.0),
        playwright_factory=world.factory,
        sleep=slept.append,
        monotonic=lambda: now[0],
    )
    client.get(URL)
    now[0] = 0.5
    client.get(URL + "/2")
    assert slept == [pytest.approx(1.5)]


def test_authenticated_requests_add_randomized_human_jitter(root: Path) -> None:
    world = World()
    for suffix in ("", "/2", "/3"):
        world.page(URL + suffix)
    slept: list[float] = []
    sampled_bounds: list[tuple[float, float]] = []
    draws = iter([1.75, 3.25])
    now = [0.0]

    def fake_uniform(low: float, high: float) -> float:
        sampled_bounds.append((low, high))
        return next(draws)

    def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    client = BrowserClient(
        BrowserSettings(data_root=root, storage_state=STATE, delay_seconds=2.0),
        playwright_factory=world.factory,
        sleep=fake_sleep,
        monotonic=lambda: now[0],
        uniform=fake_uniform,
    )
    client.get(URL)
    now[0] += 0.5
    client.get(URL + "/2")
    now[0] += 0.5
    client.get(URL + "/3")
    assert len(sampled_bounds) == 2
    assert all(0 < low < high for low, high in sampled_bounds)
    assert slept == [pytest.approx(2.0 + 1.75 - 0.5), pytest.approx(2.0 + 3.25 - 0.5)]
    assert slept[0] != slept[1]


def test_default_factory_is_resolved_at_call_time(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World()
    world.page(URL)
    monkeypatch.setattr(browser_mod, "default_playwright", world.factory)
    BrowserClient(BrowserSettings(data_root=root, delay_seconds=0)).get(URL)
    assert world.started == 1


@pytest.mark.parametrize(
    ("headers", "same_site", "expected"),
    [
        ({}, True, None),
        ({"Cookie": "sid=NATIVE"}, True, "sid=NATIVE"),
        ({"cOoKiE": "sid=NATIVE"}, False, "sid=NATIVE"),
    ],
)
def test_pinned_requests_preserve_the_native_cookie_decision(
    root: Path, headers: dict[str, str], same_site: bool, expected: str | None
) -> None:
    """The paused request has no credentials mode. Never infer one from its frame or site."""
    world = World(cookies=[dict(SID)])
    world.downloads[PRIVATE] = Download(b"{}", headers={"content-type": "application/json"})
    with make(world, root, tls_trust=pinned(root)) as client:
        context = client._start()
        page = context.new_page()
        page.url = "https://api.example.com/" if expected else URL
        session = context.new_cdp_session(page)
        browser_mod._Interceptor(client, session)
        decision = session.pause(
            {
                "requestId": "native-cookie",
                "frameId": "main-frame",
                "resourceType": "Fetch",
                "networkId": "native-network",
                "request": {
                    "url": PRIVATE,
                    "method": "GET",
                    "headers": headers,
                    "isSameSite": same_site,
                },
            }
        )
    assert decision.kind == "fulfill"
    assert world.hops[0]["headers"].get("cookie") == expected


@pytest.mark.parametrize(
    ("host", "credentials", "expected"),
    [
        ("news", "omit", None),
        ("news", "same-origin", "sid=NATIVE"),
        ("api", "same-origin", None),
        ("api", "omit", None),
        ("api", "include", "sid=NATIVE"),
    ],
)
def test_pinned_fetch_credentials_are_chosen_by_the_browser(
    root: Path, host: str, credentials: str, expected: str | None
) -> None:
    api = f"https://{host}.example.com/api"
    world = World(cookies=[dict(SID, value="NATIVE", domain=".example.com", sameSite="Strict")])
    world.page(URL, subresources=[Sub(api, "fetch", credentials=credentials)])
    world.downloads[URL] = Download(b"<html>page</html>", headers={"content-type": "text/html"})
    world.downloads[api] = Download(b"{}", headers={"content-type": "application/json"})
    with make(
        world, root, tls_trust=pinned(root, ("news.example.com", "api.example.com"))
    ) as client:
        client.get(URL)
    assert world.hops[-1]["url"] == api
    assert world.hops[-1]["headers"].get("cookie") == expected


@pytest.mark.parametrize("missing", ["origin", "credentials", "methods", "headers", None])
def test_pinned_credentialed_preflight_requires_all_server_grants(
    root: Path, missing: str | None
) -> None:
    grants = {
        "access-control-allow-origin": "https://attacker.example.net",
        "access-control-allow-credentials": "true",
        "access-control-allow-methods": "PUT",
        "access-control-allow-headers": "x-custom",
    }
    if missing:
        grants.pop(f"access-control-allow-{missing}")
    world = evil_world(
        Sub(PRIVATE, "fetch", method="PUT", headers={"X-Custom": "1"}, credentials="include"),
        private_headers=grants,
    )
    with make(world, root, tls_trust=pinned(root)) as client:
        client.get(EVIL)
    assert world.hops[0]["method"] == "OPTIONS"
    assert world.hops[0]["headers"]["access-control-request-headers"] == "x-custom"
    assert "cookie" not in world.hops[0]["headers"]
    if missing:
        assert [h["method"] for h in world.hops] == ["OPTIONS"]
        assert world.subresource_results[0]["outcome"] == "blocked by preflight"
    else:
        assert [h["method"] for h in world.hops] == ["OPTIONS", "PUT"]
        assert world.hops[1]["headers"]["cookie"] == "sid=SYNTHETIC-SESSION"
        assert world.subresource_results[0]["readable"] is True


@pytest.mark.parametrize("status", [200, 403])
def test_download_challenge_reports_vendor_and_redacted_final_url(root: Path, status: int) -> None:
    from mi.collectors.redact import redact_url

    world = World()
    url = "https://news.example.com/report.pdf"
    final_url = "https://news.example.com/check?token=SYNTHETIC-SECRET&issue=7"
    world.downloads[url] = Download(status=302, headers={"location": final_url})
    world.downloads[final_url] = Download(
        (DATA / "datadome.html").read_bytes(),
        status=status,
        headers={"content-type": "text/html"},
    )
    with make(world, root) as client, pytest.raises(BotChallengeError) as raised:
        client.get(url)
    assert raised.value.vendor == "datadome"
    assert raised.value.url == redact_url(final_url)
    assert raised.value.status_code == status
    assert "SYNTHETIC-SECRET" not in str(raised.value)
    assert [hop["url"] for hop in world.hops] == [url, final_url]


def _no_private_hops(seen: list[str]) -> Any:
    def validate(url: str) -> None:
        seen.append(url)
        if urlsplit(url).hostname == "10.1.2.3":
            raise ValueError("article destination is not publicly routable")

    return validate


def test_validate_url_rejects_a_redirect_hop_before_chromium_contacts_it(root: Path) -> None:
    """Round 2: ``validate_url`` checked the URL before ``goto`` and the final URL after the page
    was read, but Chromium followed the redirects in between itself: a private hop was contacted
    first. Each hop of the navigation is now checked while it is paused, before it is sent."""
    internal = "http://10.1.2.3/internal-admin"
    world = World()
    world.page(URL, HEALTHY, final_url=internal)  # the publisher redirects to a private address
    seen: list[str] = []
    with (
        make(world, root) as client,
        pytest.raises(httpx.TransportError, match="not publicly routable"),
    ):
        client.get(URL, validate_url=_no_private_hops(seen))
    assert world.native_requests == [URL]  # the private hop was never sent
    assert internal in seen
    [hop] = [p for p in world.paused if p["url"] == internal]
    assert hop["decision"] == "fail" and hop["redirected"]


def test_validate_url_lets_a_public_redirect_through(root: Path) -> None:
    """Only rejected hops are stopped: a redirect to an accepted URL loads as before."""
    landed = "https://news.example.com/markets/story"
    world = World()
    world.page(URL, HEALTHY, final_url=landed)
    seen: list[str] = []
    with make(world, root) as client:
        response = client.get(URL, validate_url=_no_private_hops(seen))
    assert response.final_url == landed and "monetary policy" in response.text
    assert world.native_requests == [URL, landed]
    assert seen[:3] == [URL, URL, landed]  # before goto, then each paused hop
