"""Real Chromium against the local test site.

Marked ``network``: they need a Playwright Chromium install and are not run in CI
(``pytest -m "not network"``). They prove what the fake Playwright in ``test_browser`` can only
assume: JS-rendered links, XHR capture, challenge detection, session cookies and pinned TLS
trust on scoped hops (DevTools Fetch interception + fulfil) against a real browser.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from mi.collectors.browser import BrowserClient, BrowserSettings, BrowserUnavailableError
from mi.collectors.challenge import BotChallengeError
from mi.collectors.tls import TlsTrust

from .certs import Authority
from .conftest import Site

pytestmark = pytest.mark.network

DATA = Path(__file__).parent / "data" / "challenges"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "root"


def real_client(root: Path, **kw: Any) -> BrowserClient:
    """A real-Chromium client; the caller owns it and closes it (try/finally or the fixture).

    A plain function on purpose: a generator here would be finalized as soon as ``next()``
    returned, closing the client before the test used it."""
    return BrowserClient(
        BrowserSettings(data_root=root, delay_seconds=0, settle_ms=300, timeout_seconds=20, **kw),
        challenge_grace_seconds=0,
        sleep=lambda _s: None,
    )


@pytest.fixture
def chromium(root: Path) -> Iterator[BrowserClient]:
    client = real_client(root)
    try:
        try:
            client._start()
        except BrowserUnavailableError as exc:
            pytest.skip(f"Playwright Chromium unavailable: {exc}")
        yield client
    finally:
        client.close()


JS_PAGE = """<html><head><title>spa</title></head><body><div id="out">loading</div>
<script>
  document.getElementById('out').innerHTML = '<a href="/files/js-' + 'only.pdf">JS only report</a>';
  fetch('/api/reports').then(r => r.json()).then(d => { window.__reports = d; });
</script></body></html>"""


def test_javascript_rendered_links_appear_in_the_response(
    site: Site, chromium: BrowserClient
) -> None:
    site.add("/spa", JS_PAGE)
    site.add(
        "/api/reports",
        json.dumps({"items": ["/files/api-only.pdf"]}),
        content_type="application/json",
    )
    raw = httpx.get(site.url("/spa")).text
    assert "js-only.pdf" not in raw  # plain HTTP sees an empty shell
    rendered = chromium.get(site.url("/spa"))
    assert "js-only.pdf" in rendered.text and rendered.status_code == 200
    assert rendered.final_url == site.url("/spa")
    assert rendered.extra_link_bodies == ()  # not a catalog fetch


def test_xhr_json_is_captured_for_the_catalog(site: Site, root: Path) -> None:
    site.add("/spa", JS_PAGE)
    site.add(
        "/api/reports",
        json.dumps({"items": ["/files/api-only.pdf"]}),
        content_type="application/json",
    )
    client = real_client(root, capture_xhr=True)
    try:
        response = client.get(site.url("/spa"), discover=True)
    except BrowserUnavailableError as exc:
        pytest.skip(f"Playwright Chromium unavailable: {exc}")
    finally:
        client.close()
    assert response.extra_link_bodies == ('{"items": ["/files/api-only.pdf"]}',)


def test_a_real_challenge_page_is_detected(site: Site, chromium: BrowserClient) -> None:
    site.add("/walled", (DATA / "cloudflare.html").read_text())
    with pytest.raises(BotChallengeError) as err:
        chromium.get(site.url("/walled"))
    assert err.value.vendor == "cloudflare"


def test_error_status_raises(site: Site, chromium: BrowserClient) -> None:
    with pytest.raises(httpx.HTTPStatusError) as err:
        chromium.get(site.url("/missing"))
    assert err.value.response.status_code == 404


def test_stored_session_cookies_are_sent(site: Site, root: Path, tmp_path: Path) -> None:
    site.add("/members", "<html><body>members area page with enough words</body></html>")
    state = tmp_path / "state.json"
    state.write_text(
        json.dumps(
            {
                "cookies": [
                    {
                        "name": "FTSession_s", "value": "abc123", "domain": "127.0.0.1",
                        "path": "/", "expires": time.time() + 86400, "httpOnly": False,
                        "secure": False, "sameSite": "Lax",
                    }
                ],
                "origins": [],
            }
        )
    )  # fmt: skip
    client = real_client(root, storage_state=json.loads(state.read_text()))
    try:
        client.get(site.url("/members"))
    except BrowserUnavailableError as exc:
        pytest.skip(f"Playwright Chromium unavailable: {exc}")
    finally:
        client.close()
    assert "FTSession_s=abc123" in site.hits("/members")[0].headers["cookie"]


def test_pinned_ca_reaches_chromium_through_scoped_hops_for_its_domains_only(
    tls_site: Site, ca: Authority, root: Path
) -> None:
    (root / "tls_ca").mkdir(parents=True)
    (root / "tls_ca" / "test_root.pem").write_text(ca.pem)
    trust = TlsTrust(
        ca_bundle="test_root", domains=("localhost",),
        fingerprints_sha256=(ca.fingerprint,), provenance="test",
    )  # fmt: skip
    tls_site.add("/page", "<html><title>secure page</title><body>hello</body></html>")
    unpinned = real_client(root)
    try:
        with pytest.raises(httpx.TransportError, match="ERR_CERT"):
            unpinned.get(tls_site.url("/page"))
    except BrowserUnavailableError as exc:
        pytest.skip(f"Playwright Chromium unavailable: {exc}")
    finally:
        unpinned.close()
    pinned = real_client(root, tls_trust=trust)
    try:
        assert "secure page" in pinned.get(tls_site.url("/page")).text
        assert not any(a.startswith("--ignore-certificate-errors") for a in pinned._args)
        # the same chain on a host outside tls_trust.domains: Chromium's own default trust
        with pytest.raises(httpx.TransportError, match="ERR_CERT"):
            pinned.get(tls_site.url("/page").replace("localhost", "127.0.0.1"))
    finally:
        pinned.close()


def test_browser_scratch_files_stay_under_the_data_root(
    site: Site, chromium: BrowserClient, root: Path
) -> None:
    site.add("/p", "<html><body>x</body></html>")
    chromium.get(site.url("/p"))
    scratch = root / "browser-tmp"
    assert any(scratch.iterdir())  # the Chromium profile was created here, not in /tmp


def test_pinned_requests_keep_chromiums_credentials_samesite_and_cors_policy(
    root: Path, ca: Authority
) -> None:
    """Offline: real Chromium chooses cookies and enforces CORS; httpx's wire is a mock.

    No credentials-mode field is supplied to the interceptor, which must preserve Chromium's
    Cookie header rather than deriving credentials from frame origin or isSameSite.
    """
    from mi.collectors.browser import _Interceptor

    page_origin = "https://news.example.test"
    sibling = "https://api.example.test"
    external = "https://other.example.net"
    (root / "tls_ca").mkdir(parents=True)
    (root / "tls_ca" / "test_root.pem").write_text(ca.pem)
    trust = TlsTrust(
        ca_bundle="test_root", domains=("news.example.test", "api.example.test", "other.example.net"),
        fingerprints_sha256=(ca.fingerprint,), provenance="test",
    )  # fmt: skip
    seen: list[httpx.Request] = []
    grants: dict[str, str] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text="ok", headers={"content-type": "text/html", **grants})

    cookies = [
        {
            "name": name,
            "value": name,
            "domain": domain,
            "path": "/",
            "secure": True,
            "httpOnly": True,
            "sameSite": same_site,
            "expires": -1,
        }
        for domain in (".example.test", "other.example.net")
        for name, same_site in (("strict", "Strict"), ("lax", "Lax"), ("none", "None"))
    ]
    with BrowserClient(
        BrowserSettings(
            data_root=root,
            tls_trust=trust,
            storage_state={"cookies": cookies, "origins": []},
            delay_seconds=0,
        ),
        hop_transport=httpx.MockTransport(handle),
    ) as client:
        context = client._start()
        page = context.new_page()
        interceptor = _Interceptor(client, context.new_cdp_session(page))
        with interceptor.navigation(page_origin + "/"):
            page.goto(page_origin + "/")

        def fetch(url: str, credentials: str, **options: Any) -> str:
            return page.evaluate(
                """async ([url, options]) => {
                    try { return await (await fetch(url, options)).text(); }
                    catch (e) { return e.name; }
                }""",
                [url, {"credentials": credentials, **options}],
            )

        for credentials, expected in (("omit", None), ("same-origin", True), ("include", True)):
            assert fetch(page_origin + "/api", credentials) == "ok"
            cookie = seen[-1].headers.get("cookie")
            assert cookie == ("strict=strict; lax=lax; none=none" if expected else None)

        grants.update(
            {"access-control-allow-origin": page_origin, "access-control-allow-credentials": "true"}
        )
        for credentials, expected in (("omit", None), ("same-origin", None), ("include", True)):
            assert fetch(sibling + "/api", credentials) == "ok"
            cookie = seen[-1].headers.get("cookie")
            assert cookie == ("strict=strict; lax=lax; none=none" if expected else None)

        assert fetch(external + "/api", "include") == "ok"
        assert seen[-1].headers.get("cookie") == "none=none"
        # Credentials require an exact origin and an explicit credentials grant.
        grants["access-control-allow-origin"] = "*"
        assert fetch(sibling + "/wildcard", "include") == "TypeError"
        grants["access-control-allow-origin"] = page_origin
        del grants["access-control-allow-credentials"]
        assert fetch(sibling + "/no-credentials-grant", "include") == "TypeError"

        # A grant of the origin alone must not approve a non-simple method/header.
        for suffix, extra in (
            ("missing-method", {"access-control-allow-headers": "x-custom"}),
            ("missing-header", {"access-control-allow-methods": "PUT"}),
            (
                "missing-credentials",
                {"access-control-allow-methods": "PUT", "access-control-allow-headers": "x-custom"},
            ),
            (
                "granted",
                {
                    "access-control-allow-methods": "PUT",
                    "access-control-allow-headers": "x-custom",
                    "access-control-allow-credentials": "true",
                },
            ),
        ):
            grants.clear()
            grants.update({"access-control-allow-origin": page_origin, **extra})
            if suffix != "missing-credentials":
                grants["access-control-allow-credentials"] = "true"
            url = sibling + "/" + suffix
            before = len(seen)
            result = fetch(url, "include", method="PUT", headers={"X-Custom": "1"})
            requests = [r for r in seen[before:] if str(r.url) == url]
            assert requests[0].method == "OPTIONS"
            assert "cookie" not in requests[0].headers
            if suffix == "granted":
                assert result == "ok" and [r.method for r in requests] == ["OPTIONS", "PUT"]
                assert requests[1].headers["cookie"] == "strict=strict; lax=lax; none=none"
                assert requests[1].headers["x-custom"] == "1"
            else:
                assert result == "TypeError" and [r.method for r in requests] == ["OPTIONS"]
