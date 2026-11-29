"""``public_cffi``: curl_cffi against the local test site (real library, no network)."""

from __future__ import annotations

import socket
import stat
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest

from mi.collectors.cffi import CffiClient
from mi.collectors.challenge import BotChallengeError
from mi.collectors.http import PoliteClient, Validators
from mi.collectors.tls import TlsTrust, TlsTrustError

from .certs import Authority, make_ca
from .conftest import Site, make_pdf

DATA = Path(__file__).parent / "data" / "challenges"


def client(**kw: Any) -> CffiClient:
    return CffiClient(delay_seconds=0, **kw)


def test_default_client_presents_a_chrome_fingerprint_unlike_plain_httpx(site: Site) -> None:
    site.page("/p", title="hi")
    with client() as c:
        c.get(site.url("/p"))
    with PoliteClient(delay_seconds=0) as plain:
        plain.get(site.url("/p"))
    cffi_req, plain_req = site.hits("/p")
    assert "Chrome/" in cffi_req.headers["user-agent"]
    assert "sec-ch-ua" in cffi_req.headers
    assert plain_req.headers["user-agent"] == "market-intelligence-collector/1.0"
    assert "sec-ch-ua" not in plain_req.headers


def test_impersonate_target_is_configurable(site: Site) -> None:
    site.page("/p")
    with client(impersonate="safari") as c:
        c.get(site.url("/p"))
    ua = site.hits("/p")[0].headers["user-agent"]
    assert "Safari/" in ua and "Chrome/" not in ua


def test_configured_user_agent_and_headers_override_the_defaults(site: Site) -> None:
    site.page("/p")
    with client(
        user_agent="mi-test/9",
        headers={"X-Extra": "1", "Accept-Language": "ru"},
        header_origin=site.url("/"),
    ) as c:
        c.get(site.url("/p"))
    h = site.hits("/p")[0].headers
    assert h["user-agent"] == "mi-test/9" and h["x-extra"] == "1" and h["accept-language"] == "ru"


def test_session_receives_impersonate_and_verify() -> None:
    seen: dict[str, Any] = {}

    class Spy:
        def __init__(self, **kw: Any) -> None:
            seen.update(kw)
            self.closed = False

        def close(self) -> None:
            self.closed = True

    c = CffiClient(impersonate="chrome131", verify=False, session_factory=Spy)
    assert seen["impersonate"] == "chrome131" and seen["verify"] is False
    assert seen["trust_env"] is False
    c.close()
    assert c._session.closed


def test_response_carries_final_url_status_headers_and_bytes(site: Site) -> None:
    pdf = make_pdf("cffi report")
    site.add("/f.pdf", pdf, content_type="application/pdf", etag='"v1"')
    with client() as c:
        r = c.get(site.url("/f.pdf"))
    assert r.status_code == 200 and r.content == pdf and r.final_url == site.url("/f.pdf")
    assert r.content_type == "application/pdf" and r.validators.etag == '"v1"'


def test_conditional_get_returns_not_modified(site: Site) -> None:
    site.page("/p", etag='"v1"')
    with client() as c:
        first = c.get(site.url("/p"))
        again = c.get(site.url("/p"), first.validators)
    assert first.validators.etag == '"v1"'
    assert again.not_modified and again.status_code == 304 and again.content == b""
    assert site.hits("/p")[1].headers["if-none-match"] == '"v1"'


def test_conditional_headers_are_sent_from_stored_validators(site: Site) -> None:
    site.page("/p")
    with client() as c:
        c.get(site.url("/p"), Validators(None, "Mon, 01 Jan 2024 00:00:00 GMT"))
    assert site.hits("/p")[0].headers["if-modified-since"] == "Mon, 01 Jan 2024 00:00:00 GMT"


def test_transient_statuses_are_retried_then_succeed(site: Site) -> None:
    site.page("/p", fail_times=2)
    slept: list[float] = []
    with client(retries=3, sleep=slept.append) as c:
        assert c.get(site.url("/p")).status_code == 200
    assert len(site.hits("/p")) == 3 and len(slept) == 2


def test_validated_cffi_hop_pins_the_checked_dns_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from curl_cffi import CurlOpt

    import mi.collectors.cffi as cffi_module

    monkeypatch.setattr(cffi_module, "resolve_public_addresses", lambda _host, _port: ("8.8.8.8",))
    session = SimpleNamespace(curl_options={CurlOpt.TIMEOUT: 12})
    cffi_module._pin_curl_destination(session, "https://news.example/story")
    assert session.curl_options == {
        CurlOpt.TIMEOUT: 12,
        CurlOpt.RESOLVE: ["news.example:443:8.8.8.8"],
    }


def test_cffi_validated_request_uses_its_pinned_address(
    monkeypatch: pytest.MonkeyPatch, site: Site
) -> None:
    import mi.collectors.cffi as cffi_module

    site.page("/pinned", title="pinned response")
    monkeypatch.setattr(
        cffi_module, "resolve_public_addresses", lambda _host, _port: ("127.0.0.1",)
    )
    port = urlsplit(site.base).port
    url = f"http://pinned.example:{port}/pinned"
    with client() as cffi_client:
        response = cffi_client.get(url, validate_url=lambda _url: None)
    assert response.status_code == 200
    assert "pinned response" in response.text
    assert site.hits("/pinned")


def test_persistent_server_error_raises_http_status_error(site: Site) -> None:
    site.add("/p", "x", status=500)
    with client(retries=1, sleep=lambda _s: None) as c, pytest.raises(httpx.HTTPStatusError) as e:
        c.get(site.url("/p"))
    assert e.value.response.status_code == 500 and len(site.hits("/p")) == 2


def test_not_found_is_not_retried(site: Site) -> None:
    with client(retries=3, sleep=lambda _s: None) as c, pytest.raises(httpx.HTTPStatusError) as e:
        c.get(site.url("/missing"))
    assert e.value.response.status_code == 404 and len(site.hits("/missing")) == 1


def test_connection_failure_surfaces_as_an_httpx_transport_error() -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with client(retries=1, sleep=lambda _s: None) as c, pytest.raises(httpx.TransportError):
        c.get(f"http://127.0.0.1:{port}/")


def test_a_challenge_page_served_as_200_is_an_error_never_a_document(site: Site) -> None:
    site.add("/p", (DATA / "cloudflare.html").read_text())
    with client() as c, pytest.raises(BotChallengeError) as e:
        c.get(site.url("/p"))
    assert e.value.vendor == "cloudflare" and isinstance(e.value, httpx.HTTPError)


def test_a_refusal_with_a_challenge_body_is_a_challenge_not_a_status_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mi.collectors.cffi.resolve_public_addresses", lambda host, port: ("8.8.8.8",)
    )
    body = (DATA / "datadome.html").read_bytes()

    class Resp:
        status_code = 403
        url = "https://x.test/p"
        content = body
        encoding = "utf-8"

        headers = httpx.Headers({"content-type": "text/html"})

    class Session:
        def __init__(self, **_kw: Any) -> None: ...

        def get(self, *_a: Any, **_kw: Any) -> Resp:
            return Resp()

        def close(self) -> None: ...

    c = CffiClient(delay_seconds=0, session_factory=Session)
    with pytest.raises(BotChallengeError) as e:
        c.get("https://x.test/p")
    assert e.value.vendor == "datadome" and e.value.status_code == 403


def test_healthy_pages_and_documents_pass_the_challenge_check(site: Site) -> None:
    site.add("/ok", (DATA / "healthy_article_mentions_captcha.html").read_text())
    site.add(
        "/d.pdf", b"%PDF-1.4 Press & Hold verify you are human", content_type="application/pdf"
    )
    with client() as c:
        assert c.get(site.url("/ok")).status_code == 200
        assert c.get(site.url("/d.pdf")).content.startswith(b"%PDF")


def test_requests_to_one_host_are_spaced_by_delay_and_jitter(site: Site) -> None:
    site.page("/a")
    site.page("/b")
    slept: list[float] = []
    now = [0.0]
    c = CffiClient(
        delay_seconds=2.0,
        jitter_seconds=2.0,
        sleep=slept.append,
        monotonic=lambda: now[0],
        rng=lambda: 0.25,
    )
    try:
        c.get(site.url("/a"))
        now[0] = 0.5
        c.get(site.url("/b"))
    finally:
        c.close()
    assert slept == [pytest.approx(2.0)]


def test_transport_errors_never_carry_url_credentials_or_header_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mi.collectors.cffi.resolve_public_addresses", lambda host, port: ("8.8.8.8",)
    )
    from curl_cffi.requests.exceptions import RequestException

    secret_url = "https://reader:SYNTHETIC-PASSWORD@x.test/p?api_key=SYNTHETIC-QS"

    class Session:
        def __init__(self, **_kw: Any) -> None: ...

        def get(self, url: str, **_kw: Any) -> Any:
            raise RequestException(
                f"Failed to perform, curl: (7) {url} with header X-Token: SYNTHETIC-HEADER"
            )

        def close(self) -> None: ...

    c = CffiClient(
        delay_seconds=0,
        retries=0,
        session_factory=Session,
        headers={"X-Token": "SYNTHETIC-HEADER"},
        header_origin="https://x.test/",
    )
    with pytest.raises(httpx.TransportError) as e:
        c.get(secret_url)
    text = str(e.value)
    assert "curl: (7)" in text and "x.test/p" in text
    for secret in ("SYNTHETIC-PASSWORD", "SYNTHETIC-QS", "SYNTHETIC-HEADER"):
        assert secret not in text
    assert e.value.__cause__ is None


# -- configured headers are scoped per hop ---------------------------------------------------------


CREDENTIALS = {
    "X-API-Key": "SYNTHETIC-API-KEY",
    "Authorization": "Bearer SYNTHETIC-AUTH",
    "Cookie": "sid=SYNTHETIC-COOKIE",
}


def leaks(headers: dict[str, str]) -> set[str]:
    return {k for k in ("x-api-key", "authorization", "cookie") if k in headers}


def test_headers_without_their_origin_are_refused() -> None:
    with pytest.raises(ValueError, match="header_origin"):
        CffiClient(headers={"X-Api-Key": "SYNTHETIC"})


def test_configured_credentials_never_follow_a_real_redirect_to_another_host() -> None:
    """The review's reproducer: curl kept a custom ``X-API-Key`` on a localhost -> 127.0.0.1
    redirect (it strips only Authorization and Cookie). Hops are followed here now."""
    source, destination = Site(host="localhost"), Site()
    try:
        source.add("/redirect", status=302, headers={"Location": destination.url("/sink")})
        source.add("/same", status=301, headers={"Location": "/kept"})
        source.add("/kept", "kept")
        destination.add("/sink", "ok")
        with client(headers=CREDENTIALS, header_origin=source.url("/catalog")) as c:
            moved = c.get(source.url("/redirect"))
            kept = c.get(source.url("/same"))
            c.get(destination.url("/sink"))  # an off-origin link, fetched directly
        assert moved.final_url == destination.url("/sink") and moved.status_code == 200
        assert kept.final_url == source.url("/kept")
        assert leaks(source.hits("/redirect")[0].headers) == {
            "x-api-key",
            "authorization",
            "cookie",
        }
        assert source.hits("/kept")[0].headers["x-api-key"] == "SYNTHETIC-API-KEY"
        assert [leaks(r.headers) for r in destination.requests] == [set(), set()]
        assert all("Chrome/" in r.headers["user-agent"] for r in destination.requests)
    finally:
        source.close()
        destination.close()


def test_configured_headers_never_come_back_once_a_redirect_left_the_source() -> None:
    source, bounce = Site(host="localhost"), Site()
    try:
        source.add("/start", status=302, headers={"Location": bounce.url("/b")})
        bounce.add("/b", status=302, headers={"Location": source.url("/back")})
        source.add("/back", "back home")
        with client(headers={"X-Api-Key": "SYNTHETIC-KEY"}, header_origin=source.url()) as c:
            assert c.get(source.url("/start")).final_url == source.url("/back")
        assert source.hits("/start")[0].headers.get("x-api-key") == "SYNTHETIC-KEY"
        assert "x-api-key" not in bounce.hits("/b")[0].headers
        assert "x-api-key" not in source.hits("/back")[0].headers  # the bounce chose this URL
    finally:
        source.close()
        bounce.close()


def test_an_https_downgrade_never_gets_the_headers(
    tls_site: Site, ca: Authority, tmp_path: Path
) -> None:
    plain = Site(host="localhost")  # same host, plain HTTP: another origin
    try:
        tls_site.add("/go", status=302, headers={"Location": plain.url("/landing")})
        plain.add("/landing", "plain")
        root = install(tmp_path, ca)
        with client(
            headers={"X-Api-Key": "SYNTHETIC-KEY"},
            header_origin=tls_site.url("/"),
            tls_trust=trust_for(ca),
            data_root=root,
        ) as c:
            assert c.get(tls_site.url("/go")).final_url == plain.url("/landing")
        assert tls_site.hits("/go")[0].headers["x-api-key"] == "SYNTHETIC-KEY"
        assert "x-api-key" not in plain.hits("/landing")[0].headers
    finally:
        plain.close()


def test_too_many_redirects_is_an_http_error(site: Site) -> None:
    site.add("/loop", status=302, headers={"Location": "/loop"})
    with client(retries=0) as c, pytest.raises(httpx.TooManyRedirects):
        c.get(site.url("/loop"))


# -- per-source TLS trust pins ---------------------------------------------------------------------


def trust_for(ca: Authority, *domains: str) -> TlsTrust:
    return TlsTrust(
        ca_bundle="test_root",
        domains=domains or ("localhost",),
        fingerprints_sha256=(ca.fingerprint,),
        provenance="generated by the test run",
    )


def install(tmp_path: Path, ca: Authority, pem: str | None = None) -> Path:
    root = tmp_path / "root"
    (root / "tls_ca").mkdir(parents=True, exist_ok=True)
    (root / "tls_ca" / "test_root.pem").write_text(ca.pem if pem is None else pem)
    return root


def test_a_pinned_private_ca_reaches_its_domain_with_the_impersonated_fingerprint(
    tls_site: Site, ca: Authority, tmp_path: Path
) -> None:
    tls_site.page("/p", title="pinned")
    root = install(tmp_path, ca)
    with client(tls_trust=trust_for(ca), data_root=root) as c:
        r = c.get(tls_site.url("/p"))
    assert r.status_code == 200 and "pinned" in r.text
    hit = tls_site.hits("/p")[0].headers
    assert "Chrome/" in hit["user-agent"] and "sec-ch-ua" in hit  # still curl-impersonate


def test_without_a_pin_the_private_root_is_rejected(tls_site: Site) -> None:
    with client(retries=0) as c, pytest.raises(httpx.TransportError):
        c.get(tls_site.url("/"))
    assert tls_site.requests == []


def test_the_pin_never_covers_another_host_with_the_same_chain(
    tls_site: Site, ca: Authority, tmp_path: Path
) -> None:
    # the leaf also has an IP SAN for 127.0.0.1: only the domain scoping keeps the pin away
    by_ip = tls_site.url("/").replace("localhost", "127.0.0.1")
    with (
        client(retries=0, tls_trust=trust_for(ca), data_root=install(tmp_path, ca)) as c,
        pytest.raises(httpx.TransportError),
    ):
        c.get(by_ip)
    assert tls_site.requests == []


def test_a_redirect_off_the_pinned_domain_falls_back_to_the_default_roots(
    tls_site: Site, ca: Authority, tmp_path: Path
) -> None:
    by_ip = tls_site.url("/landing").replace("localhost", "127.0.0.1")
    tls_site.add("/go", status=302, headers={"Location": by_ip})
    tls_site.add("/landing", "never reached")
    with (
        client(retries=0, tls_trust=trust_for(ca), data_root=install(tmp_path, ca)) as c,
        pytest.raises(httpx.TransportError),
    ):
        c.get(tls_site.url("/go"))
    assert tls_site.paths() == ["/go"]  # the redirect target never completed a handshake


@pytest.mark.parametrize("problem", ["missing", "swapped", "extra"])
def test_a_missing_or_tampered_bundle_fails_before_any_request(
    tls_site: Site, ca: Authority, tmp_path: Path, problem: str
) -> None:
    root = tmp_path / "root"
    if problem == "swapped":
        install(tmp_path, ca, pem=make_ca("evil").pem)
    elif problem == "extra":
        install(tmp_path, ca, pem=ca.pem + make_ca("extra").pem)
    with pytest.raises(TlsTrustError):
        client(tls_trust=trust_for(ca), data_root=root)
    assert tls_site.requests == []
    assert not (root / "tmp" / "tls").exists() or list((root / "tmp" / "tls").iterdir()) == []


def test_the_combined_ca_file_is_private_under_the_data_root_and_removed_on_close(
    ca: Authority, tmp_path: Path
) -> None:
    root = install(tmp_path, ca)
    c = client(tls_trust=trust_for(ca), data_root=root)
    [ca_file] = list((root / "tmp" / "tls").iterdir())
    assert stat.S_IMODE(ca_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(ca_file.parent.stat().st_mode) == 0o700
    text = ca_file.read_text()
    assert ca.pem.strip() in text and text.count("BEGIN CERTIFICATE") > 100  # + public roots
    c.close()
    assert list((root / "tmp" / "tls").iterdir()) == []


def test_a_symlinked_tls_scratch_directory_is_refused(ca: Authority, tmp_path: Path) -> None:
    root = install(tmp_path, ca)
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "tmp").mkdir()
    (root / "tmp" / "tls").symlink_to(outside, target_is_directory=True)
    with pytest.raises(TlsTrustError, match="symlink"):
        client(tls_trust=trust_for(ca), data_root=root)
    assert list(outside.iterdir()) == []


def test_one_sources_pin_never_reaches_another_client(
    tls_site: Site, ca: Authority, tmp_path: Path
) -> None:
    tls_site.page("/p")
    with client(tls_trust=trust_for(ca), data_root=install(tmp_path, ca)) as pinned:
        assert pinned.get(tls_site.url("/p")).status_code == 200
        with client(retries=0) as other, pytest.raises(httpx.TransportError):
            other.get(tls_site.url("/p"))  # same process, same host, no pin of its own
        assert pinned.get(tls_site.url("/p")).status_code == 200
    assert len(tls_site.hits("/p")) == 2


def test_pinned_and_default_hops_share_one_cookie_jar(
    tls_site: Site, ca: Authority, tmp_path: Path
) -> None:
    plain = Site(host="localhost")
    try:
        tls_site.add("/login", "in", headers={"Set-Cookie": "shared=SYNTHETIC; Path=/"})
        plain.add("/next", "next")
        with client(tls_trust=trust_for(ca), data_root=install(tmp_path, ca)) as c:
            c.get(tls_site.url("/login"))
            c.get(plain.url("/next"))  # an unpinned hop on the same host
        assert plain.hits("/next")[0].headers.get("cookie") == "shared=SYNTHETIC"
    finally:
        plain.close()


def test_tls_trust_needs_verification_and_a_data_root(ca: Authority) -> None:
    with pytest.raises(ValueError, match="verify"):
        CffiClient(tls_trust=trust_for(ca), verify=False, data_root=Path("/nonexistent"))
    with pytest.raises(ValueError, match="data root"):
        CffiClient(tls_trust=trust_for(ca))
