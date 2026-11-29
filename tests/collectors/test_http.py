"""Polite client against the local fixture server: conditional GETs, delays, retries."""

from __future__ import annotations

import gzip
from itertools import pairwise

import httpx
import pytest

from mi.collectors.http import PoliteClient, Validators, response_deadline

from .conftest import Site


def test_delegated_document_deadline_keeps_decoding_and_does_not_leak_to_next_fetch() -> None:
    now = [0.0]
    closed = []
    compressed = gzip.compress(b"complete document")

    class Body(httpx.SyncByteStream):
        def __iter__(self):
            yield compressed[:10]
            yield compressed[10:]

        def close(self):
            closed.append(True)

    def handle(request):
        return httpx.Response(
            200, headers={"content-encoding": "gzip", "etag": '"v1"'}, stream=Body()
        )

    with PoliteClient(transport=httpx.MockTransport(handle), delay_seconds=0) as client:
        with response_deadline(1.0, lambda: now[0]):
            result = client.get("https://news.example/report.pdf")
        now[0] = 2.0
        subsequent = client.get("https://news.example/next.pdf")
    assert result.content == subsequent.content == b"complete document"
    assert result.validators.etag == '"v1"'
    assert closed == [True, True]


def test_delegated_document_does_not_retry_an_exhausted_body_deadline() -> None:
    now = [0.0]
    requests = []
    closed = []
    sleeps = []

    class Body(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(20):
                now[0] += 0.01
                yield b"chunk"

        def close(self):
            closed.append(True)

    def handle(request):
        requests.append(str(request.url))
        return httpx.Response(200, stream=Body())

    with (
        PoliteClient(
            transport=httpx.MockTransport(handle), delay_seconds=0, retries=3, sleep=sleeps.append
        ) as client,
        response_deadline(0.05, lambda: now[0]),
        pytest.raises(httpx.ReadTimeout, match="deadline exceeded"),
    ):
        client.get("https://news.example/report.pdf")
    assert requests == ["https://news.example/report.pdf"]
    assert now[0] == pytest.approx(0.05)
    assert closed == [True] and sleeps == []


@pytest.mark.parametrize("failure", ["status", "transport", "host-delay"])
def test_delegated_document_waits_cannot_extend_deadline(failure: str) -> None:
    now = [0.0]
    requests = []
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    def handle(request):
        requests.append(str(request.url))
        if failure == "transport":
            raise httpx.ConnectError("offline failure")
        return httpx.Response(503, headers={"retry-after": "120"})

    with PoliteClient(
        transport=httpx.MockTransport(handle),
        delay_seconds=120 if failure == "host-delay" else 0,
        retries=3,
        sleep=sleep,
        monotonic=lambda: now[0],
    ) as client:
        if failure == "host-delay":
            client._last_request["news.example"] = 0
        with response_deadline(0.05, lambda: now[0]), pytest.raises(httpx.ReadTimeout):
            client.get("https://news.example/report.pdf")
    assert now[0] == pytest.approx(0.05)
    assert sleeps == [pytest.approx(0.05)]
    assert len(requests) == (0 if failure == "host-delay" else 1)


def test_first_request_is_unconditional_and_exposes_validators(site: Site) -> None:
    site.add("/doc", "hello", etag='"v1"', last_modified="Wed, 21 Oct 2026 07:28:00 GMT")
    with PoliteClient(delay_seconds=0) as client:
        resp = client.get(site.url("/doc"))
    req = site.hits("/doc")[0]
    assert "if-none-match" not in req.headers and "if-modified-since" not in req.headers
    assert resp.status_code == 200 and not resp.not_modified and resp.text == "hello"
    assert resp.validators == Validators('"v1"', "Wed, 21 Oct 2026 07:28:00 GMT")


def test_conditional_get_sends_etag_and_last_modified_and_handles_304(site: Site) -> None:
    lm = "Wed, 21 Oct 2026 07:28:00 GMT"
    site.add("/doc", "hello", etag='"v1"', last_modified=lm)
    with PoliteClient(delay_seconds=0) as client:
        resp = client.get(site.url("/doc"), Validators('"v1"', lm))
    sent = site.hits("/doc")[0].headers
    assert sent["if-none-match"] == '"v1"'
    assert sent["if-modified-since"] == lm
    assert resp.status_code == 304 and resp.not_modified and resp.content == b""


def test_last_modified_alone_gives_a_conditional_get(site: Site) -> None:
    lm = "Wed, 21 Oct 2026 07:28:00 GMT"
    site.add("/doc", "hello", last_modified=lm)
    with PoliteClient(delay_seconds=0) as client:
        resp = client.get(site.url("/doc"), Validators(None, lm))
    sent = site.hits("/doc")[0].headers
    assert sent["if-modified-since"] == lm and "if-none-match" not in sent
    assert resp.not_modified


def test_stale_validator_returns_the_new_body(site: Site) -> None:
    site.add("/doc", "new body", etag='"v2"')
    with PoliteClient(delay_seconds=0) as client:
        resp = client.get(site.url("/doc"), Validators('"v1"', None))
    assert not resp.not_modified and resp.text == "new body" and resp.validators.etag == '"v2"'


def test_requests_to_one_host_are_spaced_by_the_delay(site: Site) -> None:
    for name in ("a", "b", "c"):
        site.add(f"/{name}", name)
    with PoliteClient(delay_seconds=0.3) as client:
        for name in ("a", "b", "c"):
            client.get(site.url(f"/{name}"))
    times = [r.at for r in site.hits()]
    gaps = [b - a for a, b in pairwise(times)]
    assert len(gaps) == 2 and all(g >= 0.27 for g in gaps), gaps


def test_no_delay_when_zero(site: Site) -> None:
    site.add("/a", "a")
    slept: list[float] = []
    with PoliteClient(delay_seconds=0, sleep=slept.append) as client:
        client.get(site.url("/a"))
        client.get(site.url("/a"))
    assert slept == []


def test_delay_accounts_for_elapsed_time_per_host(site: Site) -> None:
    site.add("/a", "a")
    now = [100.0]
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    with PoliteClient(delay_seconds=2.0, sleep=sleep, monotonic=lambda: now[0]) as client:
        client.get(site.url("/a"))
        assert slept == []  # first request to a host never waits
        now[0] += 0.5
        client.get(site.url("/a"))
        assert slept == [pytest.approx(1.5)]
        now[0] += 10
        client.get(site.url("/a"))
        assert slept == [pytest.approx(1.5)]  # already waited long enough


def test_transient_errors_are_retried_then_succeed(site: Site) -> None:
    site.add("/flaky", "ok", fail_times=2)
    slept: list[float] = []
    with PoliteClient(delay_seconds=0, retries=3, sleep=slept.append) as client:
        resp = client.get(site.url("/flaky"))
    assert resp.text == "ok"
    assert [r.status for r in site.hits("/flaky")] == [503, 503, 200]
    assert len(slept) == 2


def test_retries_are_bounded(site: Site) -> None:
    site.add("/down", "x", fail_times=99)
    with (
        PoliteClient(delay_seconds=0, retries=2, sleep=lambda _s: None) as client,
        pytest.raises(httpx.HTTPStatusError) as err,
    ):
        client.get(site.url("/down"))
    assert err.value.response.status_code == 503
    assert len(site.hits("/down")) == 3


def test_client_errors_are_not_retried(site: Site) -> None:
    with (
        PoliteClient(delay_seconds=0, retries=3, sleep=lambda _s: None) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        client.get(site.url("/missing"))
    assert len(site.hits("/missing")) == 1


def test_user_agent_and_extra_headers_are_sent(site: Site) -> None:
    site.add("/a", "a")
    with PoliteClient(
        delay_seconds=0, user_agent="mi-test/9", headers={"X-Extra": "1"}, header_origin=site.url()
    ) as client:
        client.get(site.url("/a"))
    sent = site.hits("/a")[0].headers
    assert sent["user-agent"] == "mi-test/9" and sent["x-extra"] == "1"


def test_headers_without_their_origin_are_refused() -> None:
    with pytest.raises(ValueError, match="header_origin"):
        PoliteClient(headers={"X-Api-Key": "SYNTHETIC"})


CREDENTIALS = {
    "X-API-Key": "SYNTHETIC-API-KEY",
    "Authorization": "Bearer SYNTHETIC-AUTH",
    "Cookie": "sid=SYNTHETIC-COOKIE",
}


def credential_leaks(headers: dict[str, str]) -> set[str]:
    return {k for k in ("x-api-key", "authorization", "cookie") if k in headers}


def test_configured_credentials_never_follow_a_real_redirect_to_another_host() -> None:
    """localhost and 127.0.0.1 are different origins on the same machine (as in the review)."""
    source, destination = Site(host="localhost"), Site()
    try:
        source.add("/redirect", status=302, headers={"Location": destination.url("/sink")})
        source.add("/same", status=302, headers={"Location": source.url("/kept")})
        source.add("/kept", "kept")
        destination.add("/sink", "ok")
        with PoliteClient(
            delay_seconds=0, headers=CREDENTIALS, header_origin=source.url("/catalog")
        ) as client:
            assert client.get(source.url("/redirect")).status_code == 200
            kept = client.get(source.url("/same"))
            client.get(destination.url("/sink"))  # an off-origin link, fetched directly
        assert kept.final_url == source.url("/kept")
        first = source.hits("/redirect")[0].headers
        assert credential_leaks(first) == {"x-api-key", "authorization", "cookie"}
        assert first["x-api-key"] == "SYNTHETIC-API-KEY"
        assert source.hits("/kept")[0].headers["x-api-key"] == "SYNTHETIC-API-KEY"  # same origin
        assert [credential_leaks(r.headers) for r in destination.requests] == [set(), set()]
    finally:
        source.close()
        destination.close()


def test_configured_headers_never_come_back_once_a_redirect_left_the_source() -> None:
    seen: list[tuple[str, str | None]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("x-api-key")))
        if request.url.host == "news.example.com" and request.url.path == "/start":
            return httpx.Response(302, headers={"location": "https://bounce.example.net/b"})
        if request.url.host == "bounce.example.net":
            return httpx.Response(302, headers={"location": "https://news.example.com/back"})
        return httpx.Response(200, content=b"ok")

    with PoliteClient(
        delay_seconds=0,
        headers={"X-Api-Key": "SYNTHETIC-KEY"},
        header_origin="https://news.example.com/",
        transport=httpx.MockTransport(handle),
    ) as client:
        assert client.get("https://news.example.com/start").final_url == (
            "https://news.example.com/back"
        )
        client.get("https://bounce.example.net/b")  # a chain that starts elsewhere
    assert seen == [
        ("https://news.example.com/start", "SYNTHETIC-KEY"),
        ("https://bounce.example.net/b", None),
        ("https://news.example.com/back", None),  # the bounce chose this URL
        ("https://bounce.example.net/b", None),
        ("https://news.example.com/back", None),
    ]


def test_too_many_redirects_is_an_http_error() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": str(request.url)})

    with (
        PoliteClient(delay_seconds=0, transport=httpx.MockTransport(handle)) as client,
        pytest.raises(httpx.TooManyRedirects),
    ):
        client.get("https://news.example.com/loop")


def test_origin_scoped_headers_never_follow_a_redirect_to_another_origin() -> None:
    seen: list[tuple[str, dict[str, str]]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), dict(request.headers)))
        if request.url.host == "news.example.com" and request.url.path == "/r/a.pdf":
            return httpx.Response(302, headers={"location": "https://cdn.example.net/a.pdf"})
        return httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"})

    with PoliteClient(
        delay_seconds=0,
        headers={"X-Api-Key": "SYNTHETIC-KEY"},
        header_origin="https://news.example.com/catalog",
        transport=httpx.MockTransport(handle),
    ) as client:
        assert client.get("https://news.example.com/r/a.pdf").content == b"%PDF"
        client.get("http://news.example.com/r/b.pdf")  # same host, other origin
    (first, h1), (second, h2), (third, h3) = seen
    assert first == "https://news.example.com/r/a.pdf" and h1["x-api-key"] == "SYNTHETIC-KEY"
    assert second == "https://cdn.example.net/a.pdf" and "x-api-key" not in h2
    assert third == "http://news.example.com/r/b.pdf" and "x-api-key" not in h3


def test_host_overrides_apply_to_redirect_targets_and_retry_attempts():
    now = [0.0]
    hits = []
    target_attempts = [0]

    def sleep(seconds):
        now[0] += seconds

    def respond(request):
        hits.append((request.url.host, now[0]))
        if request.url.host == "origin.test":
            return httpx.Response(302, headers={"location": "https://target.test/report.pdf"})
        target_attempts[0] += 1
        if target_attempts[0] == 2:
            return httpx.Response(503, headers={"retry-after": "1"})
        return httpx.Response(200, content=b"pdf")

    with PoliteClient(
        transport=httpx.MockTransport(respond),
        delay_seconds=2,
        host_delays={"target.test": 5},
        monotonic=lambda: now[0],
        sleep=sleep,
    ) as client:
        client.get("https://target.test/report.pdf")
        client.get("https://origin.test/link")
    assert hits == [
        ("target.test", 0),
        ("origin.test", 0),
        ("target.test", 5),
        ("origin.test", 6),
        ("target.test", 10),
    ]


def test_jitter_adds_bounded_random_wait_on_top_of_host_delay() -> None:
    now = [10.0]
    slept: list[float] = []
    samples = iter([0.25, 0.80])

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    with PoliteClient(
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, content=b"ok")),
        delay_seconds=2.0,
        jitter_seconds=1.0,
        monotonic=lambda: now[0],
        sleep=sleep,
        rng=lambda: next(samples),
    ) as client:
        client.get("https://feed.example.com/a.xml")
        assert slept == []
        client.get("https://feed.example.com/b.xml")
        assert slept == [pytest.approx(2.25)]
        now[0] += 0.5
        client.ensure_host_policy("feed.example.com", delay_seconds=3.0, jitter_seconds=2.0)
        client.get("https://feed.example.com/c.xml")
        # target = 3.0 + 2.0 * 0.80 = 4.6; elapsed = 0.5 -> wait = 4.1
        assert slept == [pytest.approx(2.25), pytest.approx(4.1)]


def test_default_transport_rejects_private_addresses_at_connect_time() -> None:
    import httpcore

    from mi.collectors.http import _PublicSyncBackend

    with pytest.raises(httpcore.ConnectError, match="publicly routable"):
        _PublicSyncBackend().connect_tcp("127.0.0.1", 80)


def test_observers_count_redirect_and_retry_hops_before_status_errors() -> None:
    sent: list[str] = []
    received: list[int] = []

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": "/error"})
        return httpx.Response(503, text="unavailable")

    with (
        PoliteClient(
            delay_seconds=0,
            retries=0,
            transport=httpx.MockTransport(respond),
            on_request=sent.append,
            on_response=lambda r: received.append(r.status_code),
        ) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        client.get("https://example.org/start")
    assert sent == ["https://example.org/start", "https://example.org/error"]
    assert received == [302, 503]


def test_response_observer_can_stop_before_challenge_redirect() -> None:
    sent: list[str] = []

    def stop(response: httpx.Response) -> None:
        assert response.status_code == 302
        raise ValueError("stop at challenge")

    with (
        PoliteClient(
            delay_seconds=0,
            retries=0,
            transport=httpx.MockTransport(
                lambda r: httpx.Response(302, headers={"location": "/next"})
            ),
            on_request=sent.append,
            on_response=stop,
        ) as client,
        pytest.raises(ValueError, match="stop at challenge"),
    ):
        client.get("https://example.org/challenge")
    assert sent == ["https://example.org/challenge"]


@pytest.mark.parametrize("status", [200, 302, 503])
def test_http_challenge_stops_before_retry_or_redirect(status: int) -> None:
    from mi.collectors.challenge import BotChallengeError

    requests = []

    def respond(request):
        requests.append(str(request.url))
        return httpx.Response(
            status,
            text="<html><title>Just a moment...</title></html>",
            headers={"content-type": "text/html", "location": "/next"},
        )

    with (
        PoliteClient(delay_seconds=0, retries=3, transport=httpx.MockTransport(respond)) as client,
        pytest.raises(BotChallengeError),
    ):
        client.get("https://example.org/catalog")
    assert requests == ["https://example.org/catalog"]


def test_host_delay_cannot_be_shortened_by_variable_request_preparation_overhead() -> None:
    clock = [0.0]
    wire_times = []
    prepared = [False]

    def observe(url):
        if not prepared[0]:
            clock[0] += 0.2
            prepared[0] = True

    def respond(request):
        wire_times.append(clock[0])
        return httpx.Response(200, text="healthy")

    def sleep(seconds):
        clock[0] += seconds

    with PoliteClient(
        delay_seconds=5,
        retries=0,
        transport=httpx.MockTransport(respond),
        monotonic=lambda: clock[0],
        sleep=sleep,
        on_request=observe,
    ) as client:
        client.get("https://example.org/a")
        client.get("https://example.org/b")
    assert wire_times[1] - wire_times[0] >= 5
