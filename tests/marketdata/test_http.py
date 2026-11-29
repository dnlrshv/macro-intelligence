import httpx
import pytest

from mi.marketdata import HttpFetcher, MarketDataError, RateLimiter


def make(handler, **kw):
    sleeps: list[float] = []
    f = HttpFetcher(
        httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=sleeps.append,
        **kw,
    )
    return f, sleeps


def test_retries_5xx_with_exponential_backoff_then_succeeds():
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(503) if len(calls) < 3 else httpx.Response(200, text="ok")

    f, sleeps = make(handler, backoff_base=1.0)
    assert f.get("https://x.test/").text == "ok"
    assert len(calls) == 3
    assert sleeps == [1.0, 2.0]


def test_retry_after_header_is_honoured_and_capped():
    n = []

    def handler(req):
        n.append(1)
        if len(n) == 1:
            return httpx.Response(429, headers={"Retry-After": "7"})
        if len(n) == 2:
            return httpx.Response(429, headers={"Retry-After": "9999"})
        return httpx.Response(200, text="ok")

    f, sleeps = make(handler, backoff_max=30.0)
    f.get("https://x.test/")
    assert sleeps == [7.0, 30.0]


def test_gives_up_after_max_retries():
    f, sleeps = make(lambda req: httpx.Response(500), max_retries=2)
    with pytest.raises(MarketDataError, match="3 attempts"):
        f.get("https://x.test/")
    assert len(sleeps) == 2


def test_client_errors_are_not_retried():
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(404)

    f, sleeps = make(handler)
    with pytest.raises(MarketDataError, match="404"):
        f.get("https://x.test/")
    assert len(calls) == 1 and sleeps == []


def test_transport_errors_are_retried():
    calls = []

    def handler(req):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("boom")
        return httpx.Response(200, text="ok")

    f, _ = make(handler)
    assert f.get("https://x.test/").text == "ok"
    assert len(calls) == 2


def test_rate_limiter_spaces_calls():
    t = [100.0]
    sleeps: list[float] = []

    def sleep(s):
        sleeps.append(s)
        t[0] += s

    rl = RateLimiter(2.0, clock=lambda: t[0], sleep=sleep)
    rl.wait()  # first call is free
    rl.wait()
    t[0] += 5  # idle longer than the interval: no wait
    rl.wait()
    rl.wait()
    assert sleeps == [2.0, 2.0]


def test_fetcher_applies_rate_limit_between_requests():
    t = [0.0]
    sleeps: list[float] = []

    def sleep(s):
        sleeps.append(s)
        t[0] += s

    f = HttpFetcher(
        httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200))),
        limiter=RateLimiter(1.5, clock=lambda: t[0], sleep=sleep),
    )
    f.get("https://x.test/")
    f.get("https://x.test/")
    assert sleeps == [1.5]


def test_get_json_non_json_body_raises_market_data_error():
    f, _ = make(lambda req: httpx.Response(200, text="<html>nope</html>"))
    with pytest.raises(MarketDataError, match="not JSON"):
        f.get_json("https://x.test/a")
    f, _ = make(lambda req: httpx.Response(200, json={"a": 1}))
    assert f.get_json("https://x.test/a") == {"a": 1}


def test_close_and_context_manager_release_owned_client_only():
    with HttpFetcher() as owned:
        pass
    assert owned.client.is_closed
    injected = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    HttpFetcher(injected).close()
    assert not injected.is_closed
    injected.close()


def test_adapter_context_manager_closes_fetcher():
    from mi.marketdata import YahooAdapter

    with YahooAdapter() as a:
        client = a.fetcher.client
    assert client.is_closed
