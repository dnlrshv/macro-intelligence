"""Premium session health probe and Telegram expiry/failure alerting."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from typer.testing import CliRunner

from mi.cli import app
from mi.collectors import browser as browser_mod
from mi.collectors.probe import (
    EXPIRY_WARNING_DAYS,
    MIN_PROBE_BODY_CHARS,
    PROBE_CONFIG_RELPATH,
    deliver_session_alerts,
    load_configured_probe_urls,
    probe_session,
    probe_sessions,
)
from mi.collectors.sessions import AUTH_COOKIES, SessionError, save_session
from mi.core.settings import Settings, get_settings

from .fake_playwright import FakeBrowser, FakeContext, World

runner = CliRunner()
NOW = 1_700_000_000.0
DOMAINS = {
    "wsj": ".wsj.com",
    "barrons": ".barrons.com",
    "ft": ".ft.com",
    "sponsr": "sponsr.ru",
}
TEST_PROBE_URLS = {
    "wsj": "https://www.wsj.com/economy/central-banking/fed-rates-outlook-12345678",
    "barrons": "https://www.barrons.com/articles/treasury-yields-bond-market-87654321",
    "ft": "https://www.ft.com/content/01234567-89ab-cdef-0123-456789abcdef",
    "sponsr": "https://sponsr.ru/crimsonanalytics/54321/weekly_macro_review/",
}


def _write_probe_config(data_root: Path, urls: Mapping[str, object] = TEST_PROBE_URLS) -> Path:
    cfg_path = data_root.joinpath(*PROBE_CONFIG_RELPATH)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(dict(urls)), encoding="utf-8")
    return cfg_path


def _full_article_html(
    title: str = "Deep macro analysis", *, extra_head: str = "", extra_body: str = ""
) -> str:
    paragraph = (
        "Central bank balance sheet normalization and sovereign issuance schedules continue "
        "to reshape term premia across developed fixed-income markets this quarter. "
    )
    body = " ".join(f"<p>{paragraph} Section {i}.</p>" for i in range(10))
    assert len(body) > MIN_PROBE_BODY_CHARS + 400
    return (
        f"<html><head><title>{title}</title>{extra_head}</head>"
        f"<body><article><h1>{title}</h1>{body}{extra_body}</article></body></html>"
    )


def _save_cookie(
    data_root: Path, source: str, *, days: float = 10.0, secret: str = "SYNTHETIC-COOKIE-VAL"
) -> None:
    cookie_name = AUTH_COOKIES[source]
    save_session(
        data_root,
        source,
        {
            "cookies": [
                {
                    "name": cookie_name,
                    "value": secret,
                    "domain": DOMAINS[source],
                    "path": "/",
                    "expires": NOW + days * 86_400.0,
                }
            ],
            "origins": [],
        },
    )


def test_probe_sessions_fetches_one_paywalled_article_per_session_and_passes_when_healthy(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World()
    _write_probe_config(data_root)
    for source, url in TEST_PROBE_URLS.items():
        _save_cookie(data_root, source, days=12.0)
        world.page(url, _full_article_html(f"{source.upper()} subscriber dispatch"))

    report = probe_sessions(data_root, now=NOW, playwright_factory=world.factory)
    assert report.ok is True
    assert report.alerting == []
    assert [r.source for r in report.results] == ["wsj", "barrons", "ft", "sponsr"]
    assert world.urls == [TEST_PROBE_URLS[s] for s in ("wsj", "barrons", "ft", "sponsr")]
    assert all(
        r.body_chars >= MIN_PROBE_BODY_CHARS and r.paywall_marker is None for r in report.results
    )

    token_loader = Mock(side_effect=AssertionError("should not load Telegram token when healthy"))
    monkeypatch.setattr("mi.telegram.config.load_token", token_loader)
    sent = deliver_session_alerts(report, settings=Settings(data_root=data_root))
    assert sent == 0
    token_loader.assert_not_called()


def test_barrons_probe_recovers_from_late_navigation(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from playwright.sync_api import Error

    from mi.collectors.browser import BrowserClient

    # The real probe constructs BrowserClient; remove only its inter-request jitter in this test.
    monkeypatch.setattr(BrowserClient, "_wait_for_host", lambda *_: None)
    world = World()
    url = TEST_PROBE_URLS["barrons"]
    _save_cookie(data_root, "barrons", days=12.0)
    world.page(
        url,
        _full_article_html("Barron's subscriber dispatch"),
        content_errors={0: Error("Page.content: the page is navigating and changing the content")},
    )
    result = probe_session(data_root, "barrons", url=url, now=NOW, playwright_factory=world.factory)
    assert result.ok and not result.alert_required
    assert result.body_chars >= MIN_PROBE_BODY_CHARS
    assert world.urls == [url]
    assert world.browsers[0].contexts[0].kwargs["storage_state"]["cookies"]
    assert world.stopped == 1


@pytest.mark.parametrize("stage", ["new_page", "new_context"])
def test_creation_timeout_reports_failure_and_continues_probing(
    data_root: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    from playwright.sync_api import sync_playwright

    from mi.collectors.browser import BrowserClient

    world = World()
    _write_probe_config(data_root)
    for source in ("barrons", "ft"):
        _save_cookie(data_root, source, days=12.0)
        world.page(TEST_PROBE_URLS[source], _full_article_html())

    def client_factory(info, url):
        return BrowserClient(
            browser_mod.BrowserSettings(
                data_root=data_root,
                headed=True,
                storage_state=info.state,
                delay_seconds=0,
                settle_ms=0,
                timeout_seconds=0.05,
            ),
            playwright_factory=world.factory,
        )

    target = FakeContext if stage == "new_page" else FakeBrowser
    original = getattr(target, stage)
    with sync_playwright() as playwright:
        monkeypatch.setattr(target, "_sync", lambda self, coro: playwright._sync(coro))

        def create(self, **kwargs):
            if world.started == 1:
                return self._sync(asyncio.sleep(0.8))
            return original(self, **kwargs)

        monkeypatch.setattr(target, stage, create)
        report = probe_sessions(
            data_root,
            sources=("barrons", "ft"),
            now=NOW,
            client_factory=client_factory,
        )
    failed, healthy = report.results
    assert not failed.ok and failed.alert_required
    assert failed.source == "barrons" and failed.url == TEST_PROBE_URLS["barrons"]
    assert "deadline exceeded" in failed.reason
    assert healthy.source == "ft" and healthy.ok and not healthy.alert_required
    assert report.alerting == [failed]
    assert world.urls == [TEST_PROBE_URLS["ft"]]
    assert world.started == world.stopped == 2
    assert all(browser.closed for browser in world.browsers)


def test_probe_rejects_short_teaser_stub_without_paywall_markers(data_root: Path) -> None:
    world = World()
    _write_probe_config(data_root)
    _save_cookie(data_root, "ft", days=15.0)
    world.page(
        TEST_PROBE_URLS["ft"],
        "<html><body><article><h1>Brief headline</h1><p>Short teaser paragraph only.</p></article></body></html>",
    )
    res = probe_session(data_root, "ft", now=NOW, playwright_factory=world.factory)
    assert res.ok is False
    assert res.alert_required is True
    assert res.body_chars < MIN_PROBE_BODY_CHARS
    assert "short" in (res.reason or "").lower()


@pytest.mark.parametrize(
    ("source", "extra_body"),
    [
        (
            "wsj",
            "<div class='snippet-promotion'>Continue reading your article with a WSJ subscription.</div>",
        ),
        (
            "ft",
            "<section data-testid='paywall-barrier'><p>Subscribe to read this article.</p></section>",
        ),
        ("sponsr", "<div class='sponsr-paywall'>Оформите подписку, чтобы читать полностью</div>"),
    ],
)
def test_probe_rejects_long_article_containing_paywall_markers(
    data_root: Path, source: str, extra_body: str
) -> None:
    world = World()
    _write_probe_config(data_root)
    _save_cookie(data_root, source, days=15.0)
    world.page(TEST_PROBE_URLS[source], _full_article_html("Long stub", extra_body=extra_body))
    res = probe_session(data_root, source, now=NOW, playwright_factory=world.factory)
    assert res.body_chars >= MIN_PROBE_BODY_CHARS
    assert res.paywall_marker is not None
    assert res.ok is False
    assert res.alert_required is True


def test_probe_accepts_full_subscriber_article_with_jsonld_metadata(data_root: Path) -> None:
    world = World()
    _write_probe_config(data_root)
    _save_cookie(data_root, "wsj", days=15.0)
    ld_json = '<script type="application/ld+json">{"@type":"NewsArticle","isAccessibleForFree":false}</script>'
    world.page(
        TEST_PROBE_URLS["wsj"], _full_article_html("Subscriber full text", extra_head=ld_json)
    )
    res = probe_session(data_root, "wsj", now=NOW, playwright_factory=world.factory)
    assert res.ok is True
    assert res.alert_required is False


@pytest.mark.parametrize(
    ("days_remaining", "expect_ok", "expect_alert"),
    [
        (EXPIRY_WARNING_DAYS, True, True),
        (1.25, True, True),
        (EXPIRY_WARNING_DAYS + 0.1, True, False),
        (-0.2, False, True),
    ],
)
def test_probe_alerts_when_cookie_has_three_days_or_fewer_remaining(
    data_root: Path, days_remaining: float, expect_ok: bool, expect_alert: bool
) -> None:
    world = World()
    _write_probe_config(data_root)
    _save_cookie(data_root, "barrons", days=days_remaining)
    world.page(TEST_PROBE_URLS["barrons"], _full_article_html("Barron's cover story"))
    res = probe_session(data_root, "barrons", now=NOW, playwright_factory=world.factory)
    assert res.ok is expect_ok
    assert res.alert_required is expect_alert
    if days_remaining <= 0:
        assert world.urls == []  # expired session refused before opening browser


def test_probe_failures_never_leak_cookies_or_url_credentials(data_root: Path) -> None:
    secret_cookie = "SYNTHETIC-SESSION-COOKIE-999"
    secret_url = "https://reader:SYNTHETIC-URL-PASS@www.ft.com/content/probe?token=SYNTHETIC-TOK"
    _save_cookie(data_root, "ft", days=10.0, secret=secret_cookie)
    world = World()
    world.page(
        secret_url,
        error=f"net::ERR_ABORTED at {secret_url}\nCall log:\n  - cookie: FTSession_s={secret_cookie}",
    )
    res = probe_session(data_root, "ft", url=secret_url, now=NOW, playwright_factory=world.factory)
    assert res.ok is False and res.alert_required is True
    serialized = json.dumps(res.to_dict()) + " " + (res.alert_line() or "")
    for secret in (secret_cookie, "SYNTHETIC-URL-PASS", "SYNTHETIC-TOK"):
        assert secret not in serialized


def test_probe_cli_delivers_alerts_via_telegram_alert_path(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World()
    _write_probe_config(data_root)
    _save_cookie(data_root, "wsj", days=2.0)  # <= 3 days remaining -> alert!
    _save_cookie(data_root, "ft", days=10.0)
    world.page(TEST_PROBE_URLS["wsj"], _full_article_html("WSJ full article"))
    world.page(
        TEST_PROBE_URLS["ft"], "<html><body><p>Subscribe to read</p></body></html>"
    )  # stub -> fail!
    monkeypatch.setattr(browser_mod, "default_playwright", world.factory)
    monkeypatch.setattr("mi.collectors.probe._default_now", lambda: NOW)

    config = SimpleNamespace(owner_id="owner", allowed_chat_ids=frozenset({101, 202}))
    api = Mock()
    api.__enter__ = Mock(return_value=api)
    api.__exit__ = Mock(return_value=None)
    bot_api = Mock(return_value=api)
    token_loader = Mock(return_value="tok")
    monkeypatch.setattr("mi.telegram.config.TelegramSettings", lambda: config)
    monkeypatch.setattr("mi.telegram.config.load_token", token_loader)
    monkeypatch.setattr("mi.telegram.api.BotAPI", bot_api)

    result = runner.invoke(app, ["collect", "probe-sessions", "--source", "wsj", "--source", "ft"])
    # Exit 1 because ft failed its probe, after delivering the alert to both configured chats.
    assert result.exit_code == 1, result.output
    assert [c.args[0] for c in api.send_text.call_args_list] == [101, 202]
    sent_text = api.send_text.call_args_list[0].args[1]
    assert "wsj" in sent_text and "ft" in sent_text
    token_loader.assert_called_once()

    # --no-send --json evaluates without touching Telegram credentials:
    api.send_text.reset_mock()
    token_loader.reset_mock()
    json_res = runner.invoke(
        app, ["collect", "probe-sessions", "--source", "wsj", "--no-send", "--json"]
    )
    assert json_res.exit_code == 0, json_res.output
    payload = json.loads(json_res.output)
    assert payload["ok"] is True
    assert len(payload["alerting"]) == 1 and payload["alerting"][0]["source"] == "wsj"
    token_loader.assert_not_called()
    api.send_text.assert_not_called()


def test_probe_cli_refuses_unguarded_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MI_ALLOW_ANY_DATA_ROOT", raising=False)
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path / "internal_disk"))
    get_settings.cache_clear()
    try:
        result = runner.invoke(app, ["collect", "probe-sessions", "--no-send"])
        assert result.exit_code == 2
        assert "data root refused" in result.output
    finally:
        get_settings.cache_clear()


def test_probe_without_configured_urls_fails_closed_without_fetching_placeholders(
    data_root: Path,
) -> None:
    """Regression: probe must not ship synthetic placeholder URLs (e.g. sponsr macro_probe/post_1);
    without session_probes.yaml or --url, probing fails closed without navigating anywhere."""
    world = World()
    for source in AUTH_COOKIES:
        _save_cookie(data_root, source, days=12.0)

    report = probe_sessions(data_root, now=NOW, playwright_factory=world.factory)
    assert world.urls == []
    assert report.ok is False
    assert [r.source for r in report.alerting] == ["wsj", "barrons", "ft", "sponsr"]
    assert all("no probe url configured" in (r.reason or "").lower() for r in report.results)
    assert all(r.days_remaining == pytest.approx(12.0) for r in report.results)


def test_probe_config_rejects_invalid_or_escaping_urls_and_alerts_on_cli(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = World()
    _save_cookie(data_root, "sponsr", days=12.0)
    _save_cookie(data_root, "ft", days=12.0)
    monkeypatch.setattr(browser_mod, "default_playwright", world.factory)
    monkeypatch.setattr("mi.collectors.probe._default_now", lambda: NOW)

    config = SimpleNamespace(owner_id="owner", allowed_chat_ids=frozenset({101}))
    api = Mock()
    api.__enter__ = Mock(return_value=api)
    api.__exit__ = Mock(return_value=None)
    monkeypatch.setattr("mi.telegram.config.TelegramSettings", lambda: config)
    monkeypatch.setattr("mi.telegram.config.load_token", Mock(return_value="tok"))
    monkeypatch.setattr("mi.telegram.api.BotAPI", Mock(return_value=api))

    # Unconfigured CLI run exits 1 and delivers [FAILED] alerts without opening a browser:
    unconf = runner.invoke(app, ["collect", "probe-sessions", "--source", "sponsr"])
    assert unconf.exit_code == 1, unconf.output
    assert world.urls == []
    assert api.send_text.call_count == 1
    assert "[FAILED] sponsr" in api.send_text.call_args.args[1]
    assert "no probe URL configured" in api.send_text.call_args.args[1]

    # Invalid URL shapes in session_probes.yaml are rejected:
    for bad_cfg, expected_msg in [
        ({"sponsr": "https://sponsr.ru/"}, "article path"),
        ({"ft": "https://www.wsj.com/articles/wrong-host"}, "must belong to 'ft'"),
        ({"wsj": "file:///etc/passwd"}, "http or https"),
        ({"nyt": "https://www.nytimes.com/2026/01/01/macro.html"}, "unknown premium source"),
    ]:
        _write_probe_config(data_root, bad_cfg)
        with pytest.raises(SessionError, match=expected_msg):
            load_configured_probe_urls(data_root)

    # Symlinked session_probes.yaml escaping data_root is refused fail-closed:
    outside = tmp_path / "outside_probes.yaml"
    outside.write_text(yaml.safe_dump(TEST_PROBE_URLS), encoding="utf-8")
    cfg_path = data_root.joinpath(*PROBE_CONFIG_RELPATH)
    cfg_path.unlink()
    cfg_path.symlink_to(outside)
    with pytest.raises(SessionError):
        load_configured_probe_urls(data_root)
    res = probe_session(data_root, "ft", now=NOW, playwright_factory=world.factory)
    assert res.ok is False and res.alert_required is True
    assert world.urls == []
