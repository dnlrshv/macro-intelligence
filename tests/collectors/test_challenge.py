"""Bot-challenge detection against recorded challenge shells."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from mi.collectors.challenge import BotChallengeError, detect_bot_challenge

DATA = Path(__file__).parent / "data" / "challenges"


def load(name: str) -> str:
    return (DATA / f"{name}.html").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("fixture", "status", "vendor"),
    [
        ("cloudflare", 403, "cloudflare"),
        ("cloudflare", 200, "cloudflare"),
        ("datadome", 403, "datadome"),
        ("perimeterx", 403, "perimeterx"),
        ("servicepipe", 200, "servicepipe"),
        ("incapsula", 200, "imperva"),
        ("akamai", 403, "akamai"),
        ("generic", 429, "generic"),
        ("generic", 200, "generic"),
    ],
)
def test_challenge_shells_are_detected(fixture: str, status: int, vendor: str) -> None:
    assert detect_bot_challenge(status, load(fixture)) == vendor


@pytest.mark.parametrize(
    "fixture", ["healthy_article_mentions_captcha", "healthy_cloudflare_beacon"]
)
def test_healthy_pages_are_not_challenges(fixture: str) -> None:
    assert detect_bot_challenge(200, load(fixture)) is None


def test_cloudflare_mitigation_header_alone_is_a_challenge() -> None:
    assert detect_bot_challenge(403, "<html></html>", {"CF-Mitigated": "challenge"}) == "cloudflare"


def test_datadome_header_counts_only_on_a_refusal_status() -> None:
    assert detect_bot_challenge(401, "<html></html>", {"x-datadome": "protected"}) == "datadome"
    assert (
        detect_bot_challenge(200, "<html><p>fine</p></html>", {"x-datadome": "protected"}) is None
    )


def test_an_empty_or_plain_error_page_is_not_a_challenge() -> None:
    assert (
        detect_bot_challenge(404, "<html><title>Not Found</title><p>No such page</p></html>")
        is None
    )
    assert detect_bot_challenge(200, "") is None


def test_error_is_an_httpx_error_carrying_the_vendor() -> None:
    err = BotChallengeError("cloudflare", "https://x.test/a", 403)
    assert isinstance(err, httpx.HTTPError)
    assert err.vendor == "cloudflare" and "cloudflare" in str(err) and "403" in str(err)


def test_servicepipe_rotated_captcha_and_request_ip_block_are_detected() -> None:
    fixture_dir = Path(__file__).resolve().parents[1] / "fixtures" / "edisclosure"
    rotated_html = (fixture_dir / "servicepipe_rotated_captcha_2026-09-30.html").read_text(
        encoding="utf-8"
    )
    assert detect_bot_challenge(200, rotated_html) == "servicepipe"
    forbidden_html = (
        '<html><body><h1>403 Forbidden</h1><span id="REQUEST-IP">1.2.3.4</span></body></html>'
    )
    assert detect_bot_challenge(403, forbidden_html) == "servicepipe"


def test_passive_servicepipe_script_or_article_mention_is_not_a_challenge() -> None:
    healthy_with_vendor_script = (
        "<html><head><title>Карточка компании</title>"
        '<script src="https://servicepipe.ru/static/sp-agent.js"></script>'
        '<script src="https://servicepipe.tech/metrics.js"></script>'
        "</head><body><p>Обычная страница раскрытия информации эмитента.</p></body></html>"
    )
    assert detect_bot_challenge(200, healthy_with_vendor_script) is None

    filing_mentioning_vendor = (
        "<html><head><title>Сообщение о существенном факте</title></head><body>"
        "<p>2. Содержание сообщения: Эмитент заключил договор на защиту от DDoS-атак "
        "с ООО «Сервиспайп» (домены servicepipe.ru и servicepipe.tech).</p>"
        "</body></html>"
    )
    assert detect_bot_challenge(200, filing_mentioning_vendor) is None
