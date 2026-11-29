"""Crawl config for the new access modes (no database)."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any

import pytest

from mi.collectors.sources import (
    SUPPORTED_ACCESS_MODES,
    CrawlConfig,
    SourceConfigError,
    collectable,
)

URL = "https://www.alfabank.ru/corporate/analytics/"
PIN = {
    "ca_bundle": "russian_trusted_root_ca",
    "domains": ["alfabank.ru", "*.alfabank.ru"],
    "fingerprints_sha256": ["ab" * 32],
    "provenance": "official distribution point",
}


def parse(config: dict[str, Any], url: str | None = URL) -> CrawlConfig:
    return CrawlConfig.from_config(config, url)


def test_all_four_collecting_modes_are_supported() -> None:
    assert sorted(SUPPORTED_ACCESS_MODES) == [
        "authenticated_manual",
        "public_browser",
        "public_cffi",
        "public_http",
    ]
    for mode, url in (
        ("public_http", URL),
        ("public_cffi", URL),
        ("public_browser", URL),
        ("authenticated_manual", "https://www.ft.com/markets"),
    ):
        assert parse({"access_mode": mode}, url).access_mode == mode


@pytest.mark.parametrize("mode", ["public_api", "imap", "telegram_mtproto", "manual_drop", "nope"])
def test_other_modes_remain_unsupported(mode: str) -> None:
    with pytest.raises(SourceConfigError, match="not supported"):
        parse({"access_mode": mode})


def test_uses_browser_only_for_the_rendering_modes() -> None:
    assert not parse({}).uses_browser and not parse({"access_mode": "public_cffi"}).uses_browser
    assert parse({"access_mode": "public_browser"}).uses_browser
    assert parse({"access_mode": "authenticated_manual"}, "https://www.wsj.com/x").uses_browser


def test_impersonate_defaults_and_is_cffi_only() -> None:
    assert parse({"access_mode": "public_cffi"}).impersonate == "chrome"
    assert parse({"access_mode": "public_cffi", "impersonate": "safari"}).impersonate == "safari"
    for mode in ("public_http", "public_browser"):
        with pytest.raises(SourceConfigError, match="impersonate"):
            parse({"access_mode": mode, "impersonate": "chrome"})


def test_browser_extract_options_are_parsed() -> None:
    cfg = parse(
        {"access_mode": "public_browser", "extract": {"discover_xhr": True, "disable_http2": 1}}
    )
    assert cfg.discover_xhr and cfg.disable_http2
    plain = parse({"access_mode": "public_browser"})
    assert not plain.discover_xhr and not plain.disable_http2


def test_authenticated_manual_needs_a_known_host_or_a_session_override() -> None:
    for host in ("www.wsj.com", "www.barrons.com", "www.ft.com", "sponsr.ru"):
        assert parse({"access_mode": "authenticated_manual"}, f"https://{host}/x")
    with pytest.raises(SourceConfigError, match="no known premium host"):
        parse({"access_mode": "authenticated_manual"}, "https://example.com/x")
    cfg = parse(
        {
            "access_mode": "authenticated_manual",
            "metadata": {"storage_state_path": "secrets/x.json"},
        },
        "https://example.com/x",
    )
    assert cfg.storage_state_path == "secrets/x.json"


def test_tls_trust_is_parsed_into_a_pin() -> None:
    cfg = parse({"access_mode": "public_browser", "tls_trust": PIN})
    assert cfg.tls_trust is not None and cfg.tls_trust.ca_bundle == "russian_trusted_root_ca"
    assert cfg.tls_trust.covers_host("www.alfabank.ru")
    assert parse({}).tls_trust is None


def test_tls_trust_works_for_every_supported_mode() -> None:
    for mode in ("public_http", "public_cffi", "public_browser"):
        assert parse({"access_mode": mode, "tls_trust": PIN}).tls_trust is not None
    cfg = parse(
        {
            "access_mode": "authenticated_manual",
            "tls_trust": {**PIN, "domains": ["ft.com", "*.ft.com"]},
        },
        "https://www.ft.com/x",
    )
    assert cfg.tls_trust is not None


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"tls_trust": "yes"}, "must be an object"),
        ({"tls_trust": {"ca_bundle": "x"}}, "invalid tls_trust"),
        ({"tls_trust": {**PIN, "extra": 1}}, "invalid tls_trust"),
        ({"tls_trust": {**PIN, "fingerprints_sha256": ["nothex"]}}, "invalid tls_trust"),
        ({"tls_trust": PIN, "verify_tls": False}, "verify_tls"),
        ({"tls_trust": PIN, "access_mode": "public_cffi", "verify_tls": False}, "verify_tls"),
        ({"tls_trust": {**PIN, "domains": ["other.ru"]}}, "does not cover"),
        (
            {"tls_trust": {**PIN, "domains": ["other.ru"]}, "access_mode": "public_cffi"},
            "does not cover",
        ),
    ],
)
def test_invalid_tls_trust_fails_closed(config: dict[str, Any], message: str) -> None:
    with pytest.raises(SourceConfigError, match=message):
        parse(config)


def test_public_http_fingerprint_is_unchanged_by_this_release() -> None:
    """Stored validators of existing sources must stay valid across the upgrade."""
    cfg = parse({"extract": {"link_allow": ["a.*"], "capture_articles": True}})
    legacy = hashlib.sha256(
        json.dumps(
            {
                "url": URL,
                "allow": ("a.*",),
                "deny": (),
                "capture": True,
                "reverse": False,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    assert cfg.fingerprint(URL) == legacy


def test_fingerprint_changes_with_access_mode_and_xhr_discovery() -> None:
    base = parse({}).fingerprint(URL)
    cffi = parse({"access_mode": "public_cffi"}).fingerprint(URL)
    browser = parse({"access_mode": "public_browser"}).fingerprint(URL)
    xhr = parse({"access_mode": "public_browser", "extract": {"discover_xhr": True}}).fingerprint(
        URL
    )
    assert len({base, cffi, browser, xhr}) == 4


@pytest.mark.parametrize("mode", sorted(SUPPORTED_ACCESS_MODES))
def test_supported_modes_are_collectable(mode: str) -> None:
    row = SimpleNamespace(enabled=True, url=URL, source_type="web", config={"access_mode": mode})
    assert collectable(row)


def test_collectable_still_excludes_other_modes_and_disabled_sources() -> None:
    def row(**kw: Any) -> Any:
        base = {"enabled": True, "url": URL, "source_type": "web", "config": {}}
        return SimpleNamespace(**{**base, **kw})

    assert collectable(row())
    assert not collectable(row(config={"access_mode": "public_api"}))
    assert not collectable(row(config={"access_mode": "imap"}))
    assert not collectable(row(enabled=False))
    assert not collectable(row(url=None))
    assert not collectable(row(source_type="telegram"))


REGISTRY_YAML = """
defaults: {language: en}
sources:
  - source_id: alfa_public
    display_name: Alfa public
    source_type: web
    access_mode: public_browser
    enabled: true
    base_url: https://alfabank.ru/corporate/investments/investanalytics/
    extract:
      discover_xhr: true
      disable_http2: true
      link_allow: ['.*\\.pdf']
    tls_trust:
      ca_bundle: russian_trusted_root_ca
      domains: [alfabank.ru, '*.alfabank.ru']
      fingerprints_sha256: ['D2:6D:2D:02:31:B7:C3:9F:92:CC:73:85:12:BA:54:10:35:19:E4:40:5D:68:B5:BD:70:3E:97:88:CA:8E:CF:31']
      provenance: official distribution point
  - source_id: imf_weo
    display_name: IMF WEO
    source_type: web
    access_mode: public_cffi
    impersonate: chrome
    enabled: true
    base_url: https://www.imf.org/en/publications/weo
  - source_id: ft_markets
    display_name: FT Markets
    source_type: web
    access_mode: authenticated_manual
    enabled: true
    base_url: https://www.ft.com/markets
    tags: [paywall]
  - source_id: crimson_sponsr
    display_name: Crimson on Sponsr
    source_type: web
    access_mode: authenticated_manual
    enabled: true
    base_url: https://sponsr.ru/crimson_analytics/
"""


def test_imported_registry_entries_are_accepted_by_the_collector() -> None:
    from mi.collectors.registry import build_rows

    rows = {r["slug"]: r for r in build_rows(REGISTRY_YAML)[0]}
    alfa = CrawlConfig.from_config(rows["alfa_public"]["config"], rows["alfa_public"]["url"])
    assert alfa.access_mode == "public_browser" and alfa.discover_xhr and alfa.disable_http2
    assert alfa.tls_trust is not None and alfa.tls_trust.ca_bundle == "russian_trusted_root_ca"
    imf = CrawlConfig.from_config(rows["imf_weo"]["config"], rows["imf_weo"]["url"])
    assert imf.access_mode == "public_cffi" and imf.impersonate == "chrome"
    for slug in ("ft_markets", "crimson_sponsr"):
        cfg = CrawlConfig.from_config(rows[slug]["config"], rows[slug]["url"])
        assert cfg.access_mode == "authenticated_manual"
    assert rows["ft_markets"]["license_class"].value == "premium"
