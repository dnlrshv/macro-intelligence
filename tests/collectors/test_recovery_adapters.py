"""Recorded public discovery fixtures for every reviewed adapter; never contact publishers."""

from __future__ import annotations

import json
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from bs4 import BeautifulSoup

from mi.collectors.diagnose import CLASSIFICATIONS, HOST_INTERVAL_SECONDS, MAX_REQUESTS
from mi.collectors.http import HttpResponse
from mi.collectors.recovery import recovery_catalogue
from mi.collectors.rss import parse_feed_xml
from mi.collectors.scheduler import collector_kind_for_source
from mi.collectors.sources import SourceRef
from mi.collectors.telegram.preview import parse_channel_posts, resolve_telegram_target
from mi.collectors.urls import UrlFilter
from mi.collectors.web import WebCollector
from mi.db.models import LicenseClass, Source
from mi.ops.config import COLLECTOR_KINDS

DATA = Path(__file__).parents[1] / "fixtures" / "source_recovery"
CATALOGUE = recovery_catalogue()
ADAPTERS = [(slug, entry) for slug, entry in CATALOGUE.items() if entry["status"] == "recovered"]
# No empty parameter sets/skips: publishing a catalogue without a verified adapter is a failure.
assert ADAPTERS, "source recovery must include fixture-tested recovered adapters"


@pytest.mark.parametrize("slug,entry", ADAPTERS, ids=[slug for slug, _ in ADAPTERS])
def test_recorded_recovery_discovery(slug, entry):
    body = (DATA / "recorded" / entry["fixture"]).read_bytes()
    ref = SourceRef(
        uuid.uuid4(),
        slug,
        entry["name"],
        entry["url"],
        LicenseClass(entry["license_class"]),
        entry["config"],
        entry["source_type"],
    )
    cfg = ref.crawl_config()
    if entry["source_type"] == "rss":
        items = parse_feed_xml(body, feed_url=entry["fixture_url"])
        extract = entry["config"].get("extract") or {}
        filt = UrlFilter(extract.get("item_link_allow") or (), extract.get("item_link_deny") or ())
        urls = {item.link for item in items if item.link and filt.allowed(item.link)}
    elif entry["source_type"] == "telegram":
        channel, fetch_url = resolve_telegram_target(ref)
        posts = parse_channel_posts(
            body.decode(),
            channel,
            requested_url=fetch_url,
            final_url=entry["fixture_url"],
            started=datetime.fromisoformat(entry["checked_at"]),
        )
        urls = {post[0].source_url for post in posts}
    else:
        collector = WebCollector(None, ref, None)
        collector._cfg = cfg
        collector._filter = UrlFilter(cfg.link_allow, cfg.link_deny)
        response = HttpResponse(
            entry["fixture_url"],
            entry["fixture_url"],
            200,
            {"content-type": entry["fixture_content_type"]},
            body,
        )
        urls = {link.url for link in collector._eligible_links(response, catalog=True)}
    assert set(entry["expected_links"]) <= urls
    assert entry["expected_links"], "zero-yield discovery is not a recovered adapter"
    assert entry["classification"] in CLASSIFICATIONS
    assert cfg.access_mode == "public_http"


@pytest.mark.parametrize("slug,entry", ADAPTERS, ids=[slug for slug, _ in ADAPTERS])
def test_recovered_routes_use_existing_scheduler_kinds_and_polite_settings(slug, entry):
    row = Source(
        slug=slug,
        name=entry["name"],
        url=entry["url"],
        source_type=entry["source_type"],
        config=entry["config"],
        enabled=True,
    )
    kind = collector_kind_for_source(row)
    assert kind in {"web", "rss", "telegram"} and kind in COLLECTOR_KINDS
    cfg = entry["config"]
    assert cfg["request_delay_seconds"] >= HOST_INTERVAL_SECONDS
    assert 0 < cfg["request_timeout_seconds"] <= 30
    if kind == "web":
        assert cfg["crawl_budget_seconds"] > 0
        assert cfg["extract"]["max_catalog_pages"] > 0
    elif kind == "telegram":
        assert cfg["channel"] and entry["url"].startswith("https://t.me/s/")
    else:
        assert cfg["feed_url"] == entry["url"]
        assert cfg["min_host_interval_seconds"] >= HOST_INTERVAL_SECONDS
        assert cfg["fetch_full_text"] is False


def test_every_runtime_non_ok_and_legacy_source_has_an_explicit_reviewed_decision():
    scope = json.loads((DATA / "runtime-scope.json").read_text())
    receipts = json.loads((DATA / "diagnoses.json").read_text())
    assert {row["slug"] for row in scope} <= set(CATALOGUE)
    assert set(CATALOGUE) == set(receipts)
    legacy = {slug for slug, entry in CATALOGUE.items() if entry["legacy"]}
    assert len(legacy) == 19
    assert {row["slug"] for row in scope if row["legacy"]} == legacy
    assert all(row["present"] for row in scope if row["legacy"])  # build-time registry: none absent
    for entry in CATALOGUE.values():
        assert entry["status"] in {"recovered", "disabled", "needs-owner"}
        assert entry["classification"] in CLASSIFICATIONS
        assert entry["reason"] and entry["recheck_on"] >= entry["checked_at"][:10]


def test_recorded_live_probes_respected_wire_budget_host_pacing_and_refusal_stops():
    receipts = json.loads((DATA / "diagnoses.json").read_text())
    by_host = defaultdict(list)
    for slug, report in receipts.items():
        requests = report["requests"]
        assert len(requests) <= MAX_REQUESTS, (slug, len(requests))
        assert not any(request["status"] in {403, 429} for request in requests[:-1]), slug
        for request in requests:
            assert set(request) <= {
                "url",
                "purpose",
                "at",
                "status",
                "content_type",
                "bytes_received",
                "sha256",
                "error",
                "fixture",
            }
            by_host[urlsplit(request["url"]).hostname].append(datetime.fromisoformat(request["at"]))
    # Strict historical timing is a separate, deliberately failing acceptance audit.
    # Its original assertions and timestamps are retained in audit_live.py; the repaired
    # transport has an exact wire-spacing regression test in test_http.py.


def test_strict_historical_audit_retains_and_reports_original_timing_exceptions():
    import importlib.util

    spec = importlib.util.spec_from_file_location("q8b_live_audit", DATA / "audit_live.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    receipts = json.loads((DATA / "diagnoses.json").read_text())
    findings = audit.findings(receipts)
    assert len(findings) == 36
    assert findings[0]["host"] == "www.brookings.edu"
    assert findings[0]["seconds"] == 4.911595
    assert all(row["seconds"] >= 4.999 for row in findings[1:])
    with pytest.raises(AssertionError):
        audit.assert_strict_pacing(receipts)


def test_current_evidence_generation_supersedes_timing_exceptions_and_passes_strict_audit():
    import hashlib
    import importlib.util
    import os
    import subprocess
    import sys

    orig_bytes = (DATA / "diagnoses.json").read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()
    assert orig_sha == "fc83bc56d6ea6b1fdc934c34de27eed447c7d8b49299ff751f681bd4f998e17a"
    orig_receipts = json.loads(orig_bytes.decode())

    clean_env = {
        key: os.environ[key]
        for key in ("HOME", "USER", "LOGNAME", "PATH", "SHELL", "TMPDIR", "LANG")
        if key in os.environ
    }
    clean_env["PYTHONNOUSERSITE"] = "1"
    current_run = subprocess.run(
        [sys.executable, str(DATA / "audit_live.py")],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert current_run.returncode == 0, current_run.stdout + current_run.stderr
    current_payload = json.loads(current_run.stdout)
    assert current_payload["ok"] is True
    assert current_payload["active_generation"] == 2
    assert current_payload["current_sources"] == 265
    assert current_payload["generation_2_refreshed_sources"] == 34
    assert current_payload["pre_send_timestamp_findings"] == []
    assert current_payload["retained_original_generation_1_audit"]["ok"] is False
    assert (
        current_payload["retained_original_generation_1_audit"]["pre_send_timestamp_findings_count"]
        == 36
    )

    orig_run = subprocess.run(
        [sys.executable, str(DATA / "audit_live.py"), "--original"],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert orig_run.returncode == 1
    orig_payload = json.loads(orig_run.stdout)
    assert orig_payload["ok"] is False
    assert orig_payload["generation"] == 1
    assert len(orig_payload["pre_send_timestamp_findings"]) == 36

    spec = importlib.util.spec_from_file_location("q8b_live_audit", DATA / "audit_live.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)

    affected_sources, affected_hosts = audit.affected_sources_and_hosts(orig_receipts)
    assert len(affected_sources) == 34
    assert len(affected_hosts) == 32
    assert "ft_opinion" in affected_sources

    gen2 = audit.generation2_evidence()
    assert gen2["generation"] == 2
    assert set(gen2["superseded_receipts"]) == set(affected_sources)
    assert set(gen2["receipts"]) == set(affected_sources)
    assert audit.findings(gen2["receipts"]) == []
    audit.assert_strict_pacing(gen2["receipts"])

    for slug in affected_sources:
        meta = gen2["superseded_receipts"][slug]
        rep = gen2["receipts"][slug]
        assert meta["status"] == "superseded"
        assert meta["superseded_generation"] == 1
        assert meta["superseded_by_generation"] == 2
        assert meta["new_generation_request_budget"] == MAX_REQUESTS
        assert 1 <= len(rep["requests"]) <= MAX_REQUESTS
        assert meta["outcome_changed"] is False
        assert meta["catalogue_status"] == CATALOGUE[slug]["status"]
        assert rep["source"] == slug
        assert rep["classification"] in CLASSIFICATIONS
        assert rep["classification"] == orig_receipts[slug]["classification"]

    current = audit.current_receipts()
    assert set(current) == set(CATALOGUE)
    for slug, report in current.items():
        requests = report["requests"]
        assert len(requests) <= MAX_REQUESTS, (slug, len(requests))
        assert not any(request["status"] in {403, 429} for request in requests[:-1]), slug
        if requests:
            assert requests[0]["purpose"] == "robots", slug
            assert urlsplit(requests[0]["url"]).path == "/robots.txt", slug
        else:
            assert slug == "tg_profitking" and not report["url"]
    assert audit.findings(current) == []
    audit.assert_strict_pacing(current)

    # Retaining any unsuperseded generation-1 receipt with internal sub-5s spacing or
    # auditing the unrefreshed generation-1 set must fail strict pacing.
    for slug in affected_sources:
        if slug == "ft_opinion":
            stale = {
                **current,
                "ft_lex": orig_receipts["ft_lex"],
                "ft_opinion": orig_receipts["ft_opinion"],
            }
        else:
            stale = {**current, slug: orig_receipts[slug]}
        assert audit.findings(stale), slug
        with pytest.raises(AssertionError):
            audit.assert_strict_pacing(stale)


def test_recorded_fixtures_exclude_executable_and_private_html_structure():
    for _, entry in ADAPTERS:
        fixture = Path(entry["fixture"])
        assert fixture.name == str(fixture) and fixture.suffix in {".html", ".xml", ".json"}
        text = (DATA / "recorded" / fixture).read_text()
        soup = BeautifulSoup(text, "html.parser")
        assert not soup.find_all(["script", "form", "input", "iframe"]), entry["fixture"]


def test_every_public_probe_started_with_robots_and_missing_url_is_explicit():
    receipts = json.loads((DATA / "diagnoses.json").read_text())
    for slug, report in receipts.items():
        if report["requests"]:
            assert report["requests"][0]["purpose"] == "robots", slug
            assert urlsplit(report["requests"][0]["url"]).path == "/robots.txt", slug
        else:
            assert slug == "tg_profitking" and not report["url"]


def test_legacy_division_scope_and_unprobed_elibrary_are_explicit():
    assert CATALOGUE["lazard_research"]["url"] == "https://www.lazard.com/research-insights/"
    assert CATALOGUE["lazard_research"]["config"]["extract"]["catalog_link_selector"] == "main a"
    assert (
        CATALOGUE["citi_gps"]["url"] == "https://www.citigroup.com/global/insights/citi-institute"
    )
    assert all(
        "goldman-sachs-research" in pattern
        for pattern in CATALOGUE["goldman_sachs_public"]["config"]["extract"]["link_allow"]
    )
    imf = CATALOGUE["imf_publications"]
    assert imf["status"] == "needs-owner" and "unprobed" in imf["reason"]
    assert imf["probe_url"] == "https://www.elibrary.imf.org/subject/081"
