"""All probes use MockTransport and a fake clock; no upstream network in tests."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import httpx
import pytest

from mi.collectors.diagnose import (
    CLASSIFICATIONS,
    MAX_REQUESTS,
    Diagnoser,
    Diagnosis,
    record_diagnosis,
    sanitize_sample,
)
from mi.collectors.sources import SourceRef
from mi.core.guard import DataRootError
from mi.core.settings import Settings
from mi.db.models import LicenseClass

FIXTURES = Path(__file__).parents[1] / "fixtures" / "source_recovery" / "synthetic"
BASE = "https://research.example"


def source(url=BASE + "/catalog", *, slug="research", config=None, source_type="web"):
    return SourceRef(uuid.uuid4(), slug, slug, url, LicenseClass.PUBLIC, config or {}, source_type)


class ProbeSite:
    def __init__(self, routes=None):
        self.time = 0.0
        self.sent = []
        self.routes = {BASE + "/robots.txt": (200, "User-agent: *\nAllow: /"), **(routes or {})}

    def respond(self, request):
        self.sent.append((str(request.url), self.time))
        val = self.routes.get(str(request.url), (404, "missing"))
        if isinstance(val, Exception):
            raise val
        status, body, *headers = val
        return httpx.Response(
            status, text=body, headers=headers[0] if headers else {"content-type": "text/html"}
        )

    def sleep(self, seconds):
        self.time += seconds

    def client(self):
        return Diagnoser(
            transport=httpx.MockTransport(self.respond),
            sleep=self.sleep,
            monotonic=lambda: self.time,
            validate_destination=lambda url: None,
        )


def test_diagnose_discovers_feed_after_robots_and_records_sanitized_evidence():
    site = ProbeSite(
        {
            BASE + "/catalog": (200, (FIXTURES / "catalog.html").read_text()),
            BASE + "/feed.xml": (
                200,
                (FIXTURES / "feed.xml").read_text(),
                {"content-type": "application/rss+xml", "set-cookie": "SECRET"},
            ),
        }
    )
    with site.client() as probe:
        report = probe.diagnose(source())
    assert report.classification == "feed_or_sitemap_available"
    assert report.route == BASE + "/feed.xml"
    assert [r.purpose for r in report.requests] == ["robots", "catalog", "discovery"]
    assert [t for _, t in site.sent] == [0, 5, 10]
    assert "SECRET" not in json.dumps(report.to_dict()) + str(report.samples)
    assert all(r.sha256 and r.status == 200 for r in report.requests)


def test_shared_diagnoser_paces_same_host_across_sources():
    site = ProbeSite({BASE + "/catalog": (200, "<html></html>")})
    with site.client() as probe:
        probe.diagnose(source())
        probe.diagnose(source(slug="second"))
    assert [t for _, t in site.sent] == [0, 5, 10, 15]


def test_robots_crawl_delay_is_respected():
    site = ProbeSite(
        {
            BASE + "/robots.txt": (200, "User-agent: *\nAllow: /\nCrawl-delay: 12"),
            BASE + "/catalog": (200, ""),
        }
    )
    with site.client() as probe:
        probe.diagnose(source())
    assert [t for _, t in site.sent] == [0, 12]


@pytest.mark.parametrize(
    "robot",
    [(200, "User-agent: *\nDisallow: /"), (503, "unavailable"), (200, "<html>blocked</html>")],
)
def test_robots_denial_or_unavailability_fails_closed(robot):
    site = ProbeSite({BASE + "/robots.txt": robot})
    with site.client() as probe:
        report = probe.diagnose(source(), candidates=[BASE + "/feed.xml"])
    assert len(site.sent) == 1
    assert report.classification == "dead"
    assert "robots.txt" in report.reason


def test_robots_missing_allows_catalog():
    site = ProbeSite({BASE + "/robots.txt": (404, ""), BASE + "/catalog": (200, "")})
    with site.client() as probe:
        report = probe.diagnose(source())
    assert len(site.sent) == 2
    assert report.classification == "layout_changed"


@pytest.mark.parametrize(
    "at_robots,status", [(True, 200), (False, 302), (False, 503), (False, 200)]
)
def test_first_challenge_stops_even_before_redirect_and_never_retries(at_robots, status):
    challenge = "<html><title>Just a moment...</title><script>cf_chl_opt=SECRET</script></html>"
    target = "/robots.txt" if at_robots else "/catalog"
    site = ProbeSite({BASE + target: (status, challenge, {"location": "/next"})})
    with site.client() as probe:
        report = probe.diagnose(source(), candidates=[BASE + "/feed.xml"])
    assert len(site.sent) == (1 if at_robots else 2)
    assert report.classification == "bot_wall"
    assert "cloudflare" in report.reason
    assert "SECRET" not in str(report.samples) + json.dumps(report.to_dict())


@pytest.mark.parametrize(
    "status,expected",
    [
        (401, "auth_required"),
        (402, "auth_required"),
        (403, "bot_wall"),
        (429, "timeout/pagination"),
    ],
)
def test_refusal_stops_without_retry_or_candidate(status, expected):
    site = ProbeSite({BASE + "/catalog": (status, "refused")})
    with site.client() as probe:
        report = probe.diagnose(source(), candidates=[BASE + "/feed.xml"])
    assert len(site.sent) == 2 and report.classification == expected


def test_budget_counts_each_redirect_and_stops_at_ten_attempts():
    routes = {BASE + "/catalog": (302, "", {"location": "/p0"})}
    routes.update({BASE + f"/p{i}": (302, "", {"location": f"/p{i + 1}"}) for i in range(20)})
    site = ProbeSite(routes)
    with site.client() as probe:
        report = probe.diagnose(source())
    assert len(site.sent) == len(report.requests) == MAX_REQUESTS
    assert report.classification == "timeout/pagination"
    assert "ten-request" in report.reason


def test_redirect_new_origin_checks_its_robots_before_content():
    other = "https://other.example"
    site = ProbeSite(
        {
            BASE + "/catalog": (302, "", {"location": other + "/catalog"}),
            other + "/robots.txt": (200, "User-agent: *\nDisallow: /"),
        }
    )
    with site.client() as probe:
        report = probe.diagnose(source())
    assert [u for u, _ in site.sent] == [
        BASE + "/robots.txt",
        BASE + "/catalog",
        other + "/robots.txt",
    ]
    assert report.classification == "dead"


def test_timeout_records_failed_attempt_and_no_retry():
    site = ProbeSite({BASE + "/catalog": httpx.ReadTimeout("timeout token=not-a-url")})
    with site.client() as probe:
        report = probe.diagnose(source())
    assert len(site.sent) == 2
    assert report.classification == "timeout/pagination"
    assert report.requests[-1].status is None
    assert "ReadTimeout" in report.requests[-1].error


def test_per_source_time_budget_checks_after_pacing_before_sending():
    site = ProbeSite({BASE + "/robots.txt": (200, "User-agent: *\nCrawl-delay: 121")})
    with site.client() as probe:
        report = probe.diagnose(source())
    assert len(site.sent) == 1
    assert site.time == 0  # do not sleep past the deadline for a long robots crawl delay
    assert report.classification == "timeout/pagination"
    assert "time budget" in report.reason


def test_q1e_paywall_marker_classifies_auth_required():
    site = ProbeSite({BASE + "/catalog": (200, "<html><p>Subscribe to continue</p></html>")})
    with site.client() as probe:
        report = probe.diagnose(source())
    assert report.classification == "auth_required" and "Q1e" in report.reason


@pytest.mark.parametrize(
    "body,ctype,expected",
    [
        (
            "<urlset><url><loc>https://research.example/report.pdf</loc></url></urlset>",
            "application/xml",
            "feed_or_sitemap_available",
        ),
        ('{"report":"https://research.example/report.pdf"}', "application/json", "api_available"),
    ],
)
def test_native_discovery_routes_are_reused(body, ctype, expected):
    site = ProbeSite({BASE + "/catalog": (200, body, {"content-type": ctype})})
    with site.client() as probe:
        report = probe.diagnose(source())
    assert report.classification == expected
    assert report.route == BASE + "/catalog"


def test_rss_uses_effective_feed_url():
    site = ProbeSite({BASE + "/feed.xml": (200, (FIXTURES / "feed.xml").read_text())})
    with site.client() as probe:
        report = probe.diagnose(source(config={"feed_url": BASE + "/feed.xml"}, source_type="rss"))
    assert report.route == BASE + "/feed.xml"
    assert all(not u.endswith("/catalog") for u, _ in site.sent)


def test_sanitizer_discards_scripts_forms_and_credential_values():
    text = sanitize_sample(
        '<html><script>SECRET</script><form><input value="SECRET"></form><a href="https://example.org/?token=PRIVATE">Report</a></html>',
        "text/html",
    )
    assert "SECRET" not in text and "PRIVATE" not in text
    assert "Report" in text and "[redacted]" in text


def test_record_diagnosis_is_guarded_and_rejects_symlink_escape(tmp_path):
    settings = Settings(data_root=tmp_path / "missing", allow_any_data_root=False)
    report = Diagnosis("research", BASE, "2026-11-15", samples={"01.txt": "public"})
    with pytest.raises(DataRootError):
        record_diagnosis(report, settings=settings)
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "diagnose").symlink_to(outside, target_is_directory=True)
    with pytest.raises(DataRootError):
        record_diagnosis(report, settings=Settings(data_root=root, allow_any_data_root=True))
    assert list(outside.iterdir()) == []


def test_record_diagnosis_has_no_raw_samples_in_json(tmp_path):
    report = Diagnosis("research", BASE, "2026-11-15", samples={"01.txt": "public"})
    path = record_diagnosis(report, settings=Settings(data_root=tmp_path, allow_any_data_root=True))
    assert (path / "01.txt").read_text() == "public"
    assert "samples" not in json.loads((path / "report.json").read_text())
    assert set(CLASSIFICATIONS) == {
        "url_moved",
        "feed_or_sitemap_available",
        "api_available",
        "layout_changed",
        "bot_wall",
        "auth_required",
        "timeout/pagination",
        "dead",
    }


def test_followup_preserves_cumulative_limit_and_challenge_stop():
    site = ProbeSite({BASE + "/catalog": (200, "<html></html>")})
    with site.client() as probe:
        report = probe.diagnose(source())
        for _ in range(15):
            report = probe.diagnose(source(), previous=report)
    assert len(site.sent) == len(report.requests) == MAX_REQUESTS
    assert report.classification == "timeout/pagination"
    stopped = Diagnosis("research", BASE, "2026-11-15", classification="bot_wall")
    with site.client() as probe:
        assert probe.diagnose(source(), previous=stopped) is stopped
    assert len(site.sent) == MAX_REQUESTS


def test_record_rejects_sample_path_traversal(tmp_path):
    report = Diagnosis("research", BASE, "2026-11-15", samples={"../../escape": "secret"})
    with pytest.raises(ValueError, match="sample name"):
        record_diagnosis(report, settings=Settings(data_root=tmp_path, allow_any_data_root=True))
    assert list(tmp_path.iterdir()) == []


def test_public_binary_document_is_not_sent_to_html_parser_or_recorded_raw():
    site = ProbeSite(
        {
            BASE + "/catalog": (
                200,
                "%PDF-1.4\x00synthetic-binary",
                {"content-type": "application/pdf"},
            )
        }
    )
    with site.client() as probe:
        report = probe.diagnose(source())
    assert report.classification == "layout_changed"
    assert report.route == BASE + "/catalog"
    assert "public document" in report.reason
    assert report.samples["02.txt"] == "<document/>"


def test_bounded_followup_reuses_same_investigation_robots_without_spending_extra_attempt():
    site = ProbeSite(
        {
            BASE + "/catalog": (200, "<html></html>"),
            BASE + "/feed.xml": (200, (FIXTURES / "feed.xml").read_text()),
        }
    )
    with site.client() as probe:
        first = probe.diagnose(source())
        second = probe.diagnose(source(BASE + "/feed.xml"), previous=first)
    assert [u for u, _ in site.sent] == [
        BASE + "/robots.txt",
        BASE + "/catalog",
        BASE + "/feed.xml",
    ]
    assert len(second.requests) == 3 and second.classification == "feed_or_sitemap_available"


def test_default_destination_guard_rejects_private_targets_and_credential_urls_before_wire():
    calls = []
    with Diagnoser(transport=httpx.MockTransport(lambda request: calls.append(request))) as probe:
        private = probe.diagnose(source("https://127.0.0.1/catalog"))
        credential = probe.diagnose(source(BASE + "/?token=SYNTHETIC-SECRET"))
    assert calls == [] and private.requests == credential.requests == []
    assert private.classification == credential.classification == "dead"
    assert "SYNTHETIC-SECRET" not in json.dumps(credential.to_dict())


def test_destination_guard_checks_redirects_before_counting_or_sending_private_hops(monkeypatch):
    import mi.collectors.rss as rss

    resolve = rss.resolve_public_addresses

    def public_test_host(host, port):
        return ("93.184.216.34",) if host == "research.example" else resolve(host, port)

    monkeypatch.setattr(rss, "resolve_public_addresses", public_test_host)
    site = ProbeSite({BASE + "/catalog": (302, "", {"location": "https://127.0.0.1/private"})})
    with Diagnoser(
        transport=httpx.MockTransport(site.respond), sleep=site.sleep, monotonic=lambda: site.time
    ) as probe:
        report = probe.diagnose(source())
    assert [u for u, _ in site.sent] == [BASE + "/robots.txt", BASE + "/catalog"]
    assert len(report.requests) == 2 and report.classification == "dead"
    assert "publicly routable" in " ".join(report.evidence)


def test_telegram_sample_preserves_only_public_message_identity_date_and_brief_text():
    from datetime import UTC, datetime

    from mi.collectors.telegram.preview import parse_channel_posts

    body = '<html><script>SECRET</script><div data-post="research/42"><div class="tgme_widget_message_text">Public rates outlook</div><time datetime="2026-11-14T12:00:00+00:00"></time><img src="https://cdn.example/opaque-media-token"></div></html>'
    sample = sanitize_sample(body, "text/html")
    posts = parse_channel_posts(
        sample,
        "research",
        requested_url="https://t.me/s/research",
        final_url="https://t.me/s/research",
        started=datetime(2026, 11, 15, tzinfo=UTC),
    )
    assert len(posts) == 1 and posts[0][0].post_id == "42"
    assert posts[0][0].clean_text == "Public rates outlook"
    assert "SECRET" not in sample and "opaque-media-token" not in sample


def test_sanitized_main_context_supports_catalogue_selectors_without_navigation():
    from bs4 import BeautifulSoup

    from mi.collectors.links import extract_links

    body = '<nav><a href="/privacy">Privacy</a></nav><main><a href="/research/outlook">Outlook</a></main>'
    sample = sanitize_sample(body, "text/html")
    selected = BeautifulSoup(sample, "html.parser").select("main a")
    links = extract_links("".join(str(tag) for tag in selected), BASE)
    assert [link.url for link in links] == [BASE + "/research/outlook"]
    assert "/privacy" in sample


def test_followup_does_not_discover_candidates_from_a_previous_division_origin():
    other = "https://other.example"
    site = ProbeSite(
        {
            BASE + "/robots.txt": (200, "User-agent: *\nAllow: /\nSitemap: " + BASE + "/feed.xml"),
            BASE + "/catalog": (200, "<html></html>"),
            BASE + "/feed.xml": (200, (FIXTURES / "feed.xml").read_text()),
            other + "/robots.txt": (200, "User-agent: *\nAllow: /"),
            other + "/catalog": (200, "<html></html>"),
        }
    )
    with site.client() as probe:
        first = probe.diagnose(source())
        followup = probe.diagnose(source(other + "/catalog"), previous=first)
    assert followup.classification == "layout_changed"
    assert [u for u, _ in site.sent].count(BASE + "/feed.xml") == 1
    assert len(followup.requests) == 5
