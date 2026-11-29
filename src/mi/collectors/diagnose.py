"""Read-only, anonymous source diagnosis with an auditable, bounded polite probe.

Uses the collector HTTP transport, URL safety, challenge detection, feed/link parsers and
Q1e paywall detection. No browser, session files, ingestion or automatic challenge retries.
A shared Diagnoser retains host pacing across sources. Every wire attempt (robots and
redirects included) consumes one of the ten requests; robots failures fail closed.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

from mi.collectors.challenge import detect_bot_challenge
from mi.collectors.http import DEFAULT_USER_AGENT, HttpResponse, PoliteClient
from mi.collectors.links import extract_links, is_document_url, normalize_url
from mi.collectors.probe import detect_paywall_stub
from mi.collectors.redact import describe_error, redact_text, redact_url
from mi.collectors.rss import FeedParseError, _validate_article_destination, parse_feed_xml
from mi.collectors.sources import SourceRef
from mi.collectors.urls import UrlFilter, canonical_url
from mi.core.guard import check_data_root
from mi.core.settings import Settings
from mi.ops.safefs import contained_dir, write_file

MAX_REQUESTS = 10
HOST_INTERVAL_SECONDS = 5.0
SOURCE_BUDGET_SECONDS = 120.0
REQUEST_TIMEOUT_SECONDS = 20.0
CLASSIFICATIONS = frozenset(
    {
        "url_moved",
        "feed_or_sitemap_available",
        "api_available",
        "layout_changed",
        "bot_wall",
        "auth_required",
        "timeout/pagination",
        "dead",
    }
)


@dataclass
class ProbeRequest:
    url: str
    purpose: str
    at: str
    status: int | None = None
    content_type: str | None = None
    bytes_received: int = 0
    sha256: str | None = None
    error: str | None = None
    fixture: str | None = None


@dataclass
class Diagnosis:
    source: str
    url: str | None
    checked_at: str
    classification: str = "dead"
    reason: str = ""
    route: str | None = None
    requests: list[ProbeRequest] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    # Sanitized structural samples only, never raw cookies/headers/scripts/forms.
    samples: dict[str, str] = field(default_factory=dict, repr=False)
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k != "samples"}


class _StopProbe(Exception):
    def __init__(self, classification: str, reason: str) -> None:
        self.classification, self.reason = classification, reason
        super().__init__(reason)


def _origin_url(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, "", "", ""))


def _safe_url(url: str) -> None:
    if redact_url(url) != url:
        raise ValueError("diagnosis accepts public URLs without credentials only")
    _validate_article_destination(url)


def sanitize_sample(body: str, content_type: str) -> str:
    """Keep enough public structure to reproduce discovery; discard executable/private data.

    HTML retains only the title and links (no attribute values other than safe URLs, rel,
    type). XML retains up to three entries and their public identifiers, dates and brief
    text. JSON keeps public document URLs only. This is deliberately not a raw archive.
    """
    if is_document_url("", content_type):
        return "<document/>"  # raw binary documents do not belong in structural fixtures
    if "json" in content_type:
        links = extract_links(body, "", content_type="application/json")
        return json.dumps({"urls": [redact_url(link.url) for link in links[:100]]}, indent=2)
    if re.search(r"<(?:rss|feed|rdf:RDF|urlset|sitemapindex)\b", body[:2048], re.I):
        from lxml import etree

        try:
            root = etree.fromstring(
                body.encode(), etree.XMLParser(resolve_entities=False, no_network=True)
            )
        except (etree.XMLSyntaxError, ValueError):
            return "<invalid-xml/>"

        def local(e):
            return etree.QName(e).localname.lower()

        for parent in list(root.iter()):
            entries = [
                e
                for e in parent
                if isinstance(e.tag, str) and local(e) in {"item", "entry", "url", "sitemap"}
            ]
            keep = 1000 if local(root) in {"urlset", "sitemapindex"} else 3
            for e in entries[keep:]:
                parent.remove(e)
        for e in list(root.iter()):
            if not isinstance(e.tag, str):
                continue
            tag = local(e)
            for attr in list(e.attrib):
                if attr not in {"href", "rel", "type", "isPermaLink"}:
                    del e.attrib[attr]
                elif attr == "href":
                    e.attrib[attr] = redact_url(e.attrib[attr])
            if e.text:
                e.text = (
                    redact_text(e.text)[:500]
                    if tag not in {"link", "loc", "guid", "id"}
                    else redact_text(e.text)
                )
            e.tail = None
            if tag in {"description", "encoded", "content", "summary"} and e.text:
                e.text = BeautifulSoup(e.text, "html.parser").get_text(" ", strip=True)[:300]
        return etree.tostring(root, encoding="unicode")
    soup = BeautifulSoup(body, "html.parser")
    out = BeautifulSoup("<html><head></head><body></body></html>", "html.parser")
    widgets = soup.select("[data-post]")
    if widgets:
        # Public Telegram previews need message identity/date structure for the existing
        # Q1c parser. Keep two brief text posts, never scripts, media URLs or user profiles.
        for widget in widgets:
            identity = str(widget.get("data-post") or "")
            text = widget.select_one(".tgme_widget_message_text")
            timestamp = widget.select_one("time[datetime]")
            if not re.fullmatch(r"[A-Za-z0-9_]{3,64}/[0-9]+", identity) or text is None:
                continue
            message = out.new_tag("div", attrs={"data-post": identity})
            fragment = out.new_tag("div", attrs={"class": "tgme_widget_message_text"})
            fragment.string = redact_text(text.get_text(" ", strip=True))[:240]
            message.append(fragment)
            if timestamp:
                time_tag = out.new_tag("time", attrs={"datetime": str(timestamp["datetime"])[:40]})
                message.append(time_tag)
            out.body.append(message)
            if len(out.select("[data-post]")) == 2:
                break
        return str(out)
    if soup.title:
        title = out.new_tag("title")
        title.string = redact_text(soup.title.get_text(" ", strip=True))[:200]
        out.head.append(title)
    for tag in soup.find_all(["a", "link"])[:200]:
        href = tag.get("href")
        if not href:
            continue
        element = out.new_tag(tag.name)
        element["href"] = redact_url(str(href))
        for attr in ("rel", "type"):
            if tag.get(attr):
                element[attr] = tag[attr]
        element.string = redact_text(tag.get_text(" ", strip=True))[:160]
        if tag.find_parent("main") is not None:
            main = out.body.find("main")
            if main is None:
                main = out.new_tag("main")
                out.body.append(main)
            main.append(element)
        else:
            out.body.append(element)
    return str(out)


class Diagnoser:
    """One sequential probe client, reusable across sources to preserve per-host pacing."""

    def __init__(
        self,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        validate_destination: Callable[[str], None] = _safe_url,
    ) -> None:
        self._monotonic = monotonic
        self._sleep = sleep
        self._validate_destination = validate_destination
        self._client = PoliteClient(
            delay_seconds=HOST_INTERVAL_SECONDS,
            timeout_seconds=REQUEST_TIMEOUT_SECONDS,
            retries=0,
            transport=transport,
            sleep=self._bounded_sleep,
            monotonic=monotonic,
            on_request=self._before_request,
            on_response=self._on_response,
        )
        self._report: Diagnosis | None = None
        self._robots: dict[str, RobotFileParser] = {}
        self._robot_depth = 0
        self._purpose = "catalog"
        self._deadline = 0.0

    def _bounded_sleep(self, seconds: float) -> None:
        if self._monotonic() + seconds >= self._deadline:
            raise _StopProbe(
                "timeout/pagination", "host pacing exceeds per-source diagnosis time budget"
            )
        self._sleep(seconds)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Diagnoser:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _limit(self) -> None:
        assert self._report is not None
        if len(self._report.requests) >= MAX_REQUESTS:
            raise _StopProbe(
                "timeout/pagination", "ten-request limit reached (including robots and redirects)"
            )
        if self._monotonic() >= self._deadline:
            raise _StopProbe("timeout/pagination", "per-source diagnosis time budget reached")

    def _before_request(self, url: str) -> None:
        self._limit()
        assert self._report is not None
        self._report.requests.append(
            ProbeRequest(
                url=redact_url(url),
                purpose="robots" if self._robot_depth else self._purpose,
                at=datetime.now(UTC).isoformat(),
            )
        )

    def _on_response(self, response: httpx.Response) -> None:
        assert self._report is not None
        req = self._report.requests[-1]
        req.status = response.status_code
        req.content_type = response.headers.get("content-type", "").split(";")[0].lower()
        req.bytes_received = len(response.content)
        req.sha256 = hashlib.sha256(response.content).hexdigest()
        binary = is_document_url(str(response.url), req.content_type)
        vendor = detect_bot_challenge(
            response.status_code, "" if binary else response.text, response.headers
        )
        if vendor:
            # Record the marker, never the challenge script or opaque challenge token.
            self._report.evidence.append(f"challenge={vendor}; HTTP {response.status_code}")
            raise _StopProbe("bot_wall", f"{vendor} challenge; stopped at first challenge")
        if response.status_code == 403:
            raise _StopProbe("bot_wall", "HTTP 403 refusal; stopped without alternate attempts")
        if response.status_code == 429:
            raise _StopProbe("timeout/pagination", "HTTP 429; stopped without retry")
        if self._robot_depth:
            sample = "\n".join(
                redact_text(line)
                for line in response.text.splitlines()
                if re.match(r"(?i)^\s*(user-agent|allow|disallow|sitemap|crawl-delay)\s*:", line)
            )
        else:
            sample = sanitize_sample(response.text, req.content_type)
        name = f"{len(self._report.requests):02d}.txt"
        req.fixture = name
        self._report.samples[name] = sample

    def _validate_hop(self, url: str) -> None:
        self._validate_destination(url)
        self._limit()
        if self._robot_depth:
            return
        origin = _origin_url(url)
        if origin not in self._robots:
            self._robot_depth += 1
            try:
                response = self._get(f"{origin}/robots.txt")
            finally:
                self._robot_depth -= 1
            policy = RobotFileParser()
            if response is None:
                raise _StopProbe("dead", "robots.txt unavailable; no content requested")
            if response.status_code in {404, 410}:
                policy.parse([])
            elif response.status_code == 200 and not response.text.lstrip().startswith("<"):
                policy.parse(response.text.splitlines())
            else:
                raise _StopProbe(
                    "dead",
                    f"robots.txt HTTP {response.status_code} or non-policy body; no content requested",
                )
            self._robots[origin] = policy
            delay = policy.crawl_delay(DEFAULT_USER_AGENT) or policy.crawl_delay("*") or 0
            self._client.ensure_host_policy(
                urlsplit(url).hostname or "", max(HOST_INTERVAL_SECONDS, delay)
            )
        if not self._robots[origin].can_fetch(DEFAULT_USER_AGENT, url):
            raise _StopProbe("dead", "robots.txt disallows target; no compliant route probed")

    def _get(self, url: str) -> HttpResponse | None:
        try:
            return self._client.get(url, validate_url=self._validate_hop)
        except httpx.HTTPStatusError as exc:
            r = exc.response
            return HttpResponse(url, str(r.url), r.status_code, r.headers, r.content, r.encoding)
        except (httpx.HTTPError, ValueError, UnicodeError) as exc:
            assert self._report is not None
            if self._report.requests and self._report.requests[-1].status is None:
                self._report.requests[-1].error = describe_error(exc)
            if isinstance(exc, httpx.TimeoutException):
                raise _StopProbe("timeout/pagination", "request timed out; no retry") from exc
            self._report.evidence.append(describe_error(exc))
            return None

    def diagnose(
        self,
        source: SourceRef,
        *,
        candidates: Sequence[str] = (),
        previous: Diagnosis | None = None,
    ) -> Diagnosis:
        if previous is not None and previous.source != source.slug:
            raise ValueError("previous diagnosis belongs to another source")
        if previous is not None and (
            previous.classification == "bot_wall" or any(r.status == 429 for r in previous.requests)
        ):
            return previous  # first challenge/rate-limit stop applies to the whole investigation
        self._report = report = Diagnosis(
            source.slug,
            redact_url(source.url) if source.url else None,
            datetime.now(UTC).isoformat(),
        )
        if previous is not None:
            report.requests = [replace(r) for r in previous.requests]
            report.samples = dict(previous.samples)
            report.evidence = [*previous.evidence, "bounded follow-up; prior requests included"]
        started = self._monotonic()
        previous_elapsed = previous.elapsed_seconds if previous else 0.0
        self._robots = {}  # every source gets fresh robots evidence; pacing remains shared
        if previous is not None:
            # A bounded follow-up is the same investigation, not a new source visit.
            # Reuse only successfully recorded robots policies, never HTML/refusal bodies.
            for request in previous.requests:
                if request.purpose != "robots" or urlsplit(request.url).path != "/robots.txt":
                    continue
                body = previous.samples.get(request.fixture or "", "")
                if request.status in {404, 410} or (
                    request.status == 200 and body and not body.lstrip().startswith("<")
                ):
                    policy = RobotFileParser()
                    policy.parse(body.splitlines() if request.status == 200 else [])
                    self._robots[_origin_url(request.url)] = policy
                    delay = policy.crawl_delay(DEFAULT_USER_AGENT) or policy.crawl_delay("*") or 0
                    self._client.ensure_host_policy(
                        urlsplit(request.url).hostname or "", max(HOST_INTERVAL_SECONDS, delay)
                    )
        self._deadline = started + SOURCE_BUDGET_SECONDS - previous_elapsed
        self._purpose = "catalog"
        self._robot_depth = 0
        target = (
            str(source.config.get("feed_url") or source.url or "")
            if source.source_type == "rss"
            else source.url
        )
        if not target:
            report.reason = "source absent URL; needs owner configuration"
            return report
        try:
            response = self._get(target)
            if response is None:
                report.reason = "target unavailable; see sanitized request evidence"
                return report
            report.evidence.append(
                f"catalog HTTP {response.status_code}; {response.content_type or 'unknown content type'}"
            )
            if response.status_code in {401, 402}:
                raise _StopProbe(
                    "auth_required",
                    "HTTP authentication/subscription required; use Q1e probe-sessions",
                )
            if response.status_code == 403:
                raise _StopProbe("bot_wall", "HTTP 403 refusal; stopped without alternate attempts")
            if response.status_code >= 400:
                report.reason = f"catalog HTTP {response.status_code}; no verified route"
            else:
                if is_document_url(response.final_url, response.content_type):
                    report.classification = (
                        "url_moved"
                        if canonical_url(response.final_url) != canonical_url(target)
                        else "layout_changed"
                    )
                    report.route = response.final_url
                    report.reason = "verified public document; existing document collector applies"
                    return report
                route_class = self._route_class(response)
                if route_class:
                    report.classification, report.route = route_class, response.final_url
                    report.reason = "verified public discovery representation"
                    return report
                body = BeautifulSoup(response.text, "html.parser").get_text(" ", strip=True)
                if detect_paywall_stub(response.text, body):
                    raise _StopProbe(
                        "auth_required",
                        "Q1e paywall marker; existing premium session requires owner probe",
                    )
                if canonical_url(response.final_url) != canonical_url(target):
                    report.classification, report.route = "url_moved", response.final_url
                    report.reason = "catalog redirects to a public page"
                else:
                    extract = source.config.get("extract") or {}
                    url_filter = UrlFilter(
                        extract.get("link_allow") or (), extract.get("link_deny") or ()
                    )
                    links = [
                        link
                        for link in extract_links(
                            response.text, response.final_url, content_type=response.content_type
                        )
                        if url_filter.allowed(link.url)
                    ]
                    report.classification = "layout_changed"
                    report.reason = (
                        f"public catalog; {len(links)} eligible links; fixture review required"
                    )
                    report.evidence.append(f"eligible_links={len(links)}")
            discovered = list(candidates)
            if response.status_code < 400:
                soup = BeautifulSoup(response.text, "html.parser")
                for link in soup.find_all("link", href=True):
                    if any(t in str(link.get("type", "")).lower() for t in ("rss", "atom")) and (
                        url := normalize_url(str(link["href"]), response.final_url)
                    ):
                        discovered.append(url)
            # A previous route may belong to a different division/domain of a publisher.
            # Its robots cache is useful for pacing/permission, not candidate discovery.
            policy = self._robots.get(_origin_url(response.final_url))
            if policy is not None:
                discovered.extend(policy.site_maps() or [])
            self._purpose = "discovery"
            seen = {canonical_url(target)}
            for candidate in discovered:
                if canonical_url(candidate) in seen:
                    continue
                seen.add(canonical_url(candidate))
                alternative = self._get(candidate)
                if alternative is None or alternative.status_code >= 400:
                    continue
                if cls := self._route_class(alternative):
                    report.classification, report.route = cls, alternative.final_url
                    report.reason = (
                        "verified public discovery representation; review scope before applying"
                    )
                    return report
        except _StopProbe as exc:
            report.classification, report.reason = exc.classification, exc.reason
            report.route = None
        finally:
            report.elapsed_seconds = previous_elapsed + self._monotonic() - started
        return report

    @staticmethod
    def _route_class(response: HttpResponse) -> str | None:
        head = response.text.lstrip()[:2048]
        if re.search(r"<(?:rss|feed|rdf:RDF)\b", head, re.I):
            try:
                if parse_feed_xml(response.content, feed_url=response.final_url):
                    return "feed_or_sitemap_available"
            except FeedParseError:
                return None
        if re.search(r"<(?:urlset|sitemapindex)\b", head, re.I) and extract_links(
            response.text, response.final_url, content_type=response.content_type
        ):
            return "feed_or_sitemap_available"
        if "json" in response.content_type and extract_links(
            response.text, response.final_url, content_type=response.content_type
        ):
            return "api_available"
        return None


def record_diagnosis(report: Diagnosis, *, settings: Settings | None = None) -> Path:
    """Write sanitized evidence only under the guarded external data root."""
    root = check_data_root(settings)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", report.source):
        raise ValueError("source slug is unsafe for a diagnosis path")
    if any(not re.fullmatch(r"[0-9]{2}\.txt", name) for name in report.samples):
        raise ValueError("diagnosis sample name is unsafe")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out = contained_dir(root, "diagnose", report.source, stamp)
    for name, sample in report.samples.items():
        write_file(out / name, sample.encode(), 0o600)
    write_file(out / "report.json", json.dumps(report.to_dict(), indent=2).encode(), 0o600)
    return out
