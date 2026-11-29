"""Date-bounded archive listing readers."""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Literal, Protocol
from urllib.parse import urlencode, urljoin, urlsplit
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup

from mi.collectors.http import Fetcher, HttpResponse
from mi.collectors.parse import ParsedDocument, _parse_date, _visible_text, clean_line, clean_text
from mi.collectors.redact import redact_url
from mi.collectors.sources import SourceRef
from mi.collectors.urls import canonical_url

MSK = ZoneInfo("Europe/Moscow")
ISS_HOST = "iss.moex.com"


@dataclass(frozen=True)
class ListingItem:
    url: str
    external_id: str
    title: str | None
    published_at: datetime | None
    published_at_tz: str | None
    precision: Literal["second", "minute", "date"]
    raw: dict[str, Any]
    rubric: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    lead: str | None = None
    body: str | None = None
    paywalled: bool | None = None


@dataclass(frozen=True)
class Listed:
    item: ListingItem
    listing: HttpResponse
    error: ItemUnavailable | None = None


class ItemUnavailable(ValueError):
    def __init__(self, reason: str, status: int | None, url: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.status = status
        self.url = redact_url(url)


class InvalidListing(ValueError):
    """The catalog cannot be walked safely."""


class Enumerator(Protocol):
    body_selector: str | None

    def day_batches(
        self, first: date, last: date, client: Fetcher
    ) -> Iterator[tuple[date, list[Listed]]]: ...

    def detail(
        self, item: ListingItem, client: Fetcher
    ) -> tuple[ParsedDocument, HttpResponse] | None:
        """Optional API detail fetch, independent of the HTML fetch_article policy."""
        ...


def days_between(first: date, last: date) -> Iterator[date]:
    for offset in range((last - first).days + 1):
        yield first + timedelta(days=offset)


class InterfaxDay:
    body_selector = "article[itemprop=articleBody]"

    def __init__(self, source: SourceRef, params: dict[str, Any]) -> None:
        self.url = source.url or "https://www.interfax.ru/business/"
        sections = params.get("section", "business")
        self.sections = [sections] if isinstance(sections, str) else sections
        if (
            not isinstance(self.sections, list)
            or not self.sections
            or any(
                not isinstance(section, str) or not re.fullmatch(r"[a-z0-9_-]*", section)
                for section in self.sections
            )
        ):
            raise ValueError("interfax_day params.section must be a section or list of sections")

    def days(self, day: date, client: Fetcher) -> Iterator[Listed]:
        seen_ids: set[str] = set()
        for section in self.sections:
            prefix = f"/{section}" if section else ""
            path = f"{prefix}/news/{day:%Y/%m/%d}/"
            pending = deque([path])
            seen_pages = {path}
            while pending:
                response = client.get(urljoin(self.url, pending.popleft()), discover=True)
                soup = BeautifulSoup(response.text, "html.parser")
                if soup.select_one(".an") is None:
                    raise InvalidListing("Interfax page has no .an listing")
                # soupsieve rejects :has() nested in :is(); filter rows in Python instead.
                rows = [
                    row
                    for row in soup.select(".an > div")
                    if row.has_attr("data-id") or row.select_one(":scope > a > h3") is not None
                ]
                page_entries = []
                malformed = 0
                for index, row in enumerate(rows):
                    external_id = str(row.get("data-id", ""))
                    anchor = row.select_one(":scope > a[href]")
                    clock = row.select_one(":scope > span")
                    title = row.select_one("h3")
                    href = str(anchor["href"]) if anchor else ""
                    url = href
                    try:
                        url = urljoin(response.final_url, href)
                        target = urlsplit(url)
                        host = urlsplit(response.final_url).hostname
                        valid_url = (
                            external_id.isdecimal()
                            and target.path.rstrip("/").rsplit("/", 1)[-1] == external_id
                            and target.scheme in ("https", "http")
                            and target.hostname in (host, "www.sport-interfax.ru")
                            and target.username is None
                            and target.port in (None, 80, 443)
                        )
                    except ValueError:
                        valid_url = False
                    time_raw = clock.get_text(strip=True) if clock else ""
                    published_raw = f"{day.isoformat()}T{time_raw}"
                    parsed = (
                        _parse_date(published_raw, default_tz=MSK)
                        if re.fullmatch(r"\d{2}:\d{2}", time_raw)
                        else None
                    )
                    error = None
                    if not valid_url or parsed is None:
                        malformed += 1
                        error = ItemUnavailable("invalid_listing_row", response.status_code, url)
                    if external_id in seen_ids:
                        continue
                    if not valid_url:
                        # A malformed link is never used as the document's identity or fetched.
                        external_id = (
                            external_id or f"{urlsplit(response.final_url).path}#row-{index}"
                        )
                        url = f"{response.final_url}?{urlencode({'listing_id': external_id})}"
                    if error is None:
                        seen_ids.add(external_id)
                    entry = Listed(
                        ListingItem(
                            url=canonical_url(url),
                            external_id=external_id,
                            title=clean_line(title.get_text(" ", strip=True)) if title else None,
                            published_at=parsed.value if parsed else None,
                            published_at_tz=parsed.tz_provenance if parsed else None,
                            precision="minute",
                            rubric=[section] if section else [],
                            raw={
                                "id": external_id,
                                "time": time_raw,
                                "href": href,
                                "title": title.get_text(" ", strip=True) if title else None,
                                "section": section,
                                "published_at": published_raw,
                            },
                        ),
                        response,
                        error,
                    )
                    page_entries.append(entry)
                if malformed and (
                    malformed == len(rows) or (len(rows) > 3 and malformed * 2 > len(rows))
                ):
                    raise InvalidListing(
                        f"Interfax page has {malformed}/{len(rows)} malformed rows"
                    )
                yield from page_entries
                for link in soup.select('div.pages a[href*="/page_"]'):
                    page = str(link["href"]).rstrip("/")
                    if re.fullmatch(re.escape(path) + r"page_\d+", page) and page not in seen_pages:
                        seen_pages.add(page)
                        pending.append(page)

    def day_batches(
        self, first: date, last: date, client: Fetcher
    ) -> Iterator[tuple[date, list[Listed]]]:
        for day in days_between(first, last):
            yield day, list(self.days(day, client))

    def detail(self, item: ListingItem, client: Fetcher) -> None:
        return None


@dataclass(frozen=True)
class IssPage:
    index: int
    total: int
    size: int
    entries: list[Listed]


def _iss_rows(data: dict, key: str) -> list[dict]:
    block = data[key]
    return [dict(zip(block["columns"], row, strict=True)) for row in block["data"]]


def parse_iss_page(response: HttpResponse) -> IssPage:
    try:
        data = json.loads(response.content)
        (cursor,) = _iss_rows(data, "sitenews.cursor")
        entries = []
        for row in _iss_rows(data, "sitenews"):
            external_id = str(row["id"])
            timestamp = _parse_date(row["published_at"], default_tz=MSK)
            if timestamp is None or timestamp.date_only or not external_id.isdecimal():
                raise ValueError("missing ISS timestamp or ID")
            tag = clean_line(row["tag"]) if isinstance(row["tag"], str) else None
            entries.append(
                Listed(
                    ListingItem(
                        url=urljoin(response.final_url, f"/iss/sitenews/{external_id}.json"),
                        external_id=external_id,
                        title=clean_line(row["title"]),
                        published_at=timestamp.value,
                        published_at_tz=timestamp.tz_provenance,
                        precision="second",
                        tags=[tag] if tag else [],
                        raw=row,
                    ),
                    response,
                )
            )
        return IssPage(int(cursor["INDEX"]), int(cursor["TOTAL"]), int(cursor["PAGESIZE"]), entries)
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise InvalidListing("malformed ISS sitenews page") from exc


def parse_iss_detail(response: HttpResponse, external_id: str) -> ParsedDocument:
    try:
        mime = response.content_type
        if mime != "application/json" and not mime.endswith("+json"):
            raise ValueError("ISS detail is not JSON")
        (row,) = _iss_rows(json.loads(response.content), "content")
        if str(row["id"]) != external_id or not isinstance(row["body"], str):
            raise ValueError("ISS detail ID or body mismatch")
        published = _parse_date(row["published_at"], default_tz=MSK)
        if published is None or published.date_only:
            raise ValueError("missing ISS detail time")
        return ParsedDocument(
            text=clean_text(_visible_text(row["body"])) or None,
            title=clean_line(row["title"]),
            published_at=published.value,
            published_at_tz=published.tz_provenance,
            published_at_raw=row["published_at"],
            parser="iss-content",
        )
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ItemUnavailable("invalid_detail", response.status_code, response.final_url) from exc


def _iss_day(entry: Listed) -> date:
    published = entry.item.published_at
    assert published is not None  # required by the page parser
    return published.astimezone(MSK).date()


class IssSiteNews:
    body_selector = None

    def __init__(self, source: SourceRef, params: dict[str, Any]) -> None:
        self.url = source.url or f"https://{ISS_HOST}/iss/sitenews"
        if urlsplit(self.url).hostname != ISS_HOST:
            raise ValueError(f"iss_sitenews requires {ISS_HOST}")

    def _page(self, client: Fetcher, offset: int) -> IssPage:
        url = urljoin(self.url, f"/iss/sitenews.json?start={offset}&iss.meta=off")
        page = parse_iss_page(client.get(url, discover=True))
        if page.index != offset or page.size <= 0 or page.total < 0:
            raise InvalidListing("unexpected ISS cursor")
        if len(page.entries) != min(page.size, max(0, page.total - offset)):
            raise InvalidListing("incomplete ISS page")
        return page

    def _items(self, first: date, last: date, client: Fetcher) -> Iterator[Listed]:
        initial = self._page(client, 0)
        if not initial.total:
            return
        size, total = initial.size, initial.total
        growth = 0

        def page_at(number: int) -> IssPage:
            nonlocal growth
            if number == 0:
                return initial
            while True:
                offset = number * size + growth
                page = self._page(client, offset)
                delta = page.total - total
                if delta < growth or page.size != size:
                    raise InvalidListing("ISS cursor changed during the walk")
                if delta == growth:
                    return page
                # The newer items inserted above our snapshot shifted every offset.
                growth = delta

        # Find the oldest page with any rows on or after the requested start day.
        low, high = 0, (total + size - 1) // size
        candidate = None
        while low < high:
            middle = (low + high) // 2
            page = page_at(middle)
            if page.entries and _iss_day(page.entries[0]) >= first:
                candidate = page
                low = middle + 1
            else:
                high = middle
        if candidate is None:
            return
        previous_day = None
        for number in range(low - 1, -1, -1):
            page = candidate if number == low - 1 else page_at(number)
            for entry in reversed(page.entries):
                day = _iss_day(entry)
                if previous_day is not None and day < previous_day:
                    raise InvalidListing("ISS pages are out of date order")
                previous_day = day
                if day > last:
                    return
                if day >= first:
                    yield entry

    def day_batches(
        self, first: date, last: date, client: Fetcher
    ) -> Iterator[tuple[date, list[Listed]]]:
        entries = iter(self._items(first, last, client))
        current = next(entries, None)
        for day in days_between(first, last):
            batch = []
            while current is not None and _iss_day(current) == day:
                batch.append(current)
                current = next(entries, None)
            yield day, batch

    def detail(self, item: ListingItem, client: Fetcher) -> tuple[ParsedDocument, HttpResponse]:
        response = client.get(item.url)
        return parse_iss_detail(response, item.external_id), response


ENUMERATORS: dict[str, type[InterfaxDay] | type[IssSiteNews]] = {
    "interfax_day": InterfaxDay,
    "iss_sitenews": IssSiteNews,
}
