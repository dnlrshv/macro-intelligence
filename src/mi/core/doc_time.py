"""Document time model, publisher timezone provenance, revisions, and effective availability.

Each document separately tracks:
- ``published_at``, ``published_at_confidence``, and ``published_at_tz`` (timezone provenance);
- ``first_seen_at`` (when the upstream collector/system first observed the document);
- ``ingested_at`` (when MI ingested the document);
- content revisions: ``content_version``, ``edited_at``, ``forward_origin_at`` (Telegram forwards),
  and ``meta['revisions']``.

Availability rules:
- Date-only or low-confidence (``low`` / ``unknown``) timestamps anchor to the **next** trading
  session open (skipping any session open on the same calendar date in the market timezone).
- Content recovered or imported today is never prospectively available in the past:
  ``prospective_available_at`` is bounded below by ``max(available_at, ingested_at, first_seen_at)``
  (and ``edited_at`` when revised).
- Naive timestamps support publisher-specific timezone overrides (``Europe/Moscow`` / ``MSK`` for
  configured Russian feeds), falling back to ``naive_utc`` when unconfigured.
"""

from __future__ import annotations

import email.utils
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from mi.db.models import Document, PublishedAtConfidence

MIN_PUBLISHED_AT = datetime(1900, 1, 1, tzinfo=UTC)
MODERN_PUBLISHED_AT = datetime(1990, 1, 1, tzinfo=UTC)
PUBLISHED_AT_FUTURE_SLACK = timedelta(days=2)
MAX_REVISIONS = 50

TIMEZONE_ALIASES: dict[str, str] = {
    "MSK": "Europe/Moscow",
    "MOSCOW": "Europe/Moscow",
    "EUROPE/MOSCOW": "Europe/Moscow",
    "UTC": "UTC",
    "GMT": "UTC",
    "Z": "UTC",
    "EST": "America/New_York",
    "EDT": "America/New_York",
    "ET": "America/New_York",
    "AMERICA/NEW_YORK": "America/New_York",
    "CET": "Europe/Berlin",
    "CEST": "Europe/Berlin",
}

# Known Russian news/disclosure feeds whose naive publisher timestamps are in Moscow time (MSK).
RUSSIAN_PUBLISHER_TIMEZONES: dict[str, str] = {
    "tass": "Europe/Moscow",
    "ria": "Europe/Moscow",
    "interfax": "Europe/Moscow",
    "rbc": "Europe/Moscow",
    "kommersant": "Europe/Moscow",
    "vedomosti": "Europe/Moscow",
    "moex": "Europe/Moscow",
    "edisclosure": "Europe/Moscow",
    "e_disclosure": "Europe/Moscow",
    "e-disclosure": "Europe/Moscow",
    "smartlab": "Europe/Moscow",
    "banki_ru": "Europe/Moscow",
    "finmarket": "Europe/Moscow",
    "prime": "Europe/Moscow",
    "1prime": "Europe/Moscow",
    "forbes_ru": "Europe/Moscow",
    "lenta": "Europe/Moscow",
    "fontanka": "Europe/Moscow",
    "gazeta_ru": "Europe/Moscow",
    "finam": "Europe/Moscow",
    "rt": "Europe/Moscow",
    "sputnik": "Europe/Moscow",
    "moscow_times": "Europe/Moscow",
}

_RUSSIAN_SLUG_PREFIXES = (
    "tass_",
    "ria_",
    "interfax_",
    "rbc_",
    "kommersant_",
    "vedomosti_",
    "moex_",
    "edisclosure_",
    "e_disclosure_",
    "smartlab_",
    "finmarket_",
    "prime_",
    "1prime_",
    "lenta_",
    "finam_",
    "rt_",
    "sputnik_",
    "moscow_times_",
    "tier-tass-",
    "tier-ria-",
    "tier-interfax-",
    "tier-kommersant-",
    "tier-vedomosti-",
    "tier-1prime-",
    "tier-lenta-",
    "tier-finam-",
    "tier-rt-",
    "tier-sputnik-",
    "tier-moscow-times",
)

_ISO_OFFSET_RE = re.compile(r"^([+-])(\d{2}):?(\d{2})$")
_DATE_ONLY_ISO_RE = re.compile(r"^(\d{4})[-/](\d{2})[-/](\d{2})$")
_DATE_ONLY_DOT_RE = re.compile(r"^(\d{2})\.(\d{2})\.(\d{4})$")
_DATETIME_DOT_RE = re.compile(
    r"^(\d{2})\.(\d{2})\.(\d{4})[T\s]+(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\s*(.+))?$"
)
_PDF_DATE_RE = re.compile(
    r"^D:(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?(?:([+-Z])(\d{2})?'?(\d{2})?'?)?$"
)
_CLOCK_IN_STR_RE = re.compile(r"(?<!\d)\d{1,2}:\d{2}(?!\d)")
_TRAILING_TZ_RE = re.compile(r"(?:Z|UTC|GMT|MSK|[+-]\d{2}:?\d{2}|[+-]\d{2})\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedTimestamp:
    """A parsed UTC timestamp together with its timezone provenance and granularity."""

    value: datetime
    tz_provenance: str
    date_only: bool = False


def resolve_tzinfo(spec: str | tzinfo | None) -> tuple[tzinfo, str] | None:
    """Resolve a timezone specification (IANA name, alias like ``MSK``, ``±HH:MM``, or ``tzinfo``)
    into ``(tzinfo, canonical_provenance_name)``."""
    if spec is None:
        return None
    if isinstance(spec, tzinfo):
        if isinstance(spec, ZoneInfo) and spec.key:
            return (UTC, "UTC") if spec.key in ("UTC", "Etc/UTC", "GMT") else (spec, spec.key)
        offset = spec.utcoffset(datetime(2026, 1, 1))
        if offset is None or offset == timedelta(0):
            return UTC, "UTC"
        return spec, format_utc_offset(offset)
    if not isinstance(spec, str):
        raise TypeError(f"timezone must be a string or tzinfo, got {type(spec).__name__}")
    cleaned = spec.strip()
    if not cleaned:
        return None
    alias = TIMEZONE_ALIASES.get(cleaned.upper())
    target = alias or cleaned
    if target == "UTC":
        return UTC, "UTC"
    m = _ISO_OFFSET_RE.match(target)
    if m:
        sign = 1 if m.group(1) == "+" else -1
        hours, minutes = int(m.group(2)), int(m.group(3))
        if hours > 23 or minutes > 59:
            raise ValueError(f"invalid UTC offset {spec!r}")
        delta = sign * timedelta(hours=hours, minutes=minutes)
        if delta == timedelta(0):
            return UTC, "UTC"
        return timezone(delta), f"{m.group(1)}{hours:02d}:{minutes:02d}"
    try:
        zi = ZoneInfo(target)
    except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
        raise ValueError(f"unknown timezone {spec!r}") from exc
    return (UTC, "UTC") if zi.key in ("UTC", "Etc/UTC", "GMT") else (zi, zi.key)


def normalize_timezone_name(spec: str | tzinfo | None) -> str | None:
    """Canonical timezone provenance label for ``spec`` (e.g. ``'MSK'`` -> ``'Europe/Moscow'``)."""
    resolved = resolve_tzinfo(spec)
    return resolved[1] if resolved is not None else None


def format_utc_offset(offset: timedelta) -> str:
    total_seconds = int(offset.total_seconds())
    if total_seconds == 0:
        return "UTC"
    sign = "+" if total_seconds >= 0 else "-"
    total_minutes = abs(total_seconds) // 60
    hours, minutes = divmod(total_minutes, 60)
    return f"{sign}{hours:02d}:{minutes:02d}"


def provenance_from_aware_datetime(dt: datetime) -> str:
    """Extract the timezone provenance string from an aware :class:`datetime`."""
    tz = dt.tzinfo
    if tz is None:
        return "naive_utc"
    if isinstance(tz, ZoneInfo) and tz.key:
        return "UTC" if tz.key in ("UTC", "Etc/UTC", "GMT") else tz.key
    offset = dt.utcoffset()
    if offset is None or offset == timedelta(0):
        return "UTC"
    return format_utc_offset(offset)


def resolve_publisher_timezone(
    source_slug: str | None = None,
    source_config: Mapping[str, Any] | None = None,
    *,
    default_tz: str | tzinfo | None = None,
) -> str | None:
    """Determine the publisher timezone override for naive timestamps.

    Precedence:
    1. Explicit ``default_tz`` argument.
    2. ``source_config`` keys: ``timezone``, ``default_tz``, ``default_timezone``,
       ``feed_timezone``, ``published_at_tz``, or ``extract.timezone``.
    3. ``source_config`` flags ``use_msk: True`` or ``russian_feed: True`` -> ``Europe/Moscow``.
    4. Known Russian feed slug in :data:`RUSSIAN_PUBLISHER_TIMEZONES` -> ``Europe/Moscow``.
    5. ``None`` (generic naive-timestamp-as-UTC rule).
    """
    if default_tz is not None:
        return normalize_timezone_name(default_tz)
    cfg = source_config or {}
    if isinstance(cfg, Mapping):
        for key in (
            "timezone",
            "default_tz",
            "default_timezone",
            "feed_timezone",
            "published_at_tz",
        ):
            val = cfg.get(key)
            if isinstance(val, str) and val.strip():
                return normalize_timezone_name(val)
        extract_cfg = cfg.get("extract")
        if isinstance(extract_cfg, Mapping):
            val = extract_cfg.get("timezone") or extract_cfg.get("default_tz")
            if isinstance(val, str) and val.strip():
                return normalize_timezone_name(val)
        if cfg.get("use_msk") is True or cfg.get("russian_feed") is True:
            return "Europe/Moscow"
    if source_slug:
        slug_norm = source_slug.strip().lower()
        if slug_norm in RUSSIAN_PUBLISHER_TIMEZONES:
            return RUSSIAN_PUBLISHER_TIMEZONES[slug_norm]
        if slug_norm.startswith(_RUSSIAN_SLUG_PREFIXES):
            return "Europe/Moscow"
    return None


def _date_only_provenance(tz_name: str | None) -> str:
    return f"date_only:{tz_name}" if tz_name else "date_only"


def is_date_only_provenance(
    published_at_tz: str | None, meta: Mapping[str, Any] | None = None
) -> bool:
    """Whether a document's publication timestamp has only calendar-date granularity."""
    if published_at_tz and published_at_tz.startswith("date_only"):
        return True
    return bool(isinstance(meta, Mapping) and meta.get("published_at_date_only") is True)


def _parse_pdf_date_str(text: str, default_tz: tuple[tzinfo, str] | None) -> ParsedTimestamp | None:
    m = _PDF_DATE_RE.match(text)
    if not m:
        return None
    year = int(m.group(1))
    month = int(m.group(2) or 1)
    day = int(m.group(3) or 1)
    has_clock = m.group(4) is not None
    hour = int(m.group(4) or 0)
    minute = int(m.group(5) or 0)
    second = int(m.group(6) or 0)
    sign, tz_h, tz_m = m.group(7), m.group(8), m.group(9)
    try:
        if not has_clock and sign is None:
            dt = datetime(year, month, day, 0, 0, tzinfo=UTC)
            return ParsedTimestamp(
                dt, _date_only_provenance(default_tz[1] if default_tz else None), date_only=True
            )
        if sign in (None, "Z"):
            if sign == "Z":
                return ParsedTimestamp(
                    datetime(year, month, day, hour, minute, second, tzinfo=UTC),
                    "UTC",
                    date_only=False,
                )
            if default_tz is not None:
                local_dt = datetime(year, month, day, hour, minute, second, tzinfo=default_tz[0])
                return ParsedTimestamp(local_dt.astimezone(UTC), default_tz[1], date_only=False)
            return ParsedTimestamp(
                datetime(year, month, day, hour, minute, second, tzinfo=UTC),
                "naive_utc",
                date_only=False,
            )
        delta = timedelta(hours=int(tz_h or 0), minutes=int(tz_m or 0))
        tz = timezone(delta if sign == "+" else -delta)
        dt = datetime(year, month, day, hour, minute, second, tzinfo=tz)
        return ParsedTimestamp(
            dt.astimezone(UTC), format_utc_offset(dt.utcoffset() or timedelta(0))
        )
    except ValueError:
        return None


def parse_timestamp_with_provenance(
    value: object,
    *,
    default_tz: str | tzinfo | None = None,
) -> ParsedTimestamp | None:
    """Parse ``value`` into a UTC :class:`ParsedTimestamp` with explicit timezone provenance.

    Returns ``None`` when ``value`` cannot be parsed as a valid timestamp.
    """
    if value is None or isinstance(value, bool):
        return None
    resolved_default = resolve_tzinfo(default_tz)
    default_name = resolved_default[1] if resolved_default else None

    if isinstance(value, datetime):
        if value.tzinfo is not None and value.tzinfo.utcoffset(value) is not None:
            prov = provenance_from_aware_datetime(value)
            return ParsedTimestamp(value.astimezone(UTC), prov, date_only=False)
        if resolved_default is not None:
            aware = value.replace(tzinfo=resolved_default[0]).astimezone(UTC)
            return ParsedTimestamp(aware, resolved_default[1], date_only=False)
        return ParsedTimestamp(value.replace(tzinfo=UTC), "naive_utc", date_only=False)

    if isinstance(value, date):
        dt = datetime(value.year, value.month, value.day, 0, 0, tzinfo=UTC)
        return ParsedTimestamp(dt, _date_only_provenance(default_name), date_only=True)

    if isinstance(value, int | float):
        try:
            dt = datetime.fromtimestamp(float(value), tz=UTC)
        except (OSError, OverflowError, ValueError):
            return None
        return ParsedTimestamp(dt, "UTC", date_only=False)

    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None

    if text.startswith("D:"):
        return _parse_pdf_date_str(text, resolved_default)

    # Pure calendar dates (YYYY-MM-DD, YYYY/MM/DD, DD.MM.YYYY).
    m_iso_date = _DATE_ONLY_ISO_RE.match(text)
    if m_iso_date:
        try:
            dt = datetime(
                int(m_iso_date.group(1)),
                int(m_iso_date.group(2)),
                int(m_iso_date.group(3)),
                0,
                0,
                tzinfo=UTC,
            )
            return ParsedTimestamp(dt, _date_only_provenance(default_name), date_only=True)
        except ValueError:
            return None

    m_dot_date = _DATE_ONLY_DOT_RE.match(text)
    if m_dot_date:
        try:
            dt = datetime(
                int(m_dot_date.group(3)),
                int(m_dot_date.group(2)),
                int(m_dot_date.group(1)),
                0,
                0,
                tzinfo=UTC,
            )
            return ParsedTimestamp(dt, _date_only_provenance(default_name), date_only=True)
        except ValueError:
            return None

    # DD.MM.YYYY HH:MM[:SS] [TZ] common in Russian feeds and e-disclosure.
    m_dot_dt = _DATETIME_DOT_RE.match(text)
    if m_dot_dt:
        day_s, month_s, year_s, hour_s, min_s, sec_s, tz_tail = m_dot_dt.groups()
        try:
            naive = datetime(
                int(year_s),
                int(month_s),
                int(day_s),
                int(hour_s),
                int(min_s),
                int(sec_s or 0),
            )
            if tz_tail:
                tail_tz = resolve_tzinfo(tz_tail.strip())
                if tail_tz is None:
                    return None
                return ParsedTimestamp(
                    naive.replace(tzinfo=tail_tz[0]).astimezone(UTC), tail_tz[1], date_only=False
                )
            if resolved_default is not None:
                return ParsedTimestamp(
                    naive.replace(tzinfo=resolved_default[0]).astimezone(UTC),
                    resolved_default[1],
                    date_only=False,
                )
            return ParsedTimestamp(naive.replace(tzinfo=UTC), "naive_utc", date_only=False)
        except ValueError:
            return None

    # Trailing " MSK" / " UTC" / " GMT" on an ISO-like timestamp.
    upper = text.upper()
    for suffix, tz_label in ((" MSK", "Europe/Moscow"), (" UTC", "UTC"), (" GMT", "UTC")):
        if upper.endswith(suffix) and "," not in text:
            stem = text[: -len(suffix)].strip()
            try:
                parsed_stem = datetime.fromisoformat(stem)
            except ValueError:
                break
            if parsed_stem.tzinfo is None:
                tz_obj, prov = resolve_tzinfo(tz_label) or (UTC, "UTC")
                return ParsedTimestamp(
                    parsed_stem.replace(tzinfo=tz_obj).astimezone(UTC), prov, date_only=False
                )

    # ISO 8601 (with or without explicit timezone).
    iso_candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        dt = datetime.fromisoformat(iso_candidate)
    except ValueError:
        dt = None

    if dt is not None:
        has_clock = bool(_CLOCK_IN_STR_RE.search(text))
        if dt.tzinfo is not None and dt.tzinfo.utcoffset(dt) is not None:
            prov = "UTC" if text.endswith(("Z", "z")) else provenance_from_aware_datetime(dt)
            return ParsedTimestamp(dt.astimezone(UTC), prov, date_only=not has_clock)
        if not has_clock:
            return ParsedTimestamp(
                dt.replace(tzinfo=UTC), _date_only_provenance(default_name), date_only=True
            )
        if resolved_default is not None:
            return ParsedTimestamp(
                dt.replace(tzinfo=resolved_default[0]).astimezone(UTC),
                resolved_default[1],
                date_only=False,
            )
        return ParsedTimestamp(dt.replace(tzinfo=UTC), "naive_utc", date_only=False)

    # RFC 2822 / HTTP-date / RSS pubDate.
    try:
        dt_rfc = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        dt_rfc = None
    if dt_rfc is not None:
        if dt_rfc.tzinfo is not None and dt_rfc.tzinfo.utcoffset(dt_rfc) is not None:
            prov = provenance_from_aware_datetime(dt_rfc)
            return ParsedTimestamp(dt_rfc.astimezone(UTC), prov, date_only=False)
        if resolved_default is not None:
            return ParsedTimestamp(
                dt_rfc.replace(tzinfo=resolved_default[0]).astimezone(UTC),
                resolved_default[1],
                date_only=False,
            )
        return ParsedTimestamp(dt_rfc.replace(tzinfo=UTC), "naive_utc", date_only=False)

    # Common human-readable English date formats.
    for fmt, is_date_only in (
        ("%Y/%m/%d %H:%M:%S", False),
        ("%Y/%m/%d %H:%M", False),
        ("%d %B %Y", True),
        ("%B %d, %Y", True),
        ("%d %b %Y", True),
        ("%b %d, %Y", True),
    ):
        try:
            naive_dt = datetime.strptime(text, fmt)
        except ValueError:
            continue
        if is_date_only:
            return ParsedTimestamp(
                naive_dt.replace(tzinfo=UTC), _date_only_provenance(default_name), date_only=True
            )
        if resolved_default is not None:
            return ParsedTimestamp(
                naive_dt.replace(tzinfo=resolved_default[0]).astimezone(UTC),
                resolved_default[1],
                date_only=False,
            )
        return ParsedTimestamp(naive_dt.replace(tzinfo=UTC), "naive_utc", date_only=False)

    return None


def parse_utc(value: object, *, default_tz: str | tzinfo | None = None) -> datetime:
    """Parse ``value`` into an aware UTC :class:`datetime`, applying ``default_tz`` to naive values.

    Raises :class:`ValueError` when ``value`` cannot be parsed.
    """
    parsed = parse_timestamp_with_provenance(value, default_tz=default_tz)
    if parsed is None:
        raise ValueError(f"cannot parse timestamp: {value!r}")
    return parsed.value


def as_utc(dt: datetime, *, default_tz: str | tzinfo | None = None) -> datetime:
    """Convert ``dt`` to UTC, interpreting naive values in ``default_tz`` (or UTC if ``None``)."""
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        resolved = resolve_tzinfo(default_tz)
        tz = resolved[0] if resolved is not None else UTC
        return dt.replace(tzinfo=tz).astimezone(UTC)
    return dt.astimezone(UTC)


def _coerce_confidence(value: PublishedAtConfidence | str | None) -> PublishedAtConfidence:
    if isinstance(value, PublishedAtConfidence):
        return value
    if isinstance(value, str):
        try:
            return PublishedAtConfidence(value.lower())
        except ValueError:
            return PublishedAtConfidence.UNKNOWN
    return PublishedAtConfidence.UNKNOWN


@dataclass(frozen=True)
class EffectiveAvailability:
    """Point-in-time availability summary for a document."""

    published_at: datetime | None
    published_at_confidence: PublishedAtConfidence
    published_at_tz: str | None
    date_only: bool
    first_seen_at: datetime
    ingested_at: datetime
    available_at: datetime
    edited_at: datetime | None
    forward_origin_at: datetime | None
    backfill: bool
    content_version: int
    prospective_available_at: datetime
    reaction_effective_at: datetime
    anchors_next_session_open: bool
    anchor_calendar_date: date | None

    def is_prospective_as_of(self, as_of: datetime) -> bool:
        """Whether this document (and its current content revision) was prospectively available
        at ``as_of``. Content recovered or imported after ``as_of`` returns ``False``."""
        return self.prospective_available_at <= as_utc(as_of)

    def anchor_session_open(
        self,
        session_opens: Iterable[datetime],
        *,
        market_tz: str | tzinfo = "UTC",
        as_of: datetime | None = None,
        prospective_only: bool = False,
    ) -> datetime | None:
        """Return the first trading session open anchored to this document, or ``None``.

        Rules:
        - A high/medium-confidence intraday timestamp anchors to the first session open strictly
          after ``reaction_effective_at`` (which accounts for ``edited_at`` when edited).
        - A date-only or low/unknown-confidence timestamp anchors to the **next** trading session
          open (strictly after the document's calendar day in ``market_tz``), never the same day's
          session open.
        - When ``prospective_only=True``, content recovered/imported after ``as_of`` is excluded
          (returns ``None``), and the anchor cannot precede ``prospective_available_at``.
        """
        if prospective_only and as_of is not None and not self.is_prospective_as_of(as_of):
            return None

        resolved_mkt = resolve_tzinfo(market_tz)
        mkt_tz = resolved_mkt[0] if resolved_mkt is not None else UTC

        cutoff = self.reaction_effective_at
        if prospective_only:
            cutoff = max(cutoff, self.prospective_available_at)

        skip_on_or_before_date: date | None = None
        if self.anchors_next_session_open:
            base_ts = self.published_at or self.first_seen_at
            local_date = base_ts.astimezone(mkt_tz).date()
            if self.anchor_calendar_date is not None:
                skip_on_or_before_date = max(self.anchor_calendar_date, local_date)
            else:
                skip_on_or_before_date = local_date
            if self.edited_at is not None:
                edit_local_date = self.edited_at.astimezone(mkt_tz).date()
                if edit_local_date > skip_on_or_before_date:
                    # If edited on a later day with an exact edit timestamp, cutoff handles it.
                    pass

        opens_utc = sorted(as_utc(ts, default_tz=mkt_tz) for ts in session_opens)
        for open_utc in opens_utc:
            if open_utc <= cutoff:
                continue
            if skip_on_or_before_date is not None:
                open_local_date = open_utc.astimezone(mkt_tz).date()
                if open_local_date <= skip_on_or_before_date:
                    continue
            return open_utc
        return None


def effective_availability(
    doc_or_row: Document | Mapping[str, Any] | None = None,
    *,
    published_at: datetime | None = None,
    published_at_confidence: PublishedAtConfidence | str | None = None,
    published_at_tz: str | None = None,
    first_seen_at: datetime | None = None,
    ingested_at: datetime | None = None,
    available_at: datetime | None = None,
    edited_at: datetime | None = None,
    forward_origin_at: datetime | None = None,
    backfill: bool | None = None,
    content_version: int | None = None,
    meta: Mapping[str, Any] | None = None,
    date_only: bool | None = None,
    market_tz: str | tzinfo | None = None,
) -> EffectiveAvailability:
    """Compute :class:`EffectiveAvailability` for a :class:`Document`, row dict, or keyword args."""
    if isinstance(doc_or_row, Document):
        published_at = doc_or_row.published_at if published_at is None else published_at
        published_at_confidence = (
            doc_or_row.published_at_confidence
            if published_at_confidence is None
            else published_at_confidence
        )
        published_at_tz = doc_or_row.published_at_tz if published_at_tz is None else published_at_tz
        first_seen_at = doc_or_row.first_seen_at if first_seen_at is None else first_seen_at
        ingested_at = (
            getattr(doc_or_row, "ingested_at", None)
            or doc_or_row.created_at
            or doc_or_row.first_seen_at
            if ingested_at is None
            else ingested_at
        )
        available_at = doc_or_row.available_at if available_at is None else available_at
        edited_at = getattr(doc_or_row, "edited_at", None) if edited_at is None else edited_at
        forward_origin_at = (
            getattr(doc_or_row, "forward_origin_at", None)
            if forward_origin_at is None
            else forward_origin_at
        )
        backfill = doc_or_row.backfill if backfill is None else backfill
        content_version = (
            getattr(doc_or_row, "content_version", 1)
            if content_version is None
            else content_version
        )
        meta = doc_or_row.meta if meta is None else meta
    elif isinstance(doc_or_row, Mapping):
        published_at = doc_or_row.get("published_at") if published_at is None else published_at
        published_at_confidence = (
            doc_or_row.get("published_at_confidence")
            if published_at_confidence is None
            else published_at_confidence
        )
        published_at_tz = (
            doc_or_row.get("published_at_tz") if published_at_tz is None else published_at_tz
        )
        first_seen_at = doc_or_row.get("first_seen_at") if first_seen_at is None else first_seen_at
        ingested_at = (
            doc_or_row.get("ingested_at")
            or doc_or_row.get("created_at")
            or doc_or_row.get("first_seen_at")
            if ingested_at is None
            else ingested_at
        )
        available_at = doc_or_row.get("available_at") if available_at is None else available_at
        edited_at = doc_or_row.get("edited_at") if edited_at is None else edited_at
        forward_origin_at = (
            doc_or_row.get("forward_origin_at") if forward_origin_at is None else forward_origin_at
        )
        backfill = doc_or_row.get("backfill", False) if backfill is None else backfill
        content_version = (
            doc_or_row.get("content_version", 1) if content_version is None else content_version
        )
        meta = doc_or_row.get("meta") if meta is None else meta

    now_fallback = datetime.now(UTC)
    pub_utc = as_utc(published_at) if published_at is not None else None
    conf = _coerce_confidence(published_at_confidence)
    if pub_utc is None:
        conf = PublishedAtConfidence.UNKNOWN

    seen_utc = as_utc(first_seen_at) if first_seen_at is not None else (pub_utc or now_fallback)
    ing_utc = as_utc(ingested_at) if ingested_at is not None else seen_utc
    avail_utc = as_utc(available_at) if available_at is not None else ing_utc
    edit_utc = as_utc(edited_at) if edited_at is not None else None
    fwd_utc = as_utc(forward_origin_at) if forward_origin_at is not None else None
    is_backfill = bool(backfill)
    ver = int(content_version or 1)

    is_date_only = (
        date_only if date_only is not None else is_date_only_provenance(published_at_tz, meta)
    )

    # Prospective availability: content recovered/imported today is never prospectively available
    # in the past. It cannot precede available_at, first_seen_at, or ingested_at (when backfilled
    # or recovered), nor can edited text precede edited_at.
    prospective_candidates = [avail_utc, seen_utc, ing_utc]
    if edit_utc is not None:
        prospective_candidates.append(edit_utc)
    prospective_at = max(prospective_candidates)

    # Market-reaction effective timestamp & next-session-open rule:
    # Date-only or low/unknown-confidence timestamps anchor to the NEXT trading session open.
    low_or_unknown = conf in (PublishedAtConfidence.LOW, PublishedAtConfidence.UNKNOWN)
    anchors_next = bool(is_date_only or low_or_unknown)

    resolved_mkt = resolve_tzinfo(market_tz)
    if resolved_mkt is None and published_at_tz:
        tz_part = (
            published_at_tz.split(":", 1)[1]
            if published_at_tz.startswith("date_only:")
            else published_at_tz
        )
        if tz_part not in ("date_only", "naive_utc", "first_seen_fallback"):
            try:
                resolved_mkt = resolve_tzinfo(tz_part)
            except ValueError:
                resolved_mkt = None
    ref_tz = resolved_mkt[0] if resolved_mkt is not None else UTC

    base_event_ts = pub_utc if pub_utc is not None else seen_utc
    anchor_cal_date: date | None = None
    if anchors_next:
        if is_date_only and pub_utc is not None:
            anchor_cal_date = pub_utc.date()
        else:
            anchor_cal_date = base_event_ts.astimezone(ref_tz).date()
        eod_local = datetime.combine(anchor_cal_date, time(23, 59, 59, 999999), tzinfo=ref_tz)
        reaction_at = max(base_event_ts, eod_local.astimezone(UTC))
    else:
        reaction_at = base_event_ts

    if edit_utc is not None and edit_utc > reaction_at:
        reaction_at = edit_utc

    return EffectiveAvailability(
        published_at=pub_utc,
        published_at_confidence=conf,
        published_at_tz=published_at_tz,
        date_only=is_date_only,
        first_seen_at=seen_utc,
        ingested_at=ing_utc,
        available_at=avail_utc,
        edited_at=edit_utc,
        forward_origin_at=fwd_utc,
        backfill=is_backfill,
        content_version=ver,
        prospective_available_at=prospective_at,
        reaction_effective_at=reaction_at,
        anchors_next_session_open=anchors_next,
        anchor_calendar_date=anchor_cal_date,
    )


def anchor_session_open(
    doc_or_row: Document | Mapping[str, Any] | EffectiveAvailability,
    session_opens: Iterable[datetime],
    *,
    market_tz: str | tzinfo = "UTC",
    as_of: datetime | None = None,
    prospective_only: bool = False,
) -> datetime | None:
    """Convenience wrapper returning the anchored trading session open for ``doc_or_row``."""
    avail = (
        doc_or_row
        if isinstance(doc_or_row, EffectiveAvailability)
        else effective_availability(doc_or_row, market_tz=market_tz)
    )
    return avail.anchor_session_open(
        session_opens,
        market_tz=market_tz,
        as_of=as_of,
        prospective_only=prospective_only,
    )


def build_revision_entry(
    *,
    version: int,
    blob_sha: str | None,
    text_sha256: str | None,
    superseded_at: datetime,
    published_at: datetime | None = None,
    edited_at: datetime | None = None,
    ingested_at: datetime | None = None,
) -> dict[str, Any]:
    """Build a serializable revision record for ``documents.meta['revisions']``."""
    entry: dict[str, Any] = {
        "version": int(version),
        "blob_sha": blob_sha,
        "text_sha256": text_sha256,
        "superseded_at": as_utc(superseded_at).isoformat(),
    }
    if published_at is not None:
        entry["published_at"] = as_utc(published_at).isoformat()
    if edited_at is not None:
        entry["edited_at"] = as_utc(edited_at).isoformat()
    if ingested_at is not None:
        entry["ingested_at"] = as_utc(ingested_at).isoformat()
    return entry


def append_revision(
    existing_revisions: Sequence[Mapping[str, Any]] | None,
    entry: Mapping[str, Any],
    *,
    max_revisions: int = MAX_REVISIONS,
) -> list[dict[str, Any]]:
    revisions = [dict(r) for r in (existing_revisions or ())]
    revisions.append(dict(entry))
    return revisions[-max_revisions:]


__all__ = [
    "MAX_REVISIONS",
    "MIN_PUBLISHED_AT",
    "MODERN_PUBLISHED_AT",
    "PUBLISHED_AT_FUTURE_SLACK",
    "RUSSIAN_PUBLISHER_TIMEZONES",
    "TIMEZONE_ALIASES",
    "EffectiveAvailability",
    "ParsedTimestamp",
    "anchor_session_open",
    "append_revision",
    "as_utc",
    "build_revision_entry",
    "effective_availability",
    "format_utc_offset",
    "is_date_only_provenance",
    "normalize_timezone_name",
    "parse_timestamp_with_provenance",
    "parse_utc",
    "provenance_from_aware_datetime",
    "resolve_publisher_timezone",
    "resolve_tzinfo",
]
