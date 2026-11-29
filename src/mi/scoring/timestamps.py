"""Timestamp columns of the scoring tables (`made_at`, `resolve_at`, `known_at`) in UTC.

Naive timestamps are taken as UTC, so one column may mix naive and aware values, as datetimes or as
text. Text is read value by value where its form fixes the date: ISO 8601 (year first, any offset),
dates that name the month (`January 2, 2020`, `3 Feb 2020`, RFC 2822) and other text pandas reads
(`2020-01-02 10:00 UTC`). Text without a year (`Jan 12`, `10:00`, `now`, `today`) is not a
date, though pandas would fill one in.
Two-digit calendar years `00` through `99` mean 2000 through 2099: the corpus and forecasts
are from 2019 onward. This fixed mapping never depends on the execution date or a parser cutoff.

A day and month written as numbers before the year (`01/02/2020`, `1.2.20`) can be read either way
round, including mixed separators and whitespace (`01 / 02  2020`), so all such dates in a column
are read in one order: month first, as pandas reads such a column, unless the first can only be day first
(`13/01/2020`). One that only fits the other order raises, like a value that cannot be read at all,
instead of being read the other way round.
Valid ordinal suffixes (`02nd/01/2020`) follow the same column order. Year tokens must be
unsuffixed, and day suffixes must attach to and agree with the day, in named and numeric calendars
alike. A suffix on the inferred month is invalid.

Callers read a column whole, once, before keeping some of its rows: which rows a status, stratum or
period keeps must not change how a numeric date reads.
"""

from __future__ import annotations

import re

import pandas as pd
from pandas.tseries.api import guess_datetime_format

# Regular expressions for `Series.str`. A month by name: the text says which number is the day.
_MONTH_NAME = (
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b"
)
# One separator grammar for classification and normalization, including whitespace by punctuation.
_NUMERIC_SEP = r"(?:\s*[./-]\s*|\s+)"
_YEAR = r"(?<!\d)\d{4}(?!\d)"
_DATE_SEP = r"(?:\s*[,/.]\s*|\s+|-)"
# Share complete day tokens between calendar validation and unit-clock boundaries. Ordinals
# must agree with the day (including 11th/12th/13th); the trailing letter boundary prevents an
# unsuffixed alternative from accepting just the numeric prefix of an invalid ordinal.
_DAY_FIELD = (
    r"(?<![\d:])(?:(?:0?1|21|31)st|(?:0?2|22)nd|(?:0?3|23)rd"
    r"|(?:0?[4-9]|1\d|2[04-9]|30)th|(?:0?[1-9]|[12]\d|3[01]))(?![\d:a-z])"
)
# A year must be a complete, unsuffixed token, never the prefix of an ordinal day.
_YEAR_FIELD = r"(?<![\d:a-z])(?:\d{4}|\d{2})(?![\d:a-z])"
# Year-first calendars fix the month position; only their day can carry an ordinal.
_MONTH_FIELD = r"(?<![\d:])(?:0?[1-9]|1[0-2])(?![\d:a-z])"
# Numeric ordinals share day validation with named dates and participate in the same
# column-wide order inference as unsuffixed numeric fields. Keep three capture groups.
_NUMERIC_DATE = (
    rf"(?<![\d:.])({_DAY_FIELD}){_NUMERIC_SEP}({_DAY_FIELD}){_NUMERIC_SEP}({_YEAR_FIELD})"
)
_YEAR_FIRST_DATE = rf"(?<!\d)\d{{4}}{_NUMERIC_SEP}{_MONTH_FIELD}{_NUMERIC_SEP}{_DAY_FIELD}"
# Include malformed suffixes here so invalid numeric calendars cannot reach fallback.
_NUMERIC_DATE_LIKE = r"(?<![\d:.])\d{1,4}[a-z]*(?:[\W_]+\d{1,4}[a-z]*){2}(?![\d:])"
_NAMED_DATE_WITH_YEAR = "|".join(
    _DATE_SEP.join(fields)
    for fields in (
        (_MONTH_NAME, _DAY_FIELD, _YEAR_FIELD),
        (_DAY_FIELD, _MONTH_NAME, _YEAR_FIELD),
        (_YEAR_FIELD, _MONTH_NAME, _DAY_FIELD),
        (_MONTH_NAME, _YEAR_FIELD, _DAY_FIELD),
    )
)
# Capture the year in each alternative without changing the validation grammar.
_NAMED_DATE_YEAR = re.compile(
    _NAMED_DATE_WITH_YEAR.replace(_YEAR_FIELD, f"({_YEAR_FIELD})"), re.IGNORECASE
)
# Mask whole numeric clock fields, not just their usual two-digit spelling: pandas also reads
# single-digit seconds/minutes, extra leading zeroes and dot/comma fractions. An unmasked suffix
# could otherwise supply a date field or expose the clock's signed offset as a four-digit year.
# This is masking, not validation; pandas still checks and reads the original text below.
_CLOCK_FIELD = r"\d+(?:[.,]\d+)?"
_MERIDIEM = r"[ap](?:[\s.]*m)?(?:\s*\.)?(?![a-z])"
# dateutil ignores punctuation and filler words between clock/zone tokens. Keep them inside
# the mask too, so an offset before a numeric date cannot look like a year-first date.
_CLOCK_GAP = r"(?:[\s.,;/'()]|-(?!\d)|\b(?:at|on|and|ad|m|t|of|st|nd|rd|th)\b)*"
_CLOCK_TOKEN = rf"(?:{_MERIDIEM}|(?:GMT|UTC|Z)(?![a-z])|[+-]\d+(?::\d+)?(?![\d:]))"
# All date checks use this same clock grammar: colon fields, an hour with a meridiem,
# or fields labelled with h/m/s (including pandas' hour/minute/second word forms).
# Mask the whole clock and its zone tokens so neither can participate in a date boundary.
_CLOCK_UNIT = r"(?:h(?:ours?)?|m(?:inutes?)?|s(?:econds?)?)(?![a-z])"
# After a unit, `30 01/02` can be an unlabelled clock field followed by a yearless date.
# A punctuated day/month pair, a four-digit year, or three whitespace-separated fields
# identify a complete numeric calendar. Keep the ambiguous `30 01/02` continuation masked.
_DATE_AFTER_UNIT = (
    rf"(?:{_DAY_FIELD}\s*[./-]\s*{_DAY_FIELD}{_NUMERIC_SEP}{_YEAR_FIELD}"
    rf"|{_DAY_FIELD}{_NUMERIC_SEP}{_DAY_FIELD}{_NUMERIC_SEP}\d{{4}}(?![\d:a-z])"
    rf"|{_DAY_FIELD}\s+{_DAY_FIELD}\s+{_YEAR_FIELD})"
)
# Mask unlabelled final fields too (`10h30`, `10h00m30`, `30m15`).
# A spaced final number can precede zone tokens or a date (`10h 30 +0100 Jan 2`).
# Mask it in every position, but leave a separated calendar year (`10h 2020 Jan 2`)
# or a whole named/numeric date visible. Named calendars use the same explicit-year
# grammar as validation, so `2 Jan 2020` survives while `30 Jan 2` cannot supply a year.
# Only day-first named dates need a separate guard: month-first dates start with text,
# four-digit years are guarded below, and `30 Jan 2` must remain a clock continuation.
# Exclude whole numeric dates: their hyphens could otherwise look like chained offsets.
_UNIT_CLOCK = (
    rf"{_CLOCK_FIELD}\s*{_CLOCK_UNIT}(?:\s*{_CLOCK_FIELD}\s*{_CLOCK_UNIT})*"
    rf"(?:{_CLOCK_FIELD}|\s+(?!{_YEAR_FIRST_DATE}|{_DATE_AFTER_UNIT}"
    rf"|{_DAY_FIELD}{_DATE_SEP}{_MONTH_NAME}{_DATE_SEP}{_YEAR_FIELD}|{_YEAR}){_CLOCK_FIELD})?"
)
# A signed colon field is an offset, not a separate clock, even after the date.
_CLOCK = (
    rf"(?<![\d+-])(?:{_CLOCK_FIELD}:{_CLOCK_FIELD}(?::{_CLOCK_FIELD})?"
    rf"|{_CLOCK_FIELD}\s*{_MERIDIEM}"
    rf"|{_UNIT_CLOCK})"
    rf"(?:{_CLOCK_GAP}{_CLOCK_TOKEN})*"
)


def to_utc(col: pd.Series) -> pd.Series:
    """`col` as UTC timestamps on the same index (module docstring). Raises `ValueError` naming
    the column and the values it cannot read."""
    return pd.to_datetime(parse_timestamps(col), utc=True)


def parse_timestamps(col: pd.Series) -> pd.Series:
    """Strictly parse a whole column, retaining each timestamp's timezone (or lack of one).

    The object result holds the actual parsed timestamps, so scalar and producer consumers
    never need to reparse the original spelling to recover a timezone. Numeric date order
    is established before any rows are selected, just as for `to_utc`.
    Two-digit calendar years always map `00`-`99` to 2000-2099, independent of the current date.
    """
    return _parse_timestamps(col)


def validate_timestamp(value: str, name: str) -> None:
    """Validate forecast text without choosing the numeric order of its future batch.

    A numeric ordinal may be a day under either order. The batch parser must still infer
    one order from the whole column and reject any suffix that then marks a month.
    """
    _parse_timestamps(pd.Series([value], name=name), infer_order=False)


def _parse_timestamps(col: pd.Series, *, infer_order: bool = True) -> pd.Series:
    # Inspect values, not the dtype: categorical and mixed object columns can carry text too.
    # Materialize categories so map/str operations follow row order and ignore unused categories.
    values = col.reset_index(drop=True).astype(object)  # tables may repeat index labels
    is_text = values.map(lambda v: isinstance(v, str)).astype(bool)
    if not is_text.any():  # datetimes or numbers: nothing to read
        return values.map(pd.Timestamp).set_axis(col.index)
    text = values[is_text]
    # Pandas' ISO parser also accepts `now` and `today`. Only calendar text with an explicit
    # leading year belongs on this fast path; relative values must reach validation below.
    iso_text = text[text.str.match(r"\s*[+-]?\d{4}")]
    iso = _read_text(iso_text, "ISO8601").reindex(text.index)
    rest = text[iso.isna()]  # not ISO 8601, or a null marker such as "NaT"
    # Check ordinals before masking clocks: an implicit unit-clock continuation can hide
    # the numeric prefix of a malformed ordinal and otherwise expose it to fallback parsing.
    # Strip only valid attached suffixes, leaving their numbers visible so a detached suffix
    # separated by whitespace or punctuation (both ignored by pandas) is still rejected.
    # This also catches extra suffixes after an attached one before fallback can swap dates.
    ordinal_text = rest.str.replace(
        rf"{_DAY_FIELD}(?<=[a-z])", lambda m: m[0][:-2], case=False, regex=True
    )
    # A separated complete Thursday token is a weekday, not a suffix starting with `th`.
    # Attached tokens and incomplete/extended weekday spellings must still fail this check.
    valid_ordinals = ~ordinal_text.str.contains(
        r"(?<![\d:])\d+(?:[\W_]+(?!thu(?:rsday)?\b))?(?:st|nd|rd|th)[a-z]*", case=False
    )
    rest = rest[valid_ordinals]
    # Numeric dates cannot cross a clock, even one between the day/month and a genuine year.
    # Keep positions so only the recognized date portion of the original text is normalized.
    date_text = rest.str.replace(_CLOCK, lambda m: "_" * len(m[0]), case=False, regex=True)
    validation = rest.str.replace(_CLOCK, lambda m: " " * len(m[0]), case=False, regex=True)
    named = rest.str.contains(_MONTH_NAME, case=False).astype(bool)
    year_first = date_text.str.contains(_YEAR_FIRST_DATE, case=False).astype(bool)
    # Without this exclusion, 2020-01-02 10 would look like the numeric date 01-02 10.
    # Capture the prefix and whole date too: their lengths locate the date in the original text.
    fields = date_text[~named & ~year_first].str.extract(rf"(?is)^(.*?)({_NUMERIC_DATE})").dropna()
    numeric = rest.index.isin(fields.index)
    # Check for an explicit year before fallback parsing: pandas fills in a year for yearless
    # text, sometimes year 1, sometimes the execution year (e.g. `10:00 Jan 2`). Named dates
    # also support two-digit years; clock and offset numbers must not stand in for a year.
    named_year = validation.str.contains(_NAMED_DATE_WITH_YEAR, case=False)
    numeric_like = validation.str.contains(_NUMERIC_DATE_LIKE, case=False)
    other = ~numeric & (
        (named & named_year)
        | (~named & validation.str.contains(_YEAR) & (~numeric_like | year_first))
    )
    read = _join(
        [
            values[~is_text].map(pd.Timestamp),  # typed datetimes keep their supplied timezone
            iso,
            _numeric_dates(rest[numeric], fields, infer_order=infer_order),
            _one_by_one(rest[other]),
        ]
    ).reindex(values.index)
    unread = text[read[text.index].isna()]
    nulls = [s for s in unread.unique() if _null_text(s)]
    bad = unread[~unread.isin(nulls)].drop_duplicates()
    if not bad.empty:
        raise ValueError(
            f"{col.name} must be datetimes or date strings, with numeric dates (01/02/2020) all "
            f"day first or all month first; cannot read {bad.head(3).tolist()}"
        )
    return read.where(read.notna(), pd.NaT).set_axis(col.index)


def _numeric_dates(
    dates: pd.Series, fields: pd.DataFrame, *, infer_order: bool = True
) -> pd.Series:
    """`dates`, whose first two matched numbers are day and month in some order, read in the order
    of the first that fits either (month first if both). Dates that only fit the other order are
    left out, unread."""
    # Suffixes have already passed _DAY_FIELD. Strip only the matched date fields so
    # offsets, clock units and their original positions remain intact during normalization.
    suffixed = fields[[2, 3]].apply(lambda col: col.str.contains(r"[a-z]$", case=False))
    fields = fields.copy()
    for field in (2, 3):
        fields[field] = fields[field].str.replace(r"(?i)(?:st|nd|rd|th)$", "", regex=True)
    month_first = fields[2].astype(int).between(1, 12)
    day_first = fields[3].astype(int).between(1, 12)
    if not infer_order:
        # Construction validates a single value in either possible order. Keep its text
        # unchanged so the eventual column, rather than its ordinal, determines the order.
        month_first &= ~suffixed[2]
        day_first &= ~suffixed[3]
    fits_one = month_first | day_first
    dayfirst = fits_one.any() and not month_first[fits_one.idxmax()]
    fits = day_first if dayfirst else month_first
    # Infer order from the numbers as usual, then enforce the suffix's field identity.
    # An ordinal marks a day; stripping it must never turn it into an accepted month.
    fits &= ~suffixed[3 if dayfirst else 2]
    # Every date read here fits `dayfirst`, so pandas reads it that way round, never swapped.
    # Normalize the date's separators so a hyphen before the year cannot be read as a UTC
    # offset (e.g. `10:00 01/02-2020`). Clocks and their fractions cannot start this pattern.
    normalized = dates[fits].copy()
    for i, prefix, date, first, second, year in fields[fits].itertuples():
        # A standalone signed number after a yearless date can be an offset (`10:00 01/02
        # -0200`). Do not turn it into a year by rewriting its sign as a date separator.
        # Contiguous date hyphens (`01/02-2020`) and spaced separators (`01/02 - 2020`)
        # still normalize as before; a genuine year in the original text also stays valid.
        before_year = date[: -len(year)]
        start = len(prefix)
        if len(year) == 2:
            year = f"20{year}"
        if before_year.endswith("-") and before_year[-2:-1].isspace():
            # Expand the year in the original separators before probing leap-day validity.
            # A neutral clock still lets Period distinguish a signed offset from a year.
            probe = dates[i][:start] + before_year + year + dates[i][start + len(date) :]
            calendar = _calendar_for_year_check(pd.Series([probe]))
            if not _has_year(calendar.iloc[0]):
                normalized = normalized.drop(i)
                continue
        normalized[i] = (
            dates[i][:start] + f"{first}/{second}/{year}" + dates[i][start + len(date) :]
        )
    return _one_by_one(normalized, dayfirst)


def _one_by_one(text: pd.Series, dayfirst: bool = False) -> pd.Series:
    """The values of `text` that can be read, each on its own: those in the format of the first
    value all at once, as pandas reads a column, the rest one by one."""
    text = text.map(_expand_named_year)
    # Clock masking locates date fields; it cannot validate every token pandas accepts (e.g.
    # repeated offsets). Period's calendar parser leaves missing years at 1 rather than filling
    # in the execution year as Timestamp can. Retain a neutral clock so a zone separated from
    # the clock by the date (`10AM Jan 2 2020 +0100`) is still read as a zone, never as a year.
    # This also avoids imposing Period's compact/unit clock grammar on real dates; to_datetime
    # still determines the final instant, fractions and column-wide day/month order below.
    calendar = _calendar_for_year_check(text)
    text = text[calendar.map(_has_year).astype(bool)]
    if text.empty:
        return _join([])
    fmt = guess_datetime_format(text.iloc[0], dayfirst=dayfirst)
    read = None if fmt is None else _read_text(text, fmt)
    rest = text if read is None else text[read.isna()]
    one = _read_text(rest, "mixed", dayfirst)
    return _join([read, one[one.map(lambda at: pd.isna(at) or at.year != 1)]])


def _expand_named_year(text: str) -> str:
    """Expand a named calendar's two-digit year before pandas can choose a century."""
    calendar = re.sub(_CLOCK, lambda m: " " * len(m[0]), text, flags=re.IGNORECASE)
    match = _NAMED_DATE_YEAR.search(calendar)
    if match is not None:
        for group, year in enumerate(match.groups(), start=1):
            if year is not None and len(year) == 2:
                start = match.start(group)
                return text[:start] + "20" + text[start:]
    return text


def _read_text(text: pd.Series, fmt: str, dayfirst: bool = False) -> pd.Series:
    """Parse with the chosen column format, keeping zones even in a mixed-zone column."""
    return pd.Series(
        [pd.to_datetime(s, format=fmt, dayfirst=dayfirst, errors="coerce") for s in text],
        index=text.index,
        dtype=object,
        name=text.name,
    )


def _calendar_for_year_check(text: pd.Series) -> pd.Series:
    """Neutralize clocks and validated day suffixes for Period's calendar parser."""
    # Period cannot read every numeric ordinal after a neutral clock. Calendar validation
    # already checked the tokens; strip valid day suffixes for this year-presence probe only.
    return text.str.replace(_CLOCK, " 00:00 ", case=False, regex=True).str.replace(
        rf"{_DAY_FIELD}(?<=[a-z])", lambda m: m[0][:-2], case=False, regex=True
    )


def _has_year(text: str) -> bool:
    """Whether fallback text supplies a year instead of using the parser's default."""
    try:
        return pd.Period(text, freq="s").year != 1
    except (ValueError, OverflowError):
        return False


def _join(parts: list[pd.Series | None]) -> pd.Series:
    """The timestamps read in `parts`, NaT dropped, preserving each parsed zone and precision."""
    found = [p.dropna() for p in parts if p is not None]
    found = [p for p in found if not p.empty]
    return pd.concat([p.astype(object) for p in found]) if found else pd.Series([], dtype=object)


def _null_text(s: str) -> bool:
    """Whether pandas reads `s` as a missing timestamp ("", "NaT", "nan") rather than failing."""
    try:
        return pd.isna(pd.to_datetime(s, format="ISO8601"))
    except ValueError:
        return False


def utc_instant(value: object, name: str) -> pd.Timestamp:
    """One timestamp in UTC, read like a value of a column (`to_utc`)."""
    return to_utc(pd.Series([value], name=name)).iloc[0]


def parse_timestamp(value: object, name: str) -> pd.Timestamp:
    """A scalar with strictly parsed text, retaining its supplied timezone (or lack of one).

    Price-series helpers need naive timestamps for naive indexes and aware timestamps for aware
    indexes. Keep that contract while using exactly the table parser's calendar/clock rules.
    Typed datetime values already identify their date and need no text validation.
    """
    if not isinstance(value, str):
        return pd.Timestamp(value)
    return parse_timestamps(pd.Series([value], name=name)).iloc[0]
