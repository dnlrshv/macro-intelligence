"""Per-entity validation for annotation schemas v2–v4.

Keep valid top-level fields and entities with anchored evidence, and record every loss.
V3 additionally requires a verbatim surface name for every target.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import pairwise
from typing import Any

from pydantic import ValidationError

from mi.core.forecast_key import normalise_text
from mi.extraction.contracts import (
    AnnotationEntityPayloadV2,
    AnnotationEntityPayloadV3,
    AnnotationEntityPayloadV4,
    AnnotationPayloadV2,
    AnnotationPayloadV3,
    AnnotationPayloadV4,
    AnnotationSignalType,
    UnspecifiedHorizon,
)

VALIDATOR_VERSION = "v2"
MAX_ENTITIES = 12
MAX_QUOTE_CHARS = 200
MAX_TARGET_NAME_CHARS = 60
ALLOCATION_REMAINDER_FIELD = "remaining_explicit_allocations"

# Drop reasons (stable strings: stored, exported and counted by the re-score harness).
DROP_INVALID = "invalid_entity"
DROP_QUOTE_TOO_LONG = "quote_too_long"
DROP_QUOTE_NOT_FOUND = "quote_not_found"
DROP_OVER_CAP = "over_entity_cap"
DROP_SURFACE_NOT_IN_TEXT = "unresolved_text_not_in_document"
DROP_MISSING_SURFACE = "missing_unresolved_text"
DROP_INVALID_TARGET_NAME = "invalid_target_name"
DROP_INVALID_QUOTE = "invalid_quote_fields"
DROP_ACTUAL_WITHOUT_COMPARATOR = "actual_without_comparator"
DROP_ACTUAL_SIGN_MISMATCH = "actual_sign_mismatch"
DROP_HEADING_TARGET_MISMATCH = "heading_target_mismatch"
# A missing or non-list ``entities`` value: one pseudo-drop with index None (Round 3).
DROP_INVALID_LIST = "invalid_entity_list"

_SPACES = frozenset("            　")
_REMOVED = frozenset("­​‌‍⁠﻿")
_FOLD = {
    **dict.fromkeys("“”„‟«»″‶", '"'),
    **dict.fromkeys("‘’‚‛′‵", "'"),
    **dict.fromkeys("‐‑‒–—―−﹘﹣－", "-"),
}


def canonical_measure(measure: str | None, *, pre_q11l: bool = False) -> str:
    """Normalize comparable measure names for validation and scoring."""
    value = normalise_text((measure or "").replace("_", " "))
    if pre_q11l:
        return {
            "net profit": "net income",
            "чистая прибыль": "net income",
            "выручка": "revenue",
            "дивиденд": "dividend",
            "инфляция": "cpi",
        }.get(value, value)
    if value.startswith("market-implied "):
        return "market-implied " + canonical_measure(value[len("market-implied ") :])
    # CPI frequency remains meaningful even when it is written as a qualifier.
    monthly = re.search(
        r"\b(?:mom|m/m|м/м|мм|monthly|month.on.month|month.over.month)\b|месяч", value
    )
    value = value.rstrip(".")
    while qualifier := _MEASURE_PERIOD_QUALIFIER.search(value):
        value = value[: qualifier.start()]
    if re.search(r"\binflation\s+\(?expectations\b|инфляционн\w*\s+ожидани\w*", value):
        return value
    if re.search(r"\b(?:cpi|inflation|consumer prices?)\b|инфляц|потребительск\w*\s+цен\w*", value):
        return "cpi mom" if monthly else "cpi"
    if re.search(r"\ballocation\b", value):
        return "allocation"
    if re.search(r"\bnet\s+(?:income|profit)\b|чист\w*\s+прибыл\w*", value):
        return "net income"
    if re.search(r"\brevenue\b|выручк\w*", value):
        return "revenue"
    if re.search(r"\bdividend\s+yield\b|дивидендн\w*\s+доходност\w*", value):
        return "dividend yield"
    if re.search(r"\bdividends?\b|дивиденд\w*", value):
        return "dividend"
    if re.search(r"\bpolicy rate\b|ключев\w*\s+ставк\w*", value):
        return "policy rate"
    if re.search(
        r"\b(?:sovereign|government|treasury|gilt|bund|bond|us|uk|japanese|german|french|russian|australian|chinese|[a-z]+ treasury)\s+yields?\b|доходност\w*\s+офз",
        value,
    ):
        return "bond yield"
    if re.search(
        r"\bprice\s+versus\b|\b(?!target\b)[\w-]+\s+price\b(?!\s+(?:target|index)\b)", value
    ):
        return "price"
    return value


_SOVEREIGN_DEBT = r"treasur(?:y|ies)|gilts?|bunds?|офз|гособлигац\w*"
_ALLOCATION_ASSET = re.compile(
    r"\b(?:(?P<credit>credit|(?:high[- ]yield|investment[- ]grade)(?:\s+bonds?)?|corporate bonds?|"
    r"кредит\w*|корпоративн\w*\s+облигац\w*)|"
    rf"(?P<rates>rates?|bonds?|duration|fixed income|{_SOVEREIGN_DEBT}|"
    r"sovereigns?|ставк\w*|облигац\w*)|"
    r"(?P<equities>equit(?:y|ies)|stocks?|shares?|акци\w*)|"
    r"(?P<commodities>commodit(?:y|ies)|сырь\w*)|"
    r"(?P<fx>currenc(?:y|ies)|forex|fx|валют\w*))\b",
    re.I,
)


def allocation_asset_class(row: Mapping[str, Any]) -> str:
    """Identify the asset class from row qualifiers or the matching stance phrase."""
    name, quote, direction = (
        row.get(key) for key in ("unresolved_text", "evidence_quote", "direction")
    )
    if isinstance(name, str) and isinstance(quote, str):
        if heading := allocation_heading(name):
            name = heading[0]
        classes = set(_allocation_view_classes(quote, name, direction)) - {""}
        if len(classes) == 1:
            return classes.pop()
    for key in ("label_en", "measure"):
        if isinstance(value := row.get(key), str):
            classes = {match.lastgroup for match in _ALLOCATION_ASSET.finditer(value)}
            if len(classes) == 1:
                return classes.pop() or ""
    if not isinstance(name, str) or not isinstance(quote, str):
        return ""
    classes = {
        match.lastgroup
        for phrase, sign, _ in _allocation_phrases(quote)
        if (type(direction) is not int or direction == sign) and anchored_surface(name, phrase)
        for match in _ALLOCATION_ASSET.finditer(phrase)
    }
    return (classes.pop() or "") if len(classes) == 1 else ""


def normalize_for_anchor(text: str) -> tuple[str, list[int]]:
    """``(normalized, positions)``: ``normalized[i]`` comes from ``text[positions[i]]``.

    Runs of whitespace (including NBSP and other Unicode spaces) become one space; typographic
    quotes and dashes fold to ASCII; soft hyphens and zero-width characters are removed. Letters,
    digits, case and punctuation are otherwise unchanged (no ellipsis expansion, no
    de-hyphenation, no case folding).
    """
    out: list[str] = []
    positions: list[int] = []
    for index, char in enumerate(text):
        if char in _REMOVED:
            continue
        if char.isspace() or char in _SPACES:
            if out and out[-1] == " ":
                continue
            out.append(" ")
            positions.append(index)
            continue
        out.append(_FOLD.get(char, char))
        positions.append(index)
    return "".join(out), positions


def reanchor_quote(quote: str, text: str) -> tuple[int, int] | None:
    """The span of ``text`` whose normalization equals the normalized ``quote`` (first match)."""
    needle, _ = normalize_for_anchor(quote)
    needle = needle.strip(" ")
    if not needle:
        return None
    haystack, positions = normalize_for_anchor(text)
    at = haystack.find(needle)
    if at < 0:
        return None
    return positions[at], positions[at + len(needle) - 1] + 1


def anchor_quote(
    quote: str, text: str, char_start: int | None = None, char_end: int | None = None
) -> tuple[int, int, str] | None:
    """``(start, end, method)`` of ``quote`` in ``text``, or None.

    ``method`` is ``exact`` (the offsets match, or no offsets and an exact substring),
    ``offsets_corrected`` (an exact substring elsewhere than the given offsets) or
    ``normalized`` (:func:`reanchor_quote`).
    """
    if not quote:
        return None
    if (
        char_start is not None
        and char_end is not None
        and 0 <= char_start < char_end <= len(text)
        and text[char_start:char_end] == quote
    ):
        return char_start, char_end, "exact"
    if char_start is not None and char_end is None and text.startswith(quote, char_start):
        return char_start, char_start + len(quote), "offsets_corrected"
    if char_end is not None and char_start is None:
        start = char_end - len(quote)
        if start >= 0 and char_end <= len(text) and text[start:char_end] == quote:
            return start, char_end, "offsets_corrected"
    at = text.find(quote)
    if at >= 0:
        method = "exact" if char_start is None and char_end is None else "offsets_corrected"
        return at, at + len(quote), method
    span = reanchor_quote(quote, text)
    if span is None:
        return None
    return span[0], span[1], "normalized"


# --- summary grounding -----------------------------------------------------------------------

_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
# Claims about the document's own metadata (its publication/release date, timestamps). The trial's
# bulk seat wrote "The announcement is dated July 16, 2024, later than the document's stated
# publication date" from prompt metadata, not from the text.
_META_RE = re.compile(
    r"publication date|date of publication|publish(?:ed|ing) date|release date of (?:the|this) "
    r"(?:document|article|report)|posting date|metadata|time ?stamp|"
    r"(?:document|article|report|page)['’]s (?:stated |listed |given |reported )?date",
    re.IGNORECASE,
)


def summary_grounding_error(summary: str, text: str, title: str | None = None) -> str | None:
    """Why ``summary`` makes a date/metadata claim the document does not support, else None.

    Two deterministic checks: every four-digit year (1900-2099) in the summary occurs in the
    document text or title, and the summary does not talk about the document's publication date,
    timestamps or metadata unless the text itself uses that phrase.
    """
    source = f"{title or ''}\n{text}"
    for year in dict.fromkeys(_YEAR_RE.findall(summary)):
        if year not in source:
            return f"summary_en states the year {year}, which the document does not contain"
    meta = _META_RE.search(summary)
    if meta and meta.group(0).casefold() not in source.casefold():
        return (
            f"summary_en makes a claim about document metadata ({meta.group(0)!r}) "
            "that the document text does not state"
        )
    return None


# --- the validator -----------------------------------------------------------------------------


@dataclass
class ValidationOutcome:
    """The result of :func:`validate_annotation_v2` for one model output."""

    version: str = VALIDATOR_VERSION
    payload: AnnotationPayloadV2 | None = None  # kept entities, quotes as document substrings
    spans: list[tuple[int, int]] = field(default_factory=list)
    error: str | None = None  # whole-annotation discard reason
    entities_in: int = 0
    kept_indexes: list[int] = field(default_factory=list)  # model indexes of kept entities
    dropped: list[dict[str, Any]] = field(default_factory=list)
    reanchored: list[dict[str, Any]] = field(default_factory=list)
    # Model indexes of entities whose unresolved_text the document does not contain (dropped or
    # cleared), and of the kept entities whose ungrounded unresolved_text was cleared.
    surface_not_in_text: list[int] = field(default_factory=list)
    surface_cleared: list[dict[str, Any]] = field(default_factory=list)
    surface_reanchored: list[dict[str, Any]] = field(default_factory=list)
    notes: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.error is None and self.payload is not None

    def failing_quotes(self) -> list[int]:
        """Model indexes of entities dropped only because their quote was not found."""
        return [d["index"] for d in self.dropped if d["reason"] == DROP_QUOTE_NOT_FOUND]

    def record(self) -> dict[str, Any]:
        """The JSON validation record stored with the annotation (``data["validation"]``)."""
        dropped = self.dropped
        if not self.ok and self.entities_in:
            dropped = [
                {"index": index, "reason": "annotation_discarded", "detail": self.error}
                for index in range(self.entities_in)
            ]
        return {
            "validator": self.version,
            "status": "ok" if self.ok else "discarded",
            "error": self.error,
            "entities_in": self.entities_in,
            "entities_kept": len(self.kept_indexes),
            "kept_indexes": self.kept_indexes,
            "dropped_entities": len(dropped),
            "all_entities_dropped": bool(self.entities_in and not self.kept_indexes),
            "notes": list(self.notes),
            "dropped": dropped,
            "reanchored": self.reanchored,
            "unresolved_text_not_in_document": self.surface_not_in_text,
            "unresolved_text_cleared": self.surface_cleared,
            "surface_reanchored": self.surface_reanchored,
            "limits": {"max_entities": MAX_ENTITIES, "max_quote_chars": MAX_QUOTE_CHARS},
        }


def excludes_annotation_vote(data: Mapping[str, Any]) -> bool:
    """Exclude discarded attempts and successful cells that lost every emitted entity."""
    validation = data.get("validation") or {}
    status = data.get("status")
    return (
        status == "discarded"
        # Failed provider calls can carry a synthesized validation record for audit.
        or (status != "failed" and validation.get("status") == "discarded")
        or bool(validation.get("all_entities_dropped"))
        or (validation.get("entities_in", 0) > 0 and validation.get("entities_kept") == 0)
    )


def _surface_in_text(entity: AnnotationEntityPayloadV2, text: str) -> bool:
    if not entity.unresolved_text:
        return True
    needle, _ = normalize_for_anchor(entity.unresolved_text.casefold())
    haystack, _ = normalize_for_anchor(text.casefold())
    return needle.strip(" ") in haystack


# Prefer an exact whole surface. Only extend a Cyrillic name when one unique, short,
# common case ending is attached. This does not stem, translate or guess a missing name.
_CYRILLIC_NAME = re.compile(r"[А-ЯЁа-яё][а-яё]+(?:[- ][А-ЯЁа-яё][а-яё]+)*")
_CASE_ENDINGS = r"а|я|у|ю|е|ы|и|ом|ем|ой|ою"
_ACTION_NAME = re.compile(
    r"(?:(?:(?:further|additional|more|new|future|potential|possible) )?(?:interest |policy )?rate (?:hikes?|cuts?|increases?|decreases?)|"
    r"(?:hiking|cutting|raising|lowering) (?:interest |policy )?rates?|"
    r"(?:announce|approve|increase|decrease|raise|lower|cut|hike|buy|sell)(?:s|d)?|"
    r"(?:dividend|tax|price) (?:cuts?|hikes?|increases?|decreases?)|"
    r"(?:повысил[аи]?|снизил[аи]?|объявил[аи]?|утвердил[аи]?|повышение|снижение)|"
    r"(?:рост|повышение|снижение|понижение) (?:ключевой |процентной )?ставки|"
    r"(?:signaled further tightening|further tightening signaled)|"
    r"rate hike[s]? and rate cut[s]?)",
    re.IGNORECASE,
)


_SENTENCE_NAME = re.compile(
    r"[:;!?]|\b(?:is|are|was|were|would|could|should|expects?|rose|fell)\b",
    re.IGNORECASE,
)


def target_name_error(surface: Any) -> str | None:
    if not isinstance(surface, str):
        return "a verbatim target name is required"
    name, _ = normalize_for_anchor(surface)
    name = name.strip(" ")
    if not name:
        return "a verbatim target name is required"
    if len(name) > MAX_TARGET_NAME_CHARS:
        return f"the target name exceeds {MAX_TARGET_NAME_CHARS} characters"
    if _ACTION_NAME.fullmatch(name.strip(" .:")) or (
        not name.startswith("OKVED2:") and _SENTENCE_NAME.search(name)
    ):
        return "the surface names an action or contains a sentence"
    return None


def anchored_surface(surface: str, text: str) -> str | None:
    """Return a contiguous verbatim slice for a whole, normalized target name."""
    pattern = rf"(?<!\w){re.escape(surface)}(?!\w)"
    if re.search(pattern, text):
        return surface
    name, _ = normalize_for_anchor(surface)
    name = name.strip(" ")
    if not name:
        return None
    haystack, positions = normalize_for_anchor(text)
    pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
    if match := re.search(pattern, haystack):
        return text[positions[match.start()] : positions[match.end() - 1] + 1]
    if not _CYRILLIC_NAME.fullmatch(name):
        return None
    forms: dict[str, str] = {}
    pattern = rf"(?<!\w){re.escape(name)}(?:{_CASE_ENDINGS})(?!\w)"
    for match in re.finditer(pattern, haystack):
        forms[match[0]] = text[positions[match.start()] : positions[match.end() - 1] + 1]
        if len(forms) > 1:
            return None
    return next(iter(forms.values()), None)


def quote_anchored_surface(surface: str, text: str) -> str | None:
    """Return a contiguous verbatim slice for a whole, normalized target name."""
    pattern = rf"(?<!\w){re.escape(surface)}(?!\w)"
    if match := re.search(pattern, text, re.I):
        return match[0]
    name, _ = normalize_for_anchor(surface)
    name = name.strip(" ")
    if not name:
        return None
    haystack, positions = normalize_for_anchor(text)
    pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
    if match := re.search(pattern, haystack, re.I):
        return text[positions[match.start()] : positions[match.end() - 1] + 1]
    if not _CYRILLIC_NAME.fullmatch(name):
        return None
    forms: dict[str, str] = {}

    def inflected(word: str) -> str:
        stem = re.sub(
            r"(?:ого|его|ому|ему|ыми|ими|ая|яя|ое|ее|ые|ие|ой|ей|ый|ий|ую|юю|ам|ям|ах|ях|ом|ем|а|я|ы|и|е|у|ю|ь)$",
            "",
            word,
            flags=re.I,
        )
        return (
            re.escape(stem)
            + rf"(?:{_CASE_ENDINGS}|ого|его|ому|ему|ыми|ими|ая|яя|ое|ее|ые|ие|ей|ый|ий|ую|юю|ам|ям|ах|ях|ью|ь)?"
            if len(stem) >= 3
            else re.escape(word)
        )

    pattern = r"(?<!\w)" + r"([ -])".join(inflected(w) for w in re.split(r"[ -]", name)) + r"(?!\w)"
    for match in re.finditer(pattern, haystack, re.I):
        forms[match[0]] = text[positions[match.start()] : positions[match.end() - 1] + 1]
        if len(forms) > 1:
            return None
    return next(iter(forms.values()), None)


_STANCES = {
    1: r"overweight|positive on|constructive on|buy(?:ing)?|перевес\w*|покуп\w*|выше (?:рынка|бенчмарка)|увеличить (?:долю|вес)",
    -1: r"underweight|negative on|cautious on|sell(?:ing)?|недовес\w*|прода\w*|ниже (?:рынка|бенчмарка)|снизить (?:долю|вес)",
    0: r"(?:remain |stay )?neutral(?: on)?|нейтральн\w*(?: (?:позици\w*|вес\w*|дол\w*))?",
}
_STANCE_SIGNS = {sign: re.compile(rf"\b(?:{words})\b", re.I) for sign, words in _STANCES.items()}
_HEADING_STANCE = re.compile(
    rf"(?P<name>[^:\n]+):\s*(?P<stance>{'|'.join(_STANCES.values())})[. ]*", re.I
)
_HEADING_STANCE_START = re.compile(
    rf"[^:\n]{{1,80}}:[ \t]*(?:{'|'.join(_STANCES.values())})\b", re.I
)
_HOUSE_STANCE = re.compile(
    r"\b(?:we (?:(?:therefore|still|also|now) )?(?:are|remain|stay|go|recommend|prefer|hold|maintain|move to|continue to be|have (?:upgraded|downgraded))|"
    r"our (?:view|stance|allocation|position|recommendation)|"
    r"мы (?:сохраняем|держим|рекомендуем|покупаем|прода[её]м)|"
    r"наш[аи]? (?:позиция|рекомендация|взгляд))\b",
    re.I,
)
_NEGATED_STANCE = re.compile(r"\b(?:not|no longer|не)\s+(?:currently\s+)?$", re.I)
_ALLOCATION_CLAUSE_BREAK = re.compile(
    r"[\n;!?]|\.(?=[ \t]+[A-ZА-ЯЁ]|$)|,?[ \t]*\b(?i:but|while|whereas|тогда\s+как|но)\b|,\s*а\s+"
)
_CONSTRUCTIVE_VIEW_BREAK = re.compile(
    r",\s*(?=with\s+any\s+constructive\s+rate\s+view\s+expressed\s+via\b)", re.I
)
_ALLOCATION_LIST_BREAK = re.compile(r",\s*(?:(?:and|и)\b)?|\b(?:and|и)\b", re.I)
_PAST_STANCE = re.compile(r"\b(?:formerly|previously|used to|ранее|прежде)\b", re.I)
_RELATIVE_ALLOCATION = re.compile(r"(?:\bwe\s+|^\s*)prefer\s+(.+?)\s+over\s+(.+)", re.I)
_RELATIVE_ALLOCATION_CONTEXT = re.compile(r"[,.;]|\s+(?:as|because|amid|given)\s+", re.I)
_ALLOCATION_VIEWS = tuple(
    (sign, asset, re.compile(pattern, re.I))
    for sign, asset, pattern in (
        (
            1,
            "rates",
            r"(?:^\s*(?:any\s+)?|\bwe\s+(?:therefore\s+)?remain\s+neutral\s+on\s+"
            r"[^,;.!?]+,\s*with\s+any\s+)constructive\s+rate\s+view\s+expressed\s+via\s+"
            r"(front[- ]end\s+positioning\s*\([^)]*\)\s+and\s+curve\s+steepeners?)\b",
        ),
        (
            1,
            "rates",
            r"(?:\bwe\s+|^\s*)favou?r\s+(?:the\s+|a\s+)?(front[- ]end|steepener)\b",
        ),
        (
            1,
            "rates",
            r"\bwe\s+(?:are\s+)?position(?:ed|ing)\s+(?:for|in|with)\s+(?:a\s+)?((?:curve\s+)?steepener)\b",
        ),
        (1, "rates", r"(?:\bwe\s+|^\s*)expect\s+the\s+(curve)\s+to\s+steepen\b"),
        (-1, "rates", r"(?:\bwe\s+|^\s*)expect\s+the\s+(curve)\s+to\s+flatten\b"),
        (-1, "fx", r"\b(?:we|forces\s+continue\s+to)\s+favou?r\s+(?:a\s+)?weaker\s+(yen)\b"),
    )
)


def stance_signs(text: str) -> set[int]:
    return {sign for _, _, sign in _stance_matches(text)}


def _stance_matches(text: str) -> list[tuple[int, int, int]]:
    return sorted(
        (match.start(), match.end(), sign)
        for sign, pattern in _STANCE_SIGNS.items()
        for match in pattern.finditer(text)
        if not _NEGATED_STANCE.search(text[: match.start()])
    )


def _allocation_clauses(quote: str) -> list[str]:
    """Join soft wraps while preserving paragraph and heading boundaries."""
    lines = quote.splitlines() or [""]
    parts = [lines[0]]
    for previous, line in pairwise(lines):
        boundary = (
            not previous.strip()
            or not line.strip()
            or _HEADING_STANCE.fullmatch(previous.strip()) is not None
            or _HEADING_STANCE_START.match(line.strip()) is not None
            or re.match(r"\s*(?:[•*\-]|\d+[.)])", line) is not None
            or not (
                re.match(r"\s*(?:[a-zа-яё0-9]|[)\]}}])", line)
                or re.search(r"(?:[-,]|\b(?:and|or|the|to|of|on|in|и|в|на))\s*$", previous, re.I)
            )
        )
        parts.extend(("\n" if boundary else " ", line))
    return _ALLOCATION_CLAUSE_BREAK.split("".join(parts))


def _allocation_view_classes(quote: str, name: str, direction: Any) -> Iterator[str]:
    """Recognize relative, curve and FX calls on the matched target."""
    if type(direction) is not int or direction not in {-1, 1}:
        return
    for clause in _allocation_clauses(quote):
        if relative := _RELATIVE_ALLOCATION.search(clause):
            preferred, secondary = (
                _RELATIVE_ALLOCATION_CONTEXT.split(side, maxsplit=1)[0]
                for side in relative.groups()
            )
            target = preferred if direction == 1 else secondary
            if anchored_surface(name, target) and (
                direction == 1 or not anchored_surface(name, preferred)
            ):
                classes = {match.lastgroup for match in _ALLOCATION_ASSET.finditer(target)}
                yield (classes.pop() or "") if len(classes) == 1 else ""
        for sign, asset, pattern in _ALLOCATION_VIEWS:
            if (
                sign == direction
                and (match := pattern.search(clause))
                and anchored_surface(name, match[1])
            ):
                yield asset


def _allocation_phrases(quote: str) -> Iterator[tuple[str, int, bool]]:
    """Yield the text, sign and house attribution for each stance in the quote."""
    clauses = (
        part
        for clause in _allocation_clauses(quote)
        for part in _CONSTRUCTIVE_VIEW_BREAK.split(clause)
    )
    for clause in clauses:
        stances = _stance_matches(clause)
        stances = [
            match
            for i, match in enumerate(stances)
            if not (
                i + 1 < len(stances)
                and re.search(r"\bfrom\s*$", clause[: match[0]], re.I)
                and re.match(r"\s+to\b", clause[match[1] : stances[i + 1][0]], re.I)
            )
        ]
        left = 0
        for index, (start, end, sign) in enumerate(stances):
            right = next_left = len(clause)
            if index + 1 < len(stances):
                right = next_left = stances[index + 1][0]
                gap = clause[end:right]
                separators = list(_ALLOCATION_LIST_BREAK.finditer(gap))
                if separators:
                    # A separator immediately after the stance starts the next subject.
                    # Otherwise keep any coordinated target list before the last separator.
                    split = (
                        separators[0]
                        if not gap[: separators[0].start()].strip()
                        else separators[-1]
                    )
                    right, next_left = end + split.start(), end + split.end()
            prefix = clause[:start]
            house = not (_NON_ACTUAL.search(prefix) or _PAST_STANCE.search(prefix)) and (
                not prefix.strip() or bool(_HOUSE_STANCE.search(clause[:end]))
            )
            yield clause[left:right], sign, house
            left = next_left


def allocation_heading(text: str) -> tuple[str, int] | None:
    normalized, _ = normalize_for_anchor(text)
    heading = _HEADING_STANCE.fullmatch(normalized.strip())
    if heading and len(signs := stance_signs(heading["stance"])) == 1:
        return heading["name"].strip(), signs.pop()
    return None


def repair_candidate_names(row: Mapping[str, Any], text: str) -> list[str]:
    """Offer verbatim names from the failed surface, evidence and its section heading."""
    surface, quote = row.get("unresolved_text"), row.get("evidence_quote")
    names = []
    if isinstance(surface, str) and ":" in surface:
        names.append(surface.split(":", 1)[0].strip())
    if isinstance(quote, str) and (span := anchor_quote(quote, text)):
        evidence = text[span[0] : span[1]]
        local = evidence.splitlines()
        if span[0] and not text[text.rfind("\n", 0, span[0]) + 1 : span[0]].strip():
            previous = text[: span[0]].rstrip().rsplit("\n", 1)[-1]
            local.append(previous)
        names.extend(heading[0] for line in local if (heading := allocation_heading(line)))
        names.extend(re.findall(r'[«“"]([^»”"\n]+)[»”"]', evidence))
        names.extend(re.findall(r"\b[A-Z][A-Z0-9]{1,5}\b", evidence))
        names.extend(
            name
            for key in ("measure", "canonical_id")
            if isinstance(name := row.get(key), str) and anchored_surface(name, evidence)
        )
    candidates = {}
    for name in names:
        if not target_name_error(name) and (anchored := anchored_surface(name, text)):
            candidates.setdefault(normalise_text(anchored), anchored)
    return list(candidates.values())[:6]


def explicit_allocation(row: Mapping[str, Any], text: str) -> tuple[str, str, int] | None:
    """Return the verbatim name, quote and sign of a grounded explicit house call."""
    name, quote = row.get("unresolved_text"), row.get("evidence_quote")
    if not isinstance(name, str) or not isinstance(quote, str):
        return None
    if heading := allocation_heading(name):
        name = heading[0]
    if target_name_error(name) or len(quote) > MAX_QUOTE_CHARS:
        return None
    span = anchor_quote(quote, text)
    if span is None or span[1] - span[0] > MAX_QUOTE_CHARS:
        return None
    quote = text[span[0] : span[1]]
    name = anchored_surface(name, quote)
    if not name:
        return None
    direction = row.get("direction")
    if next(_allocation_view_classes(quote, name, direction), None) is not None:
        return name, quote, direction
    for phrase, sign, house in _allocation_phrases(quote):
        if type(direction) is int and direction != sign:
            continue
        if heading := allocation_heading(phrase):
            if anchored_surface(name, heading[0]):
                return name, quote, sign
        elif house and anchored_surface(name, phrase):
            return name, quote, sign
    return None


def is_allocation(row: Mapping[str, Any]) -> bool:
    measure = row.get("measure")
    return row.get("signal_type") == "positioning" or (
        isinstance(measure, str) and canonical_measure(measure) == "allocation"
    )


_CLAUSE_BREAK = re.compile(
    r"[;!?]|\.(?=\s+[A-ZА-ЯЁ]|$)|\s+(?:while|whereas|but|а также|тогда как|но)\s+|"
    r",\s*(?:and |with |а |и )|\s+and\s+(?=[A-Z])"
)
_PERIOD = (
    r"(?:Q[1-4]|H[12])(?:\s+\d{4})?|(?:first|second|third|fourth|[1-4](?:st|nd|rd|th)) quarter"
    r"(?: of \d{4})?|(?:first|second) half(?: of \d{4})?|"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"(?: \d{4})?|(?:last|previous|past) (?:\d+ )?(?:weeks?|months?|quarters?|years?)|"
    r"(?:\d{4}(?: год\w*)?|[1-4IV]+[ -]?(?:й|м|ом)?\s+квартал\w*(?: \d{4}(?: года)?)?|"
    r"(?:перв\w*|втор\w*) полугоди\w*(?: \d{4}(?: года)?)?|"
    r"(?:январ|феврал|март|апрел|ма[ейя]|июн|июл|август|сентябр|октябр|ноябр|декабр)\w*"
    r"(?: \d{4}(?: года)?)?|прошл\w* (?:недел\w*|месяц\w*|квартал\w*|год\w*))"
)
_NON_ACTUAL = re.compile(
    r"\b(?:if|would|could|might|(?-i:may)|will|should|expect\w*|forecast\w*|project\w*|"
    rf"pric(?:ed|es|ing) in(?!\s+(?:the\s+)?(?:{_PERIOD})\b)|"
    r"likely|potentially|если|мог\w*|мож\w*|ожида\w*|прогноз\w*|будет|будут|вероятно|закладыва\w*)\b",
    re.I,
)
_CONTRACT_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:[ -]?(?:\d{2}|\d{4}))?"
)
_MEASURE_PERIOD = (
    rf"(?:{_PERIOD}|{_CONTRACT_MONTH}|(?:q[1-4]|weekly|monthly|annual)(?:[ -]+\d{{2,4}})?)"
)
_MEASURE_PERIOD_QUALIFIER = re.compile(
    rf"\s*\({_MEASURE_PERIOD}(?:\s*[-‐‑‒–—−]\s*{_MEASURE_PERIOD})?\)\s*$", re.I
)
_PERIOD_INTRO = r"(?:in|for|during|over|за|в|по итогам)\s+(?:the\s+)?"
_REPORTING_PERIOD = re.compile(rf"\b{_PERIOD_INTRO}(?P<period>{_PERIOD})\b", re.I)
_LEADING_PERIOD = re.compile(rf"\b(?P<period>{_PERIOD})\s+$", re.I)
_EXPECTATION_INTRO = re.compile(
    r"^\s*(?:as expected|как и ожидалось|"
    r"(?:in line with|according to|despite|contrary to|against)\s+"
    r"[^,]*\b(?:expect\w*|forecast\w*|consensus)\b[^,]*|"
    r"(?:вопреки|согласно|в соответствии с|против)\s+"
    r"[^,]*\b(?:ожидани\w*|прогноз\w*|консенсус\w*)\b[^,]*),\s*",
    re.I,
)
_UP = (
    r"ris(?:e[sd]?|ing|en)|rose|up|upside|uptrend|topside|record (?:highs?|revenue|auctions?)|"
    r"рекордн\w*\s+(?:доход\w*|выручк\w*|прибыл\w*|аукцион\w*|рост\w*|продаж\w*|объ[её]м\w*|максимум\w*)|"
    r"higher|increas(?:e[sd]?|ing)|growth|"
    r"gr(?:ow[ns]?|ew|owing)|gain(?:s|ed|ing)?|climb(?:s|ed|ing)?|record highs?|"
    r"accelerat(?:e[sd]?|ing|ion)|strengthen(?:s|ed|ing)?|upgrad(?:e[sd]?|ing)|"
    r"rall(?:y|ies|ied|ying)|advanc(?:e[sd]?|ing)|jump(?:s|ed|ing)?|surg(?:e[sd]?|ing)|"
    r"rais(?:e[sd]?|ing)|hik(?:e[sd]?|ing)|doubl(?:e[sd]?|ing)|appreciat(?:e[sd]?|ing)|"
    r"recover(?:s|ed|ing|y)?|rebound(?:s|ed|ing)?|"
    r"рост\w*|вырос\w*|подрос\w*|выраст\w*|вырост\w*|росл\w*|повыш\w*|повыс\w*|поднял\w*|"
    r"увелич\w*|удвоил\w*|прибавил\w*|подорожал\w*|укреп\w*|ускор\w*|максимум\w*"
)
_DOWN = (
    r"fall(?:s|en|ing)?|fell(?!\s+short\s+of\b)|down|lower(?:s|ed|ing)?|"
    r"decreas(?:e[sd]?|ing)|declin(?:e[sd]?|ing)|drop(?:s|ped|ping)?|slow(?:s|ed|ing|down)?|"
    r"eas(?:e[sd]?|ing)|calm(?:s|ed|ing)?|shr(?:ink(?:s|ing)?|ank|unk)|weaken(?:s|ed|ing)?|"
    r"downgrad(?:e[sd]?|ing)|cut(?:s|ting)?|reduc(?:e[sd]?|ing|tion)|retracement\w*|"
    r"lost|slipp?(?:s|ed|ing)?|plung(?:e[sd]?|ing)|halv(?:e[sd]?|ing)|depreciat(?:e[sd]?|ing)|"
    r"smooth(?:s|ed|ing)?|downside|не\s+выплатил\w*|просрочен\w*|дефолт\w*|default\w*|record (?:lows?|shortfall)|"
    r"(?:рекордн\w*\s+)?(?:снижен\w*|паден\w*|минимум\w*)|"
    r"сниж\w*|сниз\w*|упал\w*|сократ\w*|ослаб\w*|замедл\w*|"
    r"понизил\w*|понижен\w*|опустил\w*|подешевел\w*"
)
_ACTUAL_MOVE = re.compile(rf"\b(?:(?P<up>{_UP})|{_DOWN})\b", re.I)
_LEVEL_PREDICATE = re.compile(
    r"\b(?:stood|traded|held|closed|settled|reached|came in|remained|was|were|"
    r"стои\w*|состав\w*|достиг\w*|был\w*|торговал\w*)\b",
    re.I,
)
_ACTUAL_SENTENCE_BREAK = re.compile(
    r"[\n;!?]|(?<!(?i:\bvs))(?<!(?i:\bU\.[SK]))\.(?=\s+[A-ZА-ЯЁ0-9])"
)
_ACTUAL_SUBORDINATE = re.compile(
    r",\s*а\s+|,?\s+\b(?:while|whereas|but|при\s+этом|as|after|before|alongside|amid|following|despite|because|"
    r"(?<!compared\s)with|тогда\s+как|на\s+фоне)\b\s+",
    re.I,
)
_ACTUAL_JOIN = re.compile(
    r"(?:(?<!\d),|,(?!\d))\s*(?:(?:and|but|и|а|но)\s+)?|\s+\b(?:and|but|и|но)\b\s+|"
    r"(?<=%)\s+(?=[^\W\d_])(?!(?:above|below|versus|vs|against|compared|from|против)\b)",
    re.I,
)
_VERB_MODIFIERS = re.compile(
    r"\b(?:also|then|again|subsequently|later|already|just|sharply|slightly|further|"
    r"significantly|had|has|have|is|are|также|снова|затем|резко|немного)\b",
    re.I,
)
_NOMINAL_MOVE_SUBJECT = re.compile(
    r"^(?:(?:(?:the|an?)\s+)?(?:rise|fall|growth|increase|decrease|decline|gain|drop)\s+(?:in|of)|"
    r"(?:рост\w*|падени\w*|снижени\w*|повышени\w*|увеличени\w*|сокращени\w*))\s+[^\W\d_]",
    re.I,
)
_LEADING_SUBJECT_PERIOD = re.compile(
    rf"^(?:(?:on|in|for|during)\s+(?:the\s+)?(?:{_PERIOD}|"
    r"Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)|"
    r"(?:в|во)\s+(?:понедельник|вторник|среду|четверг|пятницу|субботу|воскресенье))\b\s*",
    re.I,
)
_SUBJECT_START = re.compile(r"""(?:["']\s*)*(?:[$€£₽](?=[^\W\d_]))?\w""")
_COMPARATOR_START = re.compile(
    r"^(?:versus|vs|against|down from|up from|from|to|by|at|on|in|for)\b", re.I
)
_AMOUNT = r"[+\-]?\d+(?:[.,]\d+)?"
_UNIT = r"(?:%|bp(?:s)?\b|p\.p\.|б\.\s*п\.|п\.\s*п\.|руб(?:\.|лей\b)|dollars?\b)"
_VALUE = rf"[<>]?\s*(?:[$€£₽]\s*)?(?P<{{name}}>{_AMOUNT})(?:\s*(?P<{{name}}_scale>bn|billion|mn|million|млрд|млн)\b)?\s*(?:{_UNIT})?"
_FROM_TO = re.compile(
    rf"\b(?:from|с|от)\s+{_VALUE.format(name='prior')}\s+(?:to|до)\s+{_VALUE.format(name='current')}",
    re.I,
)
_COMPARISON_MARKER = r"compared (?:with|to)|versus|vs\.?|against|против|по сравнению с"
_VALUE_COMPARISON = re.compile(
    rf"(?<![\w.,]){_VALUE.format(name='current')}\s*,?\s*"
    rf"\b(?:{_COMPARISON_MARKER}|up from|down from|from|previously)\s+{_VALUE.format(name='prior')}",
    re.I,
)
_TIME_COMPARISON = re.compile(
    r"\b(?:year[- ]on[- ]year|[ymw]/[ymw]|г/г|м/м|н/н|this year|с начала года|"
    r"за неделю|weekly|за месяц)\b|"
    rf"\bна\s+\d+(?:[.,]\d+)?(?:\s*-\s*\d+(?:[.,]\d+)?)?\s*{_UNIT}",
    re.I,
)
_SIGNED_DELTA = re.compile(
    rf"(?<![\w.,%])(?P<change>[+-](?:\d+(?:[.,]\d+)?(?=\s*{_UNIT})|\d+[.,]\d+))(?!\d)",
    re.I,
)
_PERCENT_COMPARISON = re.compile(
    r"(?<![\w.,])(?:[+-]?\d+(?:[.,]\d+)?\s*%\s*(?P<en>below|above)\b|"
    r"(?P<ru>ниже|выше)\s+на\s+\d+(?:[.,]\d+)?)",
    re.I,
)
_LEVEL_AT = re.compile(r"\b(?:at|по)\s+[$€£₽]?\s*\d", re.I)
_ACTUAL_PREDICATES = (
    _ACTUAL_MOVE,
    _LEVEL_PREDICATE,
    _LEVEL_AT,
    _SIGNED_DELTA,
    _PERCENT_COMPARISON,
    _FROM_TO,
    _VALUE_COMPARISON,
)
_STATIC_LEVEL = re.compile(
    r"\b(?:(?:at|of|from|to|с|до|от)\s*|(?:was|were|held|stood|состав\w*)\s+)$|[$€£₽]\s*$",
    re.I,
)
_FORECAST_BASELINE = re.compile(
    r"\b(?:expected|forecast\w*|consensus|project\w*|ожида\w*|прогноз\w*)\b", re.I
)
_EXPECTATION_TAIL = re.compile(
    rf"[,]?\s+(?:beating|exceeding|missing|ahead of|short of|{_COMPARISON_MARKER}|"
    r"вопреки|выше|ниже)\s+[^,;]*?\b"
    r"(?:expectations?|expected|forecast\w*|consensus|project\w*|ожидани\w*|прогноз\w*|консенсус\w*)\b",
    re.I,
)
_TABLE_VALUE = rf"{_AMOUNT}(?:\s*{_UNIT})?"
_TABLE_LABEL_START = re.compile(
    rf"[^\W\d_]|(?!{_TABLE_VALUE}(?:$|[ |]))\d+[\w-]*[^\W\d_]",
    re.I,
)


def _table_cells(gap: str) -> re.Pattern[str]:
    return re.compile(
        rf"{gap}(?P<level>{_TABLE_VALUE})(?:{gap}(?P<change>{_AMOUNT})(?:\s*{_UNIT})?)?"
        rf"(?:$|{gap}(?={_TABLE_LABEL_START.pattern}))",
        re.I,
    )


_TABLE_SPACE_CELLS = _table_cells(r"\s+")
_TABLE_PIPE_CELLS = _table_cells(r"\s*\|\s*")
_GROWTH_MEASURE = re.compile(
    r"growth(?=\s+(?:rate|was|stood|came in)\b)|рост\w*(?=\s+(?:темп\w*|состав\w*)\b)", re.I
)
_SEASON_PREFIX = re.compile(r"\b(?:(?:in|during)\s+(?:the\s+)?|last\s+)$", re.I)
_NEGATED_MOVE = re.compile(r"\b(?:not|never|no|не)\s+(?:yet\s+)?$", re.I)
_TENOR_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_RUSSIAN_TENOR_WORDS = {
    "одно": 1,
    "двух": 2,
    "трех": 3,
    "четырех": 4,
    "пяти": 5,
    "шести": 6,
    "семи": 7,
    "восьми": 8,
    "девяти": 9,
    "десяти": 10,
    "пятнадцати": 15,
    "двадцати": 20,
    "тридцати": 30,
    "пятидесяти": 50,
}
_TENOR_ONES = "|".join(word for word, number in _TENOR_WORDS.items() if number < 10)
_TENOR_TENS = "|".join(word for word, number in _TENOR_WORDS.items() if number >= 20)
_RUSSIAN_TENOR = "|".join(word.replace("е", "[её]") for word in _RUSSIAN_TENOR_WORDS)
_ENGLISH_TENOR = rf"(?:{_TENOR_TENS})(?:[ -](?:{_TENOR_ONES}))?|{'|'.join(_TENOR_WORDS)}"
# Four-digit years are calendar dates in the benchmark evidence.
_TENOR_TOKEN = re.compile(
    rf"(?:(?<!\w)|(?<=\bofz)|(?<=\bофз))(?<!\d[,.])"
    rf"(?:(?P<number>\d{{1,3}}|{_ENGLISH_TENOR})[ -]*(?:ти[ -]+)?(?P<cohort>и более\s+)?"
    r"(?:(?P<years>years?|yrs?|y|лет(?:н\w*)?|год\w*)|"
    r"months?|mos?|m|месяц\w*|месячн\w*)|"
    rf"(?P<russian>{_RUSSIAN_TENOR})[ -]*"
    r"(?:(?P<russian_years>лет(?:н\w*)?|год\w*)|месяц\w*|месячн\w*)|"
    r"(?P<relative>(?:front|short|long)[ -]?(?:end|dated|term|maturity)|ultra[ -]?long))\b",
    re.I,
)
_TENOR_PERIOD_PREFIX = re.compile(r"\b(?:last|past|next|за|в течение|последни\w*)\s+$", re.I)
_TENOR_PERIOD_SUFFIX = re.compile(r"\s+(?:ago|earlier|later|назад|спустя)\b", re.I)
_TENOR_COHORT_PREFIX = re.compile(
    r"\b(?:more than|over|с\s+дюрацией\s+(?:более|до|около))\s+$", re.I
)
_YIELD_MARKET_NAMES = {
    "US": (r"us|u\.s\.|united states|american", r"usts?|treasur(?:y|ies)"),
    "RU": (r"russia[n]?|российск\w*", r"ofz|офз"),
    "GB": (r"uk|u\.k\.|united kingdom|british", r"gilts?"),
    "DE": (r"germany|german", r"bunds?"),
    "FR": (r"france|french", r"oats?"),
    "IT": (r"italy|italian", r"btps?"),
    "JP": (r"japan|japanese", r"jgbs?"),
    "CA": (r"canada|canadian", ""),
    "MX": (r"mexico|mexican", ""),
    "BR": (r"brazil|brazilian", ""),
    "AR": (r"argentina|argentine", ""),
    "CL": (r"chile|chilean", ""),
    "EA": (r"euro area|eurozone", ""),
    "CH": (r"switzerland|swiss", ""),
    "SE": (r"sweden|swedish", ""),
}
_YIELD_MARKET_QUALIFIER = (
    r"\s+(?:government|sovereign|treasur(?:y|ies)|bonds?|yields?|rates?|гособлигац\w*|облигац\w*)"
    r"|(?=\s+\d+[ -]*(?:years?|yrs?|y)\b)"
)
_YIELD_MARKET = re.compile(
    r"\b(?:"
    + "|".join(
        rf"(?P<{market}>(?:{countries})(?:{_YIELD_MARKET_QUALIFIER})"
        + (f"|{instruments}" if instruments else "")
        + ")"
        for market, (countries, instruments) in _YIELD_MARKET_NAMES.items()
    )
    + r")(?![^\W\d_])",
    re.I,
)
_YIELD_REFERENCE = re.compile(rf"\b(?:{_COMPARISON_MARKER}|вслед за)\b", re.I)
_TENOR_MARKET_GAP = re.compile(
    r"\s*(?:(?:of|on|the|government|sovereign|benchmark|indicative|yields?|rates?|ytm|"
    r"bonds?|notes?|bills?|more than|over|доходност\w*|ставк\w*|с погашением в|"
    r"с дюрацией(?: около| до| более)?|по)\b\s*)*",
    re.I,
)
_RECORD_AUCTIONS = re.compile(r"\bминфин(?:\s+рф)?\s+пров[её]л\s+рекордн\w*\s+аукцион\w*", re.I)
_LINKED_AUCTION = re.compile(
    r"\bна\s+(?:первом|втором|третьем|одном из этих)\s+аукцион\w*\s+минфин(?:\s+рф)?\s+разместил\b",
    re.I,
)
_OFZ_TARGET = re.compile(r"\b(?:офз|ofz)\b", re.I)
_RESTORATION_STARTED = re.compile(r"\bзапуск\w*\s+электрогенераци\w*\s+начал\w*\b", re.I)
_POWER_OUTAGE = re.compile(r"\bостал\w*\s+без\s+электричеств\w*\b", re.I)
_LOCAL_PRONOUN = re.compile(r"(?:он|она|оно|они)\s+", re.I)
_PRICE_MEASURE = re.compile(r"\b(?:price\w*|shares?|equity)\b|цен\w*|акци\w*", re.I)
_YIELD_MEASURE = re.compile(r"\b(?:yield\w*|rates?)\b|доходност\w*|ставк\w*", re.I)
_OTHER_MEASURE = re.compile(
    r"\b(?:sales|revenue|earnings|profit\w*|volume\w*|size|issuance|net income|"
    r"contracts?|orders?|funding|costs?|expenses?|production|"
    r"bond program\w*|debt program\w*|dividends?)\b|"
    r"выручк\w*|прибыл\w*|продаж\w*|объ[её]м\w*|облигационн\w* программ\w*|дивиденд\w*",
    re.I,
)
_REVENUE_MEASURE = re.compile(r"\b(?:sales|revenue)\b|выручк\w*|продаж\w*", re.I)
_NET_INCOME_MEASURE = re.compile(r"\b(?:net income|earnings|profit\w*)\b|прибыл\w*", re.I)
_MEASURE_CONTEXT_WORDS = r"on|after|amid|with|на фоне|после|с доходностью"
_LEADING_MEASURE_CONTEXT = re.compile(rf"^(?:{_MEASURE_CONTEXT_WORDS})\b[^,]*,\s*", re.I)
_MEASURE_CONTEXT = re.compile(rf"(?<!^)\b(?:{_MEASURE_CONTEXT_WORDS})\b", re.I)
_POST_CUE_CONTEXT = re.compile(r"\b(?:on|after|amid|while|as|на|после)\b", re.I)


def _actual_measure_matches(entity: AnnotationEntityPayloadV4, phrase: str) -> bool:
    measure = entity.measure or ""
    if _PRICE_MEASURE.search(measure) or (not measure and entity.kind == "ticker"):
        return bool(_PRICE_MEASURE.search(phrase)) or not (
            _OTHER_MEASURE.search(phrase) or _YIELD_MEASURE.search(phrase)
        )
    if _YIELD_MEASURE.search(measure) or (not measure and entity.kind == "rate"):
        return not _PRICE_MEASURE.search(phrase) and (
            not _OTHER_MEASURE.search(phrase) or bool(_YIELD_MEASURE.search(phrase))
        )
    if canonical_measure(measure) == "revenue":
        return bool(_REVENUE_MEASURE.search(phrase)) or not _NET_INCOME_MEASURE.search(phrase)
    if canonical_measure(measure) == "net income":
        return bool(_NET_INCOME_MEASURE.search(phrase)) or not _REVENUE_MEASURE.search(phrase)
    return True


def _actual_subject_matches(
    entity: AnnotationEntityPayloadV4, prefix: str, suffix: str = ""
) -> bool:
    subject = _LEADING_MEASURE_CONTEXT.sub("", prefix.strip())
    subject = _LEADING_SUBJECT_PERIOD.sub("", subject)
    subject = _MEASURE_CONTEXT.split(subject, maxsplit=1)[0]
    if predicate := _LEVEL_PREDICATE.search(subject):
        subject = subject[: predicate.start()]
    # Verb-first subjects and transitive moves can follow the cue.
    if suffix and not any(
        pattern.search(subject) for pattern in (_PRICE_MEASURE, _YIELD_MEASURE, _OTHER_MEASURE)
    ):
        subject += " " + _POST_CUE_CONTEXT.split(suffix, maxsplit=1)[0]
    return _actual_measure_matches(entity, subject)


def _numeric_sign(value: Decimal) -> int:
    return (value > 0) - (value < 0)


def _comparison_value(match: re.Match[str], name: str) -> Decimal:
    scale = match[f"{name}_scale"] or ""
    factor = {
        "bn": 10**9,
        "billion": 10**9,
        "млрд": 10**9,
        "mn": 10**6,
        "million": 10**6,
        "млн": 10**6,
    }.get(scale.casefold(), 1)
    return Decimal(match[name].replace(",", ".")) * factor


def _first_actual_predicate(text: str) -> re.Match[str] | None:
    return min(
        (match for pattern in _ACTUAL_PREDICATES if (match := pattern.search(text))),
        key=lambda match: match.start(),
        default=None,
    )


def _actual_clauses(sentence: str) -> Iterator[str]:
    """Keep shared subjects together and separate independently predicated targets."""
    sentence = _EXPECTATION_INTRO.sub("", sentence)
    for part in _ACTUAL_SUBORDINATE.split(sentence):
        start = 0
        joins = list(_ACTUAL_JOIN.finditer(part))
        for index, join in enumerate(joins):
            right = part[join.end() : joins[index + 1].start() if index + 1 < len(joins) else None]
            left = part[start : join.start()]
            predicate = _first_actual_predicate(right)
            if not predicate or not _first_actual_predicate(left):
                continue
            subject = _LEADING_SUBJECT_PERIOD.sub("", right[: predicate.start()])
            subject = _VERB_MODIFIERS.sub("", subject).strip()
            # In coordinated nominal phrases, the subjects follow the change nouns.
            if (
                (_NOMINAL_MOVE_SUBJECT.match(left.lstrip()) and _NOMINAL_MOVE_SUBJECT.match(right))
                or _NON_ACTUAL.search(subject)
                or (_SUBJECT_START.match(subject) and not _COMPARATOR_START.match(subject))
            ):
                yield left
                start = join.end()
        yield part[start:]


def _actual_clause_signs(
    entity: AnnotationEntityPayloadV4, clause: str, target: re.Match[str] | None
) -> set[int]:
    """Signs attributed to this target's clause. Zero denotes an unsigned comparison."""
    if baseline := _EXPECTATION_TAIL.search(clause):
        clause = clause[: baseline.start()]
    if _NON_ACTUAL.search(clause):
        return set()

    def supports(cue: re.Match[str], *, check_suffix: bool = False) -> bool:
        if target and cue.start() < target.end() and target.start() < cue.end():
            return False  # a change word within the name describes the series
        prefix = clause[: cue.start()]
        suffix = clause[cue.end() :] if check_suffix else ""
        return not _NEGATED_MOVE.search(prefix) and _actual_subject_matches(entity, prefix, suffix)

    signs = set()
    percentages = list(_PERCENT_COMPARISON.finditer(clause))
    for comparison in percentages:
        if supports(comparison):
            sign = (
                -1 if (comparison["en"] or comparison["ru"]).casefold() in {"below", "ниже"} else 1
            )
            signs.add(sign)
    for move in _ACTUAL_MOVE.finditer(clause):
        if not supports(move, check_suffix=True):
            continue
        if move[0].casefold().startswith("smooth") and not re.search(
            r"stress|volatil|напряж|волатильност", f"{entity.measure or ''} {clause}", re.I
        ):
            continue
        if _GROWTH_MEASURE.match(clause, move.start()):
            continue
        if move[0].casefold() == "fall" and _SEASON_PREFIX.search(clause[: move.start()]):
            continue
        signs.add(1 if move["up"] else -1)

    comparisons = [*_FROM_TO.finditer(clause), *_VALUE_COMPARISON.finditer(clause)]
    for comparison in comparisons:
        if _FORECAST_BASELINE.search(clause[comparison.end() :]) or not supports(comparison):
            continue
        current = _comparison_value(comparison, "current")
        prior = _comparison_value(comparison, "prior")
        if sign := _numeric_sign(current - prior):
            signs.add(sign)
    for delta in _SIGNED_DELTA.finditer(clause):
        prefix = clause[: delta.start()]
        if _STATIC_LEVEL.search(prefix) or any(
            match.start() <= delta.start() < match.end() for match in (*comparisons, *percentages)
        ):
            continue
        if not supports(delta):
            continue
        if sign := _numeric_sign(Decimal(delta["change"].replace(",", "."))):
            signs.add(sign)
    unsigned = list(_TIME_COMPARISON.finditer(clause))
    if not comparisons and not _FORECAST_BASELINE.search(clause):
        unsigned.extend(re.finditer(rf"\b(?:{_COMPARISON_MARKER})\b", clause, re.I))
    if any(supports(cue) for cue in unsigned):
        signs.add(0)
    return signs


def _tenor_code(match: re.Match[str]) -> str:
    if match["relative"]:
        return "relative"
    if russian := match["russian"]:
        number = _RUSSIAN_TENOR_WORDS[russian.casefold().replace("ё", "е")]
    else:
        label = match["number"].casefold()
        number = (
            int(label)
            if label.isdecimal()
            else sum(_TENOR_WORDS[word] for word in label.replace("-", " ").split())
        )
    unit = "Y" if match["years"] or match["russian_years"] else "M"
    return f"{number}{unit}"


def _is_tenor_cohort(text: str, match: re.Match[str]) -> bool:
    return bool(match["cohort"] or _TENOR_COHORT_PREFIX.search(text[: match.start()]))


def _yield_markets(text: str) -> set[str]:
    return {match.lastgroup for match in _YIELD_MARKET.finditer(text) if match.lastgroup}


def _tenor_market(text: str, tenor: re.Match[str]) -> str | None:
    """Find the sovereign instrument attached to a tenor on either side."""
    neighbours = []
    for market in _YIELD_MARKET.finditer(text):
        if market.start() >= tenor.end():
            gap = text[tenor.end() : market.start()]
        elif market.end() <= tenor.start():
            gap = text[market.end() : tenor.start()]
        else:
            continue
        if _TENOR_MARKET_GAP.fullmatch(gap):
            neighbours.append((len(gap), market.start() < tenor.start(), market))
    closest = min(neighbours, key=lambda neighbour: neighbour[:2], default=None)
    return closest[2].lastgroup if closest else None


def _maturity_tokens(text: str) -> Iterator[re.Match[str]]:
    for match in _TENOR_TOKEN.finditer(text):
        if not (
            match["relative"]
            or _TENOR_PERIOD_PREFIX.search(text[: match.start()])
            or _TENOR_PERIOD_SUFFIX.match(text, match.end())
        ):
            yield match


def _yield_tenors(text: str) -> set[str]:
    return {
        _tenor_code(match) for match in _maturity_tokens(text) if not _is_tenor_cohort(text, match)
    }


def _indicator_rows(line: str, surface: str) -> list[tuple[str, re.Match[str]]]:
    """Recognize complete indicator rows, including a row with only a level."""
    cells = _TABLE_PIPE_CELLS if "|" in line else _TABLE_SPACE_CELLS
    line = line.strip(" |")
    label_gaps = set()
    if cells is _TABLE_SPACE_CELLS and (name := quote_anchored_surface(surface, line)):
        # A space inside the anchored label (e.g. S&P 500) cannot start a value cell.
        for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", line, re.I):
            label_gaps.update(
                match.start() + index for index, char in enumerate(name) if char == " "
            )

    rows = []
    start = 0
    while _TABLE_LABEL_START.match(line, start):
        row = cells.search(line, start + 1)
        while row and row.start() in label_gaps:
            row = cells.search(line, row.start() + 1)
        if not row:
            break
        label = line[start : row.start()]
        if "|" in label or _ACTUAL_MOVE.search(label) or _LEVEL_PREDICATE.search(label):
            break
        rows.append((label, row))
        start = row.end()
        if start == len(line):
            return rows
    return []


def _is_actual_heading(line: str) -> bool:
    return len(line) <= 80 and line.isupper() and bool(re.search(r"[A-ZА-ЯЁ]", line))


def _actual_quote_blocks(
    quote: str, surface: str
) -> Iterator[tuple[str, list[tuple[str, re.Match[str]]]]]:
    """Keep table rows, paragraphs and bullets apart while joining wrapped prose."""
    for paragraph in re.split(r"\r?\n[ \t]*\r?\n", quote):
        sections: list[str] = []
        lines: list[str] = []
        for raw_line in re.split(r"\r?\n|(?=[•▪])", paragraph):
            raw = normalize_for_anchor(raw_line)[0].strip()
            line = raw.lstrip("•▪ ")
            if not line:
                continue
            rows = _indicator_rows(line, surface)
            bullet = raw != line
            heading = not bullet and _is_actual_heading(line)
            if (heading or bullet or rows) and lines:
                sections.append(" ".join(lines))
                lines.clear()
            if sections and (heading or rows or (bullet and not _is_actual_heading(sections[0]))):
                yield "\n".join(sections), []
                sections.clear()
            if rows:
                yield line, rows
            else:
                lines.append(line)
        if lines:
            sections.append(" ".join(lines))
        if sections:
            yield "\n".join(sections), []


_DEMONSTRATIVE = re.compile(r"^(?:this|that|it|these|это|этот)\b", re.I)
_CHART_BULLET_LEAD = re.compile(
    r"(?:[+\d.,% -]+|one[ -]way|(?:the\s+)?(?:prices?|yields?|rates?|цен\w*|доходност\w*))?",
    re.I,
)


def _has_bare_tenor_subject(clause: str) -> bool:
    """An unqualified subject like '2-year yields' can continue a named series."""
    subject = re.sub(r"^the\s+", "", clause, flags=re.I)
    if (tenor := _TENOR_TOKEN.match(subject)) and not tenor["relative"]:
        tail = subject[tenor.end() :].lstrip()
        if head := _YIELD_MEASURE.match(tail):
            return not re.match(r"\s+(?:on|of|for|по)\b", tail[head.end() :], re.I)
    return False


def _actual_evidence_error(entity: AnnotationEntityPayloadV4) -> str | None:
    """Validate a directional actual using its target's realized evidence in the quote."""
    measure = entity.measure or ""
    surface = entity.unresolved_text
    govt_market, _, govt_tenor = (entity.canonical_id or "").partition(".GOVT_YIELD.")
    measure_tenors = _yield_tenors(measure)
    own_tenors = {govt_tenor} if govt_tenor else set()
    if not own_tenors and (entity.kind == "rate" or _YIELD_MEASURE.search(measure)):
        own_tenors = measure_tenors or _yield_tenors(surface)
    markets = {govt_market} if govt_tenor else _yield_markets(surface)
    auction_flow = _OFZ_TARGET.search(surface) and not (
        _YIELD_MEASURE.search(measure) or _PRICE_MEASURE.search(measure)
    )
    aggregate_placement = (
        auction_flow
        and _OFZ_TARGET.fullmatch(surface.strip())
        and re.search(r"размещен|\bplacement\b", measure, re.I)
    )
    linked_auction = auction_flow and re.search(r"\bauction\b|аукцион", measure, re.I)
    normalized_measure = canonical_measure(measure)
    restoration = normalized_measure == "restoration activity"
    power_supply = normalized_measure in {"electricity supply", "power supply", "электроснабжение"}

    def scoped_tenors(clause: str) -> set[str] | None:
        exact = set()
        incompatible = False
        for match in _maturity_tokens(clause):
            if _is_tenor_cohort(clause, match):
                incompatible |= bool(measure_tenors)
            elif markets and (market := _tenor_market(clause, match)) and market not in markets:
                incompatible = True
            else:
                exact.add(_tenor_code(match))
        # A cohort move can still ground a generic yield row, which storage leaves unbound.
        if own_tenors and incompatible and not exact:
            return None
        return exact

    blocks = list(_actual_quote_blocks(entity.evidence_quote, surface))
    evidence: list[tuple[set[str], set[int]]] = []
    previous_sentence = ""
    for block, rows in blocks:
        # Document validation already anchored the surface. Permit a shorter reference
        # only when the entire quote consists of this single sentence or table row.
        name = quote_anchored_surface(surface, block)
        if rows:
            surfaceless = len(blocks) == len(rows) == 1 and not name
            for label, row in rows:
                if not (surfaceless or quote_anchored_surface(surface, label)):
                    continue
                if _NON_ACTUAL.search(label) or not _actual_measure_matches(entity, label):
                    continue
                change = row["change"]
                if (
                    not change
                    and not _STATIC_LEVEL.search(label + " ")
                    and (delta := _SIGNED_DELTA.match(row["level"]))
                ):
                    change = delta["change"]
                if change:
                    sign = _numeric_sign(Decimal(change.replace(",", ".")))
                    if (mentioned := scoped_tenors(label)) is not None:
                        evidence.append((mentioned, {sign} if sign else set()))
            previous_sentence = ""
            continue

        heading, newline, bullets = block.partition("\n")
        heading_name = quote_anchored_surface(surface, heading) if newline else None
        prose = bullets if newline else block
        sentences = [part.strip() for part in _ACTUAL_SENTENCE_BREAK.split(prose) if part.strip()]
        surfaceless = len(blocks) == len(sentences) == 1 and not (name or newline)
        has_yield_context = False
        aggregate_record = aggregate_placement and not name
        has_special_measure = restoration or power_supply or aggregate_record or linked_auction
        has_auction_record = False
        for sentence in sentences:
            refers_back = _DEMONSTRATIVE.match(sentence) and quote_anchored_surface(
                surface, previous_sentence
            )
            pending: list[tuple[set[str], set[int]]] = []
            previous_clause_name = None
            for clause in _actual_clauses(sentence):
                clause = clause.strip()
                if not clause:
                    continue
                clause_name = quote_anchored_surface(surface, clause)
                if has_special_measure and not _NON_ACTUAL.search(clause):
                    if restoration and clause_name and _RESTORATION_STARTED.search(clause):
                        evidence.append((set(), {1}))
                    if power_supply and (outage := _POWER_OUTAGE.search(clause)):
                        prefix = clause[: outage.start()]
                        # An omitted subject or a pronoun can continue the previous local subject.
                        if not _NEGATED_MOVE.search(prefix) and (
                            clause_name
                            or (
                                previous_clause_name
                                and (not prefix or _LOCAL_PRONOUN.fullmatch(prefix))
                            )
                        ):
                            evidence.append((set(), {-1}))
                    if aggregate_record or linked_auction:
                        record = _RECORD_AUCTIONS.search(clause)
                        link_start = record.end() if record and not has_auction_record else 0
                        has_auction_record |= record is not None
                        # An ordinal placement can carry forward the ministry's record sale.
                        if (aggregate_record and record) or (
                            linked_auction
                            and has_auction_record
                            and (link := _LINKED_AUCTION.search(clause, link_start))
                            and quote_anchored_surface(surface, clause[link.end() :])
                        ):
                            evidence.append((set(), {1}))
                previous_clause_name = clause_name
                reference = _YIELD_REFERENCE.search(clause) if markets or own_tenors else None
                if reference and not _YIELD_MARKET.search(clause, reference.end()):
                    reference = None
                if reference:
                    clause = clause[: reference.start()].rstrip()
                    clause_name = quote_anchored_surface(surface, clause)
                mentioned = scoped_tenors(clause)
                if mentioned is None or (own_tenors and reference and not mentioned):
                    has_yield_context = False
                    pending.clear()
                    continue
                if clause_name:
                    has_yield_context = bool(mentioned or _YIELD_MEASURE.search(clause))
                    if has_yield_context:
                        evidence.extend(pending)
                    pending.clear()
                    targets = re.finditer(rf"(?<!\w){re.escape(clause_name)}(?!\w)", clause, re.I)
                    for target in targets:
                        evidence.append((mentioned, _actual_clause_signs(entity, clause, target)))
                elif (
                    surfaceless
                    or (refers_back and _DEMONSTRATIVE.match(clause))
                    or (
                        heading_name
                        and (predicate := _first_actual_predicate(clause))
                        and _CHART_BULLET_LEAD.fullmatch(clause[: predicate.start()].strip())
                    )
                ):
                    evidence.append((mentioned, _actual_clause_signs(entity, clause, None)))
                elif own_tenors and _has_bare_tenor_subject(clause):
                    if mentioned & own_tenors:
                        # A series named later in the same sentence can identify this subject.
                        scoped = evidence if has_yield_context else pending
                        scoped.append((mentioned, _actual_clause_signs(entity, clause, None)))
                else:
                    has_yield_context = False
                    pending.clear()
            previous_sentence = sentence

    if own_tenors:
        matching = [signs for mentioned, signs in evidence if mentioned & own_tenors]
        eligible = matching or [signs for mentioned, signs in evidence if not mentioned]
    else:
        eligible = [signs for _, signs in evidence]
    signs = set().union(*eligible)
    if entity.direction in signs:
        return None
    if -entity.direction in signs:
        return DROP_ACTUAL_SIGN_MISMATCH
    return None if 0 in signs else DROP_ACTUAL_WITHOUT_COMPARATOR


_MACRO_PRINT = re.compile(
    r"\b(?:cpi|inflation|consumer prices?|credit growth|lending growth|loan growth)\b|"
    r"инфляц|потребительск\w+ цен|рост кредит",
    re.I,
)
_TRADED_ASSET = (
    r"(?:bond|treasury|gilt|stock|share|equity|asset|oil|gold|market) (?:prices?|yields?)|"
    r"(?:stocks?|shares?|yields?|equities|equity indices|bond market|exchange rate)|"
    r"(?:доходност\w*|котиров\w*|акци\w*|курс\w+ валют\w*|цен\w+ облигац\w*)"
)
_ASSET_PRICE_LINK = re.compile(
    r"\b(?:impact\w*|effect\w*|affect\w*|push\w*|driv\w*|dr[oa]ve|mov\w*|"
    r"trigger\w*|lift\w*|weigh\w* on|влияни\w*|повлия\w*|приве[лд]\w*|подтолкнул\w*)\b"
    rf"[^.;]*?\b(?:{_TRADED_ASSET})\b|"
    rf"\b(?:{_TRADED_ASSET})\b[^.;]*?"
    r"(?:because of|due to|in response to|on the (?:print|release)|из-за|на фоне)",
    re.I,
)


def _observation_period(entity: AnnotationEntityPayloadV4) -> str | None:
    quote, _ = normalize_for_anchor(entity.evidence_quote)
    for clause in _CLAUSE_BREAK.split(quote):
        if not (name := anchored_surface(entity.unresolved_text, clause)):
            continue
        prefix = clause[: clause.index(name)]
        if match := _LEADING_PERIOD.search(prefix) or _REPORTING_PERIOD.search(clause):
            return match["period"]
    return None


def _calibrate_actual(
    entity: AnnotationEntityPayloadV4,
    period: str | None,
    index: int,
    notes: list[dict[str, Any]],
) -> AnnotationEntityPayloadV4:
    quote = entity.evidence_quote
    changes: dict[str, Any] = {"expected_horizon": UnspecifiedHorizon.UNSPECIFIED}
    if period:
        measure = entity.measure or entity.unresolved_text
        if not re.search(rf"(?<!\w){re.escape(period)}(?!\w)", measure, re.I):
            changes["measure"] = f"{measure} ({period})"
    if (
        entity.magnitude > 1
        and _MACRO_PRINT.search(f"{entity.measure or ''} {entity.unresolved_text}")
        and not _ASSET_PRICE_LINK.search(quote)
    ):
        changes["magnitude"] = 1
        notes.append({"index": index, "reason": "macro_magnitude_clamped"})
    return entity.model_copy(update=changes)


_FORWARD_SIGNALS = frozenset(
    {AnnotationSignalType.FORECAST, AnnotationSignalType.GUIDANCE, AnnotationSignalType.POSITIONING}
)


def _calibrate_confidence(
    entity: AnnotationEntityPayloadV4,
    index: int,
    notes: list[dict[str, Any]],
    *,
    pre_q11l: bool = False,
) -> AnnotationEntityPayloadV4:
    if entity.signal_type in _FORWARD_SIGNALS and entity.confidence > 0.75:
        notes.append(
            {
                "index": index,
                "reason": "confidence_clamped",
                "original_confidence": entity.confidence,
                "confidence": 0.75,
            }
        )
        entity = entity.model_copy(update={"confidence": 0.75})
    if entity.direction == 0 and entity.confidence >= 0.50:
        notes.append({"index": index, "reason": "neutral_confidence"})
        if not pre_q11l:
            entity = entity.model_copy(update={"confidence": 0.49})
    return entity


def _confidence_gap(higher: float, lower: float) -> bool:
    return Decimal(str(higher)) - Decimal(str(lower)) >= Decimal("0.2")


def validate_annotation_v2(
    raw: Any,
    text: str,
    *,
    title: str | None = None,
    schema_version: str = "v2",
    resolve_signal_target: Callable[[int, AnnotationEntityPayloadV4], str | None] | None = None,
    is_resolved_security: Callable[[str], bool] | None = None,
    allocation_entities: Sequence[Any] = (),
    _pre_q11l_repair: bool = False,
) -> ValidationOutcome:
    """Validate and cap entities, using registry IDs for v4 deduplication when supplied.

    Recovery uses the historical rules only to reconstruct which rows the old request
    asked the model to repair. Repaired output goes through the current rules.
    """
    teacher = schema_version in {"v3", "v4"}
    payload_model, entity_model = {
        "v3": (AnnotationPayloadV3, AnnotationEntityPayloadV3),
        "v4": (AnnotationPayloadV4, AnnotationEntityPayloadV4),
    }.get(schema_version, (AnnotationPayloadV2, AnnotationEntityPayloadV2))
    out = ValidationOutcome(version=schema_version)
    if isinstance(raw, AnnotationPayloadV2):
        raw = raw.model_dump(mode="json", exclude_none=True)
    if not isinstance(raw, Mapping):
        out.error = f"annotation must be a JSON object, got {type(raw).__name__}"
        return out
    raw_entities = raw.get("entities")
    entities: Sequence[Any] | None = None
    if isinstance(raw_entities, Sequence) and not isinstance(raw_entities, str | bytes):
        entities = raw_entities
        out.entities_in = len(entities)
    top_fields = {**raw, "entities": []}
    if schema_version == "v4" and not _pre_q11l_repair:
        top_fields.pop(ALLOCATION_REMAINDER_FIELD, None)
    try:
        top = payload_model.model_validate(top_fields)
    except ValidationError as exc:
        out.error = str(exc)
        return out
    grounding = summary_grounding_error(top.summary_en, text, title)
    if grounding is not None:
        out.error = grounding
        return out
    if entities is None:
        # Q11a Round 3: only invalid summary or event fields discard the whole annotation. A
        # missing or malformed entity list (say "none") keeps the valid top-level fields with no
        # entities and one pseudo-drop that records the raw value.
        out.dropped.append(
            {
                "index": None,
                "reason": DROP_INVALID_LIST,
                "detail": "entities is missing"
                if "entities" not in raw
                else f"entities must be a list, got {type(raw_entities).__name__}",
                "entity": raw_entities,
            }
        )
        out.payload = top
        return out

    first_reply_count = len(entities)
    if schema_version == "v4" and allocation_entities:
        entities = [*entities, *allocation_entities[:MAX_ENTITIES]]
        out.entities_in = len(entities)
    kept: list[AnnotationEntityPayloadV2] = []
    signals: dict[int, tuple[tuple[str, str, str, str, str, str | None], str | None]] = {}
    reply_limit = MAX_ENTITIES
    for index, item in enumerate(entities):
        if index == first_reply_count:
            reply_limit = len(kept) + MAX_ENTITIES
        if schema_version == "v4" and len(kept) >= reply_limit:
            # Once the distinct prefix is full, repairs to later entities cannot survive.
            out.dropped.append({"index": index, "reason": DROP_OVER_CAP, "entity": item})
            continue
        try:
            identity_notes: list[str] = []
            entity = entity_model.model_validate(
                item, context={"identity_notes": identity_notes, "repair_quote_offsets": True}
            )
            out.notes.extend({"index": index, "reason": reason} for reason in identity_notes)
        except ValidationError as exc:
            fields = {error["loc"][0] for error in exc.errors() if error["loc"]}
            reason = DROP_INVALID
            if teacher and isinstance(item, Mapping):
                if fields and fields <= {
                    "unresolved_text",
                    "evidence_quote",
                    "char_start",
                    "char_end",
                }:
                    reason = (
                        DROP_MISSING_SURFACE if "unresolved_text" in fields else DROP_INVALID_QUOTE
                    )
                elif not fields and all("offset" in error["msg"] for error in exc.errors()):
                    # Offset-shape errors can be repaired with a fresh quote without offsets.
                    reason = DROP_INVALID_QUOTE
            out.dropped.append(
                {"index": index, "reason": reason, "detail": str(exc), "entity": item}
            )
            continue
        if len(entity.evidence_quote) > MAX_QUOTE_CHARS:
            out.dropped.append(
                {
                    "index": index,
                    "reason": DROP_QUOTE_TOO_LONG,
                    "detail": f"{len(entity.evidence_quote)} > {MAX_QUOTE_CHARS} characters",
                    "entity": item,
                }
            )
            continue
        if len(kept) >= reply_limit:
            out.dropped.append(
                {
                    "index": index,
                    "reason": DROP_OVER_CAP,
                    # Checked before anchoring: no quote re-ask is spent on such an entity.
                    "detail": f"only the first {MAX_ENTITIES} valid entities are kept",
                    "entity": item,
                }
            )
            continue
        anchored = anchor_quote(entity.evidence_quote, text, entity.char_start, entity.char_end)
        if anchored is None:
            out.dropped.append(
                {
                    "index": index,
                    "reason": DROP_QUOTE_NOT_FOUND,
                    "detail": "quote is not an exact or normalized substring of the document",
                    "entity": item,
                }
            )
            continue
        start, end, method = anchored
        if end - start > MAX_QUOTE_CHARS:
            out.dropped.append(
                {
                    "index": index,
                    "reason": DROP_QUOTE_TOO_LONG,
                    "detail": f"anchored quote exceeds {MAX_QUOTE_CHARS} characters",
                    "entity": item,
                }
            )
            continue
        if method != "exact":
            out.reanchored.append(
                {
                    "index": index,
                    "method": method,
                    "original_quote": entity.evidence_quote,
                    "original_char_start": entity.char_start,
                    "original_char_end": entity.char_end,
                    "char_start": start,
                    "char_end": end,
                }
            )
        update: dict[str, Any] = {
            "evidence_quote": text[start:end],
            "char_start": start,
            "char_end": end,
        }
        if teacher:
            surface = entity.unresolved_text
            assert surface is not None
            heading = None if _pre_q11l_repair else allocation_heading(surface)
            name_error = None
            if heading:
                name, sign = heading
                if entity.direction == sign:
                    surface = name
                    update.update(unresolved_text=surface, canonical_id=None, sector_code=None)
                else:
                    name_error = "the target heading's stance disagrees with direction"
            quoted_heading = (
                None if _pre_q11l_repair else allocation_heading(update["evidence_quote"])
            )
            if name_error or (name_error := target_name_error(surface)):
                out.dropped.append(
                    {
                        "index": index,
                        "reason": DROP_INVALID_TARGET_NAME,
                        "detail": name_error,
                        "entity": item,
                    }
                )
                continue
            if quoted_heading and not anchored_surface(surface, quoted_heading[0]):
                out.dropped.append(
                    {
                        "index": index,
                        "reason": DROP_HEADING_TARGET_MISMATCH,
                        "detail": "the evidence heading names another target",
                        "entity": item,
                    }
                )
                continue
            anchored_name = anchored_surface(surface, text)
            if anchored_name != surface:
                out.surface_not_in_text.append(index)
                if anchored_name is None:
                    out.dropped.append(
                        {
                            "index": index,
                            "reason": DROP_SURFACE_NOT_IN_TEXT,
                            "detail": "no contiguous surface name found in the document",
                            "entity": item,
                        }
                    )
                    continue
                update["unresolved_text"] = anchored_name
                out.surface_reanchored.append(
                    {
                        "index": index,
                        "original": surface,
                        "unresolved_text": anchored_name,
                    }
                )
        elif not _surface_in_text(entity, text):
            out.surface_not_in_text.append(index)
            if not entity.canonical_id:
                out.dropped.append(
                    {
                        "index": index,
                        "reason": DROP_SURFACE_NOT_IN_TEXT,
                        "detail": "unresolved_text is not the document's own surface text and "
                        "the entity has no canonical_id",
                        "entity": item,
                    }
                )
                continue
            # Keep the entity under its canonical id; the ungrounded text is never a surface label.
            update["unresolved_text"] = None
            if entity.label_en is None:
                update["label_en"] = entity.unresolved_text
            out.surface_cleared.append({"index": index, "unresolved_text": entity.unresolved_text})
        entity = entity.model_copy(update=update)
        if isinstance(entity, AnnotationEntityPayloadV4):
            period = None
            if not _pre_q11l_repair and entity.signal_type == AnnotationSignalType.ACTUAL:
                if entity.direction and (reason := _actual_evidence_error(entity)):
                    out.dropped.append({"index": index, "reason": reason, "entity": item})
                    continue
                period = _observation_period(entity)
                entity = _calibrate_actual(entity, period, index, out.notes)
            measure = canonical_measure(entity.measure, pre_q11l=_pre_q11l_repair)
            allocation = not _pre_q11l_repair and (
                entity.signal_type == AnnotationSignalType.POSITIONING or measure == "allocation"
            )
            if allocation:
                quote_heading = allocation_heading(entity.evidence_quote)
                if quote_heading and anchored_surface(entity.unresolved_text, quote_heading[0]):
                    wrong_sign = entity.direction != quote_heading[1]
                else:
                    signed_stances = {
                        sign
                        for phrase, sign, _ in _allocation_phrases(entity.evidence_quote)
                        if sign and anchored_surface(entity.unresolved_text, phrase)
                    }
                    wrong_sign = entity.direction != 0 and signed_stances == {-entity.direction}
                if wrong_sign:
                    out.dropped.append(
                        {"index": index, "reason": "allocation_sign_mismatch", "entity": item}
                    )
                    continue
            entity = _calibrate_confidence(entity, index, out.notes, pre_q11l=_pre_q11l_repair)
            target_id = resolve_signal_target(index, entity) if resolve_signal_target else None
            security_id = (
                target_id
                if target_id
                and entity.kind == "ticker"
                and (is_resolved_security is None or is_resolved_security(target_id))
                else None
            )
            key = (
                normalise_text(
                    target_id
                    or (entity.canonical_id if resolve_signal_target is None else None)
                    or entity.unresolved_text
                ),
                entity.signal_type,
                measure,
                entity.expected_horizon,
                normalise_text(period or ""),
                (
                    allocation_asset_class(entity.model_dump()) or entity.kind
                    if allocation and not security_id
                    else None
                ),
            )
            opposite: list[tuple[int, int, float]] = []
            duplicate = False
            for position, (previous_index, previous) in enumerate(
                zip(out.kept_indexes, kept, strict=True)
            ):
                previous_key, _ = signals[previous_index]
                if (
                    key == previous_key
                    and entity.direction != 0
                    and entity.direction == -previous.direction
                ):
                    opposite.append((position, previous_index, previous.confidence))
                elif key == previous_key:
                    duplicate = True
            if duplicate:
                out.dropped.append(
                    {
                        "index": index,
                        "reason": "duplicate_signal",
                        "target_id": target_id,
                        "entity": item,
                    }
                )
                continue
            for _, previous_index, _ in opposite:
                out.notes.append(
                    {
                        "index": index,
                        "other_index": previous_index,
                        "reason": "conflicting_calls",
                        "target_id": target_id,
                    }
                )
            if any(_confidence_gap(score, entity.confidence) for _, _, score in opposite):
                out.dropped.append({"index": index, "reason": "conflicting_calls", "entity": item})
                continue
            for position, previous_index, score in reversed(opposite):
                if _confidence_gap(entity.confidence, score):
                    kept.pop(position)
                    out.spans.pop(position)
                    out.kept_indexes.pop(position)
                    del signals[previous_index]
                    out.dropped.append(
                        {
                            "index": previous_index,
                            "reason": "conflicting_calls",
                            "entity": entities[previous_index],
                        }
                    )
            signals[index] = key, security_id
        kept.append(entity)
        out.spans.append((start, end))
        out.kept_indexes.append(index)
    out.dropped.sort(key=lambda drop: drop["index"])
    out.payload = top.model_copy(update={"entities": kept})
    return out
