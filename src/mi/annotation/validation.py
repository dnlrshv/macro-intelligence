"""Per-entity validation for annotation schemas v2–v4.

Keep valid top-level fields and entities with anchored evidence, and record every loss.
V3 additionally requires a verbatim surface name for every target.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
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
    if re.search(r"\b(?:cpi|inflation|consumer prices?)\b|инфляц|потребительск\w*\s+цен\w*", value):
        if re.search(r"\b(?:mom|monthly|month.on.month)\b|месяч", value):
            return "cpi mom"
        return "cpi"
    if re.search(r"\ballocation\b", value):
        return "allocation"
    if re.search(r"\bnet\s+(?:income|profit)\b|чист\w*\s+прибыл\w*", value):
        return "net income"
    if re.search(r"\brevenue\b|выручк\w*", value):
        return "revenue"
    if re.search(r"\bdividends?\b|дивиденд\w*", value):
        return "dividend"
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
    for key in ("label_en", "measure"):
        if isinstance(value := row.get(key), str):
            classes = {match.lastgroup for match in _ALLOCATION_ASSET.finditer(value)}
            if len(classes) == 1:
                return classes.pop() or ""
    name, quote, direction = (
        row.get(key) for key in ("unresolved_text", "evidence_quote", "direction")
    )
    if not isinstance(name, str) or not isinstance(quote, str):
        return ""
    if heading := allocation_heading(name):
        name = heading[0]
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
    r"(?:(?:interest |policy )?rate (?:hikes?|cuts?|increases?|decreases?)|"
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


_STANCES = {
    1: r"overweight|buy(?:ing)?|перевес\w*|покуп\w*|выше (?:рынка|бенчмарка)|увеличить (?:долю|вес)",
    -1: r"underweight|sell(?:ing)?|недовес\w*|прода\w*|ниже (?:рынка|бенчмарка)|снизить (?:долю|вес)",
    0: r"neutral|нейтральн\w*(?: (?:позици\w*|вес\w*|дол\w*))?",
}
_STANCE_SIGNS = {sign: re.compile(rf"\b(?:{words})\b", re.I) for sign, words in _STANCES.items()}
_HEADING_STANCE = re.compile(
    rf"(?P<name>[^:\n]+):\s*(?P<stance>{'|'.join(_STANCES.values())})[. ]*", re.I
)
_HOUSE_STANCE = re.compile(
    r"\b(?:we (?:are|remain|stay|go|recommend|prefer|hold|maintain|move to)|"
    r"our (?:view|stance|allocation|position|recommendation)|"
    r"мы (?:сохраняем|держим|рекомендуем|покупаем|прода[её]м)|"
    r"наш[аи]? (?:позиция|рекомендация|взгляд))\b",
    re.I,
)
_NEGATED_STANCE = re.compile(r"\b(?:not|no longer|не)\s+(?:currently\s+)?$", re.I)
_ALLOCATION_CLAUSE_BREAK = re.compile(
    r"[;\n!?]|\.(?=[ \t]+[A-ZА-ЯЁ]|$)|,?\s*\b(?i:but|while|whereas|тогда\s+как|но)\b|,\s*а\s+"
)
_ALLOCATION_LIST_BREAK = re.compile(r",\s*(?:(?:and|и)\b)?|\b(?:and|и)\b", re.I)
_PAST_STANCE = re.compile(r"\b(?:formerly|previously|used to|ранее|прежде)\b", re.I)


def stance_signs(text: str) -> set[int]:
    return {sign for _, _, sign in _stance_matches(text)}


def _stance_matches(text: str) -> list[tuple[int, int, int]]:
    return sorted(
        (match.start(), match.end(), sign)
        for sign, pattern in _STANCE_SIGNS.items()
        for match in pattern.finditer(text)
        if not _NEGATED_STANCE.search(text[: match.start()])
    )


def _allocation_phrases(quote: str) -> Iterator[tuple[str, int, bool]]:
    """Yield the text, sign and house attribution for each stance in the quote."""
    for clause in _ALLOCATION_CLAUSE_BREAK.split(quote):
        stances = _stance_matches(clause)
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
_NON_ACTUAL = re.compile(
    r"\b(?:if|would|could|might|(?-i:may)|will|should|expect\w*|forecast\w*|project\w*|"
    r"priced in|prices in|pricing in|likely|potentially|если|мог\w*|мож\w*|"
    r"ожида\w*|прогноз\w*|вероятно|закладыва\w*)\b",
    re.I,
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
_ACTUAL_SUBJECT_TAIL = (
    r"(?:['’]s\b|[«»\"“”():]|\s+|"
    rf"(?:,\s*)?\b{_PERIOD_INTRO}(?:{_PERIOD})\b,?|"
    r"\b(?:shares?|stocks?|bonds?|prices?|yields?|rates?|receipts?|payments?|output|"
    r"production|sales|revenue|net income|profits?|earnings?|inflation|growth|credit|index|crude|oil|"
    rf"{_SOVEREIGN_DEBT}|облигац\w*|ifrs|(?:us )?gaap|ras|по (?:мсфо|рсбу)|"
    r"benchmark|was|were|has|have|had|closed|opened|ended|traded|also|already|again|just|sharply|slightly|"
    r"further|significantly|volumes?|акци\w*|бумаг\w*|котиров\w*|"
    r"цен\w*|доходност\w*|ставк\w*|платеж\w*|выручк\w*|выпуск\w*|"
    r"прибыл\w*|также|снова|резко|немного|объ[её]м\w*)\b)*?"
)
_UP = (
    r"rose|risen|rallied|increased|grew|gained|advanced|jumped|surged|climbed|"
    r"raised|hiked|upgraded|doubled|strengthened|appreciated|accelerated|recovered|"
    r"вырос\w*|росл\w*|повысил\w*|поднял\w*|увеличил\w*|удвоил\w*|"
    r"прибавил\w*|подорожал\w*|укрепил\w*|ускорил\w*"
)
_DOWN = (
    r"fell|fallen|dropped|decreased|declined|lost|slipped|plunged|cut|reduced|"
    r"lowered|downgraded|halved|weakened|depreciated|slowed|"
    r"снизил\w*|сократил\w*|упал\w*|понизил\w*|опустил\w*|"
    r"подешевел\w*|ослаб\w*|замедлил\w*"
)
_VERB_FIRST_MOVE = re.compile(
    rf"\s*(?:{_PERIOD_INTRO}(?:{_PERIOD}),?\s+)?(?:(?P<up>{_UP})|{_DOWN})"
    r"(?:\s+на\s+\d+(?:[.,]\d+)?\s*%)?\s+",
    re.I,
)
_ACTUAL_MOVE = re.compile(
    rf"(?P<subject>{_ACTUAL_SUBJECT_TAIL})\b(?:"
    rf"(?P<up>{_UP}|up|higher|hit a record high)"
    rf"|(?P<down>{_DOWN}|down|lower|hit a record (?:low|shortfall))"
    r"|(?:announced|approved|enacted|объявил\w*|утвердил\w*)\s+"
    r"(?:(?:an?|the)\s+)?(?P<action>hike|increase|upgrade|cut|reduction|decrease|"
    r"downgrade|повышени\w*|снижени\w*|понижени\w*))\b",
    re.I,
)
_NUMBER = r"[+\-−]?\d+(?:[.,]\d+)?"
_AMOUNT = rf"(?:[$€£₽]\s*)?({_NUMBER})"
_LEVEL_REPORT = re.compile(
    rf"{_ACTUAL_SUBJECT_TAIL}(?:(?:\b(?:traded|stood|closed|settled|was|were|"
    r"reached|came in|held|hit|стои\w*|состав\w*|достиг\w*|сложил\w*|"
    r"был\w*|торговал\w*)\b)\s+)?"
    r"(?:(?:at|of|на уровне|отметки?|с|от|from)\s+)?" + _AMOUNT,
    re.I,
)
_COMPARISON = re.compile(
    r"\s*(?:%|руб\.?|р\.|bp(?:s)?|p\.p\.|п\.?\s*п\.?|dollars?|roubles?|рублей)?"
    r"\s*,?\s*(?P<marker>up from|down from|compared (?:with|to)|versus|vs\.?|"
    r"against|previously|from|to|против|по сравнению с|до)\s+" + _AMOUNT,
    re.I,
)
_FORECAST_BASELINE = re.compile(
    r"\b(?:expected|forecast\w*|consensus|project\w*|ожидал\w*|прогноз\w*)\b", re.I
)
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
_NET_INCOME_MEASURE = re.compile(r"\b(?:earnings|profit\w*)\b|прибыл\w*", re.I)
_LEFT_MEASURE = re.compile(
    r"\b(?:sales|revenue|earnings|profits?|prices?|rates?|yields?|dividends?|net income|"
    r"(?:(?:bond|debt) program\w* (?:volume|size))|объ[её]м\w* облигационн\w* программ\w*|"
    r"выручк\w*|(?:чист\w*\s+)?прибыл\w*|объ[её]м\w*|доходност\w*|ставк\w*|цен\w*)"
    r"(?:\s+(?:of|at|for|у))?\s+[«\"“]?$",
    re.I,
)
_RATE_ACTION = re.compile(
    r"\b(?P<action>cut|lowered|reduced|raised|hiked|increased|"
    r"повысил\w*|снизил\w*|увеличил\w*|понизил\w*)"
    r"(?:\s+(?:its|the|benchmark|key|interest|policy|ключев\w*|процентн\w*))*\s*$",
    re.I,
)


def _actual_measure_matches(entity: AnnotationEntityPayloadV4, phrase: str) -> bool:
    measure = entity.measure or ""
    if _PRICE_MEASURE.search(measure) or (not measure and entity.kind == "ticker"):
        return not (_OTHER_MEASURE.search(phrase) or _YIELD_MEASURE.search(phrase))
    if _YIELD_MEASURE.search(measure) or (not measure and entity.kind == "rate"):
        return not (_OTHER_MEASURE.search(phrase) or _PRICE_MEASURE.search(phrase))
    if canonical_measure(measure) == "revenue":
        return not _NET_INCOME_MEASURE.search(phrase)
    if canonical_measure(measure) == "net income":
        return not _REVENUE_MEASURE.search(phrase)
    return True


def _actual_comparison(tail: str, direction: int) -> bool:
    level = _LEVEL_REPORT.match(tail)
    if level is None or not (comparison := _COMPARISON.match(tail, level.end())):
        return False
    baseline_qualifier = tail[comparison.end() :].split(",", 1)[0]
    if _FORECAST_BASELINE.search(baseline_qualifier):
        return False
    current = Decimal(level[1].replace(",", ".").replace("−", "-"))
    baseline = Decimal(comparison[2].replace(",", ".").replace("−", "-"))
    if comparison["marker"].casefold() in {"to", "до"}:
        current, baseline = baseline, current
    return (current - baseline) * direction > 0


def _grounded_actual(entity: AnnotationEntityPayloadV4) -> bool:
    """Look for a realized predicate or value comparison attached to the named target."""
    quote, _ = normalize_for_anchor(entity.evidence_quote)
    for clause in _CLAUSE_BREAK.split(quote):
        # Strip only the leading expectation aside so the main clause still has to be realized.
        clause = _EXPECTATION_INTRO.sub("", clause)
        if not (name := anchored_surface(entity.unresolved_text, clause)):
            continue
        for target in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", clause):
            prefix = clause[: target.start()]
            left_measure = _LEFT_MEASURE.search(prefix)
            name_with_measure = f"{left_measure[0] if left_measure else ''}{name}"
            if _NON_ACTUAL.search(prefix) or not _actual_measure_matches(entity, name_with_measure):
                continue
            if (
                left_measure
                and (verb := _VERB_FIRST_MOVE.fullmatch(prefix[: left_measure.start()]))
                and (1 if verb["up"] else -1) == entity.direction
            ):
                return True
            if (
                _YIELD_MEASURE.search(name)
                and (enacted := _RATE_ACTION.search(prefix))
                and (1 if re.fullmatch(_UP, enacted["action"], re.I) else -1) == entity.direction
            ):
                return True
            tail = clause[target.end() :]
            if move := _ACTUAL_MOVE.match(tail):
                if (
                    move["down"]
                    and move["down"].casefold() == "fell"
                    and re.match(r"\s+short of\b", tail[move.end() :], re.I)
                ):
                    continue
                move_sign = (
                    1
                    if (
                        move["up"]
                        or (
                            move["action"]
                            and re.match(r"hike|increase|upgrade|повыш", move["action"], re.I)
                        )
                    )
                    else -1
                )
                # An active move can take the affected measure as its object. Check that
                # object as well as the target's qualifiers, up to the next modifier.
                obj = re.split(
                    r"[,.;]|\b(?:after|before|in|as|from|to|by|на|с|до|за)\b",
                    tail[move.end() :],
                    maxsplit=1,
                )[0]
                if move_sign == entity.direction and _actual_measure_matches(
                    entity, f"{name} {move['subject']} {obj}"
                ):
                    return True
            elif _actual_comparison(tail, entity.direction) and _actual_measure_matches(
                entity, f"{name} {tail.split(',')[0]}"
            ):
                return True
    return False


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
                if entity.direction and not _grounded_actual(entity):
                    out.dropped.append(
                        {"index": index, "reason": DROP_ACTUAL_WITHOUT_COMPARATOR, "entity": item}
                    )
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
