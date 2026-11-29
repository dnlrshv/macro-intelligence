"""Versioned model outputs and deterministic validation independent of a provider."""

from __future__ import annotations

import enum
import re
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Annotated, Any, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationInfo,
    model_validator,
)

from mi.db.models import (
    AnnotationEntityKind,
    AnnotationEventType,
    ExpectedHorizon,
    ForecastType,
    SightingTier,
)

Nonempty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Number = Annotated[float, Field(allow_inf_nan=False)]
SurpriseScore = Annotated[float, Field(ge=-2, le=2, allow_inf_nan=False)]
MagnitudeScore = Annotated[float, Field(ge=0, le=3, allow_inf_nan=False)]
SentimentScore = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]

# Words that end in a period without ending a sentence (compared case-insensitively, without the
# period). The pre-Q9c list is kept unchanged; Q9c adds only the lowercase Russian "im."/"им." (imeni,
# "named after", as in "AO im. T. G. Shevchenko"). Other abbreviations such as "LLC." or "Dec." can
# end a sentence ("acquired Alpha LLC. The deal closed."), so they stay boundaries.
_PRE_Q9C_ABBREVIATIONS = (
    "u.s u.k e.u e.g i.e mr mrs ms dr prof inc corp ltd co st vs etc bln mln bn mn no fig"
)
_ABBREVIATIONS = frozenset(_PRE_Q9C_ABBREVIATIONS.split())
# Compared case-sensitively: "AO im." / "АО им." but not a ticker such as "RACE IM.".
_IMENI = frozenset({"im", "им"})
# Words after which a chain of capitals is a rating grade, not initials ("downgraded to B. B. ...").
_RATING_CONTEXT = frozenset({"to", "at", "as", "of", "from", "rated", "grade", "level"})
# A candidate boundary: terminal punctuation, whitespace, then a token that can start a sentence;
# Q9c adds a period inside closing quotes ('said it was "uncertain." Investors ...'). A "?" or "!"
# inside quotes is usually a title ('"What's Next for U.S. Banks?" (published ...)') and is not one.
_BOUNDARY_RE = re.compile(
    r"([.!?])\s+(?=[A-ZА-ЯЁ0-9\"'(])"  # pre-Q9c
    r"|(?<!\.)(\.)[\"'”’»]+\s+(?=[A-ZА-ЯЁ0-9])"  # Q9c: "weak." She ...; not "?”" titles or "...”"
)
_SENTENCE_START_PUNCT = "\"'(«“"
# The word (letters, digits and inner periods) that a period closes, e.g. "Ltd", "U.S", "T".
_TOKEN_RE = re.compile(r"[^\W_](?:[\w.]*[^\W_])?$")
_INITIAL_RE = re.compile(r"[^\W\d_]\.")


def _token_before(text: str, end: int) -> str:
    match = _TOKEN_RE.search(text, 0, end)
    return match.group(0) if match else ""


def _initial_at(text: str, period: int) -> bool:
    """True when ``text[period]`` closes a single capital letter that stands alone: ``T.``."""
    start = period - 1
    return (
        start >= 0
        and text[start].isupper()
        and len(_token_before(text, period)) == 1
        and (start == 0 or text[start - 1].isspace() or text[start - 1] in "(«“\"'")
        and (period + 1 == len(text) or text[period + 1].isspace())  # "U." of "U.S." is no initial
    )


def _in_name_chain(text: str, period: int) -> bool:
    """True when the period closes one initial of a personal-name chain (``T. G. Shevchenko``).

    A chain is two or more single-capital initials separated by whitespace. It is not a name
    after a Titlecase word (``issued Series B. C. Smith led ...``) or after a word that introduces
    a rating grade (``downgraded to B. B. Riley cut ...``, ``a rating of B. J. de Vries ...``):
    there the first period ends a sentence. A capital glued to other text (``BRK-B.``) is no initial.
    A lone initial (``hired T. Shevchenko.``) stays a boundary.
    """
    if not _initial_at(text, period):
        return False
    periods = [period]
    pos = period - 2  # walk back over "X. " initials
    while True:
        before = text[: pos + 1].rstrip()
        if before.endswith(".") and _initial_at(before, len(before) - 1):
            periods.insert(0, len(before) - 1)
            pos = len(before) - 3
        else:
            break
    after_pos = period + 1
    while True:
        rest = text[after_pos:]
        stripped = rest.lstrip()
        nxt = after_pos + (len(rest) - len(stripped))
        if len(stripped) >= 2 and stripped[1] == "." and _initial_at(text, nxt + 1):
            periods.append(nxt + 1)
            after_pos = nxt + 2
        else:
            break
    if len(periods) < 2:
        return False
    head = text[: periods[0] - 1].rstrip()
    previous = head.split()[-1] if head.split() else ""
    word = previous.strip(_SENTENCE_START_PUNCT + ",;:")
    titlecase = len(word) > 1 and word[0].isupper() and word[1:].islower()
    return not titlecase and word.lower() not in _RATING_CONTEXT


def _is_sentence_end(text: str, punct: int, *, quoted: bool = False) -> bool:
    if text[punct] != ".":
        return True
    token = _token_before(text, punct)
    if quoted and ("." in token or len(token) == 1):
        return False  # «Nebius Group N.V.» Class A: a quoted name, not a sentence end
    last = token.rsplit(".", 1)[-1]  # "Co.Ltd" -> "Ltd"
    if token.lower() in _ABBREVIATIONS or last.lower() in _ABBREVIATIONS or token in _IMENI:
        return False
    return not _in_name_chain(text, punct)


def count_sentences(text: str) -> int:
    """Count sentences in a short summary string.

    A ``.``/``!``/``?`` followed by whitespace and a Latin or Cyrillic capital, digit, quote or
    parenthesis ends a sentence, and so does a newline. Exceptions: a known abbreviation
    (``Ltd.``, ``U.S.``, ``im.``) and the initials of a personal-name chain (``T. G. Shevchenko``).
    Decimals and rating notations (``2.5``, ``BB+.ru``, ``ruAA-``) never split.
    """
    total = 0
    for line in text.strip().split("\n"):  # only "\n", as before Q9c (not U+2028 etc.)
        line = line.strip()
        if not line:
            continue
        total += 1 + sum(
            1
            for m in _BOUNDARY_RE.finditer(line)
            if (
                _is_sentence_end(line, m.start(1))
                if m.group(1)
                else _is_sentence_end(line, m.start(2), quoted=True)
            )
        )
    return total


def first_two_sentences(text: str) -> str:
    """Use the same boundaries as count_sentences, preserving original punctuation."""
    count = 0
    lines = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        for match in _BOUNDARY_RE.finditer(line):
            if (
                _is_sentence_end(line, match.start(1))
                if match.group(1)
                else _is_sentence_end(line, match.start(2), quoted=True)
            ):
                count += 1
                if count == 2:
                    return "\n".join([*lines, line[: match.end()].rstrip()])
        count += 1
        lines.append(line)
        if count == 2:
            return "\n".join(lines)
    return "\n".join(lines)


class Output(BaseModel):
    model_config = ConfigDict(extra="forbid", coerce_numbers_to_str=False)


class TriagePayload(Output):
    summary: str
    key_points: list[str]
    doc_type: Nonempty
    region_tags: list[str]
    sector_tags: list[str]
    asset_tags: list[str]
    has_forecasts: bool


class ViewPayload(Output):
    subject: Nonempty
    stance: Nonempty
    rationale: Nonempty


class Forecaster(Output):
    person: Nonempty | None = None
    institution: Nonempty | None = None
    role: Nonempty | None = None

    @model_validator(mode="after")
    def named(self) -> Self:
        if not self.person and not self.institution:
            raise ValueError(
                "forecaster needs a person or institution, distinct from reporting source"
            )
        return self


class ForecastPayload(Output):
    forecaster: Forecaster
    sighting_tier: SightingTier
    target_text: Nonempty
    forecast_type: ForecastType
    direction: Annotated[int, Field(strict=True, ge=-1, le=1)] | None = None
    value_level: Number | None = None
    value_low: Number | None = None
    value_high: Number | None = None
    probability: Probability | None = None
    value_unit: str | None = None
    relative_target_text: Nonempty | None = None
    made_at: AwareDatetime
    horizon_end: AwareDatetime | None = None
    horizon_explicit: bool = False
    condition_text: Nonempty | None = None
    condition_deadline: AwareDatetime | None = None
    conviction: Probability | None = None
    # Quotes must retain leading/trailing whitespace exactly; offsets are Python characters.
    quote: Annotated[str, Field(min_length=1)]
    char_start: Annotated[int, Field(strict=True, ge=0)]
    char_end: Annotated[int, Field(strict=True, gt=0)]
    retrospective: bool
    is_revision: bool = False

    @model_validator(mode="after")
    def consistent(self) -> Self:
        required = {
            ForecastType.DIRECTION: self.direction is not None,
            ForecastType.LEVEL: self.value_level is not None,
            ForecastType.RANGE: self.value_low is not None and self.value_high is not None,
            ForecastType.PROBABILITY: self.probability is not None,
            ForecastType.RELATIVE: self.direction is not None and bool(self.relative_target_text),
        }
        if not required[self.forecast_type]:
            raise ValueError(f"missing values for {self.forecast_type}")
        if (
            self.value_low is not None
            and self.value_high is not None
            and self.value_low > self.value_high
        ):
            raise ValueError("range values reversed")
        if self.horizon_explicit and self.horizon_end is None:
            raise ValueError("explicit horizon needs horizon_end")
        if self.horizon_end is not None and self.horizon_end < self.made_at:
            raise ValueError("horizon precedes made_at")
        if self.char_end <= self.char_start:
            raise ValueError("quote offsets must span at least one character")
        if self.condition_deadline is not None and self.condition_text is None:
            raise ValueError("condition deadline needs a predicate")
        return self


class ExtractionPayload(Output):
    views: list[ViewPayload]
    forecasts: list[ForecastPayload]


def _annotation_entity_schema_extra(schema: dict[str, Any]) -> None:
    props = schema.get("properties")
    if not isinstance(props, dict):
        return
    if "canonical_id" in props and "unresolved_text" not in schema.get("required", []):
        props["target_id"] = {**props["canonical_id"], "title": "Target Id"}
    if "unresolved_text" in props and "unresolved_text" not in schema.get("required", []):
        props["text"] = {**props["unresolved_text"], "title": "Text"}


class AnnotationEntityPayload(Output):
    """Affected entity entry in structured news annotation schema v1 (Layer 2)."""

    model_config = ConfigDict(
        extra="forbid",
        coerce_numbers_to_str=False,
        json_schema_extra=_annotation_entity_schema_extra,
    )

    kind: AnnotationEntityKind
    canonical_id: Nonempty | None = None
    unresolved_text: Nonempty | None = None
    direction: Annotated[int, Field(strict=True, ge=-1, le=1)]
    magnitude: MagnitudeScore
    sentiment: SentimentScore
    expected_horizon: ExpectedHorizon
    confidence: Probability
    # Quotes must retain leading/trailing whitespace exactly; offsets are Python characters.
    evidence_quote: Annotated[str, Field(min_length=1)]
    char_start: Annotated[int, Field(strict=True, ge=0)] | None = None
    char_end: Annotated[int, Field(strict=True, gt=0)] | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_identity_keys(cls, data: Any, info: ValidationInfo) -> Any:
        if not isinstance(data, Mapping):
            return data
        out = dict(data)
        notes = (info.context or {}).get("identity_notes")
        if "target_id" in out:
            legacy_id = out.pop("target_id")
            canonical = out.get("canonical_id")
            if canonical is None:
                out["canonical_id"] = legacy_id
            elif (
                notes is not None
                and legacy_id is not None
                and str(legacy_id).strip() != str(canonical).strip()
            ):
                notes.append("conflicting_target_id")
        if "text" in out:
            legacy_text = out.pop("text")
            surface = out.get("unresolved_text")
            teacher = cls.model_fields["unresolved_text"].is_required()
            if (
                isinstance(legacy_text, str)
                and legacy_text.strip()
                and isinstance(surface, str)
                and surface.strip()
                and legacy_text.strip() != surface.strip()
            ):
                label = out.get("label_en")
                if "label_en" in cls.model_fields and (
                    label is None or (isinstance(label, str) and not label.strip())
                ):
                    out["label_en"] = legacy_text
                if notes is not None:
                    notes.append("conflicting_text")
            elif teacher:
                if notes is not None:
                    notes.append("legacy_text_ignored")
            elif surface is None:
                out["unresolved_text"] = legacy_text
        return out

    @model_validator(mode="after")
    def consistent(self, info: ValidationInfo) -> Self:
        if not self.canonical_id and not self.unresolved_text:
            raise ValueError("entity requires canonical_id or unresolved_text")
        if (self.char_start is None) != (self.char_end is None) and not (info.context or {}).get(
            "repair_quote_offsets"
        ):
            raise ValueError(
                "char_start and char_end must be provided together or omitted together"
            )
        if (
            self.char_start is not None
            and self.char_end is not None
            and self.char_end <= self.char_start
        ):
            raise ValueError("quote offsets must span at least one character")
        return self


class AnnotationPayload(Output):
    """Structured news annotation schema v1 (Layer 2)."""

    event_type: AnnotationEventType
    is_new_information: bool
    surprise: SurpriseScore
    summary_en: Nonempty
    entities: list[AnnotationEntityPayload]

    @model_validator(mode="after")
    def valid_summary(self) -> Self:
        if count_sentences(self.summary_en) > 2:
            raise ValueError("summary_en must be at most 2 sentences")
        return self


# --- Layer 2 annotation schema v2 (Q11a) ---------------------------------------------------------
# v2 keeps every v1 field and adds three optional entity fields. Entity count, quote length and
# quote anchoring are checked per entity by ``mi.annotation.validation`` (an invalid entity is
# dropped, not the whole annotation), so the JSON schema does not bound them.

# An OKVED2 section letter or a division/group/class code: "OKVED2:B", "OKVED2:05", "OKVED2:05.10".
OKVED2_CODE_PATTERN = r"^OKVED2:(?:[A-U]|[0-9]{2}(?:\.[0-9]{1,2}){0,2})$"


class AnnotationViewCall(enum.StrEnum):
    """An entity that encodes a forecaster's dated call (scoreboard input), not a news effect."""

    POSITIONING = "positioning"  # overweight / underweight / long / short / add / reduce
    FORECAST = "forecast"  # a stated direction or level for the target ("should be hiking")


class AnnotationEntityPayloadV2(AnnotationEntityPayload):
    """Affected entity entry in structured news annotation schema v2 (Layer 2, Q11a).

    ``unresolved_text`` keeps the surface text exactly as the document writes it (Russian in a
    Russian document); an English rendering goes in ``label_en``. ``sector_code`` carries an
    OKVED2 code for a Russian sector. ``view_call`` marks a forecaster's positioning or forecast
    call, whose ``direction`` is the call's direction.
    """

    label_en: Nonempty | None = None
    sector_code: Annotated[str, StringConstraints(pattern=OKVED2_CODE_PATTERN)] | None = None
    view_call: AnnotationViewCall | None = None


class AnnotationPayloadV2(AnnotationPayload):
    """Structured news annotation schema v2 (Layer 2, Q11a)."""

    entities: list[AnnotationEntityPayloadV2]


class AdditionalAnnotationKind(enum.StrEnum):
    BLOC = "bloc"
    MACRO = "macro"


class UnspecifiedHorizon(enum.StrEnum):
    UNSPECIFIED = "unspecified"


class AnnotationEntityPayloadV3(AnnotationEntityPayloadV2):
    """Teacher entity with a mandatory source-text name."""

    kind: AnnotationEntityKind | AdditionalAnnotationKind
    expected_horizon: ExpectedHorizon | UnspecifiedHorizon
    unresolved_text: Nonempty


class AnnotationPayloadV3(AnnotationPayloadV2):
    entities: list[AnnotationEntityPayloadV3]


class AnnotationSignalType(enum.StrEnum):
    ACTUAL = "actual"
    FORECAST = "forecast"
    GUIDANCE = "guidance"
    POSITIONING = "positioning"
    SPILLOVER = "spillover"
    HISTORICAL = "historical"


class AnnotationEntityPayloadV4(AnnotationEntityPayloadV3):
    """A target with the specific kind and measure of the labelled signal."""

    signal_type: AnnotationSignalType
    measure: Nonempty | None = None

    @model_validator(mode="before")
    @classmethod
    def default_historical_direction(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and data.get("signal_type") == AnnotationSignalType.HISTORICAL:
            return {"direction": 0, **data}
        return data

    @model_validator(mode="after")
    def validate_signal(self) -> Self:
        if self.signal_type == AnnotationSignalType.HISTORICAL and self.direction != 0:
            raise ValueError("historical signals require direction 0")
        if self.signal_type == AnnotationSignalType.SPILLOVER and self.confidence > 0.4:
            raise ValueError("spillover signals require confidence <= 0.4")
        return self


class AnnotationPayloadV4(AnnotationPayloadV3):
    entities: list[AnnotationEntityPayloadV4]


def _schema(model: type[Output], name: str, version: int = 1) -> dict:
    return {"$id": f"mi.extraction.{name}/{version}", **model.model_json_schema()}


TRIAGE_SCHEMA = _schema(TriagePayload, "triage")
EXTRACTION_SCHEMA = _schema(ExtractionPayload, "forecasts")
ANNOTATION_SCHEMA = _schema(AnnotationPayload, "annotation")
ANNOTATION_SCHEMA_V2 = _schema(AnnotationPayloadV2, "annotation", 2)
ANNOTATION_SCHEMA_V3 = _schema(AnnotationPayloadV3, "annotation", 3)
ANNOTATION_SCHEMA_V4 = _schema(AnnotationPayloadV4, "annotation", 4)


def validate_evidence_quote(
    quote: str,
    text: str,
    *,
    char_start: int | None = None,
    char_end: int | None = None,
) -> tuple[int, int]:
    """Validate that ``quote`` is an exact substring of ``text`` and return ``(char_start, char_end)``.

    Reused across forecast extraction and Layer 2 news annotation.
    When ``char_start`` and ``char_end`` are provided, ``text[char_start:char_end]`` must equal ``quote``.
    When omitted, ``quote`` must occur verbatim in ``text`` and the first exact span is returned.
    """
    if not quote:
        raise ValueError("evidence quote must be non-empty")
    if (char_start is None) != (char_end is None):
        raise ValueError("char_start and char_end must be provided together or omitted together")
    if char_start is not None and char_end is not None:
        if char_start < 0 or char_end <= char_start:
            raise ValueError("quote offsets must span at least one character")
        if char_end > len(text) or text[char_start:char_end] != quote:
            raise ValueError("quote does not match exact character offsets in document text")
        return char_start, char_end
    idx = text.find(quote)
    if idx < 0:
        raise ValueError("quote does not match exact substring in document text")
    return idx, idx + len(quote)


def validate_forecast(
    forecast: ForecastPayload,
    text: str,
    published_at: datetime | None,
    backfill: bool,
    *,
    window_days: int = 7,
) -> None:
    """Reject unsupported evidence before any canonical forecast/sighting is inserted."""
    if window_days < 0:
        raise ValueError("window_days must be nonnegative")
    validate_evidence_quote(
        forecast.quote,
        text,
        char_start=forecast.char_start,
        char_end=forecast.char_end,
    )
    if backfill and forecast.horizon_end is not None and not forecast.horizon_explicit:
        raise ValueError("backfill documents must never receive inferred horizons")
    if not forecast.retrospective:
        if published_at is None:
            raise ValueError("published_at is required for prospective forecasts")
        if abs(forecast.made_at - published_at) > timedelta(days=window_days):
            raise ValueError(f"made_at must be within {window_days} days of published_at")


def validate_annotation(
    annotation: AnnotationPayload,
    text: str,
) -> list[tuple[int, int]]:
    """Validate every entity evidence_quote against ``text`` using forecast evidence validation."""
    spans: list[tuple[int, int]] = []
    for entity in annotation.entities:
        span = validate_evidence_quote(
            entity.evidence_quote,
            text,
            char_start=entity.char_start,
            char_end=entity.char_end,
        )
        spans.append(span)
    return spans
