"""Append-only storage, provenance identity, and target resolution for Layer 2 news annotations (Q2a)."""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from functools import partial
from typing import Any

from pydantic import BaseModel, ValidationError
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from mi.annotation.prompts import (
    ANNOTATION_PROMPT_SHA,
    ANNOTATION_PROMPT_V1,
    ANNOTATION_SCHEMA_VERSION,
    ANNOTATION_SCHEMA_VERSION_V2,
    ANNOTATION_SCHEMA_VERSION_V3,
    ANNOTATION_SCHEMA_VERSION_V4,
    to_llm_document,
)
from mi.annotation.validation import (
    _TENOR_TOKEN,
    ValidationOutcome,
    _is_tenor_cohort,
    _tenor_code,
    _tenor_market,
    _yield_markets,
    normalize_for_anchor,
    quote_anchored_surface,
    summary_grounding_error,
    validate_annotation_v2,
)
from mi.core.forecast_key import normalise_text
from mi.core.ids import sha256_text
from mi.core.redistribution import redistributable_body
from mi.db.events import record_event
from mi.db.models import (
    Annotation,
    AnnotationEntity,
    ExtractionRun,
    SeriesBinding,
    Target,
)
from mi.db.models import Document as StoredDocument
from mi.extraction.contracts import (
    AnnotationEntityPayload,
    AnnotationEntityPayloadV4,
    AnnotationPayload,
    count_sentences,
    first_two_sentences,
    validate_annotation,
)
from mi.extraction.store import input_signature
from mi.llm.batching import BatchItem
from mi.llm.prompt import canonical_json, sha256_hex
from mi.llm.types import Document as LLMDocument
from mi.llm.types import LLMResult, Provenance
from mi.registry.matching import resolve_target, resolve_target_name

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class SeatConfig:
    """Immutable seat configuration and deterministic seat_revision for annotation runs."""

    seat: str
    provider: str
    mode: str
    requested_model: str
    effort: str
    cli_version: str
    options: Mapping[str, Any] = field(default_factory=dict)
    revision_tag: str = "r1"
    explicit_seat_revision: str | None = None

    def __post_init__(self) -> None:
        for attr in ("seat", "provider", "mode", "requested_model", "effort", "cli_version"):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"SeatConfig.{attr} must be a non-empty string")

    @property
    def seat_revision(self) -> str:
        """Deterministic immutable seat/config revision identifier."""
        if self.explicit_seat_revision is not None:
            if not self.explicit_seat_revision.strip():
                raise ValueError("explicit_seat_revision must be non-empty when provided")
            return self.explicit_seat_revision.strip()
        canonical = canonical_json(
            {
                "seat": self.seat.strip(),
                "provider": self.provider.strip(),
                "mode": self.mode.strip(),
                "requested_model": self.requested_model.strip(),
                "effort": self.effort.strip(),
                "options": dict(sorted(self.options.items())),
                "revision_tag": self.revision_tag.strip(),
            }
        )
        return f"{self.seat.strip()}:{self.revision_tag.strip()}:{sha256_text(canonical)[:12]}"


@dataclass(frozen=True, slots=True)
class AnnotationIdentity:
    """Complete provenance identity for one annotation attempt or cell."""

    template_sha: str
    input_signature: str
    content_version: int
    seat_revision: str
    effort: str
    requested_model: str
    resolved_model: str
    cli_version: str
    schema_version: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "template_sha": self.template_sha,
            "input_signature": self.input_signature,
            "content_version": self.content_version,
            "seat_revision": self.seat_revision,
            "effort": self.effort,
            "requested_model": self.requested_model,
            "resolved_model": self.resolved_model,
            "cli_version": self.cli_version,
            "schema_version": self.schema_version,
        }


def annotation_input_signature(
    doc: StoredDocument | LLMDocument,
    *,
    template_sha: str = ANNOTATION_PROMPT_SHA,
    schema_version: str = ANNOTATION_SCHEMA_VERSION,
) -> str:
    """Compute input signature reusing ``mi.extraction.store.input_signature`` over sanitized document."""
    llm_doc = to_llm_document(
        doc,
        extra_meta={"template_sha": template_sha, "schema_version": schema_version},
    )
    return input_signature(llm_doc)


def build_annotation_identity(
    doc: StoredDocument | LLMDocument,
    *,
    seat_config: SeatConfig,
    prompt: str = ANNOTATION_PROMPT_V1,
    template_sha: str | None = None,
    schema_version: str = ANNOTATION_SCHEMA_VERSION,
    resolved_model: str | None = None,
    cli_version: str | None = None,
) -> AnnotationIdentity:
    """Compute the deterministic annotation identity for ``(doc, seat_config, template)``."""
    t_sha = template_sha or sha256_hex(prompt.strip())
    if isinstance(doc, StoredDocument):
        content_version = int(doc.content_version or 1)
    else:
        content_version = int(doc.meta.get("content_version", 1))
    input_sig = annotation_input_signature(
        doc,
        template_sha=t_sha,
        schema_version=schema_version,
    )
    resolved = (resolved_model or seat_config.requested_model).strip()
    cli_ver = (cli_version or seat_config.cli_version).strip()
    if not resolved:
        raise ValueError("resolved_model must be non-empty")
    if not cli_ver:
        raise ValueError("cli_version must be non-empty")
    return AnnotationIdentity(
        template_sha=t_sha,
        input_signature=input_sig,
        content_version=content_version,
        seat_revision=seat_config.seat_revision,
        effort=seat_config.effort.strip(),
        requested_model=seat_config.requested_model.strip(),
        resolved_model=resolved,
        cli_version=cli_ver,
        schema_version=schema_version,
    )


def _sanitize_jsonb(value: Any) -> Any:
    """Recursively sanitize arbitrary values into strict PostgreSQL JSONB-compatible structures."""
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return value.replace("\x00", "\\u0000") if "\x00" in value else value
    if isinstance(value, BaseModel):
        return _sanitize_jsonb(value.model_dump(mode="python"))
    if isinstance(value, Mapping):
        return {str(k).replace("\x00", "\\u0000"): _sanitize_jsonb(v) for k, v in value.items()}
    if isinstance(value, Sequence | set | frozenset) and not isinstance(
        value, str | bytes | bytearray
    ):
        return [_sanitize_jsonb(v) for v in value]
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    return repr(value)


def _coerce_as_of_date(
    value: date | datetime | str | StoredDocument | LLMDocument | None,
) -> date | None:
    """Extract the point-in-time reference date for dated target/series bindings."""
    if value is None:
        return None
    if isinstance(value, StoredDocument):
        return _coerce_as_of_date(value.published_at or value.available_at)
    if isinstance(value, LLMDocument):
        return _coerce_as_of_date(value.meta.get("published_at") or value.meta.get("available_at"))
    if isinstance(value, datetime):
        return value.astimezone(UTC).date() if value.tzinfo is not None else value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            return date.fromisoformat(raw)
        return dt.astimezone(UTC).date() if dt.tzinfo is not None else dt.date()
    raise TypeError(f"unsupported as_of value: {value!r}")


def _extract_prov_model_and_cli(
    provenance: Provenance | Mapping[str, Any] | None,
) -> tuple[str | None, str | None]:
    if isinstance(provenance, Provenance):
        # Q9b: API providers report the exact model that answered (e.g. a dated snapshot).
        return (provenance.resolved_model or provenance.model or None), None
    if isinstance(provenance, Mapping):
        model = provenance.get("resolved_model") or provenance.get("model")
        cli = provenance.get("cli_version")
        return (str(model) if model else None), (str(cli) if cli else None)
    return None, None


def _provenance_as_dict(
    provenance: Provenance | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if isinstance(provenance, Provenance):
        return _sanitize_jsonb(provenance.as_dict())
    if isinstance(provenance, Mapping):
        return _sanitize_jsonb(dict(provenance))
    return None


# Target.kind is a registry taxonomy; annotation kinds describe the labelled object.
_COMPATIBLE_TARGET_KINDS = {
    "ticker": frozenset({"stock", "issuer", "equity"}),  # equity is a legacy stock kind
    "rate": frozenset({"rate", "yield"}),
    "fx": frozenset({"fx", "currency"}),
    "macro": frozenset({"macro"}),
    "country": frozenset({"country"}),
    "bloc": frozenset({"bloc"}),
    "sector": frozenset({"sector", "okved2"}),
    "commodity": frozenset({"commodity"}),
    "index": frozenset({"index"}),
}
_CENTRAL_BANK = re.compile(
    r"\b(?:ECB|Fed|FOMC|BoE|BoJ|PBoC|SNB|ЦБ|ФРС|ЕЦБ|Банк[а-яё]* России|"
    r"Federal Reserve|Bank of England|Bank of Japan|Bank of Korea|"
    r"Bank of Russia|Bank of Canada|Swiss National Bank|(?:\w+ )?Central Bank)\b",
    re.IGNORECASE,
)
_FX_PAIR_CODES = re.compile(r"([a-z]{3}) *(?:(?:[/\-–—]|vs\.?|versus|against|to) *)?([a-z]{3})")
ResolutionCache = dict[tuple[str | None, str, date | None], tuple[Target | None, tuple[str, ...]]]


TargetLookup = Callable[[str, str | None, date | None], tuple[Target | None, tuple[str, ...]]]
TargetNameLookup = Callable[[Set[str] | None, set[str]], Target | None]


def _lookup_target_matches(
    direct: Target | None,
    matches: Sequence[tuple[Target, str]],
    match_name: TargetNameLookup,
    kind: str | None,
) -> tuple[Target | None, tuple[str, ...]]:
    allowed = _COMPATIBLE_TARGET_KINDS.get(kind, frozenset()) if kind is not None else None
    if direct is not None:
        return (direct, ()) if allowed is None or direct.kind in allowed else (None, (direct.id,))

    rejected = {
        target.id for target, _ in matches if allowed is not None and target.kind not in allowed
    }
    bindings = {
        target.id: target for target, _ in matches if allowed is None or target.kind in allowed
    }
    # MOEX names and ticker spellings share the registry matcher's dated collision rules.
    if len(bindings) == 1 and not any(vendor == "moex" for _, vendor in matches):
        return next(iter(bindings.values())), ()
    if len(bindings) > 1:
        return None, tuple(sorted(rejected))
    target = match_name(allowed, rejected)
    return (target, ()) if target is not None else (None, tuple(sorted(rejected)))


def _lookup_target(
    session: Session, candidate: str, kind: str | None, as_of: date | None
) -> tuple[Target | None, tuple[str, ...]]:
    def match_name(allowed: Set[str] | None, rejected: set[str]) -> Target | None:
        return resolve_target_name(
            session, candidate, as_of=as_of, target_kinds=allowed, rejected=rejected
        )

    direct = resolve_target(session, candidate)
    if direct is not None:
        return _lookup_target_matches(direct, (), match_name, kind)

    norm = normalise_text(candidate)
    norm_symbol_expr = func.lower(
        func.regexp_replace(func.btrim(SeriesBinding.symbol), r"\s+", " ", "g")
    )
    binding_stmt = (
        select(Target, SeriesBinding.symbol, SeriesBinding.vendor)
        .join(Target, SeriesBinding.target_id == Target.id)
        .where(norm_symbol_expr == norm)
    )
    if as_of is not None:
        binding_stmt = binding_stmt.where(
            or_(SeriesBinding.valid_from.is_(None), SeriesBinding.valid_from <= as_of),
            or_(SeriesBinding.valid_to.is_(None), SeriesBinding.valid_to >= as_of),
        )
    else:
        binding_stmt = binding_stmt.where(SeriesBinding.valid_to.is_(None))

    matches = [
        (target, vendor)
        for target, symbol, vendor in session.execute(binding_stmt)
        if normalise_text(symbol) == norm and not (target.meta or {}).get("superseded_by")
    ]
    return _lookup_target_matches(None, matches, match_name, kind)


def _resolve_target_by_kind(
    lookup: TargetLookup,
    raw: str,
    *,
    kind: str | None,
    as_of: date | None,
    cache: ResolutionCache,
) -> tuple[Target | None, tuple[str, ...]]:
    candidate = raw.strip()
    key = (kind, candidate, as_of)
    if key not in cache:
        cache[key] = lookup(candidate, kind, as_of)
    return cache[key]


def _resolve_target_candidate(
    session: Session,
    raw: str,
    *,
    as_of: date | None = None,
    _cache: ResolutionCache | None = None,
) -> str | None:
    """Untyped registry lookup used when the caller has no annotation entity kind."""
    if not raw.strip():
        return None
    target, _ = _resolve_target_by_kind(
        partial(_lookup_target, session),
        raw,
        kind=None,
        as_of=as_of,
        cache=_cache if _cache is not None else {},
    )
    return target.id if target is not None else None


def _surface_names_fx_pair(
    lookup: TargetLookup,
    surface: str,
    target: Target,
    *,
    as_of: date | None,
    cache: ResolutionCache,
) -> bool:
    name = normalise_text(surface)
    pair = target.id.removeprefix("FX.")
    if len(pair) != 6:
        return False
    if re.search(rf"(?<![a-z]){pair.lower()}(?![a-z])", name):
        return True
    for code in (pair[:3], pair[3:]):
        currency, _ = _resolve_target_by_kind(lookup, code, kind="fx", as_of=as_of, cache=cache)
        names = [code]
        if currency is not None and currency.kind == "currency":
            names.extend([currency.name, *((currency.meta or {}).get("aliases") or [])])
        patterns = [rf"(?<!\w){re.escape(normalise_text(alias))}(?!\w)" for alias in names]
        if code == "RUB":
            patterns.append(r"(?<!\w)рубл\w*")
        if not any(re.search(pattern, name) for pattern in patterns):
            return False
    return True


def resolve_annotation_entity_target(
    session: Session,
    entity: AnnotationEntityPayload,
    as_of: date | datetime | str | StoredDocument | LLMDocument | None = None,
    *,
    doc: StoredDocument | LLMDocument | None = None,
    notes: list[dict[str, Any]] | None = None,
    retry_incompatible: bool = False,
    _cache: ResolutionCache | None = None,
    _pre_q11l_repair: bool = False,
) -> tuple[str | None, str | None]:
    """Resolve a kind-compatible target, retaining the model's surface and any rejection."""
    return _resolve_entity_with_lookup(
        partial(_lookup_target, session),
        entity,
        as_of=_coerce_as_of_date(as_of if as_of is not None else doc),
        notes=notes,
        retry_incompatible=retry_incompatible,
        context=(getattr(doc, "clean_text", None) or getattr(doc, "text", "")) if doc else "",
        cache=_cache if _cache is not None else {},
        pre_q11l_repair=_pre_q11l_repair,
    )


_YIELD_TERM = re.compile(
    r"\b(?:yields?|ytm|yield to maturity|rates?|доходност\w*|ставк\w*)\b", re.I
)
_YIELD_INSTRUMENT = (
    r"(?:usts?|ofz|офз|gilts?|bunds?|btps?|oats?|jgbs?|treasur(?:y|ies)|"
    r"bonds?|notes?|bills?|гособлигац\w*|облигац\w*)"
)
_YIELD_MODIFIERS = (
    rf"(?:\s+|\bu\.[sk]\.|\b(?:{_YIELD_INSTRUMENT}|sovereign|government|benchmark|indicative|"
    r"us|uk|united states|united kingdom|american|british|canada|canadian|mexico|mexican|"
    r"brazil|brazilian|argentina|argentine|chile|chilean|germany|german|france|french|"
    r"italy|italian|japan|japanese|euro(?:zone)?|area|sterling|switzerland|swiss|sweden|swedish|russia|russian|"
    r"государственн\w*|индикативн\w*|с дюрацией|с погашением в)\b)*"
)
_BEFORE_YIELD = re.compile(_YIELD_MODIFIERS)
_AFTER_YIELD = re.compile(rf"[\s:]*(?:(?:on|of|по)\s+(?:the\s+)?)?{_YIELD_MODIFIERS}")
_TENOR_LIST_JOIN = re.compile(
    rf"{_YIELD_MODIFIERS}(?:,\s*(?:(?:and|и)\b)?|/|\b(?:and|or|и|или)\b){_YIELD_MODIFIERS}"
)
_TENOR_TIME_PREFIX = re.compile(r"\b(?:last|next|past|for|за|в течение|последни\w*|ближайш\w*)\s+$")
_INSTRUMENT_BEFORE_TENOR = re.compile(rf"\b{_YIELD_INSTRUMENT}\b\s*$")
_INSTRUMENT_AFTER_TENOR = re.compile(rf"\s*\b{_YIELD_INSTRUMENT}\b")
_NON_YIELD_MEASURE = re.compile(
    r"\b(?:allocation|price|return|spread|issuance|supply|positioning)\b", re.I
)


def _yield_tenor_phrases(
    text: str, *, measure: bool = False, markets: set[str] | None = None
) -> list[set[str]]:
    """Collect maturities that share a yield noun or name a sovereign instrument."""
    text = normalize_for_anchor(text.casefold().replace("ё", "е"))[0]
    heads = list(_YIELD_TERM.finditer(text))
    groups: list[list[re.Match[str]]] = []
    for match in _TENOR_TOKEN.finditer(text):
        if _is_tenor_cohort(text, match) or _TENOR_TIME_PREFIX.search(text[: match.start()]):
            continue
        if groups and _TENOR_LIST_JOIN.fullmatch(text[groups[-1][-1].end() : match.start()]):
            groups[-1].append(match)
        else:
            groups.append([match])

    phrases = []
    quote_markets = _yield_markets(text) if markets else set()
    for group in groups:
        start, end = group[0].start(), group[-1].end()
        has_yield_head = any(
            (end <= head.start() and _BEFORE_YIELD.fullmatch(text[end : head.start()]))
            or (head.end() <= start and _AFTER_YIELD.fullmatch(text[head.end() : start]))
            for head in heads
        )
        # A nominal maturity can accompany a yield measure in the other field.
        nominal = not heads and (
            (
                measure
                and _BEFORE_YIELD.fullmatch(text[:start])
                and _BEFORE_YIELD.fullmatch(text[end:])
            )
            or _INSTRUMENT_BEFORE_TENOR.search(text[:start])
            or _INSTRUMENT_AFTER_TENOR.match(text[end:])
        )
        if not (has_yield_head or nominal):
            continue
        instruments = [_tenor_market(text, match) if markets else None for match in group]
        shared_markets = {instrument for instrument in instruments if instrument} or quote_markets
        tenors = {
            _tenor_code(match)
            for match, instrument in zip(group, instruments, strict=True)
            if not markets or (instrument in markets if instrument else shared_markets <= markets)
        }
        if tenors:
            phrases.append(tenors)
    return phrases


def _supports_government_yield(
    tenor: str, measure: str, quote: str, *, surface: str = "", market: str = ""
) -> bool:
    if _NON_YIELD_MEASURE.search(f"{surface} {measure}") or not _YIELD_TERM.search(
        f"{surface} {measure} {quote}"
    ):
        return False
    # A qualified measure can leave the tenor to the instrument name in the surface.
    requested_phrases = _yield_tenor_phrases(measure, measure=True) or _yield_tenor_phrases(
        surface, measure=True
    )
    if requested_phrases and not any(tenor in group for group in requested_phrases):
        return False
    quote_phrases = _yield_tenor_phrases(
        quote, markets={market} if market else _yield_markets(surface)
    )
    return any(tenor in group for group in quote_phrases)


def _pre_q11l_gilt_conflict(surface: str, measure: str, quote: str) -> bool:
    """The prior gilt guard affects historical deduplication and the repair row cap."""
    if not re.search(r"\bgilts?\b", f"{surface} {quote}", re.I):
        return False
    tenor_text = f"{surface} {measure} {quote}"
    tenors = re.findall(
        r"\b(\d+|one|two|three|five|seven|ten|fifteen|twenty|thirty|fifty)[ -]?(?:y(?:ear)?s?|yr)\b",
        tenor_text,
        re.I,
    )
    other_tenor = re.search(
        r"\b(?:front|short|long)[ -]?(?:end|dated|term|maturity)\b|\bultra[ -]?long\b|\b\d+[ -]?m(?:onth)?s?\b",
        tenor_text,
        re.I,
    )
    return bool(
        any(tenor.casefold() not in {"10", "ten"} for tenor in tenors)
        or other_tenor
        or not re.search(r"\byields?\b|доходност", measure or f"{surface} {quote}", re.I)
        or _NON_YIELD_MEASURE.search(measure)
    )


_COMMODITY_LABEL = r"[A-ZА-ЯЁ][A-ZА-ЯЁ0-9()/–— -]*?"
_COMMODITY_REGION_BREAK = re.compile(rf"(?=[•▪])|(?=^[ \t]*{_COMMODITY_LABEL}[ \t]*(?::|$))", re.M)
_COMMODITY_CHART_LABEL = re.compile(
    rf"(?P<bullet>[•▪][ \t]*)?(?P<label>{_COMMODITY_LABEL})[ \t]*(?:(?P<colon>:)|(?=\n|$))"
)


def _commodity_quote_scope(surface: str | None, quote: str) -> str:
    """Group chart headings with their child bullets and keep separate labels apart."""
    regions: list[tuple[str, list[str]]] = []
    children: list[str] | None = None
    for part in _COMMODITY_REGION_BREAK.split(quote.replace("\r\n", "\n")):
        part = part.strip()
        if not part:
            continue
        heading = _COMMODITY_CHART_LABEL.match(part)
        if heading and (not heading["bullet"] or heading["colon"]):
            parts = [part]
            regions.append((heading["label"], parts))
            inline_value = part[heading.end() :].partition("\n")[0].strip()
            children = parts if not (heading["bullet"] or inline_value) else None
        elif children is not None and part.startswith(("•", "▪")):
            children.append(part)
        else:
            regions.append(("", [part]))
            children = None

    if len(regions) == 1:
        return quote
    if not surface:
        return ""
    # An explicit chart label takes precedence over incidental mentions of the target.
    labelled = []
    mentioned = []
    for label, parts in regions:
        region = "\n".join(parts)
        if (name := quote_anchored_surface(surface, label)) and label.startswith(name):
            labelled.append(region)
        elif quote_anchored_surface(surface, region):
            mentioned.append(region)
    return "\n".join(labelled or mentioned)


def _resolve_entity_with_lookup(
    lookup: TargetLookup,
    entity: AnnotationEntityPayload,
    *,
    as_of: date | None,
    cache: ResolutionCache,
    notes: list[dict[str, Any]] | None = None,
    retry_incompatible: bool = False,
    context: str = "",
    pre_q11l_repair: bool = False,
) -> tuple[str | None, str | None]:
    kind = str(entity.kind)
    surface = entity.unresolved_text
    sector_code = getattr(entity, "sector_code", None)
    measure = getattr(entity, "measure", None) or ""
    quote = getattr(entity, "evidence_quote", None) or ""
    cpi = normalise_text(f"{measure} {surface or ''}")
    geography = normalise_text(
        f"{surface or ''} {quote} {context} {getattr(entity, 'label_en', None) or ''}"
    )
    if (
        kind == "macro"
        and not entity.canonical_id
        and re.search(r"cpi|consumer price|потребительск", cpi)
        and re.search(r"\bmom\b|monthly|месяч", cpi)
        and re.search(r"\brussia(?:n)?\b|росси|росстат", geography)
    ):
        target, _ = _resolve_target_by_kind(
            lookup, "RU.CPI.MOM", kind=kind, as_of=as_of, cache=cache
        )
        if target is not None:
            return target.id, surface
    for candidate in dict.fromkeys((entity.canonical_id, sector_code, surface)):
        if not candidate:
            continue
        target, rejected = _resolve_target_by_kind(
            lookup, candidate, kind=kind, as_of=as_of, cache=cache
        )
        if target is None and not rejected and kind == "fx" and candidate == surface:
            stripped = re.sub(
                r"^(?:ослаблени\w*|укреплени\w*|снижени\w*|падени\w*|рост\w*|курс\w*)\s+",
                "",
                candidate,
                flags=re.IGNORECASE,
            )
            if stripped != candidate:
                target, rejected = _resolve_target_by_kind(
                    lookup, stripped, kind=kind, as_of=as_of, cache=cache
                )
        if (
            pre_q11l_repair
            and target is not None
            and target.id == "GB.GOVT_YIELD.10Y"
            and _pre_q11l_gilt_conflict(surface or "", measure, quote)
        ):
            rejected = (target.id,)
        if not pre_q11l_repair and target is not None and ".GOVT_YIELD." in target.id:
            market, _, tenor = target.id.partition(".GOVT_YIELD.")
            yield_text, _ = normalize_for_anchor(f"{surface or ''} {measure} {quote}")
            cohort = any(
                _is_tenor_cohort(yield_text, match)
                and _tenor_code(match) == tenor
                and _tenor_market(yield_text, match) in {None, market}
                for match in _TENOR_TOKEN.finditer(yield_text)
            )
            if cohort or not _supports_government_yield(
                tenor, measure, quote, surface=surface or "", market=market
            ):
                if notes is not None:
                    notes.append(
                        {
                            "reason": "cohort_not_exact_tenor"
                            if cohort
                            else "unsupported_benchmark",
                            "target_id": target.id,
                        }
                    )
                return None, surface or entity.canonical_id
        if not pre_q11l_repair and target is not None and target.id.startswith("CMDTY."):
            benchmarks = [target.id.split(".", 1)[1]]
            if name := getattr(target, "name", None):
                benchmarks.append(name)
            aliases = {
                "GOLD": r"золот\w*",
                "COPPER": r"мед(?:ь|и|ью|н\w*)",
                "SILVER": r"серебр\w*",
                "BRENT": r"брент\w*",
                "NATGAS": r"газ(?:а|у|ом|е)?",
            }
            pattern = "|".join(
                [
                    *(re.escape(name) for name in benchmarks),
                    aliases.get(target.id.split(".", 1)[1], r"(?!)"),
                ]
            )
            evidence = " ".join((surface or "", measure, _commodity_quote_scope(surface, quote)))
            if not re.search(rf"(?<!\w)(?:{pattern})(?!\w)", evidence, re.I):
                if notes is not None:
                    notes.append({"reason": "unsupported_benchmark", "target_id": target.id})
                return None, surface or entity.canonical_id
        if (
            not pre_q11l_repair
            and target is not None
            and target.id.endswith(".POLICY_RATE")
            and re.search(
                r"detrimental effects on|impact on|effect on|market pricing|priced in|market.implied|ois implies",
                f"{measure} {quote}",
                re.I,
            )
        ):
            if notes is not None:
                notes.append({"reason": "unsupported_benchmark", "target_id": target.id})
            return None, surface or entity.canonical_id
        debt_instrument = (
            r"\b(?:eurobond\w*|bond\w*|coupon\w*|debt[ -]+(?:issuance|issue|placement))\b|"
            r"облигац\w*|(?:\bBO|\bБО)-\w+"
        )
        debt_quote = (
            (
                normalise_text(measure) == "allocation"
                and re.search(r"\bbonds?\b|облигац\w*", quote, re.I)
            )
            if pre_q11l_repair
            else (
                re.search(r"\b(?:allocation|issuance|placement)\b|выпуск|размещен", measure, re.I)
                and re.search(debt_instrument, quote, re.I)
            )
        )
        if (
            target is not None
            and (
                target.id.startswith("EQ.")
                or (not pre_q11l_repair and target.id.endswith(".ISSUER"))
            )
            and (
                re.search(debt_instrument, f"{kind} {measure} {surface or ''}", re.I) or debt_quote
            )
        ):
            rejected = (target.id,)
        if target is not None and kind in {"bloc", "fx"}:
            incompatible = (
                _CENTRAL_BANK.search(candidate)
                or (surface and _CENTRAL_BANK.search(surface))
                or (target.id == "EU" and normalise_text(surface or candidate) == "europe")
                or (
                    target.kind == "fx"
                    and not _surface_names_fx_pair(
                        lookup,
                        f"{surface or ''} {getattr(entity, 'evidence_quote', '') or ''}",
                        target,
                        as_of=as_of,
                        cache=cache,
                    )
                )
            )
            if incompatible:
                rejected = (target.id,)
        if rejected:
            if notes is not None:
                notes.extend(
                    {"reason": "incompatible_target", "target_id": target_id}
                    for target_id in rejected
                )
            # An explicit pair fixes the sign convention even if retrying other candidates.
            if candidate == entity.canonical_id and str(candidate).startswith("FX."):
                break
            if retry_incompatible:
                continue
            break
        if target is not None:
            return target.id, surface
    return None, surface or entity.canonical_id


def _doc_uuid_and_text(doc: StoredDocument | LLMDocument) -> tuple[uuid.UUID, str, str | None]:
    if isinstance(doc, StoredDocument):
        body = doc.clean_text or ""
        sha = doc.text_sha256 or (sha256_text(body) if body else None)
        return doc.id, body, sha
    body = doc.text or ""
    sha = sha256_text(body) if body else None
    return uuid.UUID(str(doc.id)), body, sha


def _doc_title(doc: StoredDocument | LLMDocument) -> str | None:
    if isinstance(doc, StoredDocument):
        return doc.title
    title = doc.meta.get("title")
    return str(title) if title else None


def validate_for_schema(
    raw: Any,
    doc: StoredDocument | LLMDocument,
    schema_version: str,
    *,
    session: Session | None = None,
    _resolution_cache: ResolutionCache | None = None,
    allocation_entities: Sequence[Any] = (),
    _pre_q11l_repair: bool = False,
) -> tuple[AnnotationPayload | None, ValidationOutcome | None, str | None]:
    """``(payload, outcome, error)`` for a raw model output under ``schema_version``.

    Schema v1 keeps its all-or-nothing contract (one bad quote discards the annotation). Schema
    v2–v4 validate per entity. When a registry session is supplied, v4 deduplicates by
    the resolved target as of the document date.
    """
    _, body, _ = _doc_uuid_and_text(doc)
    if schema_version in {
        ANNOTATION_SCHEMA_VERSION_V2,
        ANNOTATION_SCHEMA_VERSION_V3,
        ANNOTATION_SCHEMA_VERSION_V4,
    }:
        resolve_signal_target = None
        is_resolved_security = None
        resolution_notes: list[dict[str, Any]] = []
        if schema_version == ANNOTATION_SCHEMA_VERSION_V4 and session is not None:
            as_of = _coerce_as_of_date(doc)
            cache = _resolution_cache if _resolution_cache is not None else {}

            def is_resolved_security(target_id: str) -> bool:
                target = session.get(Target, target_id)
                return target is not None and target.kind in {"stock", "equity"}

            def resolve_signal_target(index: int, entity: AnnotationEntityPayloadV4) -> str | None:
                rejected: list[dict[str, Any]] = []
                target_id, _ = resolve_annotation_entity_target(
                    session,
                    entity,
                    as_of=as_of,
                    doc=doc,
                    notes=rejected,
                    _cache=cache,
                    _pre_q11l_repair=_pre_q11l_repair,
                )
                resolution_notes.extend({"index": index, **note} for note in rejected)
                return target_id

        outcome = validate_annotation_v2(
            raw,
            body,
            title=_doc_title(doc),
            schema_version=schema_version,
            resolve_signal_target=resolve_signal_target,
            is_resolved_security=is_resolved_security,
            allocation_entities=allocation_entities,
            _pre_q11l_repair=_pre_q11l_repair,
        )
        outcome.notes.extend(resolution_notes)
        return (outcome.payload if outcome.ok else None), outcome, outcome.error
    try:
        validated = (
            raw if isinstance(raw, AnnotationPayload) else AnnotationPayload.model_validate(raw)
        )
        validate_annotation(validated, body)
    except (ValidationError, ValueError, TypeError) as exc:
        return None, None, str(exc)
    return validated, None, None


def _with_reasked_quotes(
    raw: Any, reask: Mapping[str, Any] | None, *, mask_truncated: bool = False
) -> Any:
    """``raw`` with the quotes a re-ask returned (``reask["quotes"]``: entity index -> quote)
    in place of the failing ones, offsets removed. The stored raw output stays ``raw``.

    Quote discovery masks truncated summaries because storage can drop an ungrounded
    truncation; storage itself must validate the actual summary and record that decision.
    """
    summary = (reask or {}).get("summary_repair")
    if isinstance(raw, Mapping) and isinstance(summary, Mapping):
        summary_text = (
            "Summary unavailable."
            if mask_truncated and summary.get("truncated")
            else summary["summary_en"]
        )
        raw = {**raw, "summary_en": summary_text}
    quotes = (reask or {}).get("quotes") or {}
    surfaces = (reask or {}).get("surfaces") or {}
    resolve_surfaces = set((reask or {}).get("resolve_surfaces") or ())
    if (
        not (quotes or surfaces)
        or not isinstance(raw, Mapping)
        or not isinstance(raw.get("entities"), list)
    ):
        return raw
    entities = []
    for index, entity in enumerate(raw["entities"]):
        quote = quotes.get(str(index))
        if quote and isinstance(entity, Mapping):
            entity = {k: v for k, v in entity.items() if k not in ("char_start", "char_end")} | {
                "evidence_quote": quote
            }
        surface = surfaces.get(str(index))
        if surface and isinstance(entity, Mapping):
            entity = {**entity, "unresolved_text": surface}
            if index in resolve_surfaces:
                entity.update(canonical_id=None, sector_code=None)
        entities.append(entity)
    return {**raw, "entities": entities}


def _merge_reask(record: dict[str, Any], reask: Mapping[str, Any] | None) -> dict[str, Any]:
    if reask:
        final = dict(reask)
        kept = set(record.get("kept_indexes") or ())
        if final.get("status") == "ok" and not {"quotes", "surfaces"} & final.keys():
            final["fixed"] = sorted(kept & set(final.get("fixed") or ()))
        elif final.get("status") == "ok":
            fixed_quotes = [i for i in sorted(kept) if str(i) in (final.get("quotes") or {})]
            fixed_surfaces = [i for i in sorted(kept) if str(i) in (final.get("surfaces") or {})]
            final.update(
                fixed=sorted(set(fixed_quotes) | set(fixed_surfaces)),
                fixed_quotes=fixed_quotes,
                fixed_surfaces=fixed_surfaces,
            )
        record = {**record, "reask": _sanitize_jsonb(final)}
    return record


def _record_annotation_run(
    session: Session,
    *,
    identity: AnnotationIdentity,
    seat_config: SeatConfig,
    document_id: uuid.UUID | None,
    document_ids: Sequence[uuid.UUID],
    raw_json: Any,
    provenance: Provenance | Mapping[str, Any] | None = None,
    extra_provenance: Mapping[str, Any] | None = None,
) -> ExtractionRun:
    prov_dict: dict[str, Any] = {}
    if isinstance(provenance, Provenance):
        prov_dict.update(provenance.as_dict())
    elif isinstance(provenance, Mapping):
        prov_dict.update(provenance)

    prov_prompt_sha = prov_dict.get("prompt_sha")
    run_prompt_sha = (
        str(prov_prompt_sha)
        if isinstance(prov_prompt_sha, str) and _SHA256_HEX_RE.match(prov_prompt_sha)
        else identity.template_sha
    )

    identity_dict = identity.as_dict()
    if document_id is None and len(document_ids) > 1:
        identity_dict.pop("input_signature", None)
        identity_dict.pop("content_version", None)
    prov_dict.update(identity_dict)
    prov_dict["prompt_sha"] = run_prompt_sha
    prov_dict["seat"] = seat_config.seat
    prov_dict["options"] = dict(seat_config.options)
    if extra_provenance:
        prov_dict.update(extra_provenance)

    run = ExtractionRun(
        task="annotation",
        provider=seat_config.provider,
        mode=seat_config.mode,
        model=identity.resolved_model,
        prompt_sha=run_prompt_sha,
        schema_version=identity.schema_version,
        document_id=document_id,
        document_ids=list(document_ids),
        raw_json=_sanitize_jsonb(raw_json),
        provenance=_sanitize_jsonb(prov_dict),
    )
    session.add(run)
    session.flush()
    return run


def get_successful_annotation(
    session: Session,
    *,
    doc: StoredDocument | LLMDocument,
    seat_config: SeatConfig,
    prompt: str = ANNOTATION_PROMPT_V1,
    template_sha: str | None = None,
    schema_version: str = ANNOTATION_SCHEMA_VERSION,
) -> Annotation | None:
    """Return the unique successful annotation (`ok=True`) for a document revision and seat cell."""
    doc_id, _, _ = _doc_uuid_and_text(doc)
    identity = build_annotation_identity(
        doc,
        seat_config=seat_config,
        prompt=prompt,
        template_sha=template_sha,
        schema_version=schema_version,
    )
    return session.scalar(
        select(Annotation).where(
            Annotation.document_id == doc_id,
            Annotation.content_version == identity.content_version,
            Annotation.seat_revision == identity.seat_revision,
            Annotation.template_sha == identity.template_sha,
            Annotation.schema_version == identity.schema_version,
            Annotation.ok.is_(True),
        )
    )


def has_successful_annotation(
    session: Session,
    *,
    doc: StoredDocument | LLMDocument,
    seat_config: SeatConfig,
    identities: Sequence[tuple[str, str]],
) -> bool:
    """Whether the document revision has a successful cell of ``seat_config`` under any of the
    ``(template_sha, schema_version)`` identities (Q11a: v1 cells stay done under prompt v2)."""
    doc_id, _, _ = _doc_uuid_and_text(doc)
    content_version = (
        int(doc.content_version or 1)
        if isinstance(doc, StoredDocument)
        else int(doc.meta.get("content_version", 1))
    )
    pairs = [
        (Annotation.template_sha == sha) & (Annotation.schema_version == version)
        for sha, version in identities
    ]
    if not pairs:
        return False
    found = session.scalar(
        select(Annotation.id)
        .where(
            Annotation.document_id == doc_id,
            Annotation.content_version == content_version,
            Annotation.seat_revision == seat_config.seat_revision,
            Annotation.ok.is_(True),
            or_(*pairs),
        )
        .limit(1)
    )
    return found is not None


def list_failed_annotations(
    session: Session,
    *,
    document_id: uuid.UUID,
    seat_revision: str | None = None,
) -> list[Annotation]:
    """List failed/discarded annotation attempts (`ok=False`) stored separately from successful cells."""
    stmt = select(Annotation).where(
        Annotation.document_id == document_id,
        Annotation.ok.is_(False),
    )
    if seat_revision is not None:
        stmt = stmt.where(Annotation.seat_revision == seat_revision)
    stmt = stmt.order_by(Annotation.created_at, Annotation.id)
    return list(session.scalars(stmt).all())


def list_annotation_entities(
    session: Session,
    *,
    annotation_id: uuid.UUID,
) -> list[AnnotationEntity]:
    """Return ordered `AnnotationEntity` rows for ``annotation_id``."""
    return list(
        session.scalars(
            select(AnnotationEntity)
            .where(AnnotationEntity.annotation_id == annotation_id)
            .order_by(AnnotationEntity.ordinal)
        ).all()
    )


def store_annotation(
    session: Session,
    *,
    doc: StoredDocument | LLMDocument,
    seat_config: SeatConfig,
    payload: AnnotationPayload | Mapping[str, Any],
    provenance: Provenance | Mapping[str, Any] | None = None,
    resolved_model: str | None = None,
    cli_version: str | None = None,
    raw_output: Any = None,
    prompt: str = ANNOTATION_PROMPT_V1,
    template_sha: str | None = None,
    schema_version: str = ANNOTATION_SCHEMA_VERSION,
    extraction_run: ExtractionRun | None = None,
    deduplicate: bool = False,
    _resolution_cache: ResolutionCache | None = None,
    validation: ValidationOutcome | None = None,
    extra_data: Mapping[str, Any] | None = None,
    reask: Mapping[str, Any] | None = None,
) -> Annotation:
    """Validate and persist a successful Layer 2 news annotation and its affected entities.

    Schema v2 (Q11a) validates per entity: ``validation`` is the outcome of
    :func:`mi.annotation.validation.validate_annotation_v2` (computed here when omitted; a
    whole-annotation discard raises ``ValueError``). Its record, the per-document raw output and
    ``extra_data`` (the runner's selection flags) are stored in ``Annotation.data``.
    """
    doc_id, body, text_sha = _doc_uuid_and_text(doc)
    cache = _resolution_cache if _resolution_cache is not None else {}
    if schema_version in {
        ANNOTATION_SCHEMA_VERSION_V2,
        ANNOTATION_SCHEMA_VERSION_V3,
        ANNOTATION_SCHEMA_VERSION_V4,
    }:
        if validation is None:
            raw_payload = (
                payload.model_dump(mode="json", exclude_none=True)
                if isinstance(payload, BaseModel)
                else payload
            )
            _, validation, _ = validate_for_schema(
                raw_payload, doc, schema_version, session=session, _resolution_cache=cache
            )
            if raw_output is None:
                raw_output = raw_payload
        assert validation is not None
        if not validation.ok or validation.payload is None:
            raise ValueError(validation.error or "annotation failed validation")
        validated: AnnotationPayload = validation.payload
        spans = list(validation.spans)
    else:
        validated = (
            payload
            if isinstance(payload, AnnotationPayload)
            else AnnotationPayload.model_validate(payload)
        )
        spans = validate_annotation(validated, body)

    prov_model, prov_cli = _extract_prov_model_and_cli(provenance)

    identity = build_annotation_identity(
        doc,
        seat_config=seat_config,
        prompt=prompt,
        template_sha=template_sha,
        schema_version=schema_version,
        resolved_model=resolved_model or prov_model,
        cli_version=cli_version or prov_cli,
    )

    if deduplicate:
        existing = session.scalar(
            select(Annotation).where(
                Annotation.document_id == doc_id,
                Annotation.content_version == identity.content_version,
                Annotation.seat_revision == identity.seat_revision,
                Annotation.template_sha == identity.template_sha,
                Annotation.schema_version == identity.schema_version,
                Annotation.ok.is_(True),
            )
        )
        if existing is not None:
            return existing

    raw_json_payload = (
        raw_output
        if raw_output is not None
        else (
            payload
            if not isinstance(payload, AnnotationPayload)
            else validated.model_dump(mode="json")
        )
    )

    if extraction_run is None:
        extraction_run = _record_annotation_run(
            session,
            identity=identity,
            seat_config=seat_config,
            document_id=doc_id,
            document_ids=[doc_id],
            raw_json=raw_json_payload,
            provenance=provenance,
        )
    elif extraction_run.task != "annotation":
        raise ValueError(
            f"annotations require extraction_runs(task='annotation'), got {extraction_run.task!r}"
        )

    as_of_date = _coerce_as_of_date(doc)
    normalized_entities: list[dict[str, Any]] = []
    entity_rows: list[AnnotationEntity] = []
    resolution_notes: list[dict[str, Any]] = []
    for ordinal, (entity, (char_start, char_end)) in enumerate(
        zip(validated.entities, spans, strict=True)
    ):
        index = validation.kept_indexes[ordinal] if validation is not None else ordinal
        rejected: list[dict[str, Any]] = []
        target_id, unresolved_text = resolve_annotation_entity_target(
            session,
            entity,
            as_of=as_of_date,
            doc=doc,
            notes=None if schema_version == ANNOTATION_SCHEMA_VERSION_V4 else rejected,
            _cache=cache,
        )
        resolution_notes.extend({"index": index, **note} for note in rejected)
        if validation is not None:
            unresolved_text = entity.unresolved_text
        entity_dump = entity.model_dump(mode="json")
        if entity_dump.get("view_call") is None:
            signal = entity_dump.get("signal_type")
            if signal in {"forecast", "guidance"}:
                entity_dump["view_call"] = "forecast"
            elif signal == "positioning":
                entity_dump["view_call"] = "positioning"
        entity_dump["char_start"] = char_start
        entity_dump["char_end"] = char_end
        entity_dump["resolved_target_id"] = target_id
        entity_dump["target_masked"] = target_id is None
        entity_dump["resolved_unresolved_text"] = unresolved_text
        normalized_entities.append(entity_dump)

        entity_rows.append(
            AnnotationEntity(
                ordinal=len(entity_rows),
                kind=entity.kind.value,
                canonical_id=entity.canonical_id,
                target_id=target_id,
                unresolved_text=unresolved_text,
                direction=entity.direction,
                magnitude=float(entity.magnitude),
                sentiment=float(entity.sentiment),
                expected_horizon=entity.expected_horizon.value,
                confidence=float(entity.confidence),
                evidence_quote=entity.evidence_quote,
                char_start=char_start,
                char_end=char_end,
                text_sha256=text_sha,
                document_id=doc_id,
                extraction_run_id=extraction_run.id,
            )
        )

    ann_data: dict[str, Any] = {
        "identity": identity.as_dict(),
        # Resolution is the registry snapshot as of the document date. Current target IDs
        # live in annotation_entities and may be corrected by the audited re-resolution path.
        "annotation": {
            **validated.model_dump(mode="json"),
            "entities": normalized_entities,
        },
    }
    if validation is not None:
        ann_data["validation"] = _merge_reask(validation.record(), reask)
        ann_data["raw_output"] = _sanitize_jsonb(raw_json_payload)
    if resolution_notes:
        initial_record = {
            "validator": ANNOTATION_SCHEMA_VERSION,
            "status": "ok",
            "entities_in": len(entity_rows),
            "entities_kept": len(entity_rows),
        }
        ann_data.setdefault("validation", initial_record).setdefault("notes", []).extend(
            resolution_notes
        )
    if extra_data:
        ann_data.update(_sanitize_jsonb(dict(extra_data)))
    prov_dict = _provenance_as_dict(provenance)
    if prov_dict is not None:
        ann_data["provenance"] = prov_dict

    annotation = Annotation(
        extraction_run_id=extraction_run.id,
        document_id=doc_id,
        content_version=identity.content_version,
        input_signature=identity.input_signature,
        seat_revision=identity.seat_revision,
        template_sha=identity.template_sha,
        schema_version=identity.schema_version,
        effort=identity.effort,
        requested_model=identity.requested_model,
        resolved_model=identity.resolved_model,
        cli_version=identity.cli_version,
        ok=True,
        status="ok",
        event_type=validated.event_type.value,
        is_new_information=validated.is_new_information,
        surprise=float(validated.surprise),
        summary_en=validated.summary_en,
        error=None,
        data=ann_data,
    )
    session.add(annotation)
    session.flush()

    for row in entity_rows:
        row.annotation_id = annotation.id
        session.add(row)
    session.flush()

    record_event(
        session,
        "annotation.stored",
        entity_type="document",
        entity_id=doc_id,
        actor=f"{seat_config.provider}:{identity.resolved_model}",
        payload={
            "annotation_id": str(annotation.id),
            "extraction_run_id": str(extraction_run.id),
            "seat_revision": identity.seat_revision,
            "event_type": validated.event_type.value,
            "entities": len(entity_rows),
            **({"dropped_entities": len(validation.dropped)} if validation is not None else {}),
        },
    )
    return annotation


def record_failed_annotation(
    session: Session,
    *,
    doc: StoredDocument | LLMDocument,
    seat_config: SeatConfig,
    error: str,
    status: str = "failed",
    provenance: Provenance | Mapping[str, Any] | None = None,
    resolved_model: str | None = None,
    cli_version: str | None = None,
    raw_output: Any = None,
    prompt: str = ANNOTATION_PROMPT_V1,
    template_sha: str | None = None,
    schema_version: str = ANNOTATION_SCHEMA_VERSION,
    extraction_run: ExtractionRun | None = None,
    validation: ValidationOutcome | None = None,
    extra_data: Mapping[str, Any] | None = None,
    reask: Mapping[str, Any] | None = None,
) -> Annotation:
    """Persist a failed or discarded annotation attempt (`ok=False`) separately from successful cells.

    The raw failing output is kept in ``data.raw_output`` for audit; a schema v2 validation
    record and the runner's selection flags (``extra_data``) are stored with it."""
    if status not in ("failed", "discarded"):
        raise ValueError("failed annotation status must be 'failed' or 'discarded'")
    if not error or not error.strip():
        raise ValueError("error message must be non-empty for failed annotations")

    doc_id, _, _ = _doc_uuid_and_text(doc)
    prov_model, prov_cli = _extract_prov_model_and_cli(provenance)

    identity = build_annotation_identity(
        doc,
        seat_config=seat_config,
        prompt=prompt,
        template_sha=template_sha,
        schema_version=schema_version,
        resolved_model=resolved_model or prov_model,
        cli_version=cli_version or prov_cli,
    )

    sanitized_raw = _sanitize_jsonb(raw_output)

    if extraction_run is None:
        extraction_run = _record_annotation_run(
            session,
            identity=identity,
            seat_config=seat_config,
            document_id=doc_id,
            document_ids=[doc_id],
            raw_json=sanitized_raw if raw_output is not None else {"error": error},
            provenance=provenance,
            extra_provenance={"status": status, "error": error},
        )
    elif extraction_run.task != "annotation":
        raise ValueError(
            f"annotations require extraction_runs(task='annotation'), got {extraction_run.task!r}"
        )

    ann_data: dict[str, Any] = {
        "identity": identity.as_dict(),
        "status": status,
        "error": error,
        "raw_output": sanitized_raw,
    }
    if (
        validation is None
        and raw_output is not None
        and schema_version
        in {
            ANNOTATION_SCHEMA_VERSION_V2,
            ANNOTATION_SCHEMA_VERSION_V3,
            ANNOTATION_SCHEMA_VERSION_V4,
        }
    ):
        raw_entities = raw_output.get("entities") if isinstance(raw_output, Mapping) else None
        validation = ValidationOutcome(
            version=schema_version,
            entities_in=len(raw_entities) if isinstance(raw_entities, list) else 0,
            error=error,
        )
    if validation is not None:
        ann_data["validation"] = _merge_reask(validation.record(), reask)
    if extra_data:
        ann_data.update(_sanitize_jsonb(dict(extra_data)))
    prov_dict = _provenance_as_dict(provenance)
    if prov_dict is not None:
        ann_data["provenance"] = prov_dict

    annotation = Annotation(
        extraction_run_id=extraction_run.id,
        document_id=doc_id,
        content_version=identity.content_version,
        input_signature=identity.input_signature,
        seat_revision=identity.seat_revision,
        template_sha=identity.template_sha,
        schema_version=identity.schema_version,
        effort=identity.effort,
        requested_model=identity.requested_model,
        resolved_model=identity.resolved_model,
        cli_version=identity.cli_version,
        ok=False,
        status=status,
        event_type=None,
        is_new_information=None,
        surprise=None,
        summary_en=None,
        error=error,
        data=ann_data,
    )
    session.add(annotation)
    session.flush()

    record_event(
        session,
        "annotation.failed",
        entity_type="document",
        entity_id=doc_id,
        actor=f"{seat_config.provider}:{identity.resolved_model}",
        payload={
            "annotation_id": str(annotation.id),
            "extraction_run_id": str(extraction_run.id),
            "seat_revision": identity.seat_revision,
            "status": status,
            "error": error,
        },
    )
    return annotation


def _summary_fallback(raw: Any, reask: Mapping[str, Any] | None, schema_version: str):
    summary = raw.get("summary_en") if isinstance(raw, Mapping) else None
    if (
        schema_version in {"v2", "v3", "v4"}
        and isinstance(summary, str)
        and count_sentences(summary) > 2
        and not (reask or {}).get("summary_repair")
    ):
        return {
            **(reask or {}),
            "summary_repair": {
                "summary_en": first_two_sentences(summary),
                "truncated": True,
                "call_ids": [],
            },
        }
    return reask


def _validate_repaired(
    raw: Any,
    reask: Mapping[str, Any] | None,
    doc: Any,
    schema_version: str,
    *,
    session: Any,
    cache: ResolutionCache,
):
    # A historical re-ask must not override a quote that now validates on its own.
    original_reask = {**(reask or {}), "quotes": {}}
    original_raw = _with_reasked_quotes(raw, original_reask, mask_truncated=True)
    original_payload, original, _ = validate_for_schema(
        original_raw, doc, schema_version, session=session, _resolution_cache=cache
    )
    if original is None and original_payload is not None:
        return original_payload, None, None
    if original is not None and reask and reask.get("quotes"):
        kept = {str(index) for index in original.kept_indexes}
        filtered_quotes = {k: v for k, v in reask["quotes"].items() if str(k) not in kept}
        if isinstance(reask, dict):
            reask["quotes"] = filtered_quotes
        reask = {**reask, "quotes": filtered_quotes}
    repaired = _with_reasked_quotes(raw, reask)
    summary = (reask or {}).get("summary_repair") or {}
    dropped = bool(
        summary.get("truncated")
        and isinstance(repaired, Mapping)
        and summary_grounding_error(
            repaired.get("summary_en", ""), _doc_uuid_and_text(doc)[1], _doc_title(doc)
        )
    )
    if dropped:
        repaired = {**repaired, "summary_en": "Summary unavailable."}
    overflow = (reask or {}).get("allocation_overflow") or {}
    validated, outcome, error = validate_for_schema(
        repaired,
        doc,
        schema_version,
        session=session,
        _resolution_cache=cache,
        allocation_entities=overflow.get("entities", ()),
    )
    if outcome is not None and summary.get("truncated"):
        outcome.notes.append({"reason": "summary_truncated"})
        if dropped:
            outcome.notes.append({"reason": "summary_dropped_ungrounded"})
    return validated, outcome, error


def ingest_annotation_attempt(
    session: Session,
    *,
    doc: StoredDocument | LLMDocument,
    seat_config: SeatConfig,
    raw_payload: Any,
    provenance: Provenance | Mapping[str, Any] | None = None,
    resolved_model: str | None = None,
    cli_version: str | None = None,
    prompt: str = ANNOTATION_PROMPT_V1,
    template_sha: str | None = None,
    schema_version: str = ANNOTATION_SCHEMA_VERSION,
    reask: Mapping[str, Any] | None = None,
) -> Annotation:
    """Validate raw model output and store either a successful cell (`ok=True`) or discarded attempt (`ok=False`)."""
    effective_prov = provenance
    raw_data = raw_payload
    if isinstance(raw_payload, BatchItem):
        raw_data = raw_payload.data
        if effective_prov is None:
            effective_prov = raw_payload.provenance

    resolution_cache: ResolutionCache = {}
    reask = _summary_fallback(raw_data, reask, schema_version)
    validated, outcome, error = _validate_repaired(
        raw_data, reask, doc, schema_version, session=session, cache=resolution_cache
    )
    if validated is None:
        return record_failed_annotation(
            session,
            doc=doc,
            seat_config=seat_config,
            error=error or "annotation failed validation",
            status="discarded",
            provenance=effective_prov,
            resolved_model=resolved_model,
            cli_version=cli_version,
            raw_output=raw_data,
            prompt=prompt,
            template_sha=template_sha,
            schema_version=schema_version,
            validation=outcome,
            reask=reask,
        )
    return store_annotation(
        session,
        doc=doc,
        seat_config=seat_config,
        payload=validated,
        provenance=effective_prov,
        resolved_model=resolved_model,
        cli_version=cli_version,
        raw_output=raw_data,
        prompt=prompt,
        template_sha=template_sha,
        schema_version=schema_version,
        _resolution_cache=resolution_cache,
        validation=outcome,
        reask=reask,
    )


def _document_provenance(
    provenance: Provenance | Mapping[str, Any] | None,
    members: Sequence[uuid.UUID],
    document_id: uuid.UUID,
) -> dict[str, Any] | None:
    data = _provenance_as_dict(provenance)
    if data is None or data.get("usd") is None:
        return data
    total = Decimal(str(data["usd"]))
    # Ledger costs have six decimal places. Allocate exact integer units so the shares
    # sum back to the total, including when only a subset is stored during recovery.
    unit = Decimal(1).scaleb(min(total.as_tuple().exponent, -6))
    base, remainder = divmod(int(total / unit), len(members))
    share = unit * (base + (members.index(document_id) < remainder))
    return {**data, "usd": str(share), "call_total_usd": str(data["usd"])}


def store_batch_annotations(
    session: Session,
    *,
    docs: Sequence[StoredDocument | LLMDocument],
    seat_config: SeatConfig,
    items_by_doc_id: Mapping[str, BatchItem | AnnotationPayload | Mapping[str, Any]] | None = None,
    errors_by_doc_id: Mapping[str, str] | None = None,
    batch_result: LLMResult | None = None,
    provenance: Provenance | Mapping[str, Any] | None = None,
    resolved_model: str | None = None,
    cli_version: str | None = None,
    prompt: str = ANNOTATION_PROMPT_V1,
    template_sha: str | None = None,
    schema_version: str = ANNOTATION_SCHEMA_VERSION,
    deduplicate: bool = False,
    extra_data_by_doc_id: Mapping[str, Mapping[str, Any]] | None = None,
    reask_by_doc_id: Mapping[str, Mapping[str, Any]] | None = None,
    raw_by_doc_id: Mapping[str, Any] | None = None,
    call_document_ids: Sequence[uuid.UUID | str] | None = None,
) -> list[Annotation]:
    """Record one multi-document ``extraction_runs(task='annotation')`` row and per-document annotations.

    ``extra_data_by_doc_id`` adds per-document data (the runner's selection flags: triage
    decision, audit and overlap) to every stored attempt; ``reask_by_doc_id`` records a quote
    re-ask (schema v2) in the document's validation record. ``raw_by_doc_id`` keeps the
    per-document raw output of a failed call (the last reply a provider rejected) on the failed
    attempts. ``call_document_ids`` is the membership of the paid call when only some of its
    documents are stored (sync recovery): the run records every document the call saw, which
    the Q5 export reads as the call's membership."""
    if not docs:
        return []
    extras = extra_data_by_doc_id or {}
    reasks = reask_by_doc_id or {}
    raws = raw_by_doc_id or {}
    doc_ids = [_doc_uuid_and_text(d)[0] for d in docs]
    run_doc_ids = list(doc_ids)
    if call_document_ids is not None:
        members = [uuid.UUID(str(i)) for i in call_document_ids]
        if not set(doc_ids) <= set(members):
            raise ValueError("call_document_ids must include every stored document")
        run_doc_ids = list(dict.fromkeys(members))
    items = items_by_doc_id or {}
    errors = errors_by_doc_id or {}

    batch_prov: Provenance | Mapping[str, Any] | None = provenance
    if batch_prov is None and batch_result is not None:
        batch_prov = batch_result.provenance
    if batch_prov is None:
        for item_val in items.values():
            if isinstance(item_val, BatchItem) and item_val.provenance is not None:
                batch_prov = item_val.provenance
                break

    batch_prov_model, batch_prov_cli = _extract_prov_model_and_cli(batch_prov)
    doc_identities = [
        build_annotation_identity(
            d,
            seat_config=seat_config,
            prompt=prompt,
            template_sha=template_sha,
            schema_version=schema_version,
            resolved_model=resolved_model or batch_prov_model,
            cli_version=cli_version or batch_prov_cli,
        )
        for d in docs
    ]
    first_identity = doc_identities[0]
    raw_batch = (
        batch_result.data
        if batch_result is not None
        else {
            k: (
                v.data
                if isinstance(v, BatchItem)
                else (v.model_dump(mode="json") if isinstance(v, AnnotationPayload) else v)
            )
            for k, v in items.items()
        }
    )
    if not items and raws:
        raw_batch = {k: v for k, v in raws.items() if k in {str(d) for d in doc_ids}}
    extra_prov: dict[str, Any] = {"batch_size": len(run_doc_ids)}
    if len(doc_ids) > 1:
        extra_prov["document_inputs"] = [
            {
                "document_id": str(d_id),
                "content_version": ident.content_version,
                "input_signature": ident.input_signature,
            }
            for d_id, ident in zip(doc_ids, doc_identities, strict=True)
        ]

    batch_run = _record_annotation_run(
        session,
        identity=first_identity,
        seat_config=seat_config,
        document_id=run_doc_ids[0] if len(run_doc_ids) == 1 else None,
        document_ids=run_doc_ids,
        raw_json=raw_batch,
        provenance=batch_prov,
        extra_provenance=extra_prov,
    )

    resolution_cache: ResolutionCache = {}
    results: list[Annotation] = []
    for doc in docs:
        doc_uuid, _, _ = _doc_uuid_and_text(doc)
        key = str(doc_uuid)
        doc_prov = _document_provenance(batch_prov, run_doc_ids, doc_uuid)
        if key in errors:
            results.append(
                record_failed_annotation(
                    session,
                    doc=doc,
                    seat_config=seat_config,
                    error=errors[key],
                    status="failed",
                    raw_output=raws.get(key),
                    provenance=doc_prov,
                    resolved_model=resolved_model,
                    cli_version=cli_version,
                    prompt=prompt,
                    template_sha=template_sha,
                    schema_version=schema_version,
                    extraction_run=batch_run,
                    extra_data=extras.get(key),
                )
            )
            continue
        if key not in items:
            results.append(
                record_failed_annotation(
                    session,
                    doc=doc,
                    seat_config=seat_config,
                    error=f"missing batch output item for document_id={key}",
                    status="failed",
                    provenance=doc_prov,
                    resolved_model=resolved_model,
                    cli_version=cli_version,
                    prompt=prompt,
                    template_sha=template_sha,
                    schema_version=schema_version,
                    extraction_run=batch_run,
                    extra_data=extras.get(key),
                )
            )
            continue
        entry = items[key]
        raw_item = entry.data if isinstance(entry, BatchItem) else entry
        reask = reasks.get(key)
        # Callers that store without a repair can still preserve the original reply for audit.
        reask = _summary_fallback(raw_item, reask, schema_version)
        item_prov = (
            _document_provenance(entry.provenance, run_doc_ids, doc_uuid)
            if isinstance(entry, BatchItem) and entry.provenance is not None
            else doc_prov
        )
        validated, outcome, error = _validate_repaired(
            raw_item, reask, doc, schema_version, session=session, cache=resolution_cache
        )
        if validated is None:
            results.append(
                record_failed_annotation(
                    session,
                    doc=doc,
                    seat_config=seat_config,
                    error=error or "annotation failed validation",
                    status="discarded",
                    provenance=item_prov,
                    resolved_model=resolved_model,
                    cli_version=cli_version,
                    raw_output=raw_item,
                    prompt=prompt,
                    template_sha=template_sha,
                    schema_version=schema_version,
                    extraction_run=batch_run,
                    validation=outcome,
                    extra_data=extras.get(key),
                    reask=reask,
                )
            )
            continue
        results.append(
            store_annotation(
                session,
                doc=doc,
                seat_config=seat_config,
                payload=validated,
                provenance=item_prov,
                resolved_model=resolved_model,
                cli_version=cli_version,
                raw_output=raw_item,
                prompt=prompt,
                template_sha=template_sha,
                schema_version=schema_version,
                extraction_run=batch_run,
                deduplicate=deduplicate,
                _resolution_cache=resolution_cache,
                validation=outcome,
                extra_data=extras.get(key),
                reask=reask,
            )
        )
    return results


def revalidate_annotations(
    session: Session, since: date, *, seat: str | None = None
) -> list[dict[str, Any]]:
    """Compare stored attempts with current validation without changing persisted data."""

    stmt = (
        select(Annotation, StoredDocument)
        .join(StoredDocument, Annotation.document_id == StoredDocument.id)
        .where(
            Annotation.created_at >= datetime.combine(since, datetime.min.time(), tzinfo=UTC),
            Annotation.content_version == StoredDocument.content_version,
            StoredDocument.clean_text.is_not(None),
            StoredDocument.clean_text != "",
            redistributable_body(StoredDocument.meta),
        )
        .order_by(Annotation.created_at, Annotation.id)
    )
    if seat and seat.strip():
        seat = seat.strip()
        stmt = stmt.join(ExtractionRun, Annotation.extraction_run_id == ExtractionRun.id).where(
            or_(
                Annotation.seat_revision.startswith(f"{seat}:", autoescape=True),
                ExtractionRun.provenance["seat"].as_string() == seat,
            )
        )
    changes = []
    cache: ResolutionCache = {}
    for annotation, doc in session.execute(stmt):
        data = annotation.data or {}
        raw = data.get("raw_output")
        validation = data.get("validation") or {}
        if not isinstance(raw, Mapping) or not isinstance(raw.get("entities"), list):
            continue
        previous = (
            set(validation.get("kept_indexes", range(len(raw["entities"]))))
            if annotation.ok
            else set()
        )
        payload, outcome, _error = _validate_repaired(
            raw,
            _summary_fallback(raw, dict(validation.get("reask") or {}), annotation.schema_version),
            doc,
            annotation.schema_version,
            session=session,
            cache=cache,
        )
        current = (
            set(outcome.kept_indexes)
            if outcome and outcome.ok
            else set(range(len(raw["entities"])))
            if outcome is None and payload is not None
            else set()
        )
        reasons = {
            item["index"]: item["reason"]
            for item in validation.get("dropped", [])
            if item.get("index") is not None
        }
        new_reasons = {
            item["index"]: item["reason"]
            for item in (outcome.dropped if outcome and outcome.ok else [])
            if item.get("index") is not None
        }
        changed_reasons = {
            index
            for index in reasons.keys() & new_reasons.keys()
            if index not in previous
            and index not in current
            and reasons[index] != new_reasons[index]
        }
        for index in sorted((previous ^ current) | changed_reasons):
            changes.append(
                {
                    "id": f"{annotation.id}:{index}",
                    "before": "keep" if index in previous else "drop",
                    "after": "keep" if index in current else "drop",
                    "reason": reasons.get(index, data.get("error") or "annotation_discarded")
                    if index in current
                    else new_reasons.get(index, "annotation_discarded"),
                }
            )
    return changes
