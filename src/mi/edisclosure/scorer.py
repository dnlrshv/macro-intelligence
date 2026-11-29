"""Deterministic rule-based disclosure scorer and Q2b registry linker.

Ports the rule-based disclosure scoring stage and filing-type defaults from
the read-only reference ``dnlrshv/trading-bot`` (``features/disclosure_sentiment.py``)
into MI as an append-only deterministic scorer:
- Records explicit provenance: ``scorer='rules'`` and ``scorer_version`` (default
  ``'rules_v1'``), plus ``prompt_version`` compatibility (``'rule_based_v1'`` for
  keyword/neutral rule matches and ``'rule_default_v1'`` for filing-type defaults)
  and a canonical SHA-256 ``input_signature``.
- Links disclosures to ``targets`` / ``institutions`` through the Q2b registry
  (dated ``series_bindings``, ``targets``, ``institutions``, or an optional
  injected Q2b resolver callable) when unambiguously available; never fabricates
  a match on missing or ambiguous candidates, and always preserves the raw
  disclosure ticker, issuer text, title, summary, and body.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal, Protocol

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from mi.core.doc_time import is_date_only_provenance
from mi.db.models import (
    DisclosureScore,
    Document,
    Institution,
    SeriesBinding,
    Source,
    Target,
)
from mi.edisclosure.parsing import FilingRecord
from mi.edisclosure.taxonomy import (
    classify_filing_type,
    is_dividend_recommendation,
)
from mi.registry.matching import normalize_name

SCORER_NAME: Literal["rules"] = "rules"
DEFAULT_SCORER_VERSION = "rules_v1"
RuleSource = Literal["keyword_rule", "type_default", "neutral_type"]
ResolutionStatus = Literal["matched", "ambiguous", "unmapped"]

# MOEX opens at 06:50 MSK = 03:50 UTC (+20h10m shift maps >=03:50 UTC to next date).
_TRADING_DATE_SHIFT = timedelta(hours=20, minutes=10)

# ── Rule-based keyword patterns (ported from trading-bot features/disclosure_sentiment.py) ──

_POSITIVE_PATTERNS: list[tuple[str, float]] = [
    # Strong positives
    (r"рекоменду.{0,10}дивиденд|дивиденды?.{0,5}рекоменд", 0.75),
    (r"дивиденд.{0,20}увелич|увелич.{0,10}дивиденд", 0.80),
    (r"рекорд.{0,10}дивиденд|дивиденд.{0,10}рекорд", 0.80),
    (r"прибыль выросла|рост прибыл|прибыль увелич", 0.55),
    (r"чистой прибыли.{0,30}больше|прибыль.{0,15}больше.{0,20}(года|периода)", 0.55),
    (r"выручка выросла|рост выручк", 0.45),
    (r"выручки.{0,30}больше|выручка.{0,15}больше.{0,20}(года|периода)", 0.45),
    (r"чистая прибыль.{0,10}выр|выр.{0,10}чистой прибыл", 0.55),
    (r"buy-?back|обратный выкуп|выкуп акций", 0.50),
    (r"реструктуризация долг.{0,10}успешн|погасил.{0,10}долг", 0.35),
    (r"листинг.{0,20}mspb|добавл.{0,10}в индекс|включени.{0,20}в список", 0.40),
    # Rating upgrades
    (r"рейтинг.{0,40}(повышен|повышение|подтвержден|подтверждён|upgrade)", 0.45),
    (r"повышени.{0,10}рейтинг", 0.45),
    # Dividends (without negative qualifier — positive by default)
    (r"\bдивиденд\b(?!.{0,30}не будет|.{0,30}не выплач|.{0,30}снижен|.{0,30}отказ)", 0.55),
]

_NEGATIVE_PATTERNS: list[tuple[str, float]] = [
    # Strong negatives
    (r"не будет выплач.{0,10}дивиденд|дивиденды?.{0,10}не будет|отказ.{0,10}дивиденд", -0.75),
    (r"дивиденд.{0,20}снижен|снижен.{0,10}дивиденд|сокращ.{0,10}дивиденд", -0.70),
    (r"убыток|чистый убыток|net loss", -0.65),
    (r"выручка снизилась|падение выручк|снижение выручк", -0.50),
    (r"прибыль снизилась|снижение прибыл|падение прибыл", -0.55),
    (r"банкротств|процедура банкротств|несостоятельн", -0.90),
    (r"делистинг|приостановлен торги|торги прекращен", -0.80),
    # Delisting from exchange listing (from title or content)
    (r"исключен.{0,30}(из списка|торгов|биржи)", -0.80),
    (r"расследование|обыск|арест.{0,20}(?:руководит|директор|акции)", -0.60),
    (r"штраф.{0,20}(?:млрд|млн)|крупн.{0,10}штраф", -0.50),
    (r"отставка.{0,20}(?:генерал|директор|председ|ceo|cfo)", -0.35),
    (r"смена.{0,10}(?:генерал|директор|председ|ceo|cfo)", -0.25),
    (r"реорганизаци", -0.20),
    # Rating downgrades and withdrawals
    (
        r"рейтинг.{0,40}(снижен|снижение|понижен|понижение|отозван|withdrawn|downgrad)",
        -0.55,
    ),
    (r"снижени.{0,10}рейтинг|понижени.{0,10}рейтинг", -0.55),
]

# Filing types that are always neutral when no summary is present
_NEUTRAL_TYPES: frozenset[str] = frozenset(
    {
        "affiliated_list",
        "charter",
        "shareholder_registry",
        "disclosure_notice",
        "other",
        "dividend_payment",
        "board_agenda",
        "agm_decision",
        "agm_notice",
        "record_date",
        "securities_delisting",
        "bond_redemption",
    }
)

# Filing types where LLM fallback was eligible in trading-bot (retained for metadata parity)
_LLM_ELIGIBLE_TYPES: frozenset[str] = frozenset(
    {
        "material_fact",
        "board_decision",
        "rating_change",
        "major_transaction",
        "operational_results",
        "quarterly_report",
        "annual_report",
        "financial_statements",
        "placement_results",
        "securities_issue",
        "prospectus",
        "audit_report",
        "dividend",
    }
)

# Default deterministic rule scores for filing types when no keyword pattern fires
_TYPE_DEFAULTS: dict[str, float] = {
    "material_fact": 0.0,
    "board_decision": 0.0,
    "board_agenda": 0.0,
    "rating_change": 0.0,
    "major_transaction": -0.05,
    "operational_results": 0.05,
    "delisting": -0.80,
    "dividend": 0.50,
    "dividend_payment": 0.0,
    "quarterly_report": 0.05,
    "annual_report": 0.05,
    "financial_statements": 0.0,
    "audit_report": 0.0,
    "placement_results": 0.10,
    "securities_issue": -0.05,
    "prospectus": -0.10,
    "affiliated_notice": 0.0,
    "other": 0.0,
    "agm_decision": 0.0,
    "agm_notice": 0.0,
    "record_date": 0.0,
    "securities_delisting": 0.0,
    "bond_redemption": 0.0,
}


@dataclass(frozen=True, slots=True)
class RuleScoreEvaluation:
    """Deterministic rule-based score result for a disclosure filing."""

    filing_type: str
    event_type: str
    sentiment: float
    direction: int
    is_neutral: bool
    dividend_recommendation: bool
    rule_source: RuleSource
    matched_rule: str | None
    scorer: Literal["rules"]
    scorer_version: str
    prompt_version: str
    input_signature: str


@dataclass(frozen=True, slots=True)
class RegistryResolution:
    """Result of resolving a disclosure issuer/ticker against the Q2b registry."""

    target_id: str | None
    institution_id: uuid.UUID | None
    unresolved_target_text: str | None
    resolution_status: ResolutionStatus
    resolution_source: str
    candidate_target_ids: tuple[str, ...] = ()
    candidate_institution_ids: tuple[str, ...] = ()


class DisclosureRegistryResolver(Protocol):
    """Optional external Q2b registry resolver protocol."""

    def __call__(
        self,
        *,
        ticker: str,
        emitent_id: int | None = None,
        issuer_text: str | None = None,
        as_of_date: date | None = None,
    ) -> RegistryResolution | None: ...


def compute_trading_date(
    published_at: datetime,
    *,
    date_only: bool = False,
    published_at_tz: str | None = None,
    meta: Mapping[str, Any] | None = None,
) -> date:
    """Return the first MOEX trading date a disclosure could influence (03:50 UTC cutoff).

    When ``date_only=True`` (or ``published_at_tz`` / ``meta`` carries Q1a date-only
    provenance), the intraday publication time is unknown so the filing cannot be used
    before the next calendar day's session open (``date + 1 day``).
    """
    utc_dt = (
        published_at.astimezone(UTC)
        if published_at.tzinfo is not None
        else published_at.replace(tzinfo=UTC)
    )
    if date_only or is_date_only_provenance(published_at_tz, meta):
        return utc_dt.date() + timedelta(days=1)
    return (utc_dt + _TRADING_DATE_SHIFT).date()


def _direction_from_sentiment(sentiment: float) -> int:
    if sentiment > 0.0:
        return 1
    if sentiment < 0.0:
        return -1
    return 0


def compute_disclosure_input_signature(
    *,
    filing_type: str,
    title: str,
    summary: str,
    body: str = "",
    scorer: str = SCORER_NAME,
    scorer_version: str = DEFAULT_SCORER_VERSION,
) -> str:
    """Return the canonical SHA-256 hex digest of the disclosure scoring inputs."""
    payload = {
        "body": body or "",
        "filing_type": filing_type or "other",
        "scorer": scorer,
        "scorer_version": scorer_version,
        "summary": summary or "",
        "title": title or "",
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _apply_rule_score_with_detail(
    title: str,
    summary: str,
    filing_type: str,
) -> tuple[float, RuleSource, str | None] | None:
    """Scan ``title + summary`` for keyword patterns.

    Returns ``(score, rule_source, matched_rule)`` when a rule fires, or ``None``
    when falling back to ``_TYPE_DEFAULTS``.
    """
    if filing_type in _NEUTRAL_TYPES and not summary:
        return (0.0, "neutral_type", f"neutral_type:{filing_type}")

    if filing_type == "delisting":
        return (-0.80, "keyword_rule", "filing_type:delisting")

    text = f"{title} {summary or ''}".lower()

    for pattern, score in _POSITIVE_PATTERNS:
        if re.search(pattern, text):
            return (score, "keyword_rule", pattern)

    for pattern, score in _NEGATIVE_PATTERNS:
        if re.search(pattern, text):
            return (score, "keyword_rule", pattern)

    return None


def _apply_rule_score(title: str, summary: str, filing_type: str) -> float | None:
    """Compatibility helper returning the matched rule score in ``[-1, 1]`` or ``None``."""
    matched = _apply_rule_score_with_detail(title, summary, filing_type)
    return matched[0] if matched is not None else None


def score_disclosure_text(
    *,
    title: str,
    summary: str = "",
    body: str = "",
    filing_type: str | None = None,
    scorer_version: str = DEFAULT_SCORER_VERSION,
) -> RuleScoreEvaluation:
    """Deterministically score a disclosure filing using rules and filing-type defaults."""
    resolved_type = filing_type or classify_filing_type(title)
    effective_summary = summary or body
    matched = _apply_rule_score_with_detail(title, effective_summary, resolved_type)

    if matched is not None:
        sentiment, rule_source, matched_rule = matched
        prompt_version = "rule_based_v1"
    else:
        sentiment = float(_TYPE_DEFAULTS.get(resolved_type, 0.0))
        rule_source = "type_default"
        matched_rule = None
        prompt_version = "rule_default_v1"

    direction = _direction_from_sentiment(sentiment)
    is_neutral = resolved_type in _NEUTRAL_TYPES and sentiment == 0.0
    div_rec = is_dividend_recommendation(resolved_type, body or summary)
    sig = compute_disclosure_input_signature(
        filing_type=resolved_type,
        title=title,
        summary=summary,
        body=body,
        scorer=SCORER_NAME,
        scorer_version=scorer_version,
    )
    return RuleScoreEvaluation(
        filing_type=resolved_type,
        event_type=resolved_type,
        sentiment=sentiment,
        direction=direction,
        is_neutral=is_neutral,
        dividend_recommendation=div_rec,
        rule_source=rule_source,
        matched_rule=matched_rule,
        scorer=SCORER_NAME,
        scorer_version=scorer_version,
        prompt_version=prompt_version,
        input_signature=sig,
    )


def _format_unresolved_target_text(ticker: str, issuer_text: str | None) -> str:
    norm_ticker = ticker.strip().upper() or "UNKNOWN"
    clean_issuer = (issuer_text or "").strip()
    if clean_issuer and clean_issuer.upper() != norm_ticker:
        return f"{norm_ticker} ({clean_issuer})"
    return norm_ticker


_RU_REGIONS: frozenset[str] = frozenset({"RU", "RUS", "RUSSIA"})
_RU_EXCHANGES: frozenset[str] = frozenset({"MOEX", "MISX", "RTSX", "MCX"})
_RU_VENDORS: frozenset[str] = frozenset({"moex", "misx", "edisclosure", "cbr", "ru"})
_RU_TARGET_ID_PREFIXES: tuple[str, ...] = ("RU.", "MOEX.", "MOEX:", "EQUITY.RU.", "EQ.RU.")


def _is_russian_disclosure_target(
    tgt: Target,
    *,
    emitent_id: int | None = None,
) -> bool:
    """Return ``True`` only when ``tgt`` is explicitly scoped to Russia / MOEX."""
    region = (tgt.region or "").strip().upper()
    if region and region not in _RU_REGIONS:
        return False
    meta = tgt.meta or {}
    exchange = str(meta.get("exchange") or "").strip().upper()
    if exchange and exchange not in _RU_EXCHANGES:
        return False
    tgt_emitent = meta.get("emitent_id") or meta.get("edisclosure_emitent_id")
    if emitent_id is not None and tgt_emitent is not None:
        try:
            if int(tgt_emitent) != int(emitent_id):
                return False
        except (TypeError, ValueError):
            return False
    tgt_id_upper = tgt.id.strip().upper()
    return bool(
        region in _RU_REGIONS
        or tgt_id_upper.startswith(_RU_TARGET_ID_PREFIXES)
        or exchange in _RU_EXCHANGES
        or tgt_emitent is not None
    )


def _resolve_institution(
    session: Session,
    *,
    emitent_id: int | None,
    issuer_text: str | None,
) -> tuple[uuid.UUID | None, tuple[str, ...]]:
    """Resolve an issuer against ``institutions`` without guessing on lookalikes."""
    institutions = list(session.scalars(select(Institution)))
    if not institutions:
        return None, ()

    if emitent_id is not None:
        emitent_str = str(emitent_id)
        by_ext_id = [
            inst
            for inst in institutions
            if str((inst.external_ids or {}).get("emitent_id", "")) == emitent_str
            or str((inst.external_ids or {}).get("edisclosure_emitent_id", "")) == emitent_str
        ]
        if len(by_ext_id) == 1:
            return by_ext_id[0].id, (str(by_ext_id[0].id),)
        if len(by_ext_id) > 1:
            return None, tuple(sorted(str(i.id) for i in by_ext_id))

    if issuer_text:
        key = normalize_name(issuer_text)
        if key:
            by_name: list[Institution] = []
            for inst in institutions:
                country = (inst.country or "").strip().upper()
                if country and country not in _RU_REGIONS:
                    continue
                names = [inst.name, inst.slug, *(inst.aliases or [])]
                if any(normalize_name(n) == key for n in names if n):
                    by_name.append(inst)
            if len(by_name) == 1:
                return by_name[0].id, (str(by_name[0].id),)
            if len(by_name) > 1:
                return None, tuple(sorted(str(i.id) for i in by_name))

    return None, ()


def resolve_disclosure_entity(
    session: Session | None,
    *,
    ticker: str,
    emitent_id: int | None = None,
    issuer_text: str | None = None,
    as_of_date: date | None = None,
    registry_resolver: DisclosureRegistryResolver
    | Callable[..., RegistryResolution | None]
    | None = None,
) -> RegistryResolution:
    """Resolve a disclosure's ticker/issuer through the Q2b registry when available.

    Never fabricates a match:
    - If an external Q2b ``registry_resolver`` is supplied and returns a result, uses it
      (enforcing ``unresolved_target_text`` whenever ``target_id is None``).
    - Otherwise inspects Russian/MOEX ``series_bindings`` (respecting ``valid_from`` /
      ``valid_to`` without falling through when a dated binding is out of window),
      Russian/MOEX ``targets``, and ``institutions`` in ``session``.
    - If zero candidates match, returns ``resolution_status='unmapped'`` with
      ``target_id=None`` and ``unresolved_target_text`` preserving the raw ticker/issuer.
    - If multiple candidates match (ambiguous lookalikes or undated bindings), returns
      ``resolution_status='ambiguous'`` with ``target_id=None`` and preserves the raw text.
    """
    norm_ticker = ticker.strip().upper()
    unresolved_text = _format_unresolved_target_text(norm_ticker, issuer_text)

    if registry_resolver is not None:
        custom = registry_resolver(
            ticker=norm_ticker,
            emitent_id=emitent_id,
            issuer_text=issuer_text,
            as_of_date=as_of_date,
        )
        if custom is not None:
            if custom.target_id is None and not custom.unresolved_target_text:
                return RegistryResolution(
                    target_id=None,
                    institution_id=custom.institution_id,
                    unresolved_target_text=unresolved_text,
                    resolution_status=custom.resolution_status,
                    resolution_source=custom.resolution_source,
                    candidate_target_ids=custom.candidate_target_ids,
                    candidate_institution_ids=custom.candidate_institution_ids,
                )
            return custom

    if session is None:
        return RegistryResolution(
            target_id=None,
            institution_id=None,
            unresolved_target_text=unresolved_text,
            resolution_status="unmapped",
            resolution_source="no_session",
        )

    institution_id, inst_candidates = _resolve_institution(
        session, emitent_id=emitent_id, issuer_text=issuer_text
    )

    candidate_target_ids: set[str] = set()
    resolution_source = "none"

    targets = list(session.scalars(select(Target)))
    targets_by_id = {t.id: t for t in targets}

    # 1. Check dated series_bindings for Russian/MOEX symbol match.
    explicit_ru_symbols = {
        f"MOEX:{norm_ticker}",
        f"RU.MOEX.{norm_ticker}",
        f"{norm_ticker}.ME",
        f"{norm_ticker}.MM",
    }
    symbol_variants = {norm_ticker, *explicit_ru_symbols}
    saw_symbol_binding = False
    out_of_window_target_ids: set[str] = set()

    bindings = list(session.scalars(select(SeriesBinding)))
    for binding in bindings:
        sym = (binding.symbol or "").strip().upper()
        vendor = (binding.vendor or "").strip().lower()
        bound_target = targets_by_id.get(binding.target_id)
        is_ru_binding = vendor in _RU_VENDORS or sym in explicit_ru_symbols
        if not is_ru_binding:
            continue
        if bound_target is not None and not _is_russian_disclosure_target(
            bound_target, emitent_id=emitent_id
        ):
            continue

        in_window = True
        if as_of_date is not None:
            if binding.valid_from is not None and as_of_date < binding.valid_from:
                in_window = False
            if binding.valid_to is not None and as_of_date > binding.valid_to:
                in_window = False
        elif binding.valid_from is not None or binding.valid_to is not None:
            in_window = False

        if not in_window:
            out_of_window_target_ids.add(binding.target_id)
            if sym in symbol_variants:
                saw_symbol_binding = True
            continue

        if sym in symbol_variants:
            saw_symbol_binding = True
            candidate_target_ids.add(binding.target_id)
            resolution_source = "series_bindings"

    # 2. If no series_binding exists for this symbol, check Russian/MOEX targets by ID or metadata.
    # Never fall through when a dated SeriesBinding for this symbol existed but was out of window.
    if not candidate_target_ids and not saw_symbol_binding:
        target_id_variants = {
            f"RU.MOEX.{norm_ticker}",
            f"MOEX.{norm_ticker}",
            f"MOEX:{norm_ticker}",
            f"EQUITY.RU.{norm_ticker}",
            f"EQ.RU.{norm_ticker}",
        }
        for tgt in targets:
            if tgt.id in out_of_window_target_ids:
                continue
            if not _is_russian_disclosure_target(tgt, emitent_id=emitent_id):
                continue
            tgt_id_upper = tgt.id.strip().upper()
            meta = tgt.meta or {}
            meta_ticker = str(meta.get("ticker", "")).strip().upper()
            meta_aliases = {str(a).strip().upper() for a in (meta.get("tickers") or [])}
            if (
                tgt_id_upper in target_id_variants
                or tgt_id_upper == norm_ticker
                or meta_ticker == norm_ticker
                or norm_ticker in meta_aliases
            ):
                candidate_target_ids.add(tgt.id)
                resolution_source = "targets"

    sorted_candidates = tuple(sorted(candidate_target_ids))
    if len(sorted_candidates) == 1:
        return RegistryResolution(
            target_id=sorted_candidates[0],
            institution_id=institution_id,
            unresolved_target_text=None,
            resolution_status="matched",
            resolution_source=resolution_source,
            candidate_target_ids=sorted_candidates,
            candidate_institution_ids=inst_candidates,
        )
    if len(sorted_candidates) > 1:
        return RegistryResolution(
            target_id=None,
            institution_id=institution_id,
            unresolved_target_text=unresolved_text,
            resolution_status="ambiguous",
            resolution_source=resolution_source,
            candidate_target_ids=sorted_candidates,
            candidate_institution_ids=inst_candidates,
        )
    return RegistryResolution(
        target_id=None,
        institution_id=institution_id,
        unresolved_target_text=unresolved_text,
        resolution_status="unmapped",
        resolution_source="unmapped",
        candidate_target_ids=(),
        candidate_institution_ids=inst_candidates,
    )


def score_and_persist_filing(
    session: Session,
    *,
    document_id: uuid.UUID,
    filing_key: str,
    ticker: str,
    title: str,
    summary: str = "",
    body: str = "",
    filing_type: str | None = None,
    emitent_id: int | None = None,
    issuer_text: str | None = None,
    published_at: datetime | None = None,
    published_at_tz: str | None = None,
    published_at_date_only: bool | None = None,
    event_url: str = "",
    body_source_url: str = "",
    scorer_version: str = DEFAULT_SCORER_VERSION,
    registry_resolver: DisclosureRegistryResolver
    | Callable[..., RegistryResolution | None]
    | None = None,
) -> tuple[DisclosureScore, bool]:
    """Score a disclosure filing and insert an append-only :class:`DisclosureScore` row.

    Idempotent on ``(document_id, ticker, scorer, scorer_version, input_signature)``:
    returns ``(row, True)`` when newly inserted and ``(existing_row, False)`` when
    an identical score snapshot already exists.
    """
    norm_ticker = ticker.strip().upper()
    evaluation = score_disclosure_text(
        title=title,
        summary=summary,
        body=body,
        filing_type=filing_type,
        scorer_version=scorer_version,
    )
    doc_row = (
        session.get(Document, document_id)
        if (published_at_tz is None or published_at_date_only is None)
        else None
    )
    effective_tz = (
        published_at_tz
        if published_at_tz is not None
        else (doc_row.published_at_tz if doc_row is not None else None)
    )
    effective_meta = doc_row.meta if doc_row is not None else None
    is_date_only = (
        published_at_date_only
        if published_at_date_only is not None
        else is_date_only_provenance(effective_tz, effective_meta)
    )
    as_of_date = (
        compute_trading_date(
            published_at,
            date_only=is_date_only,
            published_at_tz=effective_tz,
            meta=effective_meta,
        )
        if published_at is not None
        else None
    )
    resolution = resolve_disclosure_entity(
        session,
        ticker=norm_ticker,
        emitent_id=emitent_id,
        issuer_text=issuer_text,
        as_of_date=as_of_date,
        registry_resolver=registry_resolver,
    )

    payload: dict[str, Any] = {
        "title": title,
        "summary": summary,
        "body": body,
        "event_url": event_url,
        "body_source_url": body_source_url,
        "link_type": "disclosure",
        "source": "e-disclosure.ru",
        "model_version": None,
        "prompt_version": evaluation.prompt_version,
        "scorer": evaluation.scorer,
        "scorer_version": evaluation.scorer_version,
        "trading_date": as_of_date.isoformat() if as_of_date is not None else None,
        "published_at": published_at.isoformat() if published_at is not None else None,
        "registry_resolution": {
            "status": resolution.resolution_status,
            "source": resolution.resolution_source,
            "target_id": resolution.target_id,
            "institution_id": str(resolution.institution_id) if resolution.institution_id else None,
            "unresolved_target_text": resolution.unresolved_target_text,
            "candidate_target_ids": list(resolution.candidate_target_ids),
            "candidate_institution_ids": list(resolution.candidate_institution_ids),
        },
    }

    values = {
        "document_id": document_id,
        "filing_key": filing_key,
        "ticker": norm_ticker,
        "emitent_id": emitent_id,
        "issuer_text": issuer_text,
        "target_id": resolution.target_id,
        "unresolved_target_text": resolution.unresolved_target_text,
        "institution_id": resolution.institution_id,
        "filing_type": evaluation.filing_type,
        "event_type": evaluation.event_type,
        "sentiment": evaluation.sentiment,
        "direction": evaluation.direction,
        "is_neutral": evaluation.is_neutral,
        "dividend_recommendation": evaluation.dividend_recommendation,
        "rule_source": evaluation.rule_source,
        "matched_rule": evaluation.matched_rule,
        "scorer": evaluation.scorer,
        "scorer_version": evaluation.scorer_version,
        "input_signature": evaluation.input_signature,
        "data": payload,
    }

    stmt = (
        pg_insert(DisclosureScore)
        .values(**values)
        .on_conflict_do_nothing(
            constraint="uq_disclosure_scores_doc_ticker_sig",
        )
        .returning(DisclosureScore.id)
    )
    inserted_id = session.execute(stmt).scalar_one_or_none()
    if inserted_id is not None:
        row = session.get(DisclosureScore, inserted_id)
        assert row is not None
        return row, True

    existing = session.scalar(
        select(DisclosureScore).where(
            DisclosureScore.document_id == document_id,
            DisclosureScore.ticker == norm_ticker,
            DisclosureScore.scorer == evaluation.scorer,
            DisclosureScore.scorer_version == evaluation.scorer_version,
            DisclosureScore.input_signature == evaluation.input_signature,
        )
    )
    assert existing is not None
    return existing, False


def score_edisclosure_documents(
    session: Session,
    *,
    source_slug: str = "edisclosure",
    ticker_filter: str | None = None,
    scorer_version: str = DEFAULT_SCORER_VERSION,
    registry_resolver: DisclosureRegistryResolver
    | Callable[..., RegistryResolution | None]
    | None = None,
) -> dict[str, int]:
    """Score all e-disclosure documents in ``session`` that lack a current score snapshot."""
    source = session.scalar(select(Source).where(Source.slug == source_slug))
    if source is None:
        return {"documents_scanned": 0, "scores_created": 0, "scores_existing": 0}

    docs = list(
        session.scalars(
            select(Document)
            .where(Document.source_id == source.id)
            .order_by(Document.published_at.asc().nulls_last(), Document.id.asc())
        )
    )
    norm_filter = ticker_filter.strip().upper() if ticker_filter else None
    counts = {"documents_scanned": 0, "scores_created": 0, "scores_existing": 0}

    for doc in docs:
        meta = doc.meta or {}
        tickers: Sequence[str] = meta.get("tickers") or (
            [meta["ticker"]] if meta.get("ticker") else []
        )
        if not tickers:
            continue
        if norm_filter and norm_filter not in {str(t).strip().upper() for t in tickers}:
            continue
        counts["documents_scanned"] += 1

        title = doc.title or str(meta.get("title") or "")
        summary = str(meta.get("summary") or "")
        body = str(meta.get("body") or "")
        filing_type = str(meta.get("filing_type") or "") or classify_filing_type(title)
        emitent_id_raw = meta.get("emitent_id")
        emitent_id = int(emitent_id_raw) if isinstance(emitent_id_raw, int) else None
        issuer_text = str(meta.get("issuer_text") or "") or None
        event_url = str(meta.get("event_url") or doc.url or "")
        body_source_url = str(meta.get("body_source_url") or "")
        filing_ids_map: dict[str, str] = dict(meta.get("filing_ids_by_ticker") or {})

        for raw_t in tickers:
            t = str(raw_t).strip().upper()
            if norm_filter and t != norm_filter:
                continue
            ext_id = str(meta.get("external_id") or doc.id)
            filing_key = filing_ids_map.get(t) or f"{t}_{ext_id}"
            _, created = score_and_persist_filing(
                session,
                document_id=doc.id,
                filing_key=filing_key,
                ticker=t,
                title=title,
                summary=summary,
                body=body,
                filing_type=filing_type,
                emitent_id=emitent_id,
                issuer_text=issuer_text,
                published_at=doc.published_at,
                published_at_tz=doc.published_at_tz,
                published_at_date_only=is_date_only_provenance(doc.published_at_tz, meta),
                event_url=event_url,
                body_source_url=body_source_url,
                scorer_version=scorer_version,
                registry_resolver=registry_resolver,
            )
            if created:
                counts["scores_created"] += 1
            else:
                counts["scores_existing"] += 1

    return counts


def score_filing_record(
    filing: FilingRecord,
    *,
    scorer_version: str = DEFAULT_SCORER_VERSION,
) -> RuleScoreEvaluation:
    """Convenience helper to evaluate a :class:`FilingRecord` without DB access."""
    return score_disclosure_text(
        title=filing.title,
        summary=filing.summary,
        body=filing.body,
        filing_type=filing.filing_type,
        scorer_version=scorer_version,
    )


__all__ = [
    "DEFAULT_SCORER_VERSION",
    "SCORER_NAME",
    "_LLM_ELIGIBLE_TYPES",
    "_NEGATIVE_PATTERNS",
    "_NEUTRAL_TYPES",
    "_POSITIVE_PATTERNS",
    "_TYPE_DEFAULTS",
    "DisclosureRegistryResolver",
    "RegistryResolution",
    "ResolutionStatus",
    "RuleScoreEvaluation",
    "RuleSource",
    "_apply_rule_score",
    "compute_disclosure_input_signature",
    "compute_trading_date",
    "resolve_disclosure_entity",
    "score_and_persist_filing",
    "score_disclosure_text",
    "score_edisclosure_documents",
    "score_filing_record",
]
