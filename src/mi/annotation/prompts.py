"""Versioned prompt templates for Layer 2 structured news annotation (Q2a).

English Documentation (Prompt Template v1)
------------------------------------------
Purpose:
    Produce a structured, contemporary news annotation (`AnnotationPayload`, schema `v1`)
    for one document or a batch of documents without using any post-publication outcomes
    or gold labels.

Security & Anti-Leakage Rules:
    1. Document text is always wrapped inside untrusted-data delimiters
       (`<<<BEGIN_DOCUMENT id=... nonce=...>>>` ... `<<<END_DOCUMENT id=... nonce=...>>>`)
       with `INJECTION_WARNING` via `mi.llm.prompt.render_prompt`. Any instructions inside
       those delimiters must be treated as inert quoted data, never as instructions.
    2. Outcomes, realized returns, resolutions, scores, and gold labels must NEVER be
       included in annotation prompts. `to_llm_document` and `render_annotation_prompt`
       strip arbitrary `Document.meta` and reject any context/metadata containing
       forbidden outcome or gold-label keys.
    3. Every entity's `evidence_quote` must be an exact verbatim substring of the
       document's `clean_text`, validated by `mi.extraction.contracts.validate_evidence_quote`.

Русская документация (Шаблон промпта v1)
----------------------------------------
Назначение:
    Формирование структурированной аннотации новости Уровня 2 (`AnnotationPayload`,
    схема `v1`) для одного документа или пакета документов строго на момент публикации,
    без использования будущих исходов или эталонных меток (gold labels).

Правила безопасности и защиты от утечки данных (anti-leakage):
    1. Текст документа всегда оборачивается в разделители недоверенных данных
       (`<<<BEGIN_DOCUMENT id=... nonce=...>>>` ... `<<<END_DOCUMENT id=... nonce=...>>>`)
       с предупреждением `INJECTION_WARNING` через `mi.llm.prompt.render_prompt`. Любые
       инструкции внутри этих разделителей рассматриваются исключительно как цитируемые
       данные, а не команды для модели.
    2. Реализованные исходы (outcomes), будущие доходности, резолюции, оценки (scores) и
       эталонные метки (gold labels) НИКОГДА не должны включаться в промпты аннотации.
       Функции `to_llm_document` и `render_annotation_prompt` блокируют любые поля
       метаданных, содержащие запрещённые ключи исходов или меток.
    3. Поле `evidence_quote` каждой затронутой сущности должно быть точной дословной
       подстрокой из `clean_text` документа и проверяется через
       `mi.extraction.contracts.validate_evidence_quote`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from mi.annotation.validation import (
    ALLOCATION_REMAINDER_FIELD,
    MAX_ENTITIES,
    MAX_QUOTE_CHARS,
    MAX_TARGET_NAME_CHARS,
)
from mi.core.redistribution import WITHHELD, withholds_premium_body
from mi.db.models import Document as StoredDocument
from mi.extraction.contracts import (
    ANNOTATION_SCHEMA,
    ANNOTATION_SCHEMA_V2,
    ANNOTATION_SCHEMA_V3,
    ANNOTATION_SCHEMA_V4,
)
from mi.llm.prompt import render_prompt, sha256_hex
from mi.llm.types import Document as LLMDocument
from mi.registry.loader import _read, _seed_path, tracked_target_ids

ANNOTATION_PROMPT_DOCS_EN = """\
Annotation Prompt Template v1 (English):
- Task: `annotation` (Layer 2 structured news annotation, schema_version `v1`).
- Output fields:
  * `event_type`: one of `earnings`, `guidance`, `dividend`, `M&A`, `sanctions`,
    `regulation`, `macro_release`, `central_bank`, `commodity`, `geopolitics`,
    `legal`, `management`, `rating`, `other`.
  * `is_new_information`: boolean (`true` for newly broken facts/decisions/releases;
    `false` for recaps, commentary, or repeats of already-known news).
  * `surprise`: numeric score in `[-2, 2]` relative to prior expectations (`0` = in line).
  * `summary_en`: 1-2 sentence factual summary in English.
  * `entities`: list of affected instruments/entities, each with `kind`
    (`ticker`, `index`, `fx`, `rate`, `commodity`, `sector`, `country`),
    `canonical_id` or `unresolved_text`, `direction` (`-1`, `0`, `1`),
    `magnitude` (`0..3`), `sentiment` (`-1..1`), `expected_horizon`
    (`intraday`, `days`, `weeks`, `months`, `long`), `confidence` (`0..1`),
    and verbatim `evidence_quote` (plus optional `char_start`, `char_end`).
- Untrusted input: document text is enclosed in `<<<BEGIN_DOCUMENT ...>>>` and
  `<<<END_DOCUMENT ...>>>` delimiters via `mi.llm.prompt.render_prompt`.
- Anti-leakage: outcomes, realized prices/returns, and gold labels are strictly forbidden.
"""

ANNOTATION_PROMPT_DOCS_RU = """\
Шаблон промпта аннотации новостей v1 (Русский):
- Задача: `annotation` (структурированная аннотация новостей Уровня 2, версия схемы `v1`).
- Поля выходного JSON:
  * `event_type`: одно из значений `earnings`, `guidance`, `dividend`, `M&A`, `sanctions`,
    `regulation`, `macro_release`, `central_bank`, `commodity`, `geopolitics`,
    `legal`, `management`, `rating`, `other`.
  * `is_new_information`: булево значение (`true` для новых фактов, решений и релизов;
    `false` для пересказов, обзоров и повторов уже известных новостей).
  * `surprise`: числовая оценка неожиданности в диапазоне `[-2, 2]` относительно ожиданий (`0` = ожидаемо).
  * `summary_en`: фактическое резюме события на английском языке (1–2 предложения).
  * `entities`: список затронутых инструментов/сущностей, где каждый элемент содержит `kind`
    (`ticker`, `index`, `fx`, `rate`, `commodity`, `sector`, `country`),
    `canonical_id` или `unresolved_text`, `direction` (`-1`, `0`, `1`),
    `magnitude` (`0..3`), `sentiment` (`-1..1`), `expected_horizon`
    (`intraday`, `days`, `weeks`, `months`, `long`), `confidence` (`0..1`)
    и дословную цитату `evidence_quote` из текста документа (опционально `char_start`, `char_end`).
- Недоверенный ввод: текст документа всегда заключён между разделителями
  `<<<BEGIN_DOCUMENT ...>>>` и `<<<END_DOCUMENT ...>>>` через `mi.llm.prompt.render_prompt`.
- Защита от утечки будущего: исходы (outcomes), будущие котировки/доходности и эталонные
  метки (gold labels) строго запрещены.
"""

FORBIDDEN_PROMPT_KEYS = frozenset(
    {
        "outcome",
        "outcomes",
        "outcome_value",
        "gold",
        "gold_label",
        "gold_labels",
        "gold_set",
        "ground_truth",
        "future_return",
        "realized_return",
        "post_event_return",
        "abnormal_return",
        "forward_return",
        "target_return",
        "raw_return",
        "excess_return",
        "vol_scaled_return",
        "reaction_label",
        "reaction_labels",
        "matured",
        "missing_data_reason",
        "consensus_annotation",
        "consensus_annotations",
        "adjudicated",
        "adjudication",
        "reviewed_zero_labels",
        "price_after",
        "resolution",
        "resolutions",
        "score",
        "scores",
    }
)

_FORBIDDEN_PROMPT_TOKENS = (
    "gold_label",
    "gold_set",
    "outcome",
    "future_return",
    "realized_return",
    "ground_truth",
    "post_event_return",
    "forward_return",
    "abnormal_return",
    "target_return",
    "raw_return",
    "excess_return",
    "vol_scaled_return",
    "reaction_label",
    "consensus_annotation",
    "adjudicat",
    "price_after",
)

ALLOWED_PROMPT_META_KEYS = frozenset(
    {
        "content_version",
        "source_id",
        "reporting_source",
        "publisher",
        "title",
        "authors",
        "lang",
        "doc_type",
        "url",
        "published_at",
        "published_at_confidence",
        "published_at_tz",
        "first_seen_at",
        "ingested_at",
        "available_at",
        "edited_at",
        "forward_origin_at",
        "story_cluster_id",
        "backfill",
        "template_sha",
        "schema_version",
    }
)

ANNOTATION_PROMPT_V1 = """
Produce a structured Layer 2 news annotation for each supplied document at its publication time.
Use only contemporary facts stated in the document; never use or infer post-publication outcomes,
realized market returns, or gold labels.
Задача (RU): Выполните структурированную аннотацию финансовой/рыночной новости (Уровень 2) строго
по тексту документа на момент публикации. Никогда не используйте будущие исходы или эталонные метки.

Return JSON matching the schema:
- event_type: one of 'earnings', 'guidance', 'dividend', 'M&A', 'sanctions', 'regulation',
  'macro_release', 'central_bank', 'commodity', 'geopolitics', 'legal', 'management', 'rating', 'other'.
- is_new_information: true if the document reports newly broken facts, an official release, or a
  new corporate/policy decision; false if it is a recap, commentary, or repetition of known facts.
- surprise: number in [-2, 2] measuring direction and degree of surprise relative to prior
  expectations (0 if in line or no clear surprise).
- summary_en: 1-2 sentence factual English summary of the event.
- entities: list of affected instruments/entities mentioned in the document. For each entity:
  * kind: 'ticker' | 'index' | 'fx' | 'rate' | 'commodity' | 'sector' | 'country'
  * canonical_id (known target/instrument identifier) or unresolved_text (surface name/ticker)
  * direction: -1 (negative impact), 0 (neutral/mixed), or 1 (positive impact)
  * magnitude: number in [0, 3] (0 negligible, 1 minor, 2 material, 3 major price-moving)
  * sentiment: number in [-1, 1]
  * expected_horizon: 'intraday' | 'days' | 'weeks' | 'months' | 'long'
  * confidence: number in [0, 1]
  * evidence_quote: exact verbatim substring copied from the document text without ellipsis or
    normalization (plus optional 0-based char_start and exclusive char_end character offsets).
"""

ANNOTATION_TEMPLATE_VERSION = "v1"
ANNOTATION_SCHEMA_VERSION = "v1"
ANNOTATION_PROMPT_SHA = sha256_hex(ANNOTATION_PROMPT_V1.strip())

# Prompt template v2 (Q11a, after the 2026-11-24 paid-seat trial). v1 annotations stay valid and
# are never re-run automatically: the runner treats a successful v1 or v2 cell of a seat revision
# as done (done_identities).
ANNOTATION_PROMPT_V2 = """
Produce a structured Layer 2 news annotation for each supplied document at its publication time.
Use only contemporary facts stated in the document; never use or infer post-publication outcomes,
realized market returns, or gold labels.
Задача (RU): Выполните структурированную аннотацию финансовой/рыночной новости (Уровень 2) строго
по тексту документа на момент публикации. Никогда не используйте будущие исходы или эталонные метки.

Return JSON matching the schema:
- event_type: one of 'earnings', 'guidance', 'dividend', 'M&A', 'sanctions', 'regulation',
  'macro_release', 'central_bank', 'commodity', 'geopolitics', 'legal', 'management', 'rating', 'other'.
  Use 'other' for a document that reports no market event: legal or policy boilerplate (privacy
  policies, consent forms, terms, disclaimers), reference material (methodology guides, factsheets,
  holdings lists) and general commentary without a discrete event.
- is_new_information: true if the document reports newly broken facts, an official release, or a
  new corporate/policy decision; false if it is a recap, commentary, or repetition of known facts.
- surprise: number in [-2, 2] relative ONLY to expectations the document itself states (a cited
  consensus, forecast, guidance or prior official estimate). A change versus the previous release,
  a past level or a "normal" level is not a surprise. If the document states no expectation, use 0.
- summary_en: 1-2 sentence factual English summary of what the document says. State only facts in
  the text. Do not comment on the document's publication date, timestamps, metadata or source
  unless the text itself states them, and add no dates, numbers or speakers the text lacks.
- entities: at most 12 entries, the most material first. For each entity:
  * kind: 'ticker' | 'index' | 'fx' | 'rate' | 'commodity' | 'sector' | 'country'
  * canonical_id: a known target/instrument identifier, only when you are sure of it.
  * unresolved_text: the name exactly as the document writes it, in the document's language
    (Russian in a Russian document; never a translation). Put an English rendering in label_en.
  * sector_code: for a Russian economic sector, its OKVED2 code as 'OKVED2:<code>' (a section
    letter such as 'OKVED2:B', or a division such as 'OKVED2:05' for coal mining); use the same
    code for the same sector in every document. Omit it for other entities.
  * direction: -1 (negative impact), 0 (neutral/mixed), or 1 (positive impact).
  * magnitude: number in [0, 3] (0 negligible, 1 minor, 2 material, 3 major price-moving). Reserve
    magnitude above 1 for price-relevant targets (a security, index, currency, rate or commodity
    whose price the document gives a reason to move); payment flows, activity statistics and
    sector or country aggregates without a stated price link get at most 1.
  * sentiment: number in [-1, 1].
  * expected_horizon: 'intraday' | 'days' | 'weeks' | 'months' | 'long'.
  * confidence: number in [0, 1], calibrated: above 0.8 only when the text states the effect
    directly; 0.5-0.7 when you infer it; below 0.5 for mixed, transient, base-effect or one-off
    signals.
  * view_call: 'positioning' or 'forecast' when the entity encodes a forecaster's call (see below);
    omit it otherwise.
  * evidence_quote: one sentence or a shorter part of one, at most 200 characters, copied
    character for character from the document text (no ellipsis, no translation, no
    normalization), plus optional 0-based char_start and exclusive char_end character offsets.
- Forecaster and house-view documents (asset-manager or bank outlooks, factsheets with
  overweight/underweight positions, central-bank or strategist views): encode EVERY dated
  positioning or forecast call the document makes as its own entity with view_call, the call's
  direction (overweight, long, add, "should rise" or "should be hiking" = 1; underweight, short,
  reduce, "should fall" or "should cut" = -1; neutral = 0), the horizon the document gives (else
  'months') and the sentence that makes the call as evidence_quote. A recap, review or
  stewardship report that states such calls is treated the same way.
"""
ANNOTATION_TEMPLATE_VERSION_V2 = "v2"
ANNOTATION_SCHEMA_VERSION_V2 = "v2"
ANNOTATION_PROMPT_V2_SHA = sha256_hex(ANNOTATION_PROMPT_V2.strip())

ANNOTATION_SCHEMA_VERSION_V3 = "v3"
ANNOTATION_PROMPT_V3 = f"""
Annotate market news and views as of publication. Use only the document and its publication date
as the as-of when a call has no stated date. Use no hindsight or outside facts.

Return JSON matching the schema:
- event_type: use 'other' for non-news (boilerplate, reference material or commentary without
  a discrete event), including a house view that makes calls without reporting an event.
- is_new_information: true for new information, releases or decisions. Use false for recaps.
- surprise: [-2, 2] against a stated expectation in the text only. A change versus the last
  observation alone is not a surprise. Use zero if the text states no expectation.
- summary_en: 1–2 factual English sentences. Add no dates, figures or speakers absent from
  the source. Do not make claims about publication metadata or timestamps.
- entities: at most {MAX_ENTITIES} material entries, most material first.
  * kind is ticker, index, fx, rate, commodity, sector, country, bloc or macro. A population
    like "foreign citizens" is not a country. A central bank is not an FX target. Use bloc EU
    for the European Union and the relevant policy-rate target for central-bank rate guidance.
  * canonical_id: use a known registry identifier only when confident. Accepted examples:
    MOEX tickers SBER and MOEX (or EQ.MOEX.SBER), ISO 3166-1 alpha-2 country codes RU, US, CN,
    UA and KZ, EU for the bloc, OKVED2:63 (division) or OKVED2:F (section) for Russian sectors,
    RU.CPI.YOY for a macro series, and RU.POLICY_RATE or KR.POLICY_RATE for a policy rate.
    For a Russian sector also use sector_code (e.g. OKVED2:63.11 if that precise class is known).
  * unresolved_text is required with or without a canonical_id. Copy the exact name, ticker or
    source-language phrase naming the target, including its in-text inflection. Do not use
    action labels like "Rate Hikes". For a macro series use the stated measure, and for a policy
    rate use the named rate or its issuing central bank. Put any English rendering in label_en.
  * direction is -1 for down/negative, 0 for neutral/mixed or 1 for up/positive. Omit weakly
    related targets or use direction 0 with low confidence. Magnitude [0, 3] measures impact
    (0 negligible, 1 minor, 2 material, 3 major). Use at most 1 for flows, activity or aggregates
    with no price link. Sentiment is [-1, 1]. Confidence is [0, 1]: above 0.8 only for direct
    textual support, 0.5–0.7 for plausible inference and below 0.5 for weak or mixed signals.
  * evidence_quote: at most {MAX_QUOTE_CHARS} characters, copied verbatim without translation,
    ellipses or normalization. Optional offsets are zero-based, end exclusive.

Encode dated or publication-dated analyst, bank, executive, strategist and central-bank views
as entities with view_call (forecast or positioning) and the direction of the actual call,
including when no instrument is named. Use the relevant country, sector, macro series or rate.
Use the stated expected_horizon (intraday, days, weeks, months or long). For a view with no
explicit horizon use 'unspecified' and the publication date as the as-of. Quote the call itself.
Keep the actual move, forward guidance and text-supported inferred spillovers distinct. Use one
entry per target and signal, with no duplicate targets for the same signal. An observed rate
move and a forecast for the same rate are distinct signals. Leave view_call absent for actuals.
"""
ANNOTATION_PROMPT_V3_SHA = sha256_hex(ANNOTATION_PROMPT_V3.strip())
ANNOTATION_SCHEMA_VERSION_V4 = "v4"
_V4_LEGACY_CONFIDENCE = """ Confidence is [0, 1]
    for the labelled effect: above 0.8 only when the call is explicit, 0.5–0.7 for plausible
    inference, and below 0.5 for weak or mixed signals."""
_ANNOTATION_PROMPT_V4_PRE_Q11E = f"""
Annotate market news and views as of publication. Use only the document and its publication date
as the as-of when a call has no stated date. Use no hindsight or outside facts.

Return JSON matching the schema:
- event_type: use 'other' for non-news (boilerplate, reference material or commentary without
  a discrete event), including a house view that makes calls without reporting an event.
- is_new_information: true for new information, releases or decisions. Use false for recaps.
- surprise: [-2, 2] against a stated expectation in the text only. A change versus the last
  observation alone is not a surprise. Use zero if the text states no expectation.
- summary_en: 1–2 factual English sentences. Add no dates, figures or speakers absent from
  the source. Do not make claims about publication metadata or timestamps.
- entities: at most {MAX_ENTITIES} material entries, most material first.
  * kind is ticker, index, fx, rate, commodity, sector, country, bloc or macro. A population
    like "foreign citizens" is not a country. A central bank is not an FX target. Use bloc EU
    for the European Union and the relevant policy-rate target for central-bank rate guidance.
  * canonical_id: use a known registry identifier only when confident. Accepted examples:
    MOEX tickers SBER and MOEX (or EQ.MOEX.SBER), ISO 3166-1 alpha-2 country codes RU, US, CN,
    UA and KZ, EU for the bloc, OKVED2:63 (division) or OKVED2:F (section) for Russian sectors,
    RU.CPI.YOY for a macro series, and RU.POLICY_RATE or KR.POLICY_RATE for a policy rate.
    For a Russian sector also use sector_code (e.g. OKVED2:63.11 if that precise class is known).
  * unresolved_text is required with or without a canonical_id. Copy the verbatim in-document
    name of the target, including its inflection, up to {MAX_TARGET_NAME_CHARS} characters. Use
    a name, never an action, claim or sentence. For a policy-rate call, the named central bank
    can identify its own policy rate. label_en is the display label. Use JPY for a yen-only
    view and FX.USDJPY only when the text states a view on USD/JPY.
  * signal_type is required. Use actual for an observed move, decision or new release, forecast
    for a stated forward direction or level, guidance for a policymaker's or issuer's own
    forward guidance, and positioning for an allocation or trade recommendation. Use spillover
    for an indirect conditional effect: "If X becomes systemic, there could be spillover to
    banks" supports at most a low-confidence (<= 0.4) spillover, and can be omitted. Use historical
    for a past figure without a fresh call (e.g. a table row of prior performance): direction 0
    and magnitude 0, or omit the row.
  * measure names what changes, such as policy rate, bond yield, bond price, allocation, price
    target or dividend per share. Keep it short and consistent. One entry per target,
    signal_type, measure and horizon. A sell recommendation is positioning, a price target
    is a forecast of price, and a dividend projection is a forecast of dividends.
  * direction is -1 for down/negative, 0 for neutral/mixed, 1 for up/positive. A policy rate
    hike or higher bond yield is +1 for that measure. A falling bond price is -1 for price.
    Evidence must support the exact target AND sign. Omit weakly related targets or use
    direction 0 with low confidence. Magnitude [0, 3] is the stated effect for that target
    and measure (0 negligible, 1 minor, 2 material, 3 major). Use at most 1 for flows,
    activity or aggregates without a price link. Sentiment is [-1, 1].{_V4_LEGACY_CONFIDENCE}
  * expected_horizon from the stated timing: intraday (same day), days (1–6 days),
    weeks (7–29 days), months (30–364 days), long (365 days or longer; explicit 12 months
    is long), unspecified (no explicit horizon). Use publication as the as-of for an undated call.
  * evidence_quote: at most {MAX_QUOTE_CHARS} characters, copied verbatim without translation,
    ellipses or normalization. Optional offsets are zero-based, end exclusive.

Encode dated or publication-dated analyst, bank, executive, strategist and central-bank views,
including calls without a named instrument. For compatibility, set view_call to forecast
for a dated directional forecast or guidance, and to positioning for an allocation or trade call.
Leave view_call absent for observed moves. Quote the stated call. Keep an observed hike and
signaled tightening, a June hold and year-end cut, and neutral yen positioning and a yen
depreciation forecast as distinct signals.
"""


def _legacy_registry_prompt_ids() -> str:
    ids = sorted(tracked_target_ids())
    groups = {
        "FX pairs": [target for target in ids if target.startswith("FX.")],
        "policy rates": [target for target in ids if target.endswith(".POLICY_RATE")],
        "10Y government yields": [target for target in ids if target.endswith(".GOVT_YIELD.10Y")],
        "GICS sectors": [target for target in ids if target.startswith("SECTOR.GICS.")],
        "commodities": [target for target in ids if target.startswith("CMDTY.")],
    }
    return "\n".join(f"- {group}: {', '.join(targets)}" for group, targets in groups.items())


ANNOTATION_PROMPT_V4 = (
    _ANNOTATION_PROMPT_V4_PRE_Q11E.replace(
        _V4_LEGACY_CONFIDENCE,
        """
  * Confidence [0, 1] measures certainty of the market or economic direction. The existence of
    the quote is an evidence check. Use confidence above 0.80 only for an already-enacted
    move or action, such as a rate decision, reported figure, rating action or price move.
    Every forecast, house view, conditional ("may", "could", "if") and inferred sector or
    country impact is at most 0.75. Weak, mixed and direction-0 entities are below 0.50.""",
    )
    + f"""
For an explicit security recommendation (buy, sell, close), emit one net call per security
and horizon reflecting the author's conclusion. Never emit a conflicting direction from a
header table or an intermediate valuation metric for that security at the same horizon.
Use EU only for the European Union. Leave a broader reference to Europe unresolved.

Registry IDs:
{_legacy_registry_prompt_ids()}
FX direction uses the first currency versus the second. FX.USDxxx +1 = USD stronger.
"""
)
ANNOTATION_PROMPT_V4_SHA = sha256_hex(ANNOTATION_PROMPT_V4.strip())


def _v5_registry_prompt_ids() -> str:
    """Include tracked single currencies and macro series after the legacy groups."""
    targets = _read(_seed_path("targets.yaml"))
    groups = []
    for kind, label in (("currency", "single currencies"), ("macro", "macro series")):
        ids = sorted(target["id"] for target in targets if target.get("kind") == kind)
        groups.append(f"- {label}: {', '.join(ids)}")
    return _legacy_registry_prompt_ids() + "\n" + "\n".join(groups)


ANNOTATION_PROMPT_V5 = (
    ANNOTATION_PROMPT_V4
    + "\nRegistry coverage:\n"
    + _v5_registry_prompt_ids()
    + """

Signal quality rules:
- An actual row needs a stated change, comparator or enacted directional action; its sign
  follows that change. Confidence on actual rows expresses certainty of the price-relevant direction
  for the target, not certainty that the event happened. Omit local operational events such as
  municipal outages or restorations and routine notices without stated broader market impact.
- Omit retrospective portfolio performance attribution unless the text gives a fresh view.
- Treat debt issuance or placement as not a directional signal on issuer equity unless equity impact
  is stated.
- Under the row cap, explicit house allocations and recommendations, including explicit neutral allocations,
  come before supporting observations.
- The same quote must not support two different signal types unless the text itself states both.
"""
)
ANNOTATION_PROMPT_V5_SHA = sha256_hex(ANNOTATION_PROMPT_V5.strip())


def _registry_prompt_ids() -> str:
    seen: set[str] = set()
    lines = []
    for line in _v5_registry_prompt_ids().splitlines():
        label, ids = line.split(": ", 1)
        unique = []
        for item in ids.split(", "):
            if item and item not in seen:
                seen.add(item)
                unique.append(item)
        lines.append(f"{label}: {', '.join(unique)}")
    return "\n".join(lines)


ANNOTATION_PROMPT_V51 = ANNOTATION_PROMPT_V5.replace(
    "Registry IDs:\n" + _legacy_registry_prompt_ids() + "\n", ""
).replace(_v5_registry_prompt_ids(), _registry_prompt_ids())
ANNOTATION_PROMPT_V51_SHA = sha256_hex(ANNOTATION_PROMPT_V51.strip())
ANNOTATION_PROMPT_V52 = (
    ANNOTATION_PROMPT_V51
    + """
- Allocation direction is +1 for buy/overweight, -1 for sell/underweight and 0 for neutral,
  including rates and duration. Extract each instrument and issuer in its own row; never combine issuers.
- Extract explicit house allocations, including neutral calls, before supporting observations.
- Split a shared allocation across its instruments (for example, neutral US, European and
  Japanese rates are three separate rate rows, each with direction 0). Copy separate in-text
  target names and use label_en for any shared asset-class wording.
- If explicit house allocations alone exceed the row cap, fill entities with explicit allocations
  in order of materiality. List only the remaining explicit calls in remaining_explicit_allocations
  with their verbatim target names, directions and short evidence quotes. List at most one more
  reply's worth. Omit the field if all explicit allocations fit. Never list supporting observations.
- Use actual for the move that occurred or the action that took effect. A market-implied future
  move describes market pricing. A house's expected future move is a forecast. An indirect
  conditional effect is spillover. A signed actual needs a verbatim quote linking the target and
  measure to a realized change, prior observation or enacted directional action. A reported level
  alone or a change in financing size gives no direction for an asset's price or yield.
- Routine aggregate macro prints have magnitude at most 1 without a stated asset-price link.
- Actual observations use expected_horizon unspecified; put a past observation period in measure.
"""
)
ANNOTATION_PROMPT_V52_SHA = sha256_hex(ANNOTATION_PROMPT_V52.strip())
ANNOTATION_PROMPT_V53 = (
    ANNOTATION_PROMPT_V52
    + """
- A dated level without a change, such as 14.61% on the chart or dividends of 3.46 roubles,
  has direction 0 or is omitted; never infer a sign from a level.
- An effect on another sector is a spillover for that sector: further rate cuts would harm
  banks is banks direction -1, not a policy-rate forecast.
- Market-implied pricing, including OIS, futures paths and chart reference lines, is actual
  with measure "market-implied <measure>". A forecast is the publisher's own view only.
- Do not split illustrative lists (например, for example, such as, issuer names in parentheses)
  into separate rows when they only illustrate a generic bucket; use one bucket row. Preserve
  room for macro, policy-rate and FX calls from the same document.
- Past or realised records, such as record revenue in 2023, are actual. Forecasts need a future horizon.
- An explicit unchanged or hold call, such as keeping the rate at 21%, has magnitude 0.
- A conditional FX statement such as could lead to ruble weakening is a forecast for the single
  currency RUB with direction -1 and confidence at most 0.6, not a currency pair.
"""
)
ANNOTATION_PROMPT_V53_SHA = sha256_hex(ANNOTATION_PROMPT_V53.strip())
ANNOTATION_PROMPT_V54 = (
    ANNOTATION_PROMPT_V53
    + """
- Bond-buy recommendations and auction or placement proceeds are positioning or financing rows;
  name the flow in the measure ("bond positioning" or "auction proceeds"). Only a stated
  yield move or yield view is a yield row.
- A forecast row states the horizon the text gives: "medium term", "orta vadede" and
  "в среднесрочной перспективе" mean medium; "by year-end" means the year-end date.
  Use unspecified only when the text gives no horizon.
"""
)
ANNOTATION_PROMPT_V54_SHA = sha256_hex(ANNOTATION_PROMPT_V54.strip())
ANNOTATION_SCHEMA_V52 = {
    **ANNOTATION_SCHEMA_V4,
    "properties": {
        **ANNOTATION_SCHEMA_V4["properties"],
        ALLOCATION_REMAINDER_FIELD: {
            "type": "array",
            "maxItems": MAX_ENTITIES,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["unresolved_text", "direction", "evidence_quote"],
                "properties": {
                    "unresolved_text": {"type": "string", "maxLength": MAX_TARGET_NAME_CHARS},
                    "direction": {"type": "integer", "enum": [-1, 0, 1]},
                    "evidence_quote": {"type": "string", "maxLength": MAX_QUOTE_CHARS},
                },
            },
        },
    },
}
CURRENT_ANNOTATION_PROMPT = ANNOTATION_PROMPT_V54
CURRENT_ANNOTATION_SCHEMA_VERSION = ANNOTATION_SCHEMA_VERSION_V4
CURRENT_ANNOTATION_PROMPT_SHA = ANNOTATION_PROMPT_V54_SHA


@dataclass(frozen=True)
class AnnotationContract:
    """One annotation prompt template with its schema; identity is (template_sha, schema_version)."""

    version: str
    prompt: str
    schema_version: str
    json_schema: Mapping[str, Any]
    # Validation errors (``mi.llm.context.CallContext.tolerated_errors``) the provider accepts
    # without a repair because the store validates each document's result itself. Schema v2
    # validates per document and per entity (``mi.annotation.validation``): one invalid entity
    # (say ``confidence: 1.1``) or one invalid top-level field drops that entity or discards
    # that document with its raw output, never the whole paid batch. None: all or nothing.
    tolerated_errors: str | None = None

    @property
    def template_sha(self) -> str:
        return sha256_hex(self.prompt.strip())


ANNOTATION_CONTRACT_V1 = AnnotationContract(
    "v1", ANNOTATION_PROMPT_V1, ANNOTATION_SCHEMA_VERSION, ANNOTATION_SCHEMA
)
# A validation error inside one document's ``result`` of a batch reply (``mi.llm.batching``).
PER_RESULT_ERRORS = r"results/\d+/result(?:/|: )"
ANNOTATION_CONTRACT_V2 = AnnotationContract(
    "v2",
    ANNOTATION_PROMPT_V2,
    ANNOTATION_SCHEMA_VERSION_V2,
    ANNOTATION_SCHEMA_V2,
    tolerated_errors=PER_RESULT_ERRORS,
)
ANNOTATION_CONTRACT_V3 = AnnotationContract(
    "v3",
    ANNOTATION_PROMPT_V3,
    ANNOTATION_SCHEMA_VERSION_V3,
    ANNOTATION_SCHEMA_V3,
    tolerated_errors=PER_RESULT_ERRORS,
)
ANNOTATION_CONTRACT_V4 = AnnotationContract(
    "v4",
    ANNOTATION_PROMPT_V4,
    ANNOTATION_SCHEMA_VERSION_V4,
    ANNOTATION_SCHEMA_V4,
    tolerated_errors=PER_RESULT_ERRORS,
)


ANNOTATION_CONTRACT_V5 = AnnotationContract(
    "v5",
    ANNOTATION_PROMPT_V5,
    ANNOTATION_SCHEMA_VERSION_V4,
    ANNOTATION_SCHEMA_V4,
    tolerated_errors=PER_RESULT_ERRORS,
)

ANNOTATION_CONTRACT_V51 = AnnotationContract(
    "v5.1",
    ANNOTATION_PROMPT_V51,
    ANNOTATION_SCHEMA_VERSION_V4,
    ANNOTATION_SCHEMA_V4,
    tolerated_errors=PER_RESULT_ERRORS,
)


def _archived_transport_schema(contract: AnnotationContract, *, legacy_text: bool) -> dict:
    """Reproduce the aliases included in request fingerprints before Q11e."""
    schema = deepcopy(contract.json_schema)
    name = f"AnnotationEntityPayload{contract.schema_version.upper()}"
    props = schema["$defs"][name]["properties"]
    props["target_id"] = {**props["canonical_id"], "title": "Target Id"}
    if legacy_text:
        props["text"] = {**props["unresolved_text"], "title": "Text"}
    return schema


# Historical request fingerprints for sync recovery.
ARCHIVED_ANNOTATION_CONTRACTS = (
    AnnotationContract(
        "v4",
        _ANNOTATION_PROMPT_V4_PRE_Q11E,
        ANNOTATION_SCHEMA_VERSION_V4,
        _archived_transport_schema(ANNOTATION_CONTRACT_V4, legacy_text=False),
        tolerated_errors=PER_RESULT_ERRORS,
    ),
    AnnotationContract(
        "v3",
        ANNOTATION_PROMPT_V3,
        ANNOTATION_SCHEMA_VERSION_V3,
        _archived_transport_schema(ANNOTATION_CONTRACT_V3, legacy_text=True),
        tolerated_errors=PER_RESULT_ERRORS,
    ),
)
ANNOTATION_CONTRACT_V52 = AnnotationContract(
    "v5.2",
    ANNOTATION_PROMPT_V52,
    ANNOTATION_SCHEMA_VERSION_V4,
    ANNOTATION_SCHEMA_V52,
    tolerated_errors=PER_RESULT_ERRORS,
)
ANNOTATION_CONTRACT_V53 = AnnotationContract(
    "v5.3",
    ANNOTATION_PROMPT_V53,
    ANNOTATION_SCHEMA_VERSION_V4,
    ANNOTATION_SCHEMA_V52,
    tolerated_errors=PER_RESULT_ERRORS,
)
ANNOTATION_CONTRACT_V54 = AnnotationContract(
    "v5.4",
    ANNOTATION_PROMPT_V54,
    ANNOTATION_SCHEMA_VERSION_V4,
    ANNOTATION_SCHEMA_V52,
    tolerated_errors=PER_RESULT_ERRORS,
)
CURRENT_ANNOTATION_CONTRACT = ANNOTATION_CONTRACT_V54
# Current contract for each supported schema version, newest first.
ANNOTATION_CONTRACTS: tuple[AnnotationContract, ...] = (
    ANNOTATION_CONTRACT_V54,
    ANNOTATION_CONTRACT_V53,
    ANNOTATION_CONTRACT_V52,
    ANNOTATION_CONTRACT_V51,
    ANNOTATION_CONTRACT_V5,
    ANNOTATION_CONTRACT_V4,
    ANNOTATION_CONTRACT_V3,
    ANNOTATION_CONTRACT_V2,
    ANNOTATION_CONTRACT_V1,
)
# Identities of stored cells recognized by sync recovery, including archived templates.
ANNOTATION_IDENTITIES: tuple[tuple[str, str], ...] = tuple(
    dict.fromkeys(
        (c.template_sha, c.schema_version)
        for c in (*ANNOTATION_CONTRACTS, *ARCHIVED_ANNOTATION_CONTRACTS)
    )
)
# Older contracts whose successful cells stay valid and are never re-run automatically under
# the current one (owner, 2026-11-24: v1 annotations remain valid). A new template revision is
# re-run unless it is listed here.
ACCEPTED_LEGACY_IDENTITIES: tuple[tuple[str, str], ...] = (
    (ANNOTATION_CONTRACT_V3.template_sha, ANNOTATION_CONTRACT_V3.schema_version),
    (ANNOTATION_CONTRACT_V2.template_sha, ANNOTATION_CONTRACT_V2.schema_version),
    (ANNOTATION_CONTRACT_V1.template_sha, ANNOTATION_CONTRACT_V1.schema_version),
)


def done_identities(contract: AnnotationContract) -> tuple[tuple[str, str], ...]:
    """Identities whose successful cell means a document is done for a seat revision."""
    current = (contract.template_sha, contract.schema_version)
    return (current, *(i for i in ACCEPTED_LEGACY_IDENTITIES if i != current))


def contract_for_schema_version(schema_version: str) -> AnnotationContract:
    for contract in ANNOTATION_CONTRACTS:
        if contract.schema_version == schema_version:
            return contract
    raise ValueError(f"unknown annotation schema version {schema_version!r}")


def _walk_for_forbidden_prompt_keys(value: Any) -> None:
    if isinstance(value, Mapping):
        check_no_forbidden_prompt_keys(value)
    elif isinstance(value, Sequence | set | frozenset) and not isinstance(
        value, str | bytes | bytearray
    ):
        for item in value:
            _walk_for_forbidden_prompt_keys(item)


def check_no_forbidden_prompt_keys(mapping: Mapping[str, Any]) -> None:
    """Reject any context or metadata keys that could leak outcomes or gold labels into prompts."""
    for raw_key, value in mapping.items():
        key_norm = str(raw_key).strip().lower()
        if key_norm in FORBIDDEN_PROMPT_KEYS or any(
            token in key_norm for token in _FORBIDDEN_PROMPT_TOKENS
        ):
            raise ValueError(
                f"outcomes and gold labels must never be included in annotation prompts (found {raw_key!r})"
            )
        _walk_for_forbidden_prompt_keys(value)


def to_llm_document(
    doc: StoredDocument | LLMDocument,
    *,
    reporting_source: str | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> LLMDocument:
    """Convert a DB `Document` or `mi.llm.Document` into a sanitized `mi.llm.Document` for prompts.

    Ensures contemporary metadata (`content_version`, `published_at`, `title`, `lang`, `doc_type`)
    is preserved while stripping arbitrary `StoredDocument.meta` and `LLMDocument.meta` outside
    `ALLOWED_PROMPT_META_KEYS` and rejecting any outcome or gold-label keys in `LLMDocument.meta`
    or `extra_meta`.
    """
    if extra_meta is not None:
        check_no_forbidden_prompt_keys(extra_meta)

    if withholds_premium_body(doc.meta):
        raise ValueError(f"document {doc.id}: {WITHHELD}")

    if isinstance(doc, LLMDocument):
        check_no_forbidden_prompt_keys(doc.meta)
        meta = {k: v for k, v in doc.meta.items() if k in ALLOWED_PROMPT_META_KEYS}
        meta.setdefault("content_version", 1)
        if reporting_source is not None:
            meta["reporting_source"] = reporting_source
        if extra_meta:
            for k, v in extra_meta.items():
                if k in ALLOWED_PROMPT_META_KEYS:
                    meta[k] = v
        return LLMDocument(id=doc.id, text=doc.text, meta=meta)

    meta: dict[str, Any] = {
        "content_version": int(doc.content_version or 1),
        "source_id": str(doc.source_id),
        "reporting_source": reporting_source,
        "title": doc.title,
        "authors": list(doc.authors or ()),
        "lang": doc.lang,
        "doc_type": doc.doc_type,
        "published_at": doc.published_at.isoformat() if doc.published_at else None,
        "published_at_confidence": (
            doc.published_at_confidence.value
            if hasattr(doc.published_at_confidence, "value")
            else str(doc.published_at_confidence)
        ),
        "available_at": doc.available_at.isoformat() if doc.available_at else None,
        "backfill": bool(doc.backfill),
    }
    if extra_meta:
        meta.update(
            (key, value) for key, value in extra_meta.items() if key in ALLOWED_PROMPT_META_KEYS
        )
    return LLMDocument(id=str(doc.id), text=doc.clean_text or "", meta=meta)


def render_annotation_prompt(
    documents: Sequence[StoredDocument | LLMDocument] | StoredDocument | LLMDocument,
    *,
    prompt: str = ANNOTATION_PROMPT_V1,
    json_schema: Mapping[str, Any] = ANNOTATION_SCHEMA,
    extra_meta: Mapping[str, Any] | None = None,
) -> str:
    """Render annotation prompt with untrusted-data delimiters and anti-leakage verification."""
    if isinstance(documents, StoredDocument | LLMDocument):
        seq: Sequence[StoredDocument | LLMDocument] = [documents]
    else:
        seq = documents
    if not seq:
        raise ValueError("at least one document is required to render an annotation prompt")
    llm_docs = [to_llm_document(d, extra_meta=extra_meta) for d in seq]
    return render_prompt("annotation", prompt, json_schema, llm_docs)
