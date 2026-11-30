"""Worth-annotating triage: an LLM stage before paid annotation (Q11a, owner amendment A).

A cheap triage seat (``task: triage`` in ``etc/annotation_panel.yaml``; default
``triage-claude-haiku-5-5`` on the Anthropic API seat, alternative ``triage-gpt-6-luna``; both
ship ``mode: off``) reads a bounded lead excerpt of each document with its title, source slug,
doc_type, lang and length, and returns ``worth_annotating``, a ``doc_class``, a one-sentence
``reason`` and a ``confidence``.

Every decision is stored durably in ``annotation_triage`` per document revision, seat and prompt
version, skips included: the raw batch reply in ``extraction_runs(task='annotation_triage')``, the
per-document raw output on the decision, and the paid call ids in its provenance (usage and USD
in the call log and the cost ledger). Text skips and full-text holds use ``stage = 'prefilter'``
and require no model call. Boilerplate keyword hits are stored as features of every record.

The LLM task name is ``annotation_triage``: the extraction pipeline already owns task ``triage``
(``mi.extraction.pipeline``, a different schema), and the call log and ``extraction_runs`` keep
the two apart.

A paid triage call is replayed like a paid annotation call (``mi.annotation.sync_recovery``): a
worker killed between the call and its storage leaves the reply in the call log, and the next
run stores those decisions from it before selecting documents, so a decision is never lost and
bought again; documents of a paid triage call whose outcome is unknown are held meanwhile. The
selection policy the inputs were rendered under is archived with the call
(``caller.triage_policy``) and reused by the replay, whatever its age; a request whose replies
were all rejected is stored as failed decisions keeping its last reply's per-document items, as
the live path stores it.

A triage seat sends any tail below five documents (Q11a Round 3): its whole remaining backlog,
or its whole remaining allowance (a weekly cap or ``--limit`` leaving fewer than five). Triage is
cheap and gates every paid annotation, so a lone document is never left undecided.
"""

from __future__ import annotations

import enum
import logging
import re
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Annotated, Any

from pydantic import Field, StringConstraints, ValidationError
from sqlalchemy import Engine, and_, case, exists, func, literal, not_, or_, select, text
from sqlalchemy.orm import Session

from mi.annotation.selection import (
    DEFAULT_MIN_CHARS,
    FRONT_MATTER_PREFIX,
    PREFILTER_SCHEMA_VERSION,
    PREFILTER_VERSION,
    REASON_AWAITING_FULL_TEXT,
    REASON_TITLE_ONLY,
    SHORT_RELEASE_FIGURE,
    STRIP_CHARS,
    TELEGRAM_SOURCE_ID_PREFIX,
    TELEGRAM_URL_PREFIXES,
    SelectionPolicy,
    document_features,
    has_synthesized_title,
    in_triage_audit_sample,
    prefilter_reason,
    triage_audit_sample_sql,
)
from mi.collectors.premium import awaiting_premium_full_text
from mi.core.redistribution import redistributable_body, withholds_premium_body
from mi.db.events import record_event
from mi.db.models import AnnotationTriage, Document, ExtractionRun, Source
from mi.extraction.contracts import Output
from mi.extraction.store import input_signature
from mi.llm.prompt import canonical_json, sha256_hex
from mi.llm.types import Document as LLMDocument
from mi.llm.types import Provenance

logger = logging.getLogger(__name__)

TRIAGE_TASK = "annotation_triage"
TRIAGE_PROMPT_VERSION = "triage-v8"


class TriageDocClass(enum.StrEnum):
    NEWS = "news"
    ANALYSIS = "analysis"
    FORECAST_OR_HOUSE_VIEW = "forecast_or_house_view"
    DATA_RELEASE = "data_release"
    FILING = "filing"
    BOILERPLATE = "boilerplate"
    STUB = "stub"
    OTHER = "other"


class TriagePayload(Output):
    """One triage decision (schema ``mi.annotation.triage/1``)."""

    worth_annotating: bool
    doc_class: TriageDocClass
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    confidence: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


TRIAGE_SCHEMA = {"$id": "mi.annotation.triage/1", **TriagePayload.model_json_schema()}
TRIAGE_SCHEMA_VERSION = "mi.annotation.triage/1"

TRIAGE_PROMPT_V1 = """
Decide whether each supplied document is worth a full market-news annotation by a paid model.
You see the title, source slug, document type, language, total length and the first part of the
text only. Judge only from what is shown; do not use outside knowledge of later events.
Задача (RU): Определите, стоит ли полноценно аннотировать документ (рыночные новости и аналитика).

Return JSON matching the schema:
- worth_annotating: true for substantive market, economic, policy or company content: news,
  analysis or commentary, central-bank or official releases, data releases, filings, forecasts,
  house views and positioning (overweight/underweight), and recap, review or stewardship reports
  that carry views or engagements. false for legal or site boilerplate (privacy policies, consent
  forms, cookie notices, terms, disclaimers), headline-only stubs with no body, navigation or
  error pages, and content with no market, economic or policy relevance.
- doc_class: one of 'news', 'analysis', 'forecast_or_house_view', 'data_release', 'filing',
  'boilerplate', 'stub', 'other'.
- reason: one sentence explaining the decision.
- confidence: number in [0, 1], your calibrated confidence in worth_annotating.
"""
TRIAGE_PROMPT_V2 = (
    TRIAGE_PROMPT_V1
    + """
A self-contained short release with a concrete figure, decision or dated call is worth
annotating even if brief. A stub lacks a usable body and must have worth_annotating=false.
Routine diplomatic or foreign-ministry rhetoric, greetings, sports, charity and
non-economic social or medical items are negatives unless the text gives a concrete
market, economic or policy development.
"""
)
TRIAGE_PROMPT_V3 = (
    TRIAGE_PROMPT_V2
    + """
Classify a data_release as the originating publication of a measured figure, such as an
official CPI release. A downstream commentary or recurring market monitor discussing releases,
prices or yields is analysis. Use forecast_or_house_view when the lead primarily states an
outlook, target, recommendation or allocation call.
Cite a concrete fact visible in the supplied lead in reason. Use only figures shown there.
For a stub, cite the lack of a usable lead. Apply the same economic materiality threshold to
an outage and its restoration. Reject vague political talk without a concrete measure,
decision or call.
"""
)
TRIAGE_PROMPT_V4 = (
    TRIAGE_PROMPT_V3
    + """
Mark municipal utility outages and restorations, routine airport restrictions, broker IT,
custody or office operational notices, and personality or lifestyle profiles as
worth_annotating=false unless the lead states a concrete, material market, economic or policy
development. Apply the same threshold to a disruption and the return to normal operations.
"""
)
TRIAGE_PROMPT_V5 = (
    TRIAGE_PROMPT_V4
    + """
Default to worth_annotating=true when visible text supports a plausible material market,
economic, policy or named-issuer implication. Brevity alone is never a reason to reject;
short wires carrying macro, policy or fiscal news are yes.
Exclude routine broker/bank client notices (changing custody or storage bank, payment details,
order-submission instructions; изменение места хранения валюты/ценных бумаг, реквизиты для зачисления,
подача поручений), local service outage or restoration notices, accidents and local incidents,
and routine launches, unless the text establishes a broader market impact. A named bank or
generic sanctions risk alone does not establish impact.
Financial-press columns analysing a consumer or luxury company's revenue, unit sales, exports
or strategy are analysis, not lifestyle, and worth annotating.
Classify by main purpose: data_release only for the originating agency, ministry or central-bank
publication of the series; news for wire or newspaper coverage, even citing official statistics;
analysis for market monitors, broker bond monitors and interpretive commentary even when opening
bullets report auction results or macro figures; forecast_or_house_view when the publisher's own
target, recommendation or allocation is central; stub only for headline-only items with no body
paragraph; rejected general-news wires about accidents, incidents or routine disruptions are other.
"""
)
TRIAGE_PROMPT_V6 = (
    TRIAGE_PROMPT_V5.replace(
        "confidence: number in [0, 1], your calibrated confidence in worth_annotating.",
        "confidence: number in [0, 1], your calibrated probability that your worth_annotating "
        "verdict (true or false) is correct.",
    )
    + """
SEC or regulatory filing notices containing only filer metadata and bare item headings
(such as Item 8.01 Other Events and Item 9.01 Financial Statements and Exhibits) with no
substantive body are worth_annotating=false, doc_class=stub.
Static governance documents, including constitutions, charters, bylaws, articles of association,
corporate governance statements, depositary or brokerage terms and regulations, are
worth_annotating=false, doc_class=boilerplate, unless they announce a material change such as
new terms changing fees, limits or rights, a restructuring, or a change of control.
Committee minutes or notices only approving or announcing publication of a consultation, without
its results or proposals, are worth_annotating=false, doc_class=other.
Excluded client notices about custody or storage bank changes, payment details or order-submission
instructions have doc_class=boilerplate.
When a research note's central content is the publisher's own buy, sell or hold call, target price
or allocation, use doc_class=forecast_or_house_view, even if most of the text is analysis.
Identifiable financing with execution terms (amount, coupon or yield, tenor, ISIN, placement or
tap result) is worth_annotating=true.
"""
)
TRIAGE_PROMPT_V7 = (
    TRIAGE_PROMPT_V6
    + """
A specific named issuer's issue, additional issue or tap, placement, offering, book-building or
auction with an execution term (amount, coupon or yield, price such as 100% of par or 100% от
номинала, tenor or maturity, ISIN, rating or order-book dates) is worth_annotating=true,
doc_class=news, even inside client order-submission instructions. Exclude client notices only
when generic how-to or account notices lack a specific issuer offering.
Exclude philanthropy, lifestyle and personality pieces, including pledges, donations and executive
profiles, are worth_annotating=false, doc_class=other, unless they state a concrete business,
market or policy implication for a named issuer or market.
A house buy/sell/hold call, target price, entry levels (покупка от уровней) or investment thesis
(Основная идея: ставка на) on a named security in the title, first paragraph, sidebar, summary
table (including when extraction splits lines) or conclusion means doc_class=forecast_or_house_view,
even when most of the body reviews results.
Decide worth_annotating and doc_class from text only, never the feed or source name. Identical
text must get the identical verdict and class.
"""
)
TRIAGE_PROMPT = (
    TRIAGE_PROMPT_V7
    + """
A newspaper or wire report of an auction result, data release or official statistic (such as
"Минфин удовлетворил заявки на ОФЗ" or "annual CPI exceeded 7%") is doc_class=news,
or doc_class=data_release when it is the official release itself, not analysis.
A social, housing or political feature teaser with no concrete figure, policy decision or market
move (such as a housing-shortage and eviction feature) is worth_annotating=false, doc_class=other.
"""
)
TRIAGE_TEMPLATE_SHA = sha256_hex(TRIAGE_PROMPT.strip())
PREFILTER_TEMPLATE_SHA = sha256_hex(
    canonical_json(
        {
            "version": PREFILTER_VERSION,
            "rule": "minimum length after a separate headline, or a figure at the default floor or below",
            "figure_pattern": SHORT_RELEASE_FIGURE,
        }
    )
)

AWAITING_FULL_TEXT_SHA = sha256_hex(REASON_AWAITING_FULL_TEXT + "/1")


# --- inputs -------------------------------------------------------------------------------------


# Require recognizable front matter, scanning at most this many characters.
_LEAD_SCAN_CHARS = 20_000
_BLOCK_END = re.compile(r"(?<=\S)\n[^\S\n]*\n")
_NONSPACE = re.compile(r"\S")
_FRONT_HEADING = re.compile(
    r"^(?:table of contents|contents|glossary(?: and abbreviations)?|abbreviations|"
    r"disclaimer|legal disclaimer|copyright|distribution notice|translation notice|title page|"
    r"содержание|оглавление|глоссарий|отказ от ответственности)\b",
    re.I,
)


def _lead_blocks(scan: str, start: int = 0) -> Iterator[tuple[int, str]]:
    """Yield blocks with their original offsets from a right-stripped scan."""
    # The archived detector ended a block only when a blank line followed a
    # nonspace character and a newline. Consume the first such blank line.
    for end in _BLOCK_END.finditer(scan, start):
        block = scan[start : end.start()].lstrip()
        # The archived matcher merged a one-character block with its successor.
        if len(block) == 1:
            continue
        yield end.start() - len(block), block
        start = end.end()
    block = scan[start:].lstrip()
    if block:
        yield len(scan) - len(block), block


def _old_lead(body: str, limit: int) -> tuple[str, int, bool]:
    """The original v5 renderer, retained for recovery of archived requests."""
    blocks = _lead_blocks(body[:_LEAD_SCAN_CHARS].rstrip())
    _, first = next(blocks, (0, ""))
    if not _FRONT_HEADING.match(first):
        return body[:limit], 0, False
    for offset, value in blocks:
        if _FRONT_HEADING.match(value) or re.match(
            r"^(?:this (?:document|publication|material)|all rights reserved|"
            r"for (?:informational|distribution) purposes|[A-Z]{2,8}:)",
            value,
            re.I,
        ):
            continue
        return body[offset : offset + limit], offset, False
    return body[:limit], 0, True


_FRONT_HEADING_LINE = re.compile(
    r"(?:table of contents|contents|glossary(?: and abbreviations)?|abbreviations|"
    r"disclaimer|legal disclaimer|copyright|distribution notice|translation notice|title page|"
    r"содержание|оглавление|глоссарий|отказ от ответственности)\s*[:.]?",
    re.I,
)
_FRONT_BLOCK = re.compile(
    r"(?:this (?:document|publication|material) is not investment advice\.?|"
    r"for information only\.?|this (?:document|publication|material) (?:is|was|has been) "
    r"(?:provided|prepared|intended|for) [^.\n]*(?:informational purposes|investment advice)[^.\n]*"
    r"(?:\.\s*and is not investment advice)?\.?|"
    r"(?:©|copyright\s+(?:19|20)\d{2}\b)[^.\n]*(?:\.\s*all rights reserved)?"
    r"(?:\.\s*not for distribution[^.\n]*)?\.?|all rights reserved\.?|"
    r"not for distribution\b[^.\n]*\.?|for (?:informational|distribution) purposes\b[^.\n]*\.?)",
    re.I,
)
_GLOSSARY_ENTRY = re.compile(r"^[A-ZА-ЯЁ]{2,8}\s*(?:[:—–-])\s*[^\n]+$")
_TITLE_YEAR = re.compile(r"(?:19|20)\d{2}")


def _title_page_end(scan: str) -> int:
    """Find the title-page form feed with the same offsets as the archived matcher."""
    if "\f" not in scan:
        return 0
    first_end = scan.find("\n", 0, 121)
    if first_end < 3:
        return 0
    start = first_end + 1
    title_end = 0
    # A date may follow up to five short title lines. Search once per candidate
    # date line for a year, then take the last form feed on the line or in the
    # whitespace after it. Long date lines cost only linear work.
    for _ in range(6):
        newline = scan.find("\n", start)
        end = len(scan) if newline == -1 else newline
        year = _TITLE_YEAR.search(scan, start, end)
        if year:
            next_text = _NONSPACE.search(scan, end)
            stop = next_text.start() if next_text else len(scan)
            title_end = max(title_end, scan.rfind("\f", year.end(), stop) + 1)
        if newline == -1 or not 1 <= end - start <= 120:
            break
        start = end + 1
    return title_end


def _toc_entry(line: str) -> bool:
    """Recognize a page-numbered entry with a linear scan of its suffix."""
    end = len(line.rstrip())
    digit_start = end
    while digit_start and line[digit_start - 1].isdigit():
        digit_start -= 1
    if digit_start == end:
        return False
    separator_end = len(line[:digit_start].rstrip())
    separator_start = separator_end
    while separator_start and line[separator_start - 1] == ".":
        separator_start -= 1
    spaces = digit_start - separator_end
    dots = separator_end - separator_start
    return (spaces >= 2 or dots >= 2) and 2 <= len(line[:separator_start].rstrip()) <= 100


def _expanded_v5_lead(body: str, limit: int) -> tuple[str, int, bool]:
    """Reconstruct the earlier v5 block detector for archived call recovery."""
    scan = body[:_LEAD_SCAN_CHARS]
    title_end = _title_page_end(scan)
    truncated = len(body) > len(scan)
    scan = scan.rstrip()
    blocks = _lead_blocks(scan)

    def front(value: str) -> bool:
        lower = value.lower()
        lines = [line.strip() for line in value.splitlines() if line.strip()]
        publication = lower.startswith(("this document ", "this publication ", "this material "))
        return bool(
            _FRONT_HEADING.match(value)
            or (publication and ("informational purposes" in lower or "investment advice" in lower))
            or lower.startswith(
                (
                    "©",
                    "copyright",
                    "all rights reserved",
                    "not for distribution",
                    "for informational purposes",
                    "for distribution purposes",
                )
            )
            or (lines and all(_toc_entry(line) for line in lines))
            or (len(lines) >= 2 and all(_GLOSSARY_ENTRY.match(line) for line in lines))
        )

    if not title_end:
        _, first = next(blocks, (0, ""))
        if not front(first):
            return body[:limit], 0, False
    for offset, block in blocks:
        if offset < title_end:
            continue
        if truncated and offset + len(block) == len(scan):
            break
        if not front(block):
            return body[offset : offset + limit], offset, False
    return body[:limit], 0, True


def _q11k_lead(body: str, limit: int, *, previous_v5: bool = False) -> tuple[str, int, bool]:
    scan = body[:_LEAD_SCAN_CHARS]
    title_end = _title_page_end(scan)
    truncated = len(body) > len(scan)
    if not previous_v5 and truncated and not body.startswith(("\n", "\r\n"), len(scan)):
        # Keep every complete line inside the scan and discard a clipped last line.
        scan = scan[: scan.rfind("\n") + 1]
    scan = scan.rstrip()
    skipped = bool(title_end)
    glossary = False
    for block_offset, block in _lead_blocks(scan, 0 if previous_v5 else title_end):
        if previous_v5:
            # Reproduce the original block cutoff only when matching an archived input.
            if block_offset < title_end:
                continue
            if truncated and block_offset + len(block) == len(scan):
                break
        lines = [
            line for line in re.finditer(r"[^\n]+", block) if previous_v5 or line.group().strip()
        ]
        glossary_block = len(lines) >= 2 and all(
            _GLOSSARY_ENTRY.fullmatch(line.group().strip()) for line in lines
        )
        for line in lines:
            value = line.group().strip()
            heading = bool(_FRONT_HEADING_LINE.fullmatch(value))
            if heading:
                glossary = value.lower().startswith(("glossary", "abbreviations", "глоссарий"))
            if (
                heading
                or (
                    len(value) <= 500
                    and (
                        _FRONT_BLOCK.fullmatch(value)
                        or all(_FRONT_BLOCK.fullmatch(part.strip()) for part in value.split(". "))
                    )
                )
                or _toc_entry(value)
                or ((glossary or glossary_block) and _GLOSSARY_ENTRY.fullmatch(value))
            ):
                skipped = True
                continue
            if not skipped:
                return body[:limit], 0, False
            offset = block_offset + line.start() + len(line.group()) - len(line.group().lstrip())
            return body[offset : offset + limit], offset, False
    return body[:limit], 0, skipped


# Headings may be preceded by a running page header on the same or preceding line.
_Q11M_HEADING = re.compile(
    r"(?:table of contents|contents(?:\s+page)?|in this\s+issue|glossary(?: and abbreviations)?|"
    r"abbreviations|acronyms|disclaimer|legal disclaimer|important information|"
    r"copyright|distribution notice|translation notice|title page|отказ от ответственности|"
    r"содержание|оглавление|сокращения|глоссарий|"
    r"içindekiler(?: tablosu)?(?: ve kısaltmalar)?|kısaltmalar|başlıca terimler)",
    re.I,
)
_SENTENCE = re.compile(r"[.!?](?:[”’\"»)]*)?(?:\s|$)")
_Q11M_SECTION_NUMBER = r"(?:(?:(?:Статья|Раздел|§)\s*)?\d+(?:\.\d+)*)"
_Q11M_ROMAN_SECTION = r"(?-i:[IVXLCDM]+)\."
_Q11M_SECTION = re.compile(rf"^(?:{_Q11M_SECTION_NUMBER}\.|{_Q11M_ROMAN_SECTION})\s+", re.I)
# Try each contiguous run of dotted initials only at its start.
_Q11M_INITIALS = re.compile(
    r"^(?:[A-ZА-ЯЁ]\.\s+)+(?=[A-ZА-ЯЁ])|\b(?<![A-ZА-ЯЁ]\.)(?:[A-ZА-ЯЁ]\.){2,}(?=\s+[A-ZА-ЯЁ])"
)
_Q11M_COMPANY_NAME = re.compile(r"(?:[A-ZÇĞİÖŞÜА-ЯЁ][\w&]*\s+){1,4}(?:Pty\.\s+Ltd\.|Pty\.|Ltd\.)")
_Q11M_MARKET = re.compile(
    r"(?<![\d.,])\d[\d.,]*%|\b[A-Z]{2,}/[A-Z]{2,}\s+[-+]?\d|"
    r"(?<!\S)[\w/]+\s+[-+]?\d+[.,]\d+\s+[-+]?\d+[.,]\d+|"
    r"[$€£¥₽]\s*\d+[.,]\d+|"
    r"\b(?i:\d{1,2}[YM]|RUONIA|SOFR|EURIBOR|LIBOR|MosPRIME|Brent|WTI|ОФЗ)\s+[-+]?\d+[.,]\d+"
)
_Q11M_TERMS = re.compile(
    r"\b(?:issuer|isin|amount|coupon|yield|tenor|target price|price target)\s*:|"
    r"^issuer\s+\S|^isin\s+[A-Z]{2}[A-Z0-9]{9}\d\b|"
    r"\b(?:amount|coupon|yield|tenor|target price|price target|TP|цель|целевая цена)\s+(?:[A-Z]{3}\s+)?\d|"
    r"\b(?:эмитент|объ[её]м(?:\s+выпуска)?|срок(?:\s+обращения)?|(?:ставка\s+)?купона?|доходность)\s*:|"
    r"\b(?:upgraded|downgraded|reiterated|initiated)\s+(?:to|at|with)\s+(?:buy|sell|hold)\b|"
    r"—\s*(?:buy|sell|hold|покупать|продавать|держать)\b",
    re.I,
)
_Q11P_CURRENCY_SYMBOL = r"[$€£¥₽]"
_Q11P_CURRENCY_UNIT = rf"(?:USD|EUR|GBP|JPY|RUB|руб\.?|{_Q11P_CURRENCY_SYMBOL})"
_Q11P_UNIT_SCALE = r"(?:billion|million|mln|bn|mn|m|b|млрд|млн|трлн|тыс)"
_Q11P_SCALED_CURRENCY = (
    rf"(?:{_Q11P_CURRENCY_UNIT}\s*{_Q11P_UNIT_SCALE}|{_Q11P_UNIT_SCALE}\s*{_Q11P_CURRENCY_UNIT})"
)
_Q11P_PRICE_LABEL = r"(?:(?:target|current)\s+price|price\s+target|(?:целевая|текущая)\s+цена)"
_Q11P_SUMMARY_SEPARATOR = r"\s*(?:[,:=–—-]\s*)?"
_Q11P_SUMMARY_TERMS = re.compile(
    r"\b(?:покупка\s+от\s+уровн(?:я|ей)|основная\s+идея\s*:\s*ставка\s+на)\b|"
    # Extraction can split a price label from its value.
    rf"\b{_Q11P_PRICE_LABEL}\b(?=\s*(?:[,:(]|$))|"
    # TOC titles can end in an infinitive, such as "No obligation to sell".
    rf"\b(?:{_Q11P_PRICE_LABEL}|(?<!\bto\s)(?:buy|sell|hold)|покупать|продавать|держать|target|TP|цель|"
    rf"share\s+price|last\s+(?:close|price)|цена\s+акци[ий])\b{_Q11P_SUMMARY_SEPARATOR}"
    rf"(?:(?:{_Q11P_CURRENCY_UNIT}|\(\s*{_Q11P_CURRENCY_UNIT}\s*\))"
    rf"{_Q11P_SUMMARY_SEPARATOR})?[-+]?\d|"
    rf"{_Q11P_CURRENCY_SYMBOL}\s*[-+]?\d|"
    # TOC titles can contain a bare code in parentheses, such as (USD).
    rf"(?:,\s*{_Q11P_CURRENCY_UNIT}|(?<!\w){_Q11P_SCALED_CURRENCY}"
    rf"|\(\s*(?:{_Q11P_SCALED_CURRENCY}|{_Q11P_CURRENCY_SYMBOL})\s*\))\s*[-+]?\d",
    re.I,
)
_Q11M_DISCLAIMER = re.compile(
    r"(?:настоящ(?:ий|ее|ая) (?:материал|документ|обзор|отч[её]т|презентация|публикация) "
    r"(?:(?:подготовлен[ао]?|предназначен[ао]?|предоставлен[ао]?) "
    r"(?:исключительно |только )?в информационных целях|"
    r"носит (?:исключительно )?информационный характер|"
    r"не является (?:инвестиционной рекомендацией|инвестиционным советом))|"
    r"исключительно в информационных целях|"
    r"this (?:document|publication|material|report|presentation|(?:marketing )?communication) "
    r"(?:is|was|has been) (?:(?:provided|prepared|intended|distributed) )?"
    r"(?:only |solely )?for (?:informational purposes|institutional investors)(?: only)?)\.?",
    re.I,
)
# The label must end before the whitespace so a padded figure cannot hide a preposition.
_Q11M_PAGE_SUFFIX = r"(?<!\bto)(?<!\bдо)\s+\d{1,3}(?:-\d{1,3})?"
_Q11M_PAGE_ROW = re.compile(rf"[^:—–\n]{{1,149}}[^\s:—–]{_Q11M_PAGE_SUFFIX}", re.I)
_Q11M_NUMBERED_PAGE_ROW = re.compile(
    rf"(?:{_Q11M_SECTION_NUMBER}\.?|{_Q11M_ROMAN_SECTION}|Schedule\s+\d+)"
    rf"\s+\S(?:[^\n]{{0,139}}\S)?{_Q11M_PAGE_SUFFIX}",
    re.I,
)
_Q11P_NUMERIC_CELL = re.compile(r"[-+]?\d+(?:[.,]\d+)?%?")
_Q11M_ISSUE_ENTRY = re.compile(r"^\d{1,3}\s+[^\d\s]")
# Keep the v5 glossary matcher unchanged for archived inputs.
_Q11M_GLOSSARY_ENTRY = re.compile(
    r"(?:[A-ZÇĞİÖŞÜА-ЯЁ]{2,8}|(?:[A-Za-zÇĞİÖŞÜçğıöşüА-Яа-яЁё]\.){2,}|bps)"
    r"\s*[:—–-]\s*[^\n]+"
)
_Q11M_GLOSSARY_ROW = re.compile(
    r"(?:[A-ZÇĞİÖŞÜА-ЯЁ]{2,8}|(?:[A-ZÇĞİÖŞÜА-ЯЁ]\.){2,})(?:\s+[A-ZÇĞİÖŞÜА-ЯЁ]|$)"
)
_Q11M_STAMP = re.compile(r"PUBLIC|\uf026.*|\uf0e3.*|\S+\.docx\s+\d{1,2}\s+[A-Z]+\s+\d{4}", re.I)
_Q11M_APPROVAL = re.compile(
    r"(?:approved by the board\b|утверждено приказом\b|\d{1,2}\s+\S[^\n]{0,200}\bonaylanmıştır\.?$)",
    re.I,
)
_Q11M_TRANSLATION = re.compile(r"Belgenin orijinal metninin tercümeleri", re.I)
_Q11M_TRANSLATION_LINE = re.compile(r"\btercüme|\bingilizce versiyon", re.I)


def _q11m_heading(
    values: list[str], index: int, *, v6_q11m: bool = False
) -> tuple[str | None, int]:
    value = values[index].rstrip(":.")
    if v6_q11m and re.fullmatch(r"contents\s+page", value.rsplit("|", 1)[-1].strip(), re.I):
        return None, 1
    if (
        value.lower() == "in this"
        and index + 1 < len(values)
        and values[index + 1].rstrip(":.").lower() == "issue"
    ):
        return "issue", 2
    match = _Q11M_HEADING.fullmatch(value.rsplit("|", 1)[-1].strip())
    if not match:
        return None, 1
    word = match.group().lower().replace("\u0307", "").replace("ı", "i")
    if word.startswith("in this"):
        return "issue", 1
    if word.endswith(" ve kisaltmalar"):
        return "toc_glossary", 1
    if word.startswith(
        ("glossary", "abbreviation", "acronym", "глосс", "сокращ", "kisalt", "başlica terimler")
    ):
        return "glossary", 1
    if word in {
        "disclaimer",
        "legal disclaimer",
        "important information",
        "copyright",
        "distribution notice",
        "translation notice",
        "title page",
        "отказ от ответственности",
    }:
        return "disclaimer", 1
    return "toc", 1


def _q11m_disclaimer(value: str, *, v6_q11m: bool = False) -> bool:
    # Require an explicit legal purpose or audience when recognizing publication language.
    return (
        len(value) <= 500
        and (
            _FRONT_BLOCK.fullmatch(value)
            or all(
                _FRONT_BLOCK.fullmatch(part) or _Q11M_DISCLAIMER.fullmatch(part)
                for part in map(str.strip, value.split(". "))
            )
        )
        and not _q11m_market(value, v6_q11m=v6_q11m)
    )


def _q11m_sentence(value: str, *, continued: bool = False) -> bool:
    # Ignore numbering and initials. A wrapped sentence can finish with a single word.
    clean = _Q11M_INITIALS.sub("", _Q11M_SECTION.sub("", value))
    return bool(_SENTENCE.search(clean) and (continued or len(clean.split()) >= 2))


def _q11m_market(value: str, *, v6_q11m: bool = False) -> bool:
    # Preserve unusually long lines unless the scanner recognizes explicit TOC leaders.
    return len(value) > 1000 or bool(
        _Q11M_MARKET.search(value)
        or _Q11M_TERMS.search(value)
        or (not v6_q11m and _Q11P_SUMMARY_TERMS.search(value))
    )


def _q11m_front_prefix(values: list[str], *, v6_q11m: bool = False) -> int | None:
    """Locate an opening marker, optionally after one running page header."""
    for i, value in enumerate(values[:2]):
        market = _q11m_market(value, v6_q11m=v6_q11m)
        if (
            _q11m_heading(values, i, v6_q11m=v6_q11m)[0]
            or _q11m_disclaimer(value, v6_q11m=v6_q11m)
            or (_Q11M_TRANSLATION.match(value) and not market)
        ):
            return i
        if len(value) > 150 or _q11m_sentence(value) or market:
            break
    return None


def _q11m_values(block: str) -> list[str]:
    return [value for line in block.splitlines() if (value := line.strip())]


def _q11m_glossary_block(values: list[str], *, v6_q11m: bool = False) -> bool:
    return len(values) >= 2 and all(
        _Q11M_GLOSSARY_ENTRY.fullmatch(value) and not _q11m_market(value, v6_q11m=v6_q11m)
        for value in values
    )


def _q11m_approval(value: str) -> bool:
    return len(value) <= 300 and bool(_Q11M_APPROVAL.match(value))


def _q11m_cover_marker(value: str) -> bool:
    return value.upper() == "PUBLIC" or _q11m_approval(value)


def _q11m_cover_has_body(values: list[str], *, v6_q11m: bool = False) -> bool:
    values = [value for value in values if not _q11m_approval(value)]
    for i, value in enumerate(values):
        if _q11m_market(value, v6_q11m=v6_q11m):
            return True
        if not _q11m_sentence(value, continued=i > 0):
            continue
        if len(values) > 1 and _Q11M_COMPANY_NAME.fullmatch(value):
            # A standalone name in a cover can end in a period. Preserve headlines
            # and company names that complete a line of possible prose.
            previous = values[i - 1] if i else ""
            if len(previous.split()) < 2 or _SENTENCE.search(previous):
                continue
        return True
    return False


def _q11m_cover_end(
    blocks: list[tuple[int, str]], *, after_title: bool = False, v6_q11m: bool = False
) -> int:
    """Find a title block corroborated by an adjacent run of cover or front-matter blocks."""
    marker_end = 0
    seen_title = False
    for index, (_, block) in enumerate(blocks):
        values = _q11m_values(block)
        if _q11m_front_prefix(values, v6_q11m=v6_q11m) is not None or _q11m_glossary_block(
            values, v6_q11m=v6_q11m
        ):
            return index
        if _q11m_cover_has_body(values, v6_q11m=v6_q11m):
            break
        if _q11m_cover_marker(values[0]):
            if index or after_title:
                marker_end = index + 1
        elif seen_title:
            break
        else:
            seen_title = True
    return marker_end


def _q11m_toc_leader(value: str) -> bool:
    # Suffix checks stay linear even when the input contains long runs of dots or digits.
    label = value.rstrip("0123456789-‐–").rstrip()
    return label.endswith("....") or (value[-1:].isdigit() and label.endswith(("..", " .")))


def _q11m_issue_has_blurbs(values: list[str], start: int, *, v6_q11m: bool = False) -> bool:
    if start == len(values) or not _Q11M_ISSUE_ENTRY.match(values[start]):
        return False
    for i in range(start, len(values)):
        value = values[i]
        if _q11m_toc_leader(value) or _q11m_heading(values, i, v6_q11m=v6_q11m)[0]:
            return False
        if _q11m_sentence(value, continued=i > start):
            return True
    return False


def _q11p_data_row(value: str) -> bool:
    cells = value.split()
    return (
        len(cells) >= 3
        and all(_Q11P_NUMERIC_CELL.fullmatch(cell) for cell in cells[-2:])
        and any(_Q11P_NUMERIC_CELL.fullmatch(cell) for cell in cells[:-2])
    )


def _q11p_undotted_run(values: list[str], *, opening: bool = False) -> int:
    """Count leading entries with strictly increasing decimal page numbers."""
    previous_page = 0
    for i, value in enumerate(values):
        if (
            not _Q11M_PAGE_ROW.fullmatch(value)
            or _q11m_sentence(value)
            or _q11m_market(value)
            or _q11m_toc_leader(value)
            or _q11p_data_row(value)
        ):
            return i
        page_token = value.rsplit(maxsplit=1)[1]
        if not page_token.isdecimal():
            return i
        page = int(page_token)
        if page <= previous_page or (opening and i == 0 and page > 20):
            return i
        previous_page = page
    return len(values)


def _q11p_table_follows(values: list[str], run_end: int, next_block: str) -> bool:
    # The data row can start the table or follow its column headings.
    following = values[run_end : run_end + 2]
    if len(following) < 2:
        following.extend(_q11m_values(next_block)[: 2 - len(following)])
    return any(_q11p_data_row(value) for value in following)


def _lead(body: str, limit: int, *, v6_q11m: bool = False) -> tuple[str, int, bool, list[str]]:
    scan = body[:40_000]
    if len(body) > len(scan) and not body.startswith(("\n", "\r\n"), len(scan)):
        scan = scan[: scan.rfind("\n") + 1]
    scan = scan.rstrip()
    blocks = list(_lead_blocks(scan))
    kinds: list[str] = []

    def add(kind: str) -> None:
        if kind not in kinds:
            kinds.append(kind)

    def lead_at(at: int) -> tuple[str, int, bool, list[str]]:
        if not v6_q11m and at and "toc" in kinds:
            end = body.find("\n", at)
            heading = body[at:end] if end >= 0 else ""
            previous_block = body[:at].rstrip().split("\n\n")[-1]
            if (
                heading
                and heading in body[: min(at, 500)].splitlines()
                and ("copyright" in previous_block.lower() or "©" in previous_block)
            ):
                next_at = end + 1
                if body[next_at : next_at + 1].strip():
                    at = next_at
        return body[at : at + limit], at, False, kinds if at else []

    if not blocks:
        return lead_at(0)
    first_values = _q11m_values(blocks[0][1])
    first_front = _q11m_front_prefix(
        first_values, v6_q11m=v6_q11m
    ) is not None or _q11m_glossary_block(first_values, v6_q11m=v6_q11m)
    mode = None
    toc_needs_entries = False
    title_end = _title_page_end(scan)
    if title_end:
        following_values = _q11m_values(scan[title_end:])
        title_front = following_values and (
            _q11m_front_prefix(following_values, v6_q11m=v6_q11m) is not None
            or _q11m_cover_marker(following_values[0])
        )
        if not title_front or _q11m_cover_has_body(_q11m_values(scan[:title_end]), v6_q11m=v6_q11m):
            title_end = 0
    if title_end:
        add("cover")
        blocks = list(_lead_blocks(scan, title_end))
        blocks = blocks[_q11m_cover_end(blocks, after_title=True, v6_q11m=v6_q11m) :]
    elif not first_front:
        cover_end = _q11m_cover_end(blocks, v6_q11m=v6_q11m)
        if (
            not v6_q11m
            and not cover_end
            and len(blocks) >= 2
            and _TITLE_YEAR.search(first_values[-1])
            and not _q11m_cover_has_body(first_values)
        ):
            # Infer an unheaded TOC only between a dated cover and a data table.
            values = _q11m_values(blocks[1][1])
            run_end = _q11p_undotted_run(values, opening=True)
            next_block = blocks[2][1] if len(blocks) >= 3 else ""
            if run_end >= 3 and _q11p_table_follows(values, run_end, next_block):
                cover_end = 1
                mode = "toc"
                toc_needs_entries = True
        if not cover_end:
            return lead_at(0)
        add("cover")
        if mode == "toc":
            add("toc")
        blocks = blocks[cover_end:]

    for block_index, (offset, block) in enumerate(blocks):
        values = []
        offsets = []
        for line in block.splitlines(keepends=True):
            value = line.strip()
            if value:
                values.append(value)
                offsets.append(offset + len(line) - len(line.lstrip()))
            offset += len(line)
        if _q11m_glossary_block(values, v6_q11m=v6_q11m):
            add("glossary")
            mode = "glossary"
            continue

        i = _q11m_front_prefix(values, v6_q11m=v6_q11m) or 0
        candidate = None
        leaders = [_q11m_toc_leader(value) for value in values]
        block_has_toc = any(leaders) or bool(_Q11M_NUMBERED_PAGE_ROW.fullmatch(values[0]))
        undotted_run_end = 0
        if not v6_q11m and mode == "toc" and not block_has_toc:
            run_end = _q11p_undotted_run(values)
            next_block = blocks[block_index + 1][1] if block_index + 1 < len(blocks) else ""
            if run_end >= 3 and (
                toc_needs_entries or _q11p_table_follows(values, run_end, next_block)
            ):
                undotted_run_end = run_end
        block_has_glossary = False
        translation = False
        while i < len(values):
            value = values[i]
            kind, heading_lines = _q11m_heading(values, i, v6_q11m=v6_q11m)
            if kind == "issue":
                entries = values
                entry_start = i + heading_lines
                if entry_start == len(values) and block_index + 1 < len(blocks):
                    entries = _q11m_values(blocks[block_index + 1][1])
                    entry_start = 0
                if _q11m_issue_has_blurbs(entries, entry_start, v6_q11m=v6_q11m):
                    # A magazine's article previews are part of its original lead.
                    return lead_at(offsets[i] if any(kind != "cover" for kind in kinds) else 0)
                kind = "toc"
            if kind:
                mode = kind
                toc_needs_entries = kind == "toc"
                block_has_toc |= kind == "toc"
                block_has_glossary |= kind == "glossary"
                translation = False
                if kind == "toc_glossary":
                    add("toc")
                    add("glossary")
                else:
                    add(kind)
                candidate = None
                i += heading_lines
                continue
            market = _q11m_market(value, v6_q11m=v6_q11m)
            translation = bool(
                (
                    _Q11M_TRANSLATION.match(value)
                    or (translation and _Q11M_TRANSLATION_LINE.search(value))
                )
                and not market
            )
            if translation or _q11m_disclaimer(value, v6_q11m=v6_q11m):
                add("disclaimer")
                mode = "disclaimer"
                candidate = None
                i += 1
                continue
            glossary_layout = block_has_glossary or mode == "toc_glossary"
            if _Q11M_STAMP.fullmatch(value):
                # Carry a leading classification stamp with a body page. Footers
                # can clear an unresolved start only inside a front-matter layout.
                if i == 0 and len(values) > 1 and value.upper() == "PUBLIC":
                    candidate = 0
                elif block_has_toc or glossary_layout:
                    candidate = None
                i += 1
                continue

            next_value = values[i + 1] if i + 1 < len(values) else ""
            next_leader = bool(next_value and leaders[i + 1])
            glossary = mode in ("glossary", "toc_glossary")
            continues = bool(
                next_value
                and next_value[0].islower()
                and not (glossary and _Q11M_GLOSSARY_ENTRY.fullmatch(next_value))
            )
            wrapped_entry = (
                mode == "toc"
                and (
                    next_leader
                    or (
                        not v6_q11m
                        and bool(_Q11M_PAGE_ROW.fullmatch(next_value))
                        and block_has_toc
                        and (i + 2 == len(values) or bool(_Q11M_PAGE_ROW.fullmatch(values[i + 2])))
                        and not _q11m_sentence(value)
                    )
                )
                and (_Q11M_SECTION.match(value) or (not v6_q11m and len(value) < 160))
                and not _Q11M_SECTION.match(next_value)
                and not market
            )
            # Complete prose can precede a dotted row. Internal periods and
            # explicit section numbering also occur in wrapped titles.
            if (
                wrapped_entry
                and next_leader
                and not v6_q11m
                and value.rstrip('”’"»)').endswith((".", "!", "?"))
                and not _Q11M_SECTION.match(value)
            ):
                wrapped_entry = not _q11m_sentence(value)
            if kinds and (
                leaders[i]
                or (mode == "toc" and (wrapped_entry or (len(value) > 1000 and _toc_entry(value))))
            ):
                # A leader on the row itself can outweigh punctuation or market cues in its label.
                block_has_toc |= wrapped_entry
                toc_needs_entries = False
                candidate = None
                i += 1
                continue
            if glossary and _Q11M_GLOSSARY_ENTRY.fullmatch(value) and not market:
                candidate = None
                i += 1
                continue

            start = i if candidate is None else candidate
            if (
                market
                or (not v6_q11m and mode == "toc" and _q11p_data_row(value))
                or _q11m_sentence(value, continued=candidate is not None)
                or (
                    value.endswith(":")
                    and len(value.split()) >= 6
                    and mode == "toc"
                    and not wrapped_entry
                )
            ):
                return lead_at(offsets[start])
            # Undelimited rows need evidence in this block. An undotted page row
            # after an unresolved heading needs explicit section numbering as well.
            toc_row = (
                mode == "toc"
                and (block_has_toc or i < undotted_run_end)
                and not continues
                and _Q11M_PAGE_ROW.fullmatch(value)
                and (candidate is None or _Q11M_NUMBERED_PAGE_ROW.fullmatch(value))
            )
            glossary_row = (
                glossary
                and glossary_layout
                and not continues
                and "|" not in value
                and not value.endswith(".")
                and _Q11M_GLOSSARY_ROW.match(value)
            )
            page_number = (
                value.isdecimal()
                and (mode == "toc" or glossary)
                and (candidate is None or (block_has_toc if mode == "toc" else glossary_layout))
            )
            if toc_row or glossary_row or page_number:
                if toc_row:
                    toc_needs_entries = False
                candidate = None
            elif mode != "toc" and not glossary:
                return lead_at(offsets[start])
            else:
                candidate = start
            i += 1

        # Mixed TOC and glossary columns can span several blocks of bare labels.
        # In other contexts, keep unresolved text rather than assuming it is front matter.
        if candidate is not None and mode != "toc_glossary":
            return lead_at(offsets[candidate])

    return body[:limit], 0, bool(kinds), kinds


def triage_document(
    doc: Document,
    *,
    source_slug: str | None,
    policy: SelectionPolicy,
    legacy: bool = False,
    original_v5: bool = False,
    expanded_v5: bool = False,
    previous_v5: bool = False,
    v5_q11k: bool = False,
    v6_q11m: bool = False,
) -> LLMDocument:
    """The bounded triage input: a lead excerpt plus title, source slug, doc_type, lang and length.

    The owner policy applies to the current document body."""
    if withholds_premium_body(doc.meta):
        raise ValueError(f"document {doc.id}: premium body withheld from model providers")
    body = doc.clean_text or ""
    kinds: list[str] = []
    if legacy:
        excerpt, offset, front_only = body[: policy.lead_chars], 0, False
    elif original_v5:
        excerpt, offset, front_only = _old_lead(body, policy.lead_chars)
    elif expanded_v5:
        excerpt, offset, front_only = _expanded_v5_lead(body, policy.lead_chars)
    elif previous_v5:
        excerpt, offset, front_only = _q11k_lead(body, policy.lead_chars, previous_v5=True)
    elif v5_q11k:
        excerpt, offset, front_only = _q11k_lead(body, policy.lead_chars)
    else:
        excerpt, offset, front_only, kinds = _lead(body, policy.lead_chars, v6_q11m=v6_q11m)
    meta = {
        "content_version": int(doc.content_version or 1),
        "title": doc.title,
        "source": source_slug,
        "doc_type": doc.doc_type,
        "lang": doc.lang,
        "text_chars": len(body),
        "excerpt_chars": len(excerpt),
        "truncated": len(excerpt) < len(body),
        "published_at": doc.published_at.isoformat() if doc.published_at else None,
    }
    if not legacy:
        meta.update(
            lead_offset=offset,
            lead_skipped="front_matter" if offset else None,
            front_matter_only=front_only,
        )
    if kinds:
        meta["lead_skip_kinds"] = kinds
    return LLMDocument(id=str(doc.id), text=excerpt, meta=meta)


def _input_signature(llm_doc: LLMDocument, template_sha: str) -> str:
    meta = {**llm_doc.meta, "template": template_sha}
    # Keep the review diagnostics in the rendered block and stored input metadata.
    meta.pop("lead_skip_kinds", None)
    return input_signature(LLMDocument(id=llm_doc.id, text=llm_doc.text, meta=meta))


# --- storage ------------------------------------------------------------------------------------


def _source_slugs(session: Session, docs: Sequence[Document]) -> dict[uuid.UUID, str]:
    ids = {d.source_id for d in docs}
    if not ids:
        return {}
    return dict(session.execute(select(Source.id, Source.slug).where(Source.id.in_(ids))).all())


def record_prefilter_skip(
    session: Session, doc: Document, *, reason: str, policy: SelectionPolicy
) -> AnnotationTriage:
    """Record an ineligible revision and the reason it was held or skipped."""
    body = doc.clean_text or ""
    features = {**document_features(doc.url, doc.title, body, policy), "prefilter_reason": reason}
    signature = sha256_hex(
        canonical_json([str(doc.id), int(doc.content_version or 1), doc.text_sha256, len(body)])
    )
    row = AnnotationTriage(
        document_id=doc.id,
        content_version=int(doc.content_version or 1),
        text_sha256=doc.text_sha256,
        stage="prefilter",
        prompt_version=PREFILTER_VERSION,
        template_sha=AWAITING_FULL_TEXT_SHA
        if reason == REASON_AWAITING_FULL_TEXT
        else PREFILTER_TEMPLATE_SHA,
        schema_version=PREFILTER_SCHEMA_VERSION,
        input_signature=signature,
        status="ok",
        worth_annotating=False,
        doc_class=TriageDocClass.STUB.value,
        reason=reason
        if reason in {REASON_TITLE_ONLY, REASON_AWAITING_FULL_TEXT}
        else (
            "empty_text: the document has no text"
            if reason == "empty_text"
            else f"{reason}: {len(body.strip(STRIP_CHARS))} characters < min_chars {policy.min_chars}"
        ),
        confidence=1.0,
        features=features,
        provenance={"policy": policy.as_dict()},
    )
    session.add(row)
    session.flush()
    return row


def _has_synthesized_title_sql() -> Any:
    """SQL twin of has_synthesized_title. Each branch is false for missing provenance."""
    meta = Document.meta
    url = func.lower(func.coalesce(Document.url, ""))
    legacy_source_id = func.coalesce(meta["legacy"]["source_id"].astext, "")
    return or_(
        Document.source_id.in_(
            select(Source.id).where(Source.source_type == "telegram").correlate(None)
        ),
        meta["collector"].astext.is_not_distinct_from("telegram"),
        meta["format"].astext.is_not_distinct_from("telegram"),
        func.starts_with(legacy_source_id, TELEGRAM_SOURCE_ID_PREFIX),
        *(func.starts_with(url, prefix) for prefix in TELEGRAM_URL_PREFIXES),
        Document.doc_type.is_not_distinct_from("post")
        & meta["format"].astext.is_distinct_from("sponsr"),
        Document.doc_type.is_not_distinct_from("pdf"),
    )


def has_information(policy: SelectionPolicy) -> Any:
    """SQL twin of prefilter_reason, including headline and short body detection."""
    body = func.btrim(func.coalesce(Document.clean_text, ""), STRIP_CHARS)
    title = func.btrim(func.coalesce(Document.title, ""), STRIP_CHARS)
    rest = func.substr(body, func.char_length(title) + 1)
    starts_with_title = (title != "") & (func.left(body, func.char_length(title)) == title)
    short_excerpt = func.char_length(func.btrim(rest, STRIP_CHARS)) < policy.min_chars
    long_enough = func.char_length(body) >= max(policy.min_chars, 1)
    if policy.min_chars <= DEFAULT_MIN_CHARS:
        short_excerpt &= ~rest.regexp_match(SHORT_RELEASE_FIGURE, flags="i")
        long_enough |= body.regexp_match(SHORT_RELEASE_FIGURE, flags="i")
    headline_only = starts_with_title & (
        (rest == "")
        | (func.left(rest, 1) == "\n") & not_(_has_synthesized_title_sql()) & short_excerpt
    )
    # Identified front matter must reach the recall-safe gate, even if very short.
    front_matter = body.regexp_match(FRONT_MATTER_PREFIX, flags="i")
    return (long_enough | front_matter) & not_(headline_only)


def _has_prefilter_record(template_sha: str) -> Any:
    return exists().where(
        AnnotationTriage.document_id == Document.id,
        AnnotationTriage.content_version == Document.content_version,
        AnnotationTriage.stage == "prefilter",
        AnnotationTriage.template_sha == template_sha,
        AnnotationTriage.status == "ok",
    )


def record_prefilter_skips(
    session: Session,
    policy: SelectionPolicy,
    *,
    limit: int = 5000,
    awaiting_only: bool = False,
) -> int:
    """Record temporary full-text holds and deterministic skips once per revision and rule."""
    awaiting = awaiting_premium_full_text(session, observe=True)
    pending_record = awaiting & not_(_has_prefilter_record(AWAITING_FULL_TEXT_SHA))
    if not awaiting_only:
        pending_record |= and_(
            not_(awaiting),
            not_(has_information(policy)),
            not_(_has_prefilter_record(PREFILTER_TEMPLATE_SHA)),
        )
    docs = session.execute(
        select(Document, awaiting.label("awaiting"))
        .where(redistributable_body(Document.meta), pending_record)
        .order_by(Document.available_at.desc(), Document.id)
        .limit(limit)
        .with_for_update(of=Document, skip_locked=True)
    ).all()
    sources = {
        source.id: source
        for source in session.scalars(
            select(Source).where(Source.id.in_({doc.source_id for doc, _ in docs}))
        )
    }
    for doc, held in docs:
        reason = prefilter_reason(
            doc.clean_text,
            policy,
            title=doc.title,
            title_synthesized=has_synthesized_title(
                doc_type=doc.doc_type,
                source_type=sources[doc.source_id].source_type,
                meta=doc.meta,
                url=doc.url,
            ),
        )
        if reason == REASON_TITLE_ONLY:
            from mi.collectors.scheduler import queue_article_refetch

            queue_article_refetch(session, sources[doc.source_id], doc)
        record_prefilter_skip(
            session,
            doc,
            reason=REASON_AWAITING_FULL_TEXT if held else (reason or "too_short"),
            policy=policy,
        )
    return len(docs)


def ok_llm_decision(
    template_sha: str = TRIAGE_TEMPLATE_SHA, seat_revision: str | None = None
) -> Any:
    """SQL: an ok LLM triage decision exists for the document's current revision."""
    conditions = [
        AnnotationTriage.document_id == Document.id,
        AnnotationTriage.content_version == Document.content_version,
        AnnotationTriage.stage == "llm",
        AnnotationTriage.status == "ok",
        AnnotationTriage.template_sha == template_sha,
    ]
    if seat_revision is not None:
        conditions.append(AnnotationTriage.seat_revision == seat_revision)
    return exists().where(*conditions)


def gate_decision(
    policy: SelectionPolicy, field: Any, *, template_sha: str | None = TRIAGE_TEMPLATE_SHA
) -> Any:
    """Latest successful decision for the configured gate and current document revision."""
    query = select(field).where(
        AnnotationTriage.document_id == Document.id,
        AnnotationTriage.content_version == Document.content_version,
        AnnotationTriage.stage == "llm",
        AnnotationTriage.status == "ok",
        AnnotationTriage.seat == policy.triage_gate,
    )
    if template_sha is not None:
        query = query.where(AnnotationTriage.template_sha == template_sha)
    return (
        query.order_by(AnnotationTriage.created_at.desc(), AnnotationTriage.id.desc())
        .limit(1)
        .correlate(Document)
        .scalar_subquery()
    )


def triage_gate_condition(audit_sql: str, policy: SelectionPolicy) -> Any:
    positive = gate_decision(
        policy,
        AnnotationTriage.worth_annotating.is_(True)
        & (AnnotationTriage.doc_class != TriageDocClass.STUB.value),
    )
    return positive.is_(True) | (positive.is_(False) & text(audit_sql))


def decisions_for(
    session: Session, docs: Sequence[Document]
) -> dict[uuid.UUID, list[AnnotationTriage]]:
    """Ok LLM triage decisions of each document's current revision."""
    if not docs:
        return {}
    versions = {d.id: int(d.content_version or 1) for d in docs}
    rows = session.scalars(
        select(AnnotationTriage)
        .where(
            AnnotationTriage.document_id.in_(versions),
            AnnotationTriage.stage == "llm",
            AnnotationTriage.status == "ok",
        )
        .order_by(AnnotationTriage.created_at, AnnotationTriage.id)
    ).all()
    out: dict[uuid.UUID, list[AnnotationTriage]] = {}
    for row in rows:
        if row.content_version == versions[row.document_id]:
            out.setdefault(row.document_id, []).append(row)
    return out


# Match tokens independently so an earlier, unrelated word cannot consume a later cue.
_ACTION = r"(?:issu(?:e[ds]?|ance|ing)|tap|placement|offering|book[ -]?building|auction|reopening|pricing|rais(?:e|ed|ing)|выпуск\w*+|размещени\w*+|доразмещени\w*+|аукцион\w*+|(?:сбор\w*+|книг\w*+)\s+заявок|order[ -]?book)"
_ISIN = r"(?-i:[A-Z]{2}[A-Z0-9]{9}[0-9])"
_YEAR_TENOR = r"\d++(?:[.,]\d++)?[ -]*year[ -]+"
_INSTRUMENT = (
    # Preserve 20xx maturity years and filter numbered financial-statement headings.
    r"(?:bonds?|notes(?!\s+(?!20\d{2}\b)\d++\b)|"
    rf"{_YEAR_TENOR}note|eurobonds?|debentures?|isin|{_ISIN}|"
    r"облигаци\w*+|офз|евробонд\w*+|купон\w*+|"
    # Series identifiers are case-sensitive and must follow their label on the same line.
    r"series[ \t]+(?-i:[A-Z0-9][A-Z0-9-]*)|"
    r"сери(?:я|и|ю|ей|ею|й|ям|ями|ях)[ \t]+(?-i:[A-ZА-ЯЁ0-9][A-ZА-ЯЁ0-9-]*))"
)
_ACTION_TOKEN = re.compile(rf"\b{_ACTION}\b", re.I)
_INSTRUMENT_TOKEN = re.compile(rf"\b{_INSTRUMENT}\b", re.I)
_COUPON_OR_YIELD = r"\b(?:coupon|yield|купон\w*+|доходност\w*+)"
_DATE = r"(?:\d{1,4}[./-]\d{1,2}[./-]\d{2,4}|\d{1,2}\s+[A-Za-zА-Яа-яЁё]+\s+\d{4}|[A-Za-zА-Яа-яЁё]+\s+\d{1,2},?\s+\d{4})"
_NUMBER = r"(?<![\d.,])\d[\d,.]*+"
_CURRENCY = (
    r"(?:[$€£¥]|USD|EUR|GBP|RUB|JPY|dollars?|euros?|руб(?:ль|ля|лей|ли|лях|лем|лю)?|доллар\w*)"
)
_SCALE = r"(?:billion|million|bn|mln|mn|млрд|млн)"
_EXECUTION_TERM = re.compile(
    r"\b(?-i:[A-Z]{2}[A-Z0-9]{9}[0-9])\b|"
    r"\b\d++(?:[.,]\d++)?\s*%\s*(?:of\s+(?:par|nominal)\b|от\s+номинал\w*\b)|"
    rf"{_COUPON_OR_YIELD}[^\n%]{{0,60}}\d++(?:[.,]\d++)?\s*%|"
    rf"\b\d++(?:[.,]\d++)?\s*%[^\n]{{0,30}}{_COUPON_OR_YIELD}|"
    rf"(?:{_CURRENCY}\s*{_NUMBER}\s*{_SCALE}\b|{_NUMBER}\s*{_SCALE}\s*{_CURRENCY}(?!\w)|"
    rf"[$€£¥]\s*{_NUMBER}\s*(?:bn|m)\b)|"
    rf"\b(?:matur\w*+|погашени\w*+|due\s+on)[^\n]{{0,40}}{_DATE}|"
    rf"\b{_YEAR_TENOR}(?:bonds?|notes?|eurobonds?|debentures?)\b|"
    r"\bна\s+\d+\s+(?:год|года|лет)\b|"
    rf"\b(?:order[ -]?book|book[ -]?building|сбор\w*\s+заявок)[^\n]{{0,80}}{_DATE}",
    re.I,
)
_FINANCING_EXCLUSION = re.compile(
    r"\bnotes?\s+to\s+(?:the\s+)?(?:consolidated\s+)?financial\s+statements\b|"
    r"\bissue(?:d)?\s+(?:an|the|our)\s+(?:(?:independent\s+)?auditor['’]s\s+)?(?:report|opinion)\b|"
    r"\bissues?\s+(?:of\s+)?(?:social|political|housing|racial|economic|policy)\b|"
    r"\b(?:social|political|housing|racial|economic|policy)\s+issues?\b|"
    r"\b(?:fee\s+schedule|fees?\s+per\s+(?:page|hour)|per\s+page|per\s+hour)\b",
    re.I,
)
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")


def _financing_terms(value: str) -> bool:
    for paragraph in re.split(r"\r?\n[ \t]*\r?\n", value):
        exclusions = list(_FINANCING_EXCLUSION.finditer(paragraph))
        events = []
        for kind, pattern in enumerate((_ACTION_TOKEN, _INSTRUMENT_TOKEN, _EXECUTION_TERM)):
            exclusion_index = 0
            for match in pattern.finditer(paragraph):
                while (
                    exclusion_index < len(exclusions)
                    and exclusions[exclusion_index].end() <= match.start()
                ):
                    exclusion_index += 1
                if (
                    exclusion_index < len(exclusions)
                    and exclusions[exclusion_index].start() < match.end()
                ):
                    continue
                events.append((match.start(), match.end(), kind))
        events.sort()
        latest = [None, None, None]
        for start, end, kind in events:
            latest[kind] = (start, end)
            if any(item is None for item in latest):
                continue
            left = min(item[0] for item in latest)
            right = max(item[1] for item in latest)
            if right - left > 400:
                continue
            # Check nearby context on both sides, stopping at sentence boundaries.
            before = paragraph[max(0, left - 80) : left]
            boundaries = list(_SENTENCE_END.finditer(before))
            if boundaries:
                before = before[boundaries[-1].end() :]
            after = paragraph[right : right + 80]
            boundary = _SENTENCE_END.search(after)
            if boundary:
                after = after[: boundary.end()]
            if not _FINANCING_EXCLUSION.search(before + paragraph[left:right] + after):
                return True
    return False


def _review_reason(
    doc: Document, llm_doc: LLMDocument, decision: TriagePayload, policy: SelectionPolicy
) -> tuple[str | None, str | None]:
    if decision.worth_annotating and decision.doc_class != TriageDocClass.STUB:
        return None, None
    body = doc.clean_text or ""
    sampled = (
        "deterministic_sample"
        if in_triage_audit_sample(
            str(doc.id), int(doc.content_version or 1), policy.triage_audit_fraction
        )
        else None
    )
    if llm_doc.meta.get("front_matter_only"):
        return "front_matter", sampled
    if _financing_terms(llm_doc.text) or _financing_terms(body[:40_000]):
        return "financing_terms", sampled
    if decision.confidence >= 0.9 and len(body) > 3000 and _EXECUTION_TERM.search(llm_doc.text):
        return None, "high_confidence_execution_terms"
    return None, sampled


def store_triage_results(
    session: Session,
    *,
    docs: Sequence[Document],
    llm_docs: Mapping[str, LLMDocument],
    seat: str,
    seat_revision: str,
    provider: str,
    mode: str,
    model: str,
    policy: SelectionPolicy,
    items: Mapping[str, Any] | None = None,
    errors: Mapping[str, str] | None = None,
    raw_batch: Any = None,
    provenance: Provenance | Mapping[str, Any] | None = None,
    raw_by_doc_id: Mapping[str, Any] | None = None,
    call_document_ids: Sequence[uuid.UUID | str] | None = None,
    prompt_version: str = TRIAGE_PROMPT_VERSION,
    template_sha: str = TRIAGE_TEMPLATE_SHA,
    trial_run_id: str | None = None,
) -> list[AnnotationTriage]:
    """One ``extraction_runs(task='annotation_triage')`` row and one decision per document.

    ``raw_by_doc_id`` keeps the per-document items of a failed call's last reply on the failed
    rows; ``call_document_ids`` is the paid call's full membership when only some of its
    documents are stored (sync recovery), recorded as the run's ``document_ids``."""
    if trial_run_id is not None:
        return _store_trial_results(
            session,
            docs=docs,
            llm_docs=llm_docs,
            seat=seat,
            seat_revision=seat_revision,
            provider=provider,
            mode=mode,
            model=model,
            policy=policy,
            items=items or {},
            errors=errors or {},
            provenance=provenance,
            raw_batch=raw_batch,
            raw_by_doc_id=raw_by_doc_id or {},
            run_id=trial_run_id,
        )
    items = items or {}
    errors = errors or {}
    raws = raw_by_doc_id or {}
    prov: dict[str, Any] = {}
    if isinstance(provenance, Provenance):
        prov = provenance.as_dict()
    elif isinstance(provenance, Mapping):
        prov = dict(provenance)
    for value in items.values():  # BatchItem provenance (call ids, usage, resolved model)
        item_prov = getattr(value, "provenance", None)
        if isinstance(item_prov, Provenance) and not prov:
            prov = item_prov.as_dict()
    from mi.annotation.store import _sanitize_jsonb

    prov = _sanitize_jsonb(prov)
    resolved = str(prov.get("resolved_model") or prov.get("model") or model)
    doc_ids = [d.id for d in docs]
    run_doc_ids = list(doc_ids)
    if call_document_ids is not None:
        members = list(dict.fromkeys(uuid.UUID(str(i)) for i in call_document_ids))
        if not set(doc_ids) <= set(members):
            raise ValueError("call_document_ids must include every stored document")
        run_doc_ids = members
    run = ExtractionRun(
        task=TRIAGE_TASK,
        provider=provider,
        mode=mode,
        model=resolved,
        prompt_sha=template_sha,
        schema_version=TRIAGE_SCHEMA_VERSION,
        document_id=run_doc_ids[0] if len(run_doc_ids) == 1 else None,
        document_ids=run_doc_ids,
        raw_json=_sanitize_jsonb(
            raw_batch
            if raw_batch is not None
            else {k: getattr(v, "data", v) for k, v in items.items()}
            or dict(raws)
            or {"errors": dict(errors)}
        ),
        provenance={
            **prov,
            "seat": seat,
            "seat_revision": seat_revision,
            "template_sha": template_sha,
            "prompt_version": prompt_version,
            "batch_size": len(run_doc_ids),
        },
    )
    session.add(run)
    session.flush()
    slugs = _source_slugs(session, docs)
    rows: list[AnnotationTriage] = []
    for doc in docs:
        key = str(doc.id)
        llm_doc = llm_docs.get(key) or triage_document(
            doc, source_slug=slugs.get(doc.source_id), policy=policy
        )
        features = document_features(doc.url, doc.title, doc.clean_text, policy)
        features["excerpt_chars"] = len(llm_doc.text)
        features["input_meta"] = dict(llm_doc.meta)
        base = {
            "document_id": doc.id,
            "content_version": int(doc.content_version or 1),
            "text_sha256": doc.text_sha256,
            "stage": "llm",
            "seat": seat,
            "seat_revision": seat_revision,
            "prompt_version": prompt_version,
            "template_sha": template_sha,
            "schema_version": TRIAGE_SCHEMA_VERSION,
            "input_signature": _input_signature(llm_doc, template_sha),
            "features": features,
            "extraction_run_id": run.id,
            "provenance": {
                "call_ids": list(prov.get("call_ids") or []),
                "resolved_model": resolved,
                "requested_model": model,
                "policy": policy.as_dict(),
                "role": "gate" if seat == policy.triage_gate else "audit",
            },
        }
        if key in errors or key not in items:
            row = AnnotationTriage(
                **base,
                status="failed",
                error=errors.get(key) or f"missing batch output item for document_id={key}",
                raw_output=_sanitize_jsonb(raws[key]) if raws.get(key) is not None else None,
            )
        else:
            raw = getattr(items[key], "data", items[key])
            try:
                decision = TriagePayload.model_validate(raw)
            except ValidationError as exc:
                row = AnnotationTriage(
                    **base, status="discarded", error=str(exc), raw_output=_sanitize_jsonb(raw)
                )
            else:
                override_front = (
                    llm_doc.meta.get("front_matter_only")
                    and seat == policy.triage_gate
                    and not (
                        decision.worth_annotating and decision.doc_class != TriageDocClass.STUB
                    )
                )
                forward, sampled = (None, None)
                if seat == policy.triage_gate and prompt_version in ("triage-v7", "triage-v8"):
                    forward, sampled = _review_reason(doc, llm_doc, decision, policy)
                    if forward or sampled:
                        features["review"] = {"forward_reason": forward, "sampled_reason": sampled}
                override_financing = forward == "financing_terms"
                row = AnnotationTriage(
                    **base,
                    status="ok",
                    worth_annotating=(override_front or override_financing)
                    or (decision.worth_annotating and decision.doc_class != TriageDocClass.STUB),
                    doc_class=(
                        TriageDocClass.OTHER.value
                        if override_front or override_financing
                        else decision.doc_class.value
                    ),
                    reason=(
                        "front matter only; routed forward"
                        if override_front
                        else (
                            "financing terms; routed forward"
                            if override_financing
                            else decision.reason
                        )
                    ),
                    confidence=float(decision.confidence),
                    raw_output=_sanitize_jsonb(raw),
                )
        session.add(row)
        rows.append(row)
    session.flush()
    record_event(
        session,
        "annotation.triaged",
        entity_type="extraction_run",
        entity_id=run.id,
        actor=f"{provider}:{resolved}",
        payload={
            "seat": seat,
            "documents": len(rows),
            "worth_annotating": sum(bool(r.worth_annotating) for r in rows if r.status == "ok"),
            "failed": sum(r.status != "ok" for r in rows),
        },
    )
    return rows


def _store_trial_results(
    session: Session,
    *,
    docs: Sequence[Document],
    llm_docs: Mapping[str, LLMDocument],
    seat: str,
    seat_revision: str,
    provider: str,
    mode: str,
    model: str,
    policy: SelectionPolicy,
    items: Mapping[str, Any],
    errors: Mapping[str, str],
    provenance: Provenance | Mapping[str, Any] | None,
    raw_batch: Any,
    raw_by_doc_id: Mapping[str, Any],
    run_id: str,
) -> list[Any]:
    """Keep trial decisions in an isolated extraction run, never in the live gate table."""
    from types import SimpleNamespace

    from mi.annotation.store import _sanitize_jsonb

    prov = provenance.as_dict() if isinstance(provenance, Provenance) else dict(provenance or {})
    for item in items.values():
        item_prov = getattr(item, "provenance", None)
        if not prov and isinstance(item_prov, Provenance):
            prov = item_prov.as_dict()
    sources = {
        s.id: s
        for s in session.scalars(
            select(Source).where(Source.id.in_({d.source_id for d in docs}))
        ).all()
    }
    # Compare only against earlier gate decisions in this same isolated trial.
    gates: dict[tuple[str, int], dict[str, Any]] = {}
    if seat != policy.triage_gate:
        prior = session.scalars(
            select(ExtractionRun)
            .where(
                ExtractionRun.task == "annotation_triage_trial",
                ExtractionRun.provenance["trial_run_id"].astext == run_id,
            )
            .order_by(ExtractionRun.created_at, ExtractionRun.id)
        ).all()
        for run in prior:
            for row in (run.provenance or {}).get("trial_decisions", []):
                if row.get("seat") == policy.triage_gate and row.get("status") == "ok":
                    gates[(str(row["document_id"]), int(row["content_version"]))] = row
    decisions = []
    results = []
    for doc in docs:
        key = str(doc.id)
        llm_doc = llm_docs[key]
        raw = getattr(items.get(key), "data", items.get(key))
        error = errors.get(key)
        decision = None
        if error is None:
            try:
                decision = TriagePayload.model_validate(raw)
            except ValidationError as exc:
                error = str(exc)
        source = sources.get(doc.source_id)
        reason = prefilter_reason(
            doc.clean_text,
            policy,
            title=doc.title,
            title_synthesized=has_synthesized_title(
                doc_type=doc.doc_type,
                source_type=source.source_type if source else None,
                meta=doc.meta,
                url=doc.url,
            ),
        )
        override_front = bool(
            decision
            and llm_doc.meta.get("front_matter_only")
            and seat == policy.triage_gate
            and not (decision.worth_annotating and decision.doc_class != TriageDocClass.STUB)
        )
        forward, sampled_reason = (None, None)
        if decision and seat == policy.triage_gate:
            forward, sampled_reason = _review_reason(doc, llm_doc, decision, policy)
        override_financing = forward == "financing_terms"
        status = "ok" if decision else ("failed" if key in errors else "discarded")
        gate_row = gates.get((key, int(doc.content_version or 1)))
        decisions.append(
            {
                "decision_id": str(uuid.uuid4()),
                "document_id": key,
                "content_version": doc.content_version,
                "text_sha256": doc.text_sha256,
                "seat": seat,
                "seat_revision": seat_revision,
                "role": "gate" if seat == policy.triage_gate else "audit",
                "template_sha": TRIAGE_TEMPLATE_SHA,
                "prompt_version": TRIAGE_PROMPT_VERSION,
                "input_lead": llm_doc.text,
                "input_meta": llm_doc.meta,
                "input_signature": _input_signature(llm_doc, TRIAGE_TEMPLATE_SHA),
                "prefilter_reason": reason,
                "status": status,
                "error": error,
                "raw_output": raw if raw is not None else raw_by_doc_id.get(key),
                "worth_annotating": (
                    override_front
                    or override_financing
                    or (decision.worth_annotating and decision.doc_class != TriageDocClass.STUB)
                )
                if decision
                else None,
                "doc_class": (
                    TriageDocClass.OTHER.value
                    if override_front or override_financing
                    else decision.doc_class.value
                    if decision
                    else None
                ),
                "reason": (
                    "front matter only; routed forward"
                    if override_front
                    else "financing terms; routed forward"
                    if override_financing
                    else decision.reason
                    if decision
                    else None
                ),
                "confidence": decision.confidence if decision else None,
                "review": {
                    "forward_reason": forward,
                    "sampled_reason": sampled_reason,
                    "sampled_gate_no": bool(
                        decision
                        and seat == policy.triage_gate
                        and not (
                            (llm_doc.meta.get("front_matter_only"))
                            or override_financing
                            or (
                                decision.worth_annotating
                                and decision.doc_class != TriageDocClass.STUB
                            )
                        )
                        and sampled_reason is not None
                    ),
                    "gate_decision_id": gate_row["decision_id"] if gate_row else None,
                    "disagreement": (
                        gate_row["worth_annotating"]
                        != (decision.worth_annotating and decision.doc_class != TriageDocClass.STUB)
                        if gate_row and decision
                        else None
                    ),
                },
            }
        )
        results.append(SimpleNamespace(status=status))
    session.add(
        ExtractionRun(
            task="annotation_triage_trial",
            provider=provider,
            mode=mode,
            model=str(prov.get("resolved_model") or model),
            prompt_sha=TRIAGE_TEMPLATE_SHA,
            schema_version=TRIAGE_SCHEMA_VERSION,
            document_id=docs[0].id if len(docs) == 1 else None,
            document_ids=[d.id for d in docs],
            raw_json=_sanitize_jsonb(
                raw_batch
                if raw_batch is not None
                else {k: getattr(v, "data", v) for k, v in items.items()}
            ),
            provenance=_sanitize_jsonb(
                {
                    **prov,
                    "trial_run_id": run_id,
                    "seat": seat,
                    "policy": policy.as_dict(),
                    "trial_decisions": decisions,
                }
            ),
        )
    )
    session.flush()
    return results


def triage_review_rows(
    decisions: Sequence[Mapping[str, Any]],
    *,
    gate_seat: str,
    fraction: float,
    since: Any = None,
) -> list[dict[str, Any]]:
    """Pair latest successful decisions by revision for read-only review and exports.

    Inputs are mappings with document_id, content_version, seat, status,
    worth_annotating and created_at. The caller supplies persisted decisions, including
    the gate even when it predates since; since filters the resulting gate decisions.
    """
    groups: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for row in sorted(decisions, key=lambda item: item["created_at"]):
        if row.get("status") != "ok" or row.get("worth_annotating") is None:
            continue
        key = (str(row["document_id"]), int(row["content_version"]))
        groups.setdefault(key, []).append(row)
    result = []
    for (document_id, revision), revision_rows in sorted(groups.items()):
        gates = [row for row in revision_rows if row["seat"] == gate_seat]
        gate = gates[-1] if gates else None
        if gate is None or (since is not None and gate["created_at"] < since):
            continue
        seats = {gate_seat: gate}
        for row in revision_rows:
            if row["seat"] != gate_seat and all(
                gate.get(field) is None or row.get(field) == gate[field]
                for field in ("template_sha", "prompt_version")
            ):
                seats[str(row["seat"])] = row
        disagreements = sorted(
            name
            for name, row in seats.items()
            if name != gate_seat
            and (
                row["worth_annotating"] != gate["worth_annotating"]
                or (
                    row.get("doc_class") is not None
                    and gate.get("doc_class") is not None
                    and row["doc_class"] != gate["doc_class"]
                )
            )
        )
        sampled = not gate["worth_annotating"] and in_triage_audit_sample(
            document_id, revision, fraction
        )
        if sampled or disagreements:
            result.append(
                {
                    "document_id": document_id,
                    "content_version": revision,
                    "gate": gate,
                    "audits": {k: v for k, v in seats.items() if k != gate_seat},
                    "sampled_gate_no": sampled,
                    "disagreements": disagreements,
                }
            )
    return result


# --- candidates ---------------------------------------------------------------------------------


def triage_candidates(
    session: Session,
    *,
    seat_revision: str,
    policy: SelectionPolicy,
    limit: int,
    attempted: set[uuid.UUID],
    source_condition: Any,
    audit: bool = False,
    priority_condition: Any = False,
) -> list[Document]:
    """Select undecided eligible revisions, prioritizing sources used by paid annotation."""
    if limit <= 0:
        return []
    if audit:
        disagreement_prone = Document.source_id.in_(
            select(Source.id).where(Source.slug.in_(policy.triage_audit_sources))
        )
        sampled = text(triage_audit_sample_sql(policy.triage_audit_fraction))
        gate_worth = gate_decision(policy, AnnotationTriage.worth_annotating)
        targeted = (
            gate_decision(policy, AnnotationTriage.features["review"]["sampled_reason"].astext)
            == "high_confidence_execution_terms"
        )
        forwarded = gate_decision(
            policy, AnnotationTriage.features["review"]["forward_reason"].astext
        )
        source_condition = (
            gate_decision(policy, AnnotationTriage.id).is_not(None)
            & forwarded.is_(None)
            & or_(
                disagreement_prone,
                and_(gate_worth.is_(False), targeted),
                and_(sampled, or_(source_condition, gate_worth.is_(False))),
            )
        )
    priority = case((priority_condition, 0), else_=1)
    query = (
        select(Document)
        .where(
            has_information(policy),
            not_(awaiting_premium_full_text(session)),
            Document.id.not_in(attempted) if attempted else literal(True),
            source_condition,
            redistributable_body(Document.meta),
            not_(ok_llm_decision(TRIAGE_TEMPLATE_SHA, seat_revision)),
        )
        .order_by(priority, Document.available_at.desc(), Document.id.desc())
        .limit(limit)
    )
    return list(session.scalars(query).all())


# --- the triage seat loop -----------------------------------------------------------------------


def run_triage_seat(
    engine: Engine,
    gate: Any,
    cfg: Any,
    router: Any,
    _gold_ids: frozenset[uuid.UUID],
    *,
    manual: bool,
    limit: int | None,
    run_id: str,
    tier1: Any,
    policy: SelectionPolicy,
    priority_condition: Any = False,
    trial: Mapping[uuid.UUID, tuple[int, str | None]] | None = None,
) -> Any:
    """Run one triage seat (``task: triage``) through the same gate, USD guard and call log as
    annotation seats. Returns a :class:`mi.annotation.runner.SeatRun`."""
    from mi.annotation.gate import AnnotationPreflightFailed, AnnotationQuotaBlocked, QuotaGatedLLM
    from mi.annotation.panel import PanelConfigError
    from mi.annotation.prompts import PER_RESULT_ERRORS
    from mi.annotation.runner import (
        RECOVERY_BLOCKERS,
        SeatRun,
        _config_changed,
        _money_reason,
        _run_calls,
        api_storage_options,
        failed_reply_items,
    )
    from mi.annotation.sources import source_filter
    from mi.annotation.store import SeatConfig as StorageSeat
    from mi.llm.batching import complete_batched
    from mi.llm.context import call_context
    from mi.llm.providers.api_base import APIProvider
    from mi.llm.providers.base import CLIProvider
    from mi.llm.sandbox import SandboxError
    from mi.llm.types import AllProvidersFailed, LLMError, QuotaExceeded
    from mi.ops.window import WindowClosed, WindowExpired, allowed, checkpoint_work, heavy_work

    report = SeatRun(cfg.name)
    trigger = "manual" if manual else "schedule"
    attempted: set[uuid.UUID] = set()  # also: documents of paid triage calls still unresolved
    with Session(engine, expire_on_commit=False) as session:
        seat = StorageSeat(
            seat=cfg.name,
            provider=cfg.provider,
            mode=cfg.cli_mode,
            requested_model=cfg.model,
            effort=cfg.effort,
            cli_version="unprobed",
        )
        resolved_model = cfg.model
        source_condition = source_filter(cfg.sources, tier1=tier1)
        while limit is None or report.completed + report.failed < limit:
            if not allowed():
                report.status, report.reason = "deferred", "outside_host_window"
                break
            try:
                with heavy_work():
                    try:
                        if gate.config_loader.load().seat(cfg.name) != cfg:
                            report.status, report.reason = "blocked", "seat_config_changed"
                            break
                        if seat.cli_version == "unprobed":
                            provider = router.routing.route(
                                TRIAGE_TASK if trial is None else "annotation_triage_trial"
                            )[0].build()
                            if isinstance(provider, APIProvider):
                                seat = replace(
                                    seat, cli_version="api", options=api_storage_options(provider)
                                )
                                # Before selecting (and paying for) documents: store the
                                # decisions of paid triage calls a killed run never stored.
                                blocked = gate.check_batch(cfg.name, trigger=trigger).reason
                                if trial is not None:
                                    pass  # Trial calls have a separate task and never enter production recovery.
                                elif blocked in RECOVERY_BLOCKERS:
                                    report.recovered = (
                                        *report.recovered,
                                        f"sync_recovery_skipped:{blocked}",
                                    )
                                else:
                                    deferred = _recover_triage_seat(
                                        session, cfg, seat, provider, policy, report
                                    )
                                    if deferred is None:
                                        report.status = "deferred"
                                        report.reason = "sync_recovery_error"
                                        break
                                    attempted.update(deferred)
                            elif isinstance(provider, CLIProvider):
                                try:
                                    seat = replace(seat, cli_version=provider.cli_version())
                                except SandboxError:
                                    raise
                                except LLMError as exc:
                                    raise PanelConfigError(str(exc)) from exc
                            resolved_model = provider.model
                        # After recovery: replayed decisions are already paid for and counted. A
                        # one-document group: a tail may be all the weekly cap allows (Round 3).
                        decision = gate.require_batch(cfg.name, trigger=trigger, batch_docs=1)
                        allowance = decision.suggested_docs
                        if limit is not None:
                            allowance = min(allowance, limit - report.completed - report.failed)
                        # The seat and the panel's selection policy (zero-information length,
                        # lead excerpt) as they are now, where this group is selected and its
                        # paid call follows: one edited since the run read them sends nothing
                        # more in this run (mi.annotation.runner._config_changed).
                        if (changed := _config_changed(gate, cfg, policy)) is not None:
                            report.status, report.reason = "blocked", changed
                            break
                        if trial is None:
                            docs = triage_candidates(
                                session,
                                seat_revision=seat.seat_revision,
                                policy=policy,
                                limit=allowance,
                                attempted=attempted,
                                source_condition=source_condition,
                                audit=cfg.name != policy.triage_gate,
                                priority_condition=priority_condition,
                            )
                        else:
                            # Re-read and lock the exact revisions before rendering each call.
                            candidates = {
                                d.id: d
                                for d in session.scalars(
                                    select(Document)
                                    .where(
                                        Document.id.in_(trial),
                                        redistributable_body(Document.meta),
                                        has_information(policy),
                                        not_(awaiting_premium_full_text(session)),
                                    )
                                    .with_for_update(of=Document)
                                ).all()
                            }
                            docs = [
                                candidates[key]
                                for key in trial
                                if key not in attempted
                                and key in candidates
                                and (candidates[key].content_version, candidates[key].text_sha256)
                                == trial[key]
                            ][:allowance]
                        batch = docs[: decision.max_batch_docs]
                        if not batch:
                            report.status = (
                                "partial"
                                if report.failed
                                else ("ok" if report.completed else "idle")
                            )
                            report.reason = (
                                "trial_revisions_ineligible_or_changed"
                                if trial is not None
                                else "fewer_than_five_missing_documents"
                            )
                            break
                        slugs = _source_slugs(session, batch)
                        llm_docs = {
                            str(d.id): triage_document(
                                d, source_slug=slugs.get(d.source_id), policy=policy
                            )
                            for d in batch
                        }
                        refs = {
                            str(d.id): {
                                "content_version": d.content_version,
                                "text_sha256": d.text_sha256,
                            }
                            for d in batch
                        }
                        gated = QuotaGatedLLM(router, gate, cfg.name, trigger=trigger)
                        report.batches += 1
                        calls_before = (
                            set(_run_calls(session, cfg.name, run_id)) if cfg.is_api else set()
                        )
                        store = {
                            "docs": batch,
                            "llm_docs": llm_docs,
                            "seat": cfg.name,
                            "seat_revision": seat.seat_revision,
                            "provider": cfg.provider,
                            "mode": cfg.cli_mode,
                            "model": resolved_model,
                            "policy": policy,
                            **({"trial_run_id": run_id} if trial is not None else {}),
                        }
                        try:
                            with call_context(
                                engine=engine,
                                seat=cfg.name,
                                run_id=run_id,
                                delivery="sync",
                                seat_weekly_usd_cap=cfg.weekly_usd_cap,
                                document_refs=refs,
                                seat_revision=seat.seat_revision,
                                # One document's invalid decision is that document's discarded
                                # record (stored with its raw output), never a repair of the batch.
                                tolerated_errors=PER_RESULT_ERRORS,
                                # The policy the inputs were rendered under (lead excerpt length):
                                # sync recovery renders them again with it, so a later policy
                                # change never makes a paid call's documents look changed.
                                caller_metadata={"triage_policy": policy.as_dict()},
                            ):
                                items = complete_batched(
                                    gated,
                                    TRIAGE_TASK if trial is None else "annotation_triage_trial",
                                    TRIAGE_PROMPT,
                                    TRIAGE_SCHEMA,
                                    list(llm_docs.values()),
                                    min_size=1,
                                    max_size=decision.max_batch_docs,
                                )
                        except AnnotationPreflightFailed as exc:
                            raise PanelConfigError(str(exc)) from exc
                        except (AnnotationQuotaBlocked, PanelConfigError, SandboxError):
                            raise
                        except (LLMError, ValueError) as exc:
                            money = _money_reason(exc)
                            group_calls = (
                                {
                                    c: billed
                                    for c, billed in _run_calls(session, cfg.name, run_id).items()
                                    if c not in calls_before
                                }
                                if cfg.is_api
                                else {}
                            )
                            if money is not None and not any(group_calls.values()):
                                report.status, report.reason = "blocked", money
                                break
                            store_triage_results(
                                session,
                                errors={str(d.id): str(exc) for d in batch},
                                raw_by_doc_id=failed_reply_items(exc, batch),
                                provenance={"call_ids": sorted(group_calls)}
                                if group_calls
                                else None,
                                **store,
                            )
                            session.commit()
                            report.failed += len(batch)
                            if money is not None:
                                report.status, report.reason = "blocked", money
                                break
                            quota = isinstance(exc, QuotaExceeded) or (
                                isinstance(exc, AllProvidersFailed)
                                and any(r.startswith("QUOTA:") for _, r in exc.failures)
                            )
                            report.status, report.reason = (
                                ("blocked" if quota else "failed"),
                                str(exc),
                            )
                            break
                        rows = store_triage_results(session, items=items, **store)
                        session.commit()
                        attempted.update(d.id for d in batch)
                        report.completed += sum(r.status == "ok" for r in rows)
                        report.failed += sum(r.status != "ok" for r in rows)
                        report.status = "ok" if not report.failed else "partial"
                    except AnnotationQuotaBlocked as exc:
                        report.status = "blocked"
                        report.reason = exc.decision.reason if exc.decision else str(exc)
                        break
            except (WindowClosed, WindowExpired):
                with checkpoint_work():
                    session.rollback()
                report.status, report.reason = "deferred", "host_window_checkpoint"
                break
    return report


def _recover_triage_seat(
    session: Session, cfg: Any, seat: Any, provider: Any, policy: SelectionPolicy, report: Any
) -> set[uuid.UUID] | None:
    """Replay this triage seat's paid sync calls (``mi.annotation.sync_recovery``); the documents
    of calls whose outcome is unknown are held. None defers the seat (no new paid call)."""
    from sqlalchemy.exc import SQLAlchemyError

    from mi.annotation.sync_recovery import recover_triage_calls
    from mi.llm.sandbox import SandboxError
    from mi.llm.types import LLMError, error_text

    try:
        recovery = recover_triage_calls(
            session, seat_name=cfg.name, storage=seat, provider=provider, policy=policy
        )
    except SandboxError:
        raise
    except (SQLAlchemyError, LLMError, OSError, ValueError) as exc:
        session.rollback()
        report.recovered = (*report.recovered, f"sync_recovery_error:{error_text(exc)}")
        return None
    report.completed += recovery.documents
    report.recovered = (*report.recovered, *(f"sync:{c}" for c in recovery.calls))
    if recovery.documents:
        report.status = "ok"
    return recovery.deferred_document_ids


__all__ = [
    "TRIAGE_PROMPT_V1",
    "TRIAGE_SCHEMA",
    "TRIAGE_TASK",
    "TRIAGE_TEMPLATE_SHA",
    "TriageDocClass",
    "TriagePayload",
    "decisions_for",
    "has_information",
    "record_prefilter_skips",
    "run_triage_seat",
    "store_triage_results",
    "triage_candidates",
    "triage_document",
    "triage_gate_condition",
]
