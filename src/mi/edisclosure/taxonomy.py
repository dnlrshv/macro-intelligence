"""714-P disclosure filing taxonomy and dividend-recommendation detector.

Ported from the read-only reference ``dnlrshv/trading-bot``
(``ingestion/disclosure_filing_taxonomy.py``).
"""

from __future__ import annotations

import re

# Ordered regex patterns -> filing_type.
# First match wins; ``other`` is the fallback.
_FILING_TYPE_PATTERNS: list[tuple[str, str]] = [
    # Order matters — more specific first
    (r"сущ.*фак|существенн.*фак|существенн.*влиян", "material_fact"),
    (r"решени.*совет.{0,15}директор|решени.*наблюдательн.*совет", "board_decision"),
    (
        r"присвоени.*рейтинг|изменени.*рейтинг|рейтинг.*присвоен|рейтинг.*изменен",
        "rating_change",
    ),
    (r"исключени.{0,30}(из списка|торгов|биржи)|делистинг", "delisting"),
    (r"совершени.*существенн.*сделк|существенн.*сделк", "major_transaction"),
    (r"операционн.*результат|операционн.*показател", "operational_results"),
    (
        r"заседани.*совет.{0,15}директор.*повестк|повестк.*заседани.*совет",
        "board_agenda",
    ),
    (r"выплаченн.*доход|начисленн.*доход.*ценн.*бумаг", "dividend_payment"),
    (r"дивиденд", "dividend"),
    (r"ежеквартальн.*отчет|ежеквартальный", "quarterly_report"),
    (r"годов.*отчет|годовой отчет|раскрытие.*годов.*бухгалтер", "annual_report"),
    (r"список аффилирован", "affiliated_list"),
    (r"устав|учредительн", "charter"),
    (r"реестр.*акционер", "shareholder_registry"),
    (r"проспект", "prospectus"),
    (
        r"решени.*о выпуск|регистрация выпуск|регистрация программ.*облигац",
        "securities_issue",
    ),
    (
        r"отчет об итогах|итоги размещения|завершение размещения|итогах приобретения",
        "placement_results",
    ),
    (r"уведомление о раскрытии", "disclosure_notice"),
    (r"аудиторское заключение", "audit_report"),
    (r"консолидированн.*отчетност|мсфо|ifrs|gaap", "financial_statements"),
    (
        r"сообщение.*аффилированн|совершени.*сделк.*заинтересованн",
        "affiliated_notice",
    ),
    # Corporate-action classes split out of "other" (#3718). Kept last so any title
    # matched by a pattern above keeps its type; only former "other" titles move.
    (r"решени\w* общ\w* собрани|собрани\w*.{0,40}несостоявш", "agm_decision"),
    (r"созыв\w* общ\w* собрани|проведени\w* общ\w* собрани", "agm_notice"),
    (
        r"дат\w* определени\w* \(?фиксаци|дат\w*,? на которую определяются",
        "record_date",
    ),
    (r"исключени\w*.{0,60}из списка", "securities_delisting"),
    (r"погашени\w* облигаци", "bond_redemption"),
]

# Routine administrative noise types skipped at ingest.
_SKIP_TYPES: frozenset[str] = frozenset(
    {
        "affiliated_list",
        "charter",
        "shareholder_registry",
        "disclosure_notice",
        "affiliated_notice",
        "dividend_payment",
    }
)

# High-value filing types whose full Section-2 detail page is fetched.
_CONTENT_FETCH_TYPES: frozenset[str] = frozenset(
    {
        "material_fact",
        "board_decision",
        "board_agenda",
        "rating_change",
        "major_transaction",
        "operational_results",
        "securities_issue",
        "placement_results",
    }
)

# Dividend recommendation inside a ``board_decision`` body or summary (#3718).
_DIVIDEND_RECOMMENDATION_RE = re.compile(
    r"(рекоменд|предлож)\w*.{0,250}дивиденд|дивиденд\w*.{0,150}(рекоменд|предлож)",
    re.DOTALL,
)


def classify_filing_type(title: str) -> str:
    """Classify a Russian 714-P disclosure event title into a canonical filing_type."""
    if not title:
        return "other"
    text = title.lower()
    for pattern, filing_type in _FILING_TYPE_PATTERNS:
        if re.search(pattern, text):
            return filing_type
    return "other"


def is_relevant_filing(filing_type: str) -> bool:
    """Return True if the filing type is ingested (not in ``_SKIP_TYPES``)."""
    return filing_type not in _SKIP_TYPES


def needs_content_fetch(filing_type: str) -> bool:
    """Return True if the filing type warrants fetching the event detail page."""
    return filing_type in _CONTENT_FETCH_TYPES


def is_dividend_recommendation(filing_type: str, body: object) -> bool:
    """True when a ``board_decision`` body or summary recommends a dividend to the AGM."""
    if filing_type != "board_decision" or not isinstance(body, str) or not body:
        return False
    return bool(_DIVIDEND_RECOMMENDATION_RE.search(body.lower()))


__all__ = [
    "_CONTENT_FETCH_TYPES",
    "_DIVIDEND_RECOMMENDATION_RE",
    "_FILING_TYPE_PATTERNS",
    "_SKIP_TYPES",
    "classify_filing_type",
    "is_dividend_recommendation",
    "is_relevant_filing",
    "needs_content_fetch",
]
