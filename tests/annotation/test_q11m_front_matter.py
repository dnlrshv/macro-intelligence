import json
from pathlib import Path
from uuid import uuid4

import pytest

from mi.annotation import triage
from mi.annotation.selection import SelectionPolicy
from mi.db.models import Document

CASES = json.loads((Path(__file__).parent / "fixtures/triage_front_matter_cases.json").read_text())
BODY_STARTS = {
    "01a200ad": "Yönetici Özeti\nGeçtiğimiz Ülke Stratejisi döneminde",
    "01a1e76c": "The Bank of New York Mellon Corporation LCR Disclosure\n"
    "Introduction liquidity metrics as set forth herein",
    "01a200b3": "PUBLIC\nTMT 2025 – 2029 Sector Strategy | Executive Summary\n"
    "Telecommunications, Media, and Technology",
    "01a1e379": "Раздел 1. Общие положения\n§ 1. Основные положения\nСтатья 1. Услуги депозитария",
    "01a206bd": "Macquarie Group Limited\n1 Definitions and interpretation\n1.1 Definitions",
    "01a21a93": "Индикаторы Гособлигации Валюты Металлы / Сырье\nRuonia",
}
FIXTURE_LEADS = {
    "01a200ad": (3067, ["cover", "disclaimer", "toc", "glossary"]),
    "01a1e76c": (2693, ["cover", "toc"]),
    "01a200b3": (1886, ["cover", "toc", "glossary"]),
    "01a1e379": (13357, ["cover", "toc"]),
    "01a206bd": (9052, ["cover", "toc"]),
    "01a21a93": (259, ["cover", "toc"]),
}


def render(body, **kwargs):
    return triage.triage_document(
        Document(id=uuid4(), clean_text=body, content_version=1),
        source_slug="test",
        policy=SelectionPolicy(lead_chars=3000),
        **kwargs,
    )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_real_document_openings(case):
    lead = render(case["text"])
    assert all(phrase in lead.text for phrase in case["lead_must_contain"]), (
        lead.meta["lead_offset"],
        repr(lead.text[:240]),
        case["lead_must_contain"],
    )
    if case["kind"] == "skip":
        assert lead.meta["lead_offset"] > 0
        assert lead.meta["lead_skipped"] == "front_matter"
        assert not lead.meta["front_matter_only"]
        assert lead.meta["lead_skip_kinds"]
    case_id = case["id"].split("-", 1)[0]
    if case_id in BODY_STARTS:
        start = case["text"].index(BODY_STARTS[case_id])
        assert lead.meta["lead_offset"] == start
        assert lead.text == case["text"][start : start + 3000]
    elif case_id == "01a21039":  # The Invesco contents page has substantive article blurbs.
        assert lead.meta["lead_offset"] == 0
        assert lead.text == case["text"][:3000]
    offset, kinds = FIXTURE_LEADS.get(case_id, (0, None))
    assert lead.meta["lead_offset"] == offset
    assert lead.meta["lead_skipped"] == ("front_matter" if offset else None)
    assert lead.meta.get("lead_skip_kinds") == kinds
    assert lead.text == case["text"][offset : offset + 3000]
    assert not lead.meta["front_matter_only"]


@pytest.mark.parametrize(
    "body",
    [
        "Markets rally\nGlobal strategy\n\nStocks rose sharply today.",
        "CPI rose 3%.",
        "News headline\nNovember 2026\n\f\n\nRates rose.",
        "Headline\nRates rose.\n\nContents\nMarkets ........ 7",
        "Markets rally\nGlobal strategy\n\nStocks rose sharply today.\n"
        "Disclaimer\nFor informational purposes only.",
        "Central Bank of Russia raised the key policy rate to twenty-one\n"
        "percent.\n\nDisclaimer\nFor informational purposes only.\n\nPrepared by Research Department.",
        "The merger was approved by regulators on Tuesday.\n\nDisclaimer\nFor information only.",
    ],
    ids=[
        "headline",
        "wire",
        "form-feed",
        "body-before-toc",
        "late-disclaimer",
        "wrapped-cover",
        "merger-before-disclaimer",
    ],
)
def test_headline_and_short_wire_remain(body):
    lead = render(body)
    assert lead.text == body
    assert lead.meta["lead_offset"] == 0


def test_long_toc_routes_forward():
    lead = render("Contents\n" + "Markets ........ 7\n" * 4000)
    assert lead.meta["front_matter_only"]


@pytest.mark.parametrize(
    "row",
    [
        "1. Macroeconomic Conditions. Inflation Dynamics ........................ 3",
        "2. FX Market: USD/RUB and EUR/USD Outlook .............................. 5",
        "3. Bond yield at 5.25% and forecast for 2027 ...........................",
    ],
)
def test_dotted_toc_takes_precedence_over_prose_and_market_cues(row):
    front = (
        "PUBLIC\nMonetary Policy Report\nNovember 2026\n\nTable of Contents\n"
        + row
        + "\n"
        + "4. Financial Markets and Interest Rates ................................ 8\n" * 50
    )
    body = "Financial Markets and Interest Rates\nThe central bank raised the policy rate today."
    lead = render(front + "\n" + body)
    assert lead.meta["lead_offset"] == len(front) + 1
    assert lead.text == body
    lead = render(front)
    assert lead.meta["front_matter_only"]
    assert lead.meta["lead_skip_kinds"] == ["cover", "toc"]


@pytest.mark.parametrize(
    ("front", "body", "kinds"),
    [
        (
            "Contents\n1. Overview ........ 2\n\n",
            "Overview\nGazprom announced a RUB 500 billion capital expenditure cut\n"
            "across its domestic pipeline projects during the upcoming\n"
            "fiscal year in response to lower export volumes.",
            ["toc"],
        ),
        (
            "Table of Contents\n1. Policy Decision ........ 2\n\n",
            "The Monetary Policy Committee decided to leave the benchmark rate\n"
            "unchanged.\n\nThis report was prepared for institutional clients.",
            ["toc"],
        ),
        (
            "Glossary\nGDP: gross domestic product\n\n",
            "Policy decision\nThe committee left the rate\nunchanged.",
            ["glossary"],
        ),
        (
            "Contents\nMonetary policy ........ 2\n",
            "The central bank raised the key rate to 21\npercent.",
            ["toc"],
        ),
        (
            "In this\nissue\nMarkets ........ 2\nPUBLIC\n\uf026 Back to contents\n",
            "Inflation fell to 3 percent.",
            ["toc"],
        ),
        ("In this\nissue\n", "Inflation fell to 3 percent.", ["toc"]),
        (
            "Disclaimer\nFor information only. Not for distribution to retail investors.\n",
            "CBR hiked the key rate by 200 bps to 21%.",
            ["disclaimer"],
        ),
        (
            "Disclaimer\nThis document is for informational purposes only.\n\n",
            "Lukoil — Buy, Target Price RUB 9500\nGazprom — Sell, Target Price RUB 110\n"
            "Key rate raised from 19 to 21\n\nPrepared by Research Department.",
            ["disclaimer"],
        ),
        (
            "Disclaimer\nFor informational purposes only.\n\n",
            "1. Lukoil upgraded to Buy (TP RUB 9,500)\n"
            "2. Gazprom downgraded to Sell (TP RUB 110)\n\nPrepared by Research Department.",
            ["disclaimer"],
        ),
        (
            "Table of Contents\n1. Deal Terms ........ 2\n\n",
            "Deal Terms\nIssuer Gazprom Capital LLC\nISIN XS1585190389\nAmount USD 750,000,000\n"
            "Yield 5.35 per annum\nTenor 5 years\n\n"
            "This communication is directed only at institutional investors.",
            ["toc"],
        ),
        (
            "Contents\nOverview ........ 2\n\n",
            "Lukoil — Buy, Target Price RUB 9500\nGazprom — Sell, Target Price RUB 110",
            ["toc"],
        ),
        (
            "Contents\nOverview ........ 2\n",
            "1. Lukoil upgraded to Buy (TP RUB 9,500)\nAppendix ........ 9",
            ["toc"],
        ),
        (
            "Contents\nDeal Terms ........ 2\n\n",
            "ISIN: XS1585190389\nTENOR: 5 years",
            ["toc"],
        ),
        (
            "Global Fixed Income Strategy\nSEPTEMBER 2026\n\n"
            "In this\nissue\nMarkets ........ 2\nCredit ........ 6\n\n",
            "Inflation fell to 3 percent.",
            ["cover", "toc"],
        ),
        (
            "Market Outlook\nNovember 2026\n\n"
            "For information only. Not for distribution to retail investors.\n\n",
            "The central bank held rates steady.",
            ["cover", "disclaimer"],
        ),
        (
            "For information only. Not for distribution to retail investors.\n",
            "The central bank held rates steady.",
            ["disclaimer"],
        ),
    ],
    ids=[
        "wrapped-with-heading",
        "wrapped-one-word-tail",
        "wrapped-after-glossary",
        "wrapped-after-number",
        "stamps-before-body",
        "split-issue-heading",
        "multi-sentence-disclaimer",
        "calls-after-disclaimer",
        "bullets-after-disclaimer",
        "colon-free-terms",
        "calls-after-toc",
        "numbered-call-before-dotted-row",
        "uppercase-financing-terms",
        "cover-before-split-issue",
        "cover-before-multi-sentence-disclaimer",
        "opening-multi-sentence-disclaimer",
    ],
)
def test_complete_body_starts_after_front_matter(front, body, kinds):
    lead = render(front + body)
    assert lead.meta["lead_offset"] == len(front)
    assert lead.text == body
    assert lead.meta["lead_skip_kinds"] == kinds
    assert not lead.meta["front_matter_only"]


@pytest.mark.parametrize(
    ("front", "body", "kinds"),
    [
        pytest.param(
            "",
            "Банк России повысил ключевую ставку на 200 б.п. в октябре 2026 г.\n\n"
            "Отказ от ответственности\n"
            "Настоящий материал подготовлен исключительно в информационных целях.\n\n"
            "Аналитическое управление.",
            None,
            id="year-and-basis-points-before-disclaimer",
        ),
        pytest.param(
            "",
            "Fitch downgraded Acme Holdings senior unsecured notes from BB to B.\n\n"
            "Disclaimer\nFor informational purposes only.\n\nPrepared by Credit Research.",
            None,
            id="credit-rating-before-disclaimer",
        ),
        pytest.param(
            "Abbreviations\nIG: Investment Grade\nHY: High Yield\n\n",
            "FITCH downgraded Acme Holdings senior unsecured notes from BB to B.\n\n"
            "Prepared by Credit Research.",
            ["glossary"],
            id="credit-rating-after-glossary",
        ),
        pytest.param(
            "",
            "Gazprom agreed to acquire a controlling stake in Sakhalin Energy Ltd.\n\n"
            "Disclaimer\nThis document is for informational purposes only.\n\n"
            "Prepared by Equity Research.",
            None,
            id="company-suffix-before-disclaimer",
        ),
        pytest.param(
            "Abbreviations\nLNG: Liquefied Natural Gas\n\n",
            "BHP agreed to acquire a controlling stake in Oz Minerals Ltd.\n\n"
            "Prepared by Equity Research.",
            ["glossary"],
            id="company-suffix-after-glossary",
        ),
        pytest.param(
            "",
            "BHP acquired Minerals Ltd.\n\nDisclaimer\nFor informational purposes only.",
            None,
            id="short-prose-ending-with-company-suffix",
        ),
        pytest.param(
            "",
            "BHP acquired Oz Minerals Pty. Ltd.\n\nDisclaimer\nFor informational purposes only.",
            None,
            id="prose-ending-with-proprietary-company-suffix",
        ),
        pytest.param(
            "Содержание\nОбзор рынка ........ 2\n\n",
            "Лукойл — Покупать, цель 9500\nГазпром — Продавать, цель 110\n"
            "Ключевая ставка повышена с 19 до 21\n\nОбзор подготовлен аналитическим управлением.",
            ["toc"],
            id="russian-analyst-calls",
        ),
        pytest.param(
            "Contents\nMarket Summary ........ 2\n\n",
            "Lukoil — Buy, Price Target 9500\nGazprom — Sell, Price Target 110\n"
            "Key policy rate raised from 19 to 21\n\nThis report was prepared by Equity Research.",
            ["toc"],
            id="english-analyst-calls",
        ),
        pytest.param(
            "Contents\nFinancial Highlights ........ 2\n\n",
            "Revenue (USD m) 12450\nEBITDA (USD m) 4320\nNet Debt (USD m) 8900\n\n"
            "This presentation is for institutional investors only.",
            ["toc"],
            id="financial-highlights-table",
        ),
        pytest.param(
            "Содержание\nПараметры выпуска ........ 2\n\n",
            "Эмитент: ООО Газпром Капитал\nОбъем выпуска: 50000000000\n"
            "Срок обращения (лет): 5\nКупон: 21\n\n"
            "Настоящий материал носит информационный характер.",
            ["toc"],
            id="russian-financing-terms",
        ),
        pytest.param(
            "Glossary\nECB: European Central Bank\n\n",
            "Overview\nECB policymakers signaled a pause in the\n"
            "Monetary Policy Council's tightening cycle today.",
            ["glossary"],
            id="wrapped-ecb-prose",
        ),
        pytest.param(
            "Сокращения\nЦБ: Центральный банк\n\n",
            "Обзор\nЦБ РФ принял решение повысить ключевую ставку на заседании\n"
            "Совета директоров в октябре 2026 года.",
            ["glossary"],
            id="wrapped-cbr-prose",
        ),
        pytest.param(
            "Abbreviations\nGDP: Gross Domestic Product\n\n",
            "Macro Outlook\nGDP growth accelerated in\nQ3 2026 across emerging markets.",
            ["glossary"],
            id="wrapped-gdp-prose",
        ),
        pytest.param(
            "Table of Contents\n1. Monetary Policy ........ 2\n",
            "Monetary Policy\nThe Central Bank of Russia raised the key policy rate on 25\n"
            "October 2026 to curb elevated inflation expectations.",
            ["toc"],
            id="wrapped-day-after-toc",
        ),
        pytest.param(
            "Table of Contents\n1. Outlook for 2027 ........ 2\n\n",
            "Outlook for 2027\nIn fiscal year 2026\nGlobal growth slowed to three percent.",
            ["toc"],
            id="wrapped-year-after-toc",
        ),
        pytest.param(
            "Belgenin orijinal metninin tercümeleri sadece bilgi amaçlıdır.\n",
            "Yönetici Özeti\nTürkiye Cumhuriyet Merkez Bankası politika faizini "
            "500 baz puan artırarak %50'ye yükseltti.\n\nKaynak: TCMB.",
            ["disclaimer"],
            id="body-on-translation-disclaimer-page",
        ),
        pytest.param(
            "Disclaimer\nThis document is for informational purposes only.\n\n",
            "CBR hiked the key rate by 200 bps to 21%, signaling more to come...\n\n"
            "Prepared by Research.",
            ["disclaimer"],
            id="prose-ellipsis-after-disclaimer",
        ),
    ],
)
def test_round4_substantive_lead_recall(front, body, kinds):
    lead = render(front + body)
    assert lead.meta["lead_offset"] == len(front)
    assert lead.meta.get("lead_skip_kinds") == kinds
    assert lead.meta["lead_skipped"] == ("front_matter" if kinds else None)
    assert not lead.meta["front_matter_only"]
    assert lead.text == body


@pytest.mark.parametrize(
    ("front", "body", "kinds"),
    [
        pytest.param(
            "Table of Contents\n1.2. Macroeconomic Conditions. Inflation and\n"
            "Monetary Policy Outlook ........................ 15\n"
            + "2. Financial Markets ................................................ 20\n" * 60
            + "\n",
            "1.2. Macroeconomic Conditions\nThe central bank raised rates by 100 bps today.",
            ["toc"],
            id="wrapped-arabic-toc-entry",
        ),
        pytest.param(
            "Table of Contents\nIV. Macroeconomic Conditions. Inflation and\n"
            "Monetary Policy Outlook ........................ 15\n",
            "Macroeconomic Conditions\nThe central bank raised rates by 100 bps today.",
            ["toc"],
            id="wrapped-roman-toc-entry",
        ),
        pytest.param(
            "KISALTMALAR\nTCMB: Türkiye Cumhuriyet Merkez Bankası\n"
            "TÜFE: Tüketici Fiyat Endeksi\n\n",
            "Politika faizi artırıldı.",
            ["glossary"],
            id="turkish-uppercase-abbreviations",
        ),
        pytest.param(
            "BAŞLICA TERİMLER\nTCMB: Türkiye Cumhuriyet Merkez Bankası\n\n",
            "Politika faizi artırıldı.",
            ["glossary"],
            id="turkish-uppercase-key-terms",
        ),
        pytest.param(
            "İÇİNDEKİLER TABLOSU VE KISALTMALAR\nTCMB: Türkiye Cumhuriyet Merkez Bankası\n\n",
            "Politika faizi artırıldı.",
            ["toc", "glossary"],
            id="turkish-uppercase-contents-and-abbreviations",
        ),
        pytest.param(
            "Сокращения\nЦБ — Центральный банк\nб.п. — базисный пункт\n\n",
            "Банк России повысил ставку.",
            ["glossary"],
            id="lowercase-dotted-cyrillic-abbreviation",
        ),
        pytest.param(
            "Abbreviations\nECB — European Central Bank\nbps — basis points\np.a. — per annum\n\n",
            "The central bank raised rates today.",
            ["glossary"],
            id="lowercase-latin-abbreviations",
        ),
        pytest.param(
            "TMT Sector Strategy\n2025 – 2029\n\n"
            "Approved by the Board of Directors on 26 February 2025\n\n"
            "Table of Contents\nExecutive Summary ........ 2\n\n",
            "Telecommunications is at the heart of digital transformation.",
            ["cover", "toc"],
            id="separate-board-approval",
        ),
        pytest.param(
            "PUBLIC\n\nTMT Sector Strategy\n2025 – 2029\n\n"
            "Table of Contents\nExecutive Summary ........ 2\n\n",
            "Telecommunications is at the heart of digital transformation.",
            ["cover", "toc"],
            id="separate-public-banner",
        ),
    ],
)
def test_round4_front_matter_structure(front, body, kinds):
    lead = render(front + body)
    assert lead.meta["lead_offset"] == len(front)
    assert lead.meta["lead_skipped"] == "front_matter"
    assert lead.meta["lead_skip_kinds"] == kinds
    assert not lead.meta["front_matter_only"]
    assert lead.text == body


@pytest.mark.parametrize(
    ("front", "body", "offset", "kinds"),
    [
        pytest.param(
            "Содержание\nОбзор рынка ........ 2\n1\n\n",
            "Обзор рынка\nЛукойл — Покупать, цель 9500\nГазпром — Продавать, цель 110\n"
            "Ключевая ставка повышена с 19 до 21\n2\n\n"
            "Обзор подготовлен аналитическим управлением.",
            37,
            ["toc"],
            id="1.1a-page-number-after-russian-calls",
        ),
        pytest.param(
            "PUBLIC\nEquity Strategy | Table of Contents\nRecommendations ........ 2\n1\nPUBLIC\n\n",
            "PUBLIC\nEquity Strategy | Recommendations\nLukoil — Buy, Price Target 9500\n"
            "Gazprom — Sell, Price Target 110\n2\nPUBLIC\n\n"
            "This report was prepared by Equity Research.",
            80,
            ["toc"],
            id="1.1b-running-classification-stamps",
        ),
        pytest.param(
            "Contents\nFinancial Highlights ........ 2\n\n",
            "Financial Highlights\nRevenue (USD m) 12450\nEBITDA (USD m) 4320\n"
            "Net Debt (USD m) 8900\n2\n\nThis presentation is for institutional investors only.",
            42,
            ["toc"],
            id="1.1c-page-number-after-financial-highlights",
        ),
        pytest.param(
            "Содержание\nПараметры выпуска ........ 2\n\n",
            "Эмитент: ООО Газпром Капитал\nОбъем выпуска: 50000000000\n"
            "Срок обращения (лет): 5\nКупон: 21\n2\n\n"
            "Настоящий материал носит информационный характер.",
            41,
            ["toc"],
            id="1.1d-page-number-after-financing-terms",
        ),
        pytest.param(
            "Содержание\nПараметры выпуска ........ 2\n\n",
            "Эмитент: ООО Газпром Капитал\nОбъем выпуска: 50000000000\n"
            "Срок обращения (лет): 5\nКупон: 21\n\uf026 к Содержанию\n\n"
            "Настоящий материал носит информационный характер.",
            41,
            ["toc"],
            id="1.1e-running-footer-after-financing-terms",
        ),
        pytest.param(
            "Abbreviations\nEBITDA: Earnings Before Interest, Taxes, Depreciation and Amortization\n\n",
            "Financial Highlights\nRevenue (USD m) 12450\nEBITDA (USD m) 4320\n2\n\n"
            "For institutional investors only.",
            86,
            ["glossary"],
            id="1.1f-page-number-on-body-page-after-glossary",
        ),
        pytest.param(
            "",
            "Gazprom agreed to acquire a controlling stake in\nSakhalin Energy Ltd.\n\n"
            "Disclaimer\nThis document is for informational purposes only.\n\n"
            "Prepared by Equity Research.",
            0,
            None,
            id="1.2a-wrapped-company-suffix",
        ),
        pytest.param(
            "",
            "BHP Acquires Oz Minerals Ltd.\n\n"
            "Disclaimer\nThis document is for informational purposes only.\n\n"
            "Prepared by Equity Research.",
            0,
            None,
            id="1.2b-single-line-company-suffix",
        ),
        pytest.param(
            "Abbreviations\nLNG: Liquefied Natural Gas\n",
            "BHP Acquires Oz Minerals Ltd.\n\nPrepared by Equity Research.",
            41,
            ["glossary"],
            id="1.2c-company-suffix-on-glossary-page",
        ),
        pytest.param(
            "",
            "Market Snapshot\nUS 10Y 4.25\nRUONIA 21.00\nBrent $74.50\n\n"
            "Disclaimer\nFor informational purposes only.\n\nPrepared by Macro Research.",
            0,
            None,
            id="1.3a-opening-market-snapshot",
        ),
        pytest.param(
            "",
            "Lukoil — Buy, Price Target 9500\nGazprom — Sell, Price Target 110\n"
            "Key policy rate raised from 19 to 21\n\n"
            "Disclaimer\nThis document is for informational purposes only.\n\n"
            "Prepared by Equity Research.",
            0,
            None,
            id="1.3b-opening-price-targets",
        ),
        pytest.param(
            "",
            "Лукойл — Покупать, цель 9500\nГазпром — Продавать, цель 110\n"
            "Ключевая ставка повышена с 19 до 21\n\n"
            "Disclaimer\nFor informational purposes only.\n\nАналитическое управление.",
            0,
            None,
            id="1.3c-opening-russian-calls",
        ),
        pytest.param(
            "",
            "Параметры выпуска облигаций\nЭмитент: ООО Газпром Капитал\n"
            "Объем выпуска: 50 млрд руб\nСрок обращения: 5 лет\nСтавка купона: 21 годовых\n\n"
            "Disclaimer\nFor informational purposes only.\n\nДепартамент долгового капитала.",
            0,
            None,
            id="1.3d-opening-russian-financing-terms",
        ),
        pytest.param(
            "Contents\nCredit Markets ........ 2\n\n",
            "CDX IG 5Y spread widened in October from 52 to 68\n"
            "DM sovereign bond issuance rose in Q3 to 450\n\nPrepared by Credit Strategy.",
            36,
            ["toc"],
            id="1.4a-credit-market-acronyms",
        ),
        pytest.param(
            "Contents\nKey Takeaways ........ 2\n\n",
            "1. Policy rate hiked by the central bank from 19 to 21\n"
            "2. Brent crude oil forecast raised for next year to 85\n\nPrepared by Macro Research.",
            35,
            ["toc"],
            id="1.4b-numbered-english-takeaways",
        ),
        pytest.param(
            "Содержание\nОсновные выводы ........ 2\n\n",
            "1. Ключевая ставка Банка России повышена с 19 до 21\n"
            "2. Прогноз цены нефти Brent повышен на следующий год до 85\n\n"
            "Обзор подготовлен аналитическим управлением.",
            39,
            ["toc"],
            id="1.4c-numbered-russian-takeaways",
        ),
        pytest.param(
            "Отказ от ответственности\n"
            "Настоящий материал подготовлен исключительно в информационных целях.\n\n",
            "Банк России повысил ключевую ставку на 200 б.п. до 21%.",
            95,
            ["disclaimer"],
            id="2.1a-russian-disclaimer",
        ),
        pytest.param(
            "Important information\n"
            "This marketing communication is intended only for institutional investors.\n\n",
            "Global equities rallied 4% in October.",
            98,
            ["disclaimer"],
            id="2.1b-institutional-disclaimer",
        ),
    ],
)
def test_round5_exact_lead(front, body, offset, kinds):
    lead = render(front + body)
    assert lead.meta["lead_offset"] == offset
    assert lead.text == body
    assert lead.meta["lead_skipped"] == ("front_matter" if offset else None)
    assert lead.meta.get("lead_skip_kinds") == kinds
    assert not lead.meta["front_matter_only"]


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            "Financial Highlights\nRevenue (USD m) 12450\n\uf026 Back to contents",
            id="footer-without-market-cue",
        ),
        pytest.param(
            "CDX IG spreads 68\nDM issuance 450",
            id="dotless-acronyms-without-preposition",
        ),
        pytest.param(
            "1. Policy rate raised to   21\n2. Brent forecast 85",
            id="preposition-before-padded-figure",
        ),
    ],
)
def test_round5_ambiguous_toc_body_is_retained(body):
    front = "Contents\nHighlights ........ 2\n\n"
    body += "\n\nPrepared by Research."
    lead = render(front + body)
    assert lead.meta["lead_offset"] == len(front)
    assert lead.meta["lead_skip_kinds"] == ["toc"]
    assert not lead.meta["front_matter_only"]
    assert lead.text == body


@pytest.mark.parametrize(
    ("heading", "body"),
    [
        pytest.param(
            "Important information",
            "This report was prepared after the board approved the merger.",
            id="english-publication-prose",
        ),
        pytest.param(
            "Отказ от ответственности",
            "Настоящий обзор подготовлен после объявления о слиянии компаний.",
            id="russian-publication-prose",
        ),
    ],
)
def test_round5_disclaimer_heading_retains_ambiguous_prose(heading, body):
    lead = render(f"{heading}\n{body}")
    assert lead.meta["lead_offset"] == len(heading) + 1
    assert lead.meta["lead_skip_kinds"] == ["disclaimer"]
    assert not lead.meta["front_matter_only"]
    assert lead.text == body


@pytest.mark.parametrize(
    ("preamble", "toc", "separator", "kinds"),
    [
        (
            "",
            "The Bank of New York Mellon Corporation LCR Disclosure\nTable of Contents\n",
            "\n\n",
            ["toc"],
        ),
        ("", "PUBLIC\nTMT Sector Strategy | Table of Contents\n", "\n\n", ["toc"]),
        (
            "Disclaimer\nFor information only.\n\n",
            "The Bank of New York Mellon Corporation LCR Disclosure\nTable of Contents\n",
            "\n\n",
            ["disclaimer", "toc"],
        ),
        (
            "",
            "The Bank of New York Mellon Corporation LCR Disclosure\nTable of Contents\n",
            "\n",
            ["toc"],
        ),
    ],
)
def test_running_header_before_toc(preamble, toc, separator, kinds):
    front = preamble + toc + "Introduction ........ 2" + separator
    body = "In this Liquidity Coverage Ratio Disclosure, references to BNY Mellon refer to the company."
    lead = render(front + body)
    assert lead.meta["lead_offset"] == len(front)
    assert lead.text == body
    assert lead.meta["lead_skip_kinds"] == kinds


def test_unchanged_signature_and_q11k_history():
    doc = Document(id=uuid4(), clean_text="The central bank cut rates today.", content_version=1)
    kw = {"source_slug": "test", "policy": SelectionPolicy()}
    current = triage.triage_document(doc, **kw)
    old = triage.triage_document(doc, **kw, v5_q11k=True)
    assert triage._input_signature(current, "same-sha") == triage._input_signature(old, "same-sha")


@pytest.mark.parametrize("front_only", [False, True], ids=["body-after-toc", "toc-only"])
def test_unchanged_signature_with_skip_kinds(front_only):
    toc = "Contents\n\nMarkets ........ 7"
    excerpt = toc if front_only else "Inflation fell to 3 percent."
    body = toc if front_only else f"{toc}\n\n{excerpt}"
    doc = Document(id=uuid4(), clean_text=body, content_version=1)
    kwargs = {"source_slug": "test", "policy": SelectionPolicy()}
    current = triage.triage_document(doc, **kwargs)
    q11k = triage.triage_document(doc, **kwargs, v5_q11k=True)

    assert current.text == q11k.text == excerpt
    assert q11k.meta["lead_offset"] == (0 if front_only else 30)
    assert q11k.meta["front_matter_only"] is front_only
    assert "lead_skip_kinds" not in q11k.meta
    assert current.meta == {**q11k.meta, "lead_skip_kinds": ["toc"]}
    assert triage._input_signature(current, "same-sha") == triage._input_signature(q11k, "same-sha")


def test_v6_prompt_rules_and_history():
    assert triage.TRIAGE_PROMPT_VERSION == "triage-v8"
    assert triage.sha256_hex(triage.TRIAGE_PROMPT_V5.strip()) == (
        "94e72d44343e038aed230fb8c7916069023e02f58ca174dea25bbac9dd6f0b3c"
    )
    assert triage.sha256_hex(triage.TRIAGE_PROMPT_V5.strip()) != triage.TRIAGE_TEMPLATE_SHA
    prompt = triage.TRIAGE_PROMPT_V6.lower()
    for phrase in (
        "filer metadata",
        "item 8.01",
        "constitutions",
        "change of control",
        "committee minutes",
        "consultation",
        "custody",
        "boilerplate",
        "forecast_or_house_view",
        "calibrated probability",
        "true or false",
        "execution terms",
        "isin",
    ):
        assert phrase in prompt


@pytest.mark.parametrize(
    ("heading", "row", "kind"),
    [
        ("Contents", "Markets ........ 7", "toc"),
        ("Table of Contents", "Markets ........ 7", "toc"),
        ("In this issue", "Markets ........ 7", "toc"),
        ("Glossary", "GDP: Gross Domestic Product", "glossary"),
        ("Abbreviations", "GDP Gross Domestic Product", "glossary"),
        ("Acronyms", "GDP\nCPI", "glossary"),
        ("Disclaimer", "This document is for informational purposes only.", "disclaimer"),
        (
            "Important information",
            "This marketing communication is intended only for institutional investors.",
            "disclaimer",
        ),
        ("Содержание", "Рынки ........ 7", "toc"),
        ("Оглавление", "Рынки ........ 7", "toc"),
        ("Сокращения", "ЦБ: Центральный банк", "glossary"),
        ("Глоссарий", "ВВП Валовой внутренний продукт", "glossary"),
        (
            "Отказ от ответственности",
            "Настоящий материал подготовлен исключительно в информационных целях.",
            "disclaimer",
        ),
        ("İçindekiler", "Piyasalar ........ 7", "toc"),
        ("İçindekiler Tablosu", "Piyasalar ........ 7", "toc"),
        ("Kısaltmalar", "TCMB: Türkiye Cumhuriyet Merkez Bankası", "glossary"),
        ("Başlıca Terimler", "TÜFE Tüketici Fiyat Endeksi", "glossary"),
    ],
    ids=[
        "contents",
        "table-of-contents",
        "in-this-issue",
        "glossary",
        "abbreviations",
        "acronyms",
        "disclaimer",
        "important-information",
        "russian-contents",
        "russian-index",
        "russian-abbreviations",
        "russian-glossary",
        "russian-disclaimer",
        "turkish-contents",
        "turkish-table-of-contents",
        "turkish-abbreviations",
        "turkish-key-terms",
    ],
)
def test_multilingual_headings(heading, row, kind):
    front = f"{heading}\n{row}\n\n"
    lead = render(front + "The bank cut rates today.")
    assert lead.text.startswith("The bank cut rates today.")
    assert lead.meta["lead_offset"] > 0
    assert lead.meta["lead_offset"] == len(front)
    assert lead.meta["lead_skip_kinds"] == [kind]


def test_entries_and_market_table_stop():
    front = (
        "Contents\nExecutive Summary 3\n1.4 Listing Rules interpretation 3\n"
        "IV. Markets 13\n§ 1. Rules 5\nСтатья 1. Terms 5\nAppendix .....\n7"
    )
    lead = render(front + "\n\nUSD/RUB 62.7 3.63%\nRUS 10Y 5.02 0.26")
    assert lead.text.startswith("USD/RUB 62.7")
    assert lead.meta["lead_skip_kinds"] == ["toc"]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            "Lukoil — Buy, Target Price RUB 9500\nGazprom — Sell, Target Price RUB 110\nKey rate raised from 19 to 21\nDisclaimer\nThis note is prepared by Research for institutional clients.",
            "Lukoil",
        ),
        (
            "Contents\nOverview ........ 2\n\nIn Q3 2026, GDP growth accelerated sharply across the region. See Table 1\n\nAppendix ........ 9",
            "In Q3",
        ),
        (
            "Disclaimer\nThis document is for informational purposes only.\n\nIssuer: Gazprom Capital LLC\nISIN: XS1585190389\nAmount: USD 750,000,000\nCoupon: 5.35% per annum\nTenor: 5 years\n\nFor informational purposes only.",
            "Issuer:",
        ),
        (
            "Содержание\nНовости и события 3\n\nИндикаторы ставок и облигаций\nRuonia 7.10 0.05\nMosPRIME 3M 7.30 0.00\n\nНастоящий обзор подготовлен аналитическим управлением.",
            "Индикаторы",
        ),
        (
            "Glossary and abbreviations\n"
            + "GDP: gross domestic product\n" * 150
            + "Inflation fell to 3 percent as the central bank cut rates.",
            "Inflation fell",
        ),
        (
            "Table of Contents\n1. Executive Summary\n1.1 Overview ........ 3\n\nInflation fell to 3 percent.",
            "Inflation fell",
        ),
        (
            "Abbreviations\nFX Foreign exchange\nU.S. Dollars United States Dollars\n\nInflation fell to 3 percent.",
            "Inflation fell",
        ),
        (
            "Утверждено приказом от 14 сентября 2026 года\nГенеральный директор ООО «АТОН»\nА. М. Звездочкин\n\nСОДЕРЖАНИЕ\nСтатья 1. Услуги ........ 5\n\n1. ООО «АТОН» оказывает депонентам услуги.",
            "1. ООО",
        ),
        (
            "Constitution\nof\nMacquarie Group Pty. Ltd.\nACN 122 169 279\n\nContents\n1 Definitions 1\n\nIn this Constitution unless the contrary intention appears.",
            "In this Constitution",
        ),
        (
            "In this\nissue\nMarkets ........ 2\nCredit ........ 6\n\nInflation fell to 3 percent.",
            "Inflation fell",
        ),
        (
            "GLOBAL ECONOMIC OUTLOOK\nNovember 2026\n\nThis document is provided for informational purposes only and is not investment advice.\n\nInflation fell to 3 percent.",
            "Inflation fell",
        ),
    ],
)
def test_review_recall_and_front_matter(body, expected):
    assert render(body).text.startswith(expected)


@pytest.mark.parametrize(
    "heading",
    [
        "Disclaimer:",
        "Отказ от ответственности",
        "Translation notice",
        "Copyright",
        "Distribution notice",
        "Title page",
    ],
)
def test_historical_headings_remain_front_matter(heading):
    assert render(heading + "\nFor information only.").meta["front_matter_only"]


def test_body_before_footer_keeps_signature():
    doc = Document(
        id=uuid4(),
        clean_text="The central bank cut rates today.\nDisclaimer\nFor informational purposes only.",
        content_version=1,
    )
    kwargs = {"source_slug": "test", "policy": SelectionPolicy()}
    current = triage.triage_document(doc, **kwargs)
    old = triage.triage_document(doc, **kwargs, v5_q11k=True)
    assert triage._input_signature(current, "same") == triage._input_signature(old, "same")


@pytest.mark.parametrize(
    "body",
    [
        "Contents\n" + "." * 39980 + "X\n",
        "Glossary\n" + "AB\n" * 13330,
        "Glossary\n" + ("A" * 999 + "\n") * 40,
        "Glossary\n" + ("9" * 999 + "\n") * 40,
        "10" + " " * 39950 + "X\n\nContents\nMarkets ........ 2",
        "notes " + "1 " * 19990 + "X",
        "купон" * 8000,
        "доходност" * 4444,
        "matur" * 8000,
        "погашени" * 5000,
        "In this issue\n1 Markets\n" + "A." * 19980 + "X\n",
    ],
    ids=[
        "toc-dots",
        "glossary-short",
        "glossary-letters",
        "glossary-digits",
        "approval-spaces",
        "financing-repeated-numbers",
        "financing-coupon-stems",
        "financing-yield-stems",
        "financing-maturity-stems",
        "financing-redemption-stems",
        "issue-dotted-initials",
    ],
)
def test_hostile_front_matter_cpu_budget(body):
    import subprocess
    import sys

    code = """import signal
import sys
import time
from mi.annotation.triage import _EXECUTION_TERM, _financing_terms, _lead
signal.signal(signal.SIGPROF, signal.SIG_DFL)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGPROF})
body = sys.stdin.read()
start = time.process_time()
signal.setitimer(signal.ITIMER_PROF, 1)
_lead(body, 1000)
_EXECUTION_TERM.search(body)
_financing_terms("notes " + body)
signal.setitimer(signal.ITIMER_PROF, 0)
elapsed = time.process_time() - start
assert elapsed < 1, elapsed
"""
    result = subprocess.run([sys.executable, "-c", code], input=body, text=True, timeout=300)
    assert result.returncode == 0


def test_q11k_archived_renderer_has_distinct_signature():
    body = (
        "Contents\n"
        + "Markets ........ 7\n" * 200
        + "Acronyms\nGDP: Gross Domestic Product\n"
        + "Inflation fell to 3 percent.\n" * 1000
    )
    doc = Document(id=uuid4(), clean_text=body, content_version=1)
    kwargs = {"source_slug": "test", "policy": SelectionPolicy(lead_chars=200)}
    q11k = triage.triage_document(doc, **kwargs, v5_q11k=True)
    assert q11k.text.startswith("Acronyms\n")
    signature = triage._input_signature(q11k, "same-sha")
    for option in ({}, {"previous_v5": True}, {"expanded_v5": True}, {"original_v5": True}):
        other = triage.triage_document(doc, **kwargs, **option)
        assert other.text != q11k.text
        assert triage._input_signature(other, "same-sha") != signature
