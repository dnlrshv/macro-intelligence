import json
from pathlib import Path

import pytest

from mi.annotation import triage
from tests.annotation.test_q11m_front_matter import render

FIXTURES = Path(__file__).parent / "fixtures"
FINANCING = json.loads((FIXTURES / "triage_financing_cases.json").read_text())
TOC = json.loads((FIXTURES / "triage_toc_continuation_cases.json").read_text())


def test_prompt_v7_history_and_rules():
    assert triage.TRIAGE_PROMPT_VERSION == "triage-v8"
    assert triage.sha256_hex(triage.TRIAGE_PROMPT_V6.strip()) == (
        "ccc385af7fa6df8b1f23ac878bf3ca0881a10ff98ddfffce10fdc5374f2b2d1f"
    )
    assert triage.sha256_hex(triage.TRIAGE_PROMPT.strip()) == triage.TRIAGE_TEMPLATE_SHA
    assert triage.TRIAGE_PROMPT_V6 != triage.TRIAGE_PROMPT
    for phrase in (
        "100% of par",
        "100% от номинала",
        "doc_class=news",
        "order-submission instructions",
        "philanthropy",
        "sidebar",
        "покупка от уровней",
        "Основная идея: ставка на",
        "source name",
        "identical verdict and class",
    ):
        assert phrase in " ".join(triage.TRIAGE_PROMPT.split())


@pytest.mark.parametrize("case", FINANCING, ids=lambda c: c["id"])
def test_financing_cases(case):
    assert triage._financing_terms(case["text"]) is case["detector_fires"]


def test_custody_isin_without_issuance():
    assert not triage._financing_terms("Custody and registrar payment details: ISIN RU000A1090N4")


@pytest.mark.parametrize("case", TOC, ids=lambda c: c["id"])
def test_toc_continuations(case):
    lead = render(case["text"])
    if case["kind"] == "skip":
        assert lead.text.lstrip().startswith(case["lead_must_start_with"])
        assert lead.meta["lead_skipped"] == "front_matter"
        assert not lead.meta["front_matter_only"]
    else:
        assert case["lead_must_start_with"] in lead.text


@pytest.mark.parametrize(
    "term",
    [
        "ISIN RU000A1090N4",
        "100% of par",
        "100% от номинала",
        "coupon 7.5%",
        "yield 6%",
        "доходность 6%",
        "6% yield",
        "5 billion USD",
        "USD 5 billion",
        "5 млрд руб",
        "5млрд руб",
        "maturity 12/12/2030",
        "maturity 12 December 2030",
        "дата погашения 12 декабря 2030",
        "5-year bond",
    ],
)
def test_execution_terms_and_issuance_required(term):
    assert triage._financing_terms(f"Bond offering: {term}")
    assert not triage._financing_terms(f"Custody details: {term}")


def test_inflected_coupon_rate():
    assert triage._financing_terms("размещение облигаций: ставка купона 7,5%")


def test_unchanged_input_signature_without_detector_match():
    from uuid import uuid4

    from mi.annotation.selection import SelectionPolicy
    from mi.db.models import Document

    doc = Document(id=uuid4(), clean_text="Custody ISIN RU000A1090N4.", content_version=1)
    policy = SelectionPolicy(lead_chars=3000)
    current = triage.triage_document(doc, source_slug="test", policy=policy)
    old = triage.triage_document(doc, source_slug="test", policy=policy, v6_q11m=True)
    assert triage._input_signature(current, "same") == triage._input_signature(old, "same")


@pytest.mark.parametrize(
    ("length", "confidence", "term", "expected"),
    [
        (3001, 0.9, "ISIN RU000A1090N4", "high_confidence_execution_terms"),
        (3000, 0.9, "ISIN RU000A1090N4", None),
        (3001, 0.89, "ISIN RU000A1090N4", None),
        (3001, 0.9, "custody details", None),
    ],
)
def test_targeted_audit_boundaries(length, confidence, term, expected):
    from uuid import uuid4

    from mi.annotation.selection import SelectionPolicy
    from mi.db.models import Document

    body = term + " " + "x" * (length - len(term) - 1)
    doc = Document(id=uuid4(), clean_text=body, content_version=1)
    policy = SelectionPolicy(lead_chars=3000, triage_audit_fraction=0.0)
    lead = triage.triage_document(doc, source_slug="test", policy=policy)
    verdict = triage.TriagePayload(
        worth_annotating=False, doc_class="other", reason="fake", confidence=confidence
    )
    assert triage._review_reason(doc, lead, verdict, policy) == (None, expected)


def test_wrapped_undotted_entry_and_subheading():
    body = (
        "Contents\nFinancial Statements\nA report with a very long\n"
        "wrapped entry 5\nCash flows 6\nAccounts 7\n\n"
        "Revenue rose significantly during the quarter."
    )
    lead = render(body)
    assert lead.text.startswith("Revenue rose significantly")


def test_single_wrapped_undotted_entry():
    lead = render("Contents\nA report with a very long\nwrapped entry 5\n\nRevenue rose 10%.")
    assert lead.text.startswith("Revenue rose 10%.")


def test_single_wrapped_entry_with_uppercase_continuation():
    lead = render("Contents\nFinancial Results for\nNorth America 5\n\nRevenue rose 10%.")
    assert lead.text.startswith("Revenue rose 10%.")


@pytest.mark.parametrize("leader", ["............ 5", ". . . . 5", "............\n5"])
def test_wrapped_dotted_entry(leader):
    front = f"Contents\n1. U.S. Financial Results for\nNorth America {leader}\n\n"
    body = "Revenue rose 10%."
    for archived in (False, True):
        lead = render(front + body, v6_q11m=archived)
        assert lead.text == body
        assert lead.meta["lead_offset"] == len(front)
        assert lead.meta["lead_skip_kinds"] == ["toc"]
        assert not lead.meta["front_matter_only"]


@pytest.mark.parametrize(
    "body",
    [
        "CBR raised the key rate by 200 bps to 21% today.\n"
        "Bank A 10\nBank B 12\nBank C 15\n\nAnalysts expect further tightening in Q4.",
        "Contents of the leaked Treasury memo point to wider tariff exemptions.\n"
        "Macro and market impact are significant.\nItem A 1\nItem B 2\nItem C 3\n\n"
        "Reporting by Jane Doe.",
        "Bank A 10\nBank B 12\nBank C 15\n\nAnalysts expect further tightening in Q4.",
    ],
)
def test_numbered_rows_do_not_hide_opening_prose(body):
    assert render(body).meta["lead_offset"] == 0


def test_toc_continuation_preserves_interleaved_mission_prose():
    body = (
        "First Look Institute\n2021\n\nContents\nGiving democracy a fighting chance.\n"
        "First Look Institute is a nonprofit organization committed to fearless reporting.\n"
        "Letter From the CEO 2\nBy the Numbers 5\nAccolades & Awards 6\n\n"
        "Letter From the CEO\nDear Friends, thank you."
    )
    assert "Giving democracy a fighting chance." in render(body).text


def test_toc_dotted_leader_preserves_interleaved_mission_prose():
    front = "Contents\nLetter from the CEO ............ 2\n"
    body = (
        "The institute will expand its reporting to five new cities next year.\n"
        "Accolades and Awards ............ 6\n\n"
        "Appendix. This section lists the directors."
    )
    for archived in (True, False):
        lead = render(front + body, v6_q11m=archived)
        assert lead.meta["lead_offset"] == len(front)
        assert lead.text == body
        assert lead.meta["lead_skip_kinds"] == ["toc"]
        assert not lead.meta["front_matter_only"]


@pytest.mark.parametrize("heading", ["Contents", "Contents Page"])
def test_toc_subheading_before_two_undotted_rows(heading):
    body = (
        f"{heading}\nReport of Independent Certified Public Accountants 3\n"
        "Financial Statements\nStatement of financial position 5\n"
        "Statement of activities 6\n\nGRANT THORNTON LLP\nIndependent auditor report."
    )
    assert render(body).text.startswith("GRANT THORNTON LLP")


def test_contents_page_preserves_archived_v6_renderer():
    body = "Contents Page\nFirst entry 2\nSecond entry 3\n\nRevenue rose 10%."
    assert triage._lead(body, 3000, v6_q11m=True)[1] == 0
    assert triage._lead(body, 3000)[0].startswith("Revenue rose 10%.")


def test_toc_subheading_among_undotted_rows():
    body = (
        "Contents Page\nReport 3\nFinancial Statements\nPosition 5\nActivities 6\n"
        "Cash flows 7\n\nGRANT THORNTON LLP\nIndependent auditor report."
    )
    assert render(body).text.startswith("GRANT THORNTON LLP")


@pytest.mark.parametrize(
    "text",
    [
        "Custody notice: see publication1 regarding account issues.",
        "Уведомление депозитария от 14 сентября 2026 года об изменении реквизитов хранения облигаций.",
        "Please note: custody and registrar details for client accounts changed in 2024, Europe.",
        "50% of participants attended the charity gala on social issues.",
        "Bond notice 17\nEUR details.",
        "Выпуск 1. Рубрика справочника.",
        "Bond notes: precoupon 7%.",
        "Bond notes: 7% overyield.",
        "Bond notes: prematurity 12/12/2030.",
    ],
)
def test_financing_false_positives(text):
    assert not triage._financing_terms(text)


@pytest.mark.parametrize("word", ["сборе", "сбора"])
def test_inflected_order_collection(word):
    assert triage._financing_terms(f"Уведомление о {word} заявок: ISIN RU000A1090N4")


def test_financing_cpu_budget():
    import signal

    def timeout(*_args):
        raise AssertionError("financing detector exceeded CPU budget")

    previous = signal.signal(signal.SIGPROF, timeout)
    signal.setitimer(signal.ITIMER_PROF, 1)
    try:
        assert not triage._financing_terms("bond 1" + " " * 39950 + "X")
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, previous)


@pytest.mark.parametrize(
    "body",
    [
        "Lukoil — Buy, Target Price RUB 9500\nWe upgrade Lukoil to Buy as free cash flow surges.\n\n2025 Target 550\n2026 Target 620\n2027 Target 700\n\nContacts: Research Department.",
        "CBR hiked the key rate by 200 bps to 21% and signalled further tightening.\n\nQ4 2026 rate 21\nQ1 2027 rate 20\nQ2 2027 rate 18\n\nPress service of the Bank of Russia.",
        "Содержание нового пакета санкций ЕС касается торговли.\n\n2025 Trade 550\n2026 Trade 620\n2027 Trade 700\n\nФото: ТАСС",
        "Brent $80.5 75\nWTI $76.2 71\nUrals $68.4 65\n\nContacts: Research",
    ],
)
def test_continuation_keeps_substantive_opening(body):
    assert render(body).meta["lead_offset"] == 0


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            "Газпром нефть: сильные результаты\n09 октября 2024\n\n"
            "Текущая цена, руб 512\nПокупка от уровней 400-440\nЦелевая цена, руб 600\n\n"
            "Выручка компании выросла на 15% г/г по итогам квартала.",
            id="house-call",
        ),
        pytest.param(
            "Gazprom Neft 3Q24 Review\nSolid Broker\n\n"
            "Revenue (RUB bn) 945\nEBITDA (RUB bn) 310\nNet Income (RUB bn) 165\n\n"
            "Gazprom Neft reported strong Q3 results.",
            id="earnings-kpis",
        ),
        pytest.param(
            "Earnings Review\n29 November 2026\n\n"
            "Revenue (RUB bn) 101\n2027 Revenue (RUB bn) 125\n2028 Revenue (RUB bn) 156\n\n"
            "Revenue rose 4%, EBITDA rose 3%, and net income fell 2%.",
            id="ascending-kpis-before-market-prose",
        ),
        pytest.param(
            "Газпром нефть: сильные результаты за 3К24\n09 октября 2024\n\n"
            "Покупка от уровней 400-440\nТекущая цена, руб 512\nЦелевая цена, руб 600\n\n"
            "Финансовые показатели\nВыручка 800 945 1050\nEBITDA 280 310 350",
            id="ascending-house-call-before-table",
        ),
        pytest.param(
            "Gazprom Neft 3Q24 Review\n29 November 2026\n\n"
            "Net Income (RUB bn) 165\nEBITDA (RUB bn) 310\nRevenue (RUB bn) 945\n\n"
            "Financial Highlights\nRevenue 800 900 945\nEBITDA 250 280 310",
            id="ascending-kpis-before-table",
        ),
        pytest.param(
            "Gazprom Neft 3Q24 Review\n29 November 2026\n\n"
            "Entry level 400-440\nShare price 512\nTarget price (RUB) 600\n\n"
            "Financial Highlights\nRevenue 800 900 945\nEBITDA 250 280 310",
            id="parenthesized-target-price-before-table",
        ),
        pytest.param(
            "Gazprom Neft 3Q24 Review\n29 November 2026\n\n"
            "Buy 400-440\nLast close 512\nTarget 600\n\n"
            "Financial Highlights\nRevenue 800 900 945\nEBITDA 250 280 310",
            id="english-house-call-before-table",
        ),
        pytest.param(
            "Газпром нефть: сильные результаты за 3К24\n09 октября 2024\n\n"
            "Покупать 400-440\nЦена акции (руб) 512\nЦель (руб) 600\n\n"
            "Финансовые показатели\nВыручка 800 945 1050\nEBITDA 280 310 350",
            id="russian-house-call-before-table",
        ),
        pytest.param(
            "Gazprom Neft 3Q24 Review\n29 November 2026\n\n"
            "Net Income ($m) 165\nEBITDA ($m) 310\nRevenue ($m) 945\n\n"
            "Financial Highlights\nRevenue 800 900 945\nEBITDA 250 280 310",
            id="kpis-with-attached-units-before-table",
        ),
        pytest.param(
            "Gazprom Neft 3Q24 Review (RUB bn)\n29 November 2026\n\n"
            "Net Income 165\nEBITDA 310\nRevenue 945\n\n"
            "Financial Highlights\nRevenue 800 900 945\nEBITDA 250 280 310",
            id="kpis-with-unit-in-header-before-table",
        ),
        pytest.param(
            "Газпром нефть\nОсновная идея: ставка на дивиденды\nПокупка от уровней 400-440\n"
            "Целевая цена, руб 600\n09 октября 2024\n\n"
            "Отказ от ответственности\nНастоящий обзор подготовлен исключительно в информационных целях.\n\n"
            "Обзор результатов за 3К24\nВыручка компании составила 945 млрд руб.",
            id="russian-house-call-before-disclaimer",
        ),
        pytest.param(
            "Gazprom Neft 3Q24 Review\nCurrent price, RUB 512\nTarget price (RUB) 600\n29 November 2026\n\n"
            "Disclaimer\nThis report is prepared solely for informational purposes.\n\n"
            "3Q24 Results Review\nRevenue reached RUB 945 bn.",
            id="english-house-call-before-disclaimer",
        ),
        pytest.param(
            "Gazprom Neft 3Q24 Review\nRevenue (RUB bn) 945\nEBITDA (RUB bn) 310\nNet Income (RUB bn) 165\n"
            "29 November 2026\n\nDisclaimer\nThis report is prepared solely for informational purposes.\n\n"
            "3Q24 Results Review\nRevenue reached RUB 945 bn.",
            id="kpis-before-disclaimer",
        ),
    ],
)
def test_opening_integer_summary_tables_remain_in_the_lead(body):
    lead = render(body)
    assert lead.text == body
    assert lead.meta["lead_offset"] == 0
    assert lead.meta["lead_skipped"] is None
    assert not lead.meta["front_matter_only"]


@pytest.mark.parametrize("first_page", [1, 20])
def test_unheaded_toc_preserves_first_data_table(first_page):
    front = (
        f"Annual Report\n2024\n\nOverview {first_page}\n"
        f"Financial Statements {first_page + 2}\nCash Flows {first_page + 6}\n"
    )
    body = "Financial Highlights\nRevenue 512 543 600\nEBITDA 150 170 220"
    lead = render(front + body)
    assert lead.text == body
    assert lead.meta["lead_offset"] == len(front)
    assert lead.meta["lead_skip_kinds"] == ["cover", "toc"]
    assert not lead.meta["front_matter_only"]


@pytest.mark.parametrize("first_figure", ["4-8", "21"])
def test_unheaded_toc_requires_plausible_first_page(first_figure):
    body = (
        f"Earnings Review\n2024\n\nNet Income {first_figure}\nEBITDA 22\nRevenue 23\n\n"
        "Financial Highlights\nRevenue 32 41 52\nEBITDA 19 22 25"
    )
    assert render(body).meta["lead_offset"] == 0


def test_house_call_before_disclaimer_in_same_block():
    front = "Target (RUB) 600\nDisclaimer\nThis report is for informational purposes only.\n\n"
    body = "Revenue rose 10%."
    assert render(front + body).text == front + body
    historical = render(front + body, v6_q11m=True)
    assert historical.text == body
    assert historical.meta["lead_offset"] == len(front)
    assert historical.meta["lead_skip_kinds"] == ["disclaimer"]


@pytest.mark.parametrize(
    "summary",
    [
        "Sell: £512",
        "Hold (JPY) 512",
        "Продавать (руб) 512",
        "Держать 512",
        "TP, руб 600",
        "TP (RUB): 600",
        "Share price 512",
        "Last price 512",
        "Revenue $945",
        "Revenue ($bn) 945",
        "Revenue (€m) 945",
        "Revenue (RUBm) 945",
        "Revenue (USDm) 945",
        "Выручка (тыс руб) 945",
    ],
)
def test_summary_on_form_feed_cover_remains_before_toc(summary):
    body = f"Earnings Review\n{summary}\n2024\n\f\nContents\nOverview ..... 3\n\nRevenue rose 10%."
    assert render(body).meta["lead_offset"] == 0


def test_integer_kpi_summary_after_toc_remains_in_the_lead():
    front = "Annual Report\n2024\n\nContents\nOverview ..... 1\nFinancial Statements ..... 3\n"
    body = (
        "Net Income (bn RUB) 165\nEBITDA (bn RUB) 310\nRevenue (bn RUB) 945\n\n"
        "Financial Highlights\nRevenue 800 900 945\nEBITDA 250 280 310"
    )
    lead = render(front + body)
    assert lead.text == body
    assert lead.meta["lead_offset"] == len(front)
    assert lead.meta["lead_skip_kinds"] == ["cover", "toc"]
    assert not lead.meta["front_matter_only"]


@pytest.mark.parametrize(
    ("front_block", "kind"),
    [
        pytest.param(
            "Disclaimer\nThis document is for informational purposes only.",
            "disclaimer",
            id="disclaimer",
        ),
        pytest.param(
            "Glossary\nGDP: gross domestic product\nCPI: consumer price index",
            "glossary",
            id="glossary",
        ),
        pytest.param("Copyright\nFor information only.", "disclaimer", id="copyright"),
        pytest.param("Translation notice\nFor information only.", "disclaimer", id="translation"),
    ],
)
@pytest.mark.parametrize("separator", ["\n", "\n\n"], ids=["same-block", "split-block"])
def test_undotted_toc_continues_through_following_front_matter(front_block, kind, separator):
    front = (
        f"Report Title\n2024\n\nContents{separator}Overview 1\nMacroeconomic Conditions 3\n"
        f"Financial Markets 7\n\n{front_block}\n\n"
    )
    body = "Overview\nInflation fell to 2%."
    lead = render(front + body)
    assert lead.text == body
    assert lead.meta["lead_offset"] == len(front)
    assert lead.meta["lead_skip_kinds"] == ["cover", "toc", kind]
    assert not lead.meta["front_matter_only"]


@pytest.mark.parametrize(
    "body",
    [
        "Contents\nFinancial Statements\nStatement of financial position 5\nStatement of activities 6\n\nRevenue rose 10%.",
        "Contents Page\nReport of Independent Auditors 3\nFinancial Statements\nStatement of financial position 5\nStatement of activities 6\n\nRevenue rose 10%.",
        "Contents\nReport of Independent Certified\nPublic Accountants 3\n\nRevenue rose 10%.",
    ],
)
def test_short_toc_layouts(body):
    assert render(body).text.startswith("Revenue rose 10%.")


def test_review_stub_and_lead_beyond_scan_window():
    from dataclasses import replace
    from uuid import uuid4

    from mi.annotation.selection import SelectionPolicy
    from mi.db.models import Document

    body = "x" * 40001 + " Bond offering ISIN RU000A1090N4"
    doc = Document(id=uuid4(), clean_text=body, content_version=1)
    policy = SelectionPolicy(triage_audit_fraction=0)
    lead = triage.triage_document(doc, source_slug="test", policy=policy)
    lead = replace(lead, text=body[39000:])
    stub = triage.TriagePayload(
        worth_annotating=True, doc_class="stub", reason="fake", confidence=0.95
    )
    yes = triage.TriagePayload(
        worth_annotating=True, doc_class="news", reason="fake", confidence=0.95
    )
    assert triage._review_reason(doc, lead, stub, policy) == ("financing_terms", None)
    assert triage._review_reason(doc, lead, yes, policy) == (None, None)
    lead = replace(lead, meta={**lead.meta, "front_matter_only": True})
    assert triage._review_reason(doc, lead, stub, policy) == ("front_matter", None)


def test_v6_renderer_history_changes_signature():
    from uuid import uuid4

    from mi.annotation.selection import SelectionPolicy
    from mi.db.models import Document

    body = "Contents Page\nFirst entry 2\nSecond entry 3\n\nRevenue rose 10%."
    doc = Document(id=uuid4(), clean_text=body, content_version=1)
    policy = SelectionPolicy(lead_chars=3000)
    current = triage.triage_document(doc, source_slug="test", policy=policy)
    old = triage.triage_document(doc, source_slug="test", policy=policy, v6_q11m=True)
    assert old.meta["lead_offset"] == 0
    assert current.meta["lead_offset"] > 0
    assert triage._input_signature(old, "same") != triage._input_signature(current, "same")
