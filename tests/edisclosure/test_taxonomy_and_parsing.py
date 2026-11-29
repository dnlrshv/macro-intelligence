"""Tests for e-disclosure taxonomy, Section-2 content extraction, HTML parser,
MSK timestamp provenance, and saved blocked/no-table failure diagnosis."""

from __future__ import annotations

import csv
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from mi.core.doc_time import anchor_session_open, effective_availability
from mi.db.models import PublishedAtConfidence
from mi.edisclosure import (
    _CONTENT_FETCH_TYPES,
    _SKIP_TYPES,
    SUMMARY_MAX_CHARS,
    classify_filing_type,
    detect_interstitial,
    diagnose_unparsed_directory,
    diagnose_unparsed_sample,
    extract_section2_body,
    extract_section2_from_html,
    group_tickers_by_emitent_id,
    is_dividend_recommendation,
    is_relevant_filing,
    load_issuer_mapping,
    make_canonical_external_id,
    make_filing_id,
    needs_content_fetch,
    normalize_edisclosure_event_url,
    page_text_lines,
    parse_company_page,
    parse_msk_publication_date,
    summary_from_body,
)

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "edisclosure"


def _fixture_text(name: str) -> str:
    return (FIXTURE_DIR / name).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Filing taxonomy & archive title invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "expected_type"),
    [
        (
            "Сообщение о существенном факте о решениях, принятых советом директоров",
            "material_fact",
        ),
        ("Решения совета директоров (наблюдательного совета)", "board_decision"),
        ("Присвоение или изменение кредитного рейтинга", "rating_change"),
        ("Делистинг ценных бумаг на бирже", "delisting"),
        ("Совершение эмитентом существенной сделки", "major_transaction"),
        ("Операционные результаты деятельности эмитента", "operational_results"),
        (
            "Проведение заседания совета директоров (наблюдательного совета) и его повестка дня",
            "board_agenda",
        ),
        ("Выплаченные доходы по эмиссионным ценным бумагам эмитента", "dividend_payment"),
        ("Выплаченные дивиденды по акциям эмитента", "dividend"),
        ("Ежеквартальный отчет эмитента ценных бумаг", "quarterly_report"),
        ("Раскрытие в сети Интернет годового отчета", "annual_report"),
        ("Список аффилированных лиц", "affiliated_list"),
        ("Устав акционерного общества", "charter"),
        ("Изменение сведений о лице, ведущем реестр акционеров", "shareholder_registry"),
        ("Проспект ценных бумаг", "prospectus"),
        ("Регистрация выпуска ценных бумаг (облигаций)", "securities_issue"),
        ("Завершение размещения ценных бумаг эмитента", "placement_results"),
        ("Уведомление о раскрытии информации", "disclosure_notice"),
        ("Аудиторское заключение по бухгалтерской отчетности", "audit_report"),
        ("Консолидированная финансовая отчетность по МСФО", "financial_statements"),
        (
            "Совершение сделки, в совершении которой имеется заинтересованность",
            "affiliated_notice",
        ),
        ("Решения общих собраний участников (акционеров)", "agm_decision"),
        ("Созыв общего собрания участников (акционеров)", "agm_notice"),
        (
            "Дата, на которую определяются лица, имеющие право на осуществление прав по ценным бумагам",
            "record_date",
        ),
        (
            "Исключение эмиссионных ценных бумаг эмитента из списка допущенных к торгам",
            "securities_delisting",
        ),
        ("Погашение облигаций серии 001Р-02", "bond_redemption"),
        ("Иное информационное сообщение эмитента", "other"),
        ("", "other"),
    ],
)
def test_classify_filing_type_all_patterns(title: str, expected_type: str) -> None:
    assert classify_filing_type(title) == expected_type


def test_archive_74_titles_classification_invariance() -> None:
    csv_path = FIXTURE_DIR / "disclosure_filing_titles_2026-02-09_2026-07-23.csv"
    with csv_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 74

    new_counts: dict[str, int] = {}
    for row in rows:
        title = row["title"]
        stored_type = row["stored_filing_type"]
        n = int(row["rows"])
        classified = classify_filing_type(title)
        if stored_type != "other":
            assert classified == stored_type
        else:
            new_counts[classified] = new_counts.get(classified, 0) + n

    assert new_counts == {
        "record_date": 123,
        "bond_redemption": 104,
        "securities_delisting": 97,
        "agm_notice": 96,
        "agm_decision": 85,
        "other": 330,
        "dividend_payment": 102,
        "affiliated_notice": 7,
    }


def test_skip_and_content_fetch_sets() -> None:
    for skip_type in (
        "affiliated_list",
        "charter",
        "shareholder_registry",
        "disclosure_notice",
        "affiliated_notice",
        "dividend_payment",
    ):
        assert skip_type in _SKIP_TYPES
        assert is_relevant_filing(skip_type) is False
    for relevant_type in (
        "board_decision",
        "material_fact",
        "financial_statements",
        "agm_decision",
        "bond_redemption",
        "other",
    ):
        assert is_relevant_filing(relevant_type) is True
    for fetch_type in (
        "material_fact",
        "board_decision",
        "board_agenda",
        "rating_change",
        "major_transaction",
        "operational_results",
        "securities_issue",
        "placement_results",
    ):
        assert fetch_type in _CONTENT_FETCH_TYPES
        assert needs_content_fetch(fetch_type) is True
    for no_fetch_type in ("agm_decision", "record_date", "bond_redemption", "other"):
        assert needs_content_fetch(no_fetch_type) is False


def test_is_dividend_recommendation_flag() -> None:
    assert is_dividend_recommendation(
        "board_decision",
        "Рекомендовать Общему собранию акционеров выплатить дивиденды 35 руб. на акцию.",
    )
    assert is_dividend_recommendation(
        "board_decision",
        "По вопросу о дивидендах принято решение рекомендовать не выплачивать дивиденды.",
    )
    assert not is_dividend_recommendation(
        "agm_decision",
        "Рекомендовать Общему собранию акционеров выплатить дивиденды 35 руб.",
    )
    assert not is_dividend_recommendation("board_decision", "Об утверждении бюджета на 2027 год.")
    assert not is_dividend_recommendation("board_decision", "")
    assert not is_dividend_recommendation("board_decision", None)


# ---------------------------------------------------------------------------
# 2. Section-2 extraction and summary helpers
# ---------------------------------------------------------------------------


def test_extract_section2_from_event_html_and_placement_fixture() -> None:
    html = _fixture_text("event_page_board_dividend_recommendation.html")
    title = (
        "Сообщение о существенном факте о решениях, принятых советом директоров "
        "(наблюдательного совета) эмитента"
    )
    body = extract_section2_from_html(html, title=title)
    assert "2.1. Кворум заседания совета директоров" in body
    assert "Рекомендовать Общему собранию акционеров ПАО Сбербанк выплатить дивиденды" in body
    assert "1.1. Полное фирменное наименование" not in body
    assert "3.1. Президент, Председатель Правления" not in body
    assert is_dividend_recommendation("board_decision", body) is True

    placement_txt = _fixture_text("edisclosure_event_placement_results_synthetic.txt")
    placement_lines = page_text_lines(placement_txt)
    placement_body = extract_section2_body(placement_lines, "Завершение размещения ценных бумаг")
    assert placement_body.startswith("2. Содержание сообщения")
    assert len(placement_body) > SUMMARY_MAX_CHARS
    summary = summary_from_body(placement_body)
    assert len(summary) == SUMMARY_MAX_CHARS
    assert summary == placement_body[:SUMMARY_MAX_CHARS].strip()
    assert "\n" in summary


def test_extract_section2_supports_svedeniya_informatsiya_and_returns_empty_without_section2() -> (
    None
):
    svedeniya_html = (
        "<html><body><div id='cont_wrap'>"
        "<p>1. Общие сведения</p>"
        "<p>1.1. Полное фирменное наименование эмитента: ПАО «Газпром»</p>"
        "<p>2. Сведения о проводимом заседании совета директоров</p>"
        "<p>2.1. Дата проведения заседания: 30.06.2026.</p>"
        "<p>3. Подпись</p>"
        "<p>3.1. Председатель Правления А.Б. Миллер</p>"
        "</div></body></html>"
    )
    sved_body = extract_section2_from_html(svedeniya_html)
    assert sved_body == (
        "2. Сведения о проводимом заседании совета директоров\n"
        "2.1. Дата проведения заседания: 30.06.2026."
    )

    info_html = (
        "<html><body><div id='cont_wrap'>"
        "<p>1. Общие сведения</p>"
        "<p>2. Информация о существенном факте</p>"
        "<p>2.1. Краткое описание события: погашение серии облигаций.</p>"
        "<p>3. Подписи</p>"
        "</div></body></html>"
    )
    info_body = extract_section2_from_html(info_html)
    assert info_body == (
        "2. Информация о существенном факте\n"
        "2.1. Краткое описание события: погашение серии облигаций."
    )

    item_only_html = (
        "<html><body><div id='cont_wrap'>"
        "<p>1.1. Наименование эмитента: ПАО Сбербанк</p>"
        "<p>2.1. Решение принято советом директоров единогласно.</p>"
        "<p>3.1. Президент Г.О. Греф</p>"
        "</div></body></html>"
    )
    assert extract_section2_from_html(item_only_html) == (
        "2.1. Решение принято советом директоров единогласно."
    )

    # Error/placeholder or Section-1-only pages must return "" rather than scraping fallback lines.
    error_html = (
        "<html><body><div id='cont_wrap'>"
        "<p>1. Общие сведения</p>"
        "<p>1.1. Полное фирменное наименование эмитента: Публичное акционерное общество</p>"
        "<p>Временно недоступна детальная карточка сообщения, попробуйте обновить страницу позже.</p>"
        "</div></body></html>"
    )
    assert extract_section2_from_html(error_html) == ""


# ---------------------------------------------------------------------------
# 3. MSK timestamp provenance, dual-class IDs, and company page parsing
# ---------------------------------------------------------------------------


def test_parse_msk_publication_date_uses_q1a_europe_moscow_provenance() -> None:
    parsed_time = parse_msk_publication_date("24.06.2026 18:05")
    assert parsed_time is not None
    dt, conf, tz_prov, date_only = parsed_time
    assert dt == datetime(2026, 6, 24, 15, 5, tzinfo=UTC)
    assert conf == PublishedAtConfidence.HIGH
    assert tz_prov == "Europe/Moscow"
    assert date_only is False

    parsed_date = parse_msk_publication_date("24.06.2026")
    assert parsed_date is not None
    dt_d, conf_d, tz_prov_d, date_only_d = parsed_date
    assert dt_d == datetime(2026, 6, 24, 0, 0, tzinfo=UTC)
    assert conf_d == PublishedAtConfidence.MEDIUM
    assert tz_prov_d == "date_only:Europe/Moscow"
    assert date_only_d is True

    # Q1a lookahead protection: date-only "24.06.2026" anchors to 2026-06-25 morning open,
    # never 2026-06-24 morning open.
    avail = effective_availability(
        published_at=dt_d,
        published_at_confidence=conf_d,
        published_at_tz=tz_prov_d,
        first_seen_at=datetime(2026, 6, 24, 12, 0, tzinfo=UTC),
        ingested_at=datetime(2026, 6, 24, 12, 0, tzinfo=UTC),
        available_at=datetime(2026, 6, 24, 12, 0, tzinfo=UTC),
        meta={"published_at_date_only": True},
        market_tz="Europe/Moscow",
    )
    assert avail.anchors_next_session_open is True
    assert avail.anchor_calendar_date == date(2026, 6, 24)
    moex_opens = [
        datetime(2026, 6, 24, 3, 50, tzinfo=UTC),
        datetime(2026, 6, 25, 3, 50, tzinfo=UTC),
    ]
    assert anchor_session_open(avail, moex_opens, market_tz="Europe/Moscow") == datetime(
        2026, 6, 25, 3, 50, tzinfo=UTC
    )

    assert parse_msk_publication_date("не указана") is None
    assert parse_msk_publication_date("") is None


def test_parse_company_page_rejects_off_origin_and_non_https_event_urls() -> None:
    assert (
        normalize_edisclosure_event_url("/portal/event.aspx?EventId=AbCdEf01")
        == "https://e-disclosure.ru/portal/event.aspx?EventId=AbCdEf01"
    )
    assert (
        normalize_edisclosure_event_url("https://www.e-disclosure.ru/portal/event.aspx?EventId=Ab1")
        == "https://www.e-disclosure.ru/portal/event.aspx?EventId=Ab1"
    )
    for unsafe_url in (
        "http://127.0.0.1:8000/portal/event.aspx?EventId=SSRF1",
        "https://127.0.0.1/portal/event.aspx?EventId=SSRF2",
        "http://e-disclosure.ru/portal/event.aspx?EventId=PlainHttp",
        "https://evil.example.com/portal/event.aspx?EventId=OffOrigin",
        "https://e-disclosure.ru:8443/portal/event.aspx?EventId=BadPort",
        "https://user@e-disclosure.ru/portal/event.aspx?EventId=UserInfo",
        "//127.0.0.1:8000/portal/event.aspx?EventId=ProtoRel",
        "javascript:alert(1)",
    ):
        assert normalize_edisclosure_event_url(unsafe_url) == "", unsafe_url

    html = """
    <html><body><div id="cont_wrap">
      <h1>ПАО Сбербанк</h1>
      <table class="zebra noBorderTbl">
        <tr><th>Дата события</th><th>Дата публикации</th><th>Событие</th></tr>
        <tr>
          <td>24.06.2026</td>
          <td>24.06.2026 18:05</td>
          <td><a href="http://127.0.0.1:8000/portal/event.aspx?EventId=LocalSSRF">Решения совета директоров (наблюдательного совета)</a></td>
        </tr>
        <tr>
          <td>24.06.2026</td>
          <td>24.06.2026 18:00</td>
          <td><a href="https://e-disclosure.ru/portal/event.aspx?EventId=ValidEvt99">Сообщение о существенном факте</a></td>
        </tr>
      </table>
    </div></body></html>
    """
    parsed = parse_company_page(html, "SBER", emitent_id=3043)
    assert parsed.status == "ok"
    assert len(parsed.records) == 2
    assert parsed.records[0].event_url == ""
    assert parsed.records[0].event_id is None
    assert (
        parsed.records[1].event_url
        == "https://e-disclosure.ru/portal/event.aspx?EventId=ValidEvt99"
    )
    assert parsed.records[1].event_id == "ValidEvt99"


def test_dual_class_filing_ids_and_canonical_external_id() -> None:
    sber_id = make_filing_id("SBER", "AbCdEf01", "24.06.2026 18:05", "24.06.2026", "Решения СД")
    sberp_id = make_filing_id("SBERP", "AbCdEf01", "24.06.2026 18:05", "24.06.2026", "Решения СД")
    assert sber_id == "SBER_AbCdEf01"
    assert sberp_id == "SBERP_AbCdEf01"
    assert sber_id != sberp_id

    # Same emitent_id=3043 maps to one canonical Document external_id, while different emitent_ids stay distinct.
    ext_sber = make_canonical_external_id(
        3043, "SBER", "AbCdEf01", "24.06.2026 18:05", "24.06.2026", "Решения СД"
    )
    ext_sberp = make_canonical_external_id(
        3043, "SBERP", "AbCdEf01", "24.06.2026 18:05", "24.06.2026", "Решения СД"
    )
    ext_gazp = make_canonical_external_id(
        934, "GAZP", "AbCdEf01", "24.06.2026 18:05", "24.06.2026", "Решения СД"
    )
    assert ext_sber == ext_sberp == "edisclosure:emitent:3043:AbCdEf01"
    assert ext_gazp == "edisclosure:emitent:934:AbCdEf01"


def test_parse_company_page_legacy_dom_and_since_date_cutoff() -> None:
    html = _fixture_text("company_page_legacy_dom.html")
    res = parse_company_page(html, "SBER", emitent_id=3043)
    assert res.status == "ok"
    assert res.selector_mode == "legacy_zebra_nobordertbl"
    assert res.issuer_text == "ПАО Сбербанк"
    assert [r.filing_type for r in res.records] == [
        "material_fact",
        "board_decision",
        "dividend",
        "financial_statements",
        "material_fact",
        "material_fact",
        "material_fact",
    ]
    assert res.records[0].published_at == datetime(2026, 6, 24, 15, 5, tzinfo=UTC)
    assert res.records[0].published_at_tz == "Europe/Moscow"
    assert res.records[0].published_at_confidence == PublishedAtConfidence.HIGH

    # Cutoff at 2026-06-09 00:00 UTC matches reference test_edisclosure_page_parsing.py
    res_since = parse_company_page(
        html, "SBER", emitent_id=3043, cutoff_utc=datetime(2026, 6, 9, tzinfo=UTC)
    )
    assert [r.filing_type for r in res_since.records] == [
        "material_fact",
        "board_decision",
        "dividend",
        "financial_statements",
        "material_fact",
    ]


def test_parse_company_page_fallback_table_recovers_markup_drift() -> None:
    html = _fixture_text("company_page_fallback_table_dom.html")
    # Strict reference selector fails with no_table:
    strict_res = parse_company_page(html, "GAZP", emitent_id=934, allow_fallback_selectors=False)
    assert strict_res.status == "no_table"
    assert strict_res.records == []

    # MI fallback selector recovers both 714-P filings:
    mi_res = parse_company_page(html, "GAZP", emitent_id=934, allow_fallback_selectors=True)
    assert mi_res.status == "ok"
    assert mi_res.selector_mode == "fallback_714p_table"
    assert mi_res.issuer_text == "ПАО «Газпром»"
    assert [r.id for r in mi_res.records] == ["GAZP_GazpEvt01", "GAZP_GazpEvt02"]
    assert [r.filing_type for r in mi_res.records] == ["board_decision", "other"]


def test_parse_company_page_detects_blocked_and_no_table() -> None:
    captcha_html = _fixture_text("servicepipe_rotated_captcha_2026-09-30.html")
    blocked = parse_company_page(
        captcha_html,
        "SBER",
        final_url="https://e-disclosure.ru/xpvnsulc/?back_location=https://e-disclosure.ru/",
    )
    assert blocked.status == "blocked"
    assert blocked.challenge_vendor == "servicepipe"
    assert blocked.records == []

    unknown_html = _fixture_text("company_page_unknown_dom.html")
    no_table = parse_company_page(unknown_html, "SBER")
    assert no_table.status == "no_table"
    assert no_table.records == []

    # A no_table page embedding passive servicepipe.ru JS is still no_table, never blocked.
    passive_sp_no_table = (
        "<html><head><script src='https://servicepipe.ru/sp.js'></script></head>"
        "<body><div id='cont_wrap'><h1>Карточка компании</h1></div></body></html>"
    )
    assert detect_interstitial(passive_sp_no_table) is None
    sp_res = parse_company_page(passive_sp_no_table, "SBER")
    assert sp_res.status == "no_table"


# ---------------------------------------------------------------------------
# 4. Diagnosis of saved *_blocked_*.html and *_no_table_*.html samples
# ---------------------------------------------------------------------------


def test_diagnose_unparsed_samples_and_directory(tmp_path: Path) -> None:
    blocked_diag = diagnose_unparsed_sample(
        _fixture_text("2026-11-10_blocked_SBER.html"),
        filename="2026-11-10_blocked_SBER.html",
        url="https://e-disclosure.ru/xpvnsulc/?back_location=/portal/company.aspx?id=3043",
    )
    assert blocked_diag.failure_category == "challenge_interstitial"
    assert blocked_diag.reference_status == "blocked"
    assert blocked_diag.mi_status == "blocked"
    assert blocked_diag.vendor == "servicepipe"
    assert "sp_rotated_captcha" in blocked_diag.matched_markers

    drift_diag = diagnose_unparsed_sample(
        _fixture_text("company_page_fallback_table_dom.html"),
        filename="2026-11-10_no_table_GAZP.html",
    )
    assert drift_diag.failure_category == "markup_selector_drift"
    assert drift_diag.reference_status == "no_table"
    assert drift_diag.mi_status == "ok"
    assert drift_diag.recovered_records_count == 2

    unknown_diag = diagnose_unparsed_sample(
        _fixture_text("2026-11-10_no_table_GAZP.html"),
        filename="2026-11-10_no_table_GAZP.html",
    )
    assert unknown_diag.failure_category == "unknown_dom_no_table"
    assert unknown_diag.reference_status == "no_table"
    assert unknown_diag.mi_status == "no_table"

    empty_diag = diagnose_unparsed_sample("<html><body></body></html>", filename="empty.html")
    assert empty_diag.failure_category == "incomplete_or_empty_shell"

    # Directory batch diagnosis on saved samples
    sample_dir = tmp_path / "unparsed"
    sample_dir.mkdir()
    (sample_dir / "2026-11-10_blocked_SBER.html").write_text(
        _fixture_text("2026-11-10_blocked_SBER.html"), encoding="utf-8"
    )
    (sample_dir / "2026-11-10_no_table_GAZP.html").write_text(
        _fixture_text("2026-11-10_no_table_GAZP.html"), encoding="utf-8"
    )
    dir_diags = diagnose_unparsed_directory(sample_dir)
    assert [d.filename for d in dir_diags] == [
        "2026-11-10_blocked_SBER.html",
        "2026-11-10_no_table_GAZP.html",
    ]
    assert [d.failure_category for d in dir_diags] == [
        "challenge_interstitial",
        "unknown_dom_no_table",
    ]


def test_load_issuer_mapping_and_dual_class_grouping() -> None:
    mapping = load_issuer_mapping()
    assert len(mapping) == 156
    assert mapping["SBER"] == 3043
    assert mapping["SBERP"] == 3043
    grouped = group_tickers_by_emitent_id(mapping)
    assert grouped[3043] == ["SBER", "SBERP"]
    assert detect_interstitial("<html><body>ok</body></html>") is None
    assert (
        parse_company_page(
            _fixture_text("company_page_legacy_dom.html"),
            "SBER",
            since_date=date(2027, 1, 1),
        ).records
        == []
    )
