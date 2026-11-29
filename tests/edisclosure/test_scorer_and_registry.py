"""Tests for deterministic rule-based disclosure scoring, provenance, and Q2b registry linking."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, date, datetime
from typing import Any

import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.db import migrate
from mi.db.engine import make_engine
from mi.db.models import (
    DisclosureScore,
    Document,
    Institution,
    SeriesBinding,
    Source,
    Target,
)
from mi.edisclosure import (
    _TYPE_DEFAULTS,
    DEFAULT_SCORER_VERSION,
    SCORER_NAME,
    RegistryResolution,
    _apply_rule_score,
    compute_trading_date,
    resolve_disclosure_entity,
    score_and_persist_filing,
    score_disclosure_text,
    score_edisclosure_documents,
)
from tests.db.conftest import pg_dsn, scratch_dsn  # noqa: F401


@pytest.fixture
def pg(scratch_dsn: str) -> Iterator[Engine]:  # noqa: F811
    migrate.upgrade(scratch_dsn)
    eng = make_engine(scratch_dsn)
    yield eng
    eng.dispose()


# ---------------------------------------------------------------------------
# 1. Deterministic rule-based scoring & filing-type defaults
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "summary", "filing_type", "expected_score", "expected_source", "expected_prompt"),
    [
        (
            "Решения совета директоров (наблюдательного совета)",
            "Совет директоров рекомендует дивиденды 35 руб. на акцию",
            "board_decision",
            0.75,
            "keyword_rule",
            "rule_based_v1",
        ),
        (
            "Сообщение о существенном факте",
            "Дивиденды увеличены на 25% по сравнению с прошлым годом",
            "material_fact",
            0.80,
            "keyword_rule",
            "rule_based_v1",
        ),
        (
            "Финансовая отчетность по МСФО",
            "Чистая прибыль выросла на 18% за полугодие",
            "financial_statements",
            0.55,
            "keyword_rule",
            "rule_based_v1",
        ),
        (
            "Операционные результаты",
            "Выручка выросла на 12% год к году",
            "operational_results",
            0.45,
            "keyword_rule",
            "rule_based_v1",
        ),
        (
            "Решения совета директоров",
            "Одобрить программу обратный выкуп акций (buyback)",
            "board_decision",
            0.50,
            "keyword_rule",
            "rule_based_v1",
        ),
        (
            "Изменение кредитного рейтинга",
            "Кредитный рейтинг повышен до уровня ruAAA",
            "rating_change",
            0.45,
            "keyword_rule",
            "rule_based_v1",
        ),
        (
            "Решения совета директоров",
            "Дивиденды не будет выплачивать за 2025 год",
            "board_decision",
            -0.75,
            "keyword_rule",
            "rule_based_v1",
        ),
        (
            "Решения совета директоров",
            "Дивиденд снижен вдвое по сравнению с прошлым годом",
            "board_decision",
            -0.70,
            "keyword_rule",
            "rule_based_v1",
        ),
        (
            "Финансовая отчетность по МСФО",
            "Чистый убыток составил 10 млрд руб.",
            "financial_statements",
            -0.65,
            "keyword_rule",
            "rule_based_v1",
        ),
        (
            "Сообщение о существенном факте",
            "Подано заявление о банкротстве дочернего общества",
            "material_fact",
            -0.90,
            "keyword_rule",
            "rule_based_v1",
        ),
        (
            "Делистинг ценных бумаг на бирже",
            "",
            "delisting",
            -0.80,
            "keyword_rule",
            "rule_based_v1",
        ),
        (
            "Изменение кредитного рейтинга",
            "Кредитный рейтинг понижен до уровня ruBBB",
            "rating_change",
            -0.55,
            "keyword_rule",
            "rule_based_v1",
        ),
        (
            "Решения общих собраний участников (акционеров)",
            "",
            "agm_decision",
            0.0,
            "neutral_type",
            "rule_based_v1",
        ),
        (
            "Погашение облигаций",
            "",
            "bond_redemption",
            0.0,
            "neutral_type",
            "rule_based_v1",
        ),
        (
            "Совершение эмитентом существенной сделки",
            "Обычные условия договора поставки оборудования",
            "major_transaction",
            -0.05,
            "type_default",
            "rule_default_v1",
        ),
        (
            "Завершение размещения ценных бумаг",
            "Размещение завершено в установленный срок",
            "placement_results",
            0.10,
            "type_default",
            "rule_default_v1",
        ),
        (
            "Регистрация выпуска ценных бумаг",
            "Зарегистрирован дополнительный выпуск",
            "securities_issue",
            -0.05,
            "type_default",
            "rule_default_v1",
        ),
    ],
)
def test_score_disclosure_text_rules_and_defaults(
    title: str,
    summary: str,
    filing_type: str,
    expected_score: float,
    expected_source: str,
    expected_prompt: str,
) -> None:
    eval_res = score_disclosure_text(
        title=title,
        summary=summary,
        filing_type=filing_type,
    )
    assert eval_res.scorer == SCORER_NAME == "rules"
    assert eval_res.scorer_version == DEFAULT_SCORER_VERSION == "rules_v1"
    assert eval_res.sentiment == pytest.approx(expected_score)
    assert eval_res.rule_source == expected_source
    assert eval_res.prompt_version == expected_prompt
    assert len(eval_res.input_signature) == 64
    if expected_score > 0:
        assert eval_res.direction == 1
    elif expected_score < 0:
        assert eval_res.direction == -1
    else:
        assert eval_res.direction == 0


def test_apply_rule_score_returns_none_when_no_keyword_fires_on_non_neutral() -> None:
    assert (
        _apply_rule_score(
            "Совершение эмитентом существенной сделки",
            "Стороны подписали дополнительное соглашение",
            "major_transaction",
        )
        is None
    )
    assert _TYPE_DEFAULTS["major_transaction"] == -0.05


def test_compute_trading_date_respects_0350_utc_cutoff() -> None:
    # 03:49 UTC -> same calendar date
    before_open = datetime(2026, 6, 24, 3, 49, tzinfo=UTC)
    assert compute_trading_date(before_open) == date(2026, 6, 24)
    # 03:50 UTC (06:50 MSK MOEX open) -> next trading date
    at_open = datetime(2026, 6, 24, 3, 50, tzinfo=UTC)
    assert compute_trading_date(at_open) == date(2026, 6, 25)
    # Date-only filing ("24.06.2026" -> 2026-06-24 00:00 UTC) must never get same-day
    # morning lookahead; it assigns next trading date 2026-06-25
    date_only_dt = datetime(2026, 6, 24, 0, 0, tzinfo=UTC)
    assert compute_trading_date(date_only_dt, date_only=True) == date(2026, 6, 25)
    assert compute_trading_date(date_only_dt, published_at_tz="date_only:Europe/Moscow") == date(
        2026, 6, 25
    )
    assert compute_trading_date(date_only_dt, meta={"published_at_date_only": True}) == date(
        2026, 6, 25
    )


# ---------------------------------------------------------------------------
# 2. Q2b registry resolution & DB score persistence
# ---------------------------------------------------------------------------


@pytest.mark.db
def test_registry_linking_matched_unmapped_and_ambiguous_never_fabricates(pg: Engine) -> None:
    with Session(pg) as session, session.begin():
        source = Source(slug="edisclosure", name="e-disclosure", source_type="edisclosure")
        session.add(source)
        session.flush()

        # 1. Unmapped ticker (no Target or SeriesBinding in DB yet)
        unmapped_res = resolve_disclosure_entity(
            session,
            ticker="SBER",
            emitent_id=3043,
            issuer_text="ПАО Сбербанк",
            as_of_date=date(2026, 6, 25),
        )
        assert unmapped_res.resolution_status == "unmapped"
        assert unmapped_res.target_id is None
        assert unmapped_res.institution_id is None
        assert unmapped_res.unresolved_target_text == "SBER (ПАО Сбербанк)"

        # Persist score when unmapped: preserves disclosure text and unresolved_target_text
        doc_unmapped = Document(
            source_id=source.id,
            title="Решения совета директоров (наблюдательного совета)",
            clean_text="Совет директоров рекомендует дивиденды 35 руб.",
            published_at=datetime(2026, 6, 24, 15, 5, tzinfo=UTC),
            meta={
                "external_id": "edisclosure:emitent:3043:evt-unmapped",
                "ticker": "SBER",
                "tickers": ["SBER"],
                "emitent_id": 3043,
                "issuer_text": "ПАО Сбербанк",
                "summary": "Совет директоров рекомендует дивиденды 35 руб.",
                "body": "2.2. Совет директоров рекомендует дивиденды 35 руб.",
                "filing_type": "board_decision",
            },
        )
        session.add(doc_unmapped)
        session.flush()

        score_row, created = score_and_persist_filing(
            session,
            document_id=doc_unmapped.id,
            filing_key="SBER_evt-unmapped",
            ticker="SBER",
            title=doc_unmapped.title or "",
            summary="Совет директоров рекомендует дивиденды 35 руб.",
            body="2.2. Совет директоров рекомендует дивиденды 35 руб.",
            filing_type="board_decision",
            emitent_id=3043,
            issuer_text="ПАО Сбербанк",
            published_at=doc_unmapped.published_at,
        )
        assert created is True
        assert score_row.target_id is None
        assert score_row.unresolved_target_text == "SBER (ПАО Сбербанк)"
        assert score_row.scorer == "rules"
        assert score_row.scorer_version == "rules_v1"
        assert score_row.sentiment == pytest.approx(0.75)
        assert score_row.dividend_recommendation is True
        assert score_row.data["body"] == "2.2. Совет директоров рекомендует дивиденды 35 руб."
        assert score_row.data["registry_resolution"]["status"] == "unmapped"

        # Re-scoring identical input is idempotent (no duplicate row)
        score_row_dup, created_dup = score_and_persist_filing(
            session,
            document_id=doc_unmapped.id,
            filing_key="SBER_evt-unmapped",
            ticker="SBER",
            title=doc_unmapped.title or "",
            summary="Совет директоров рекомендует дивиденды 35 руб.",
            body="2.2. Совет директоров рекомендует дивиденды 35 руб.",
            filing_type="board_decision",
            emitent_id=3043,
            issuer_text="ПАО Сбербанк",
            published_at=doc_unmapped.published_at,
        )
        assert created_dup is False
        assert score_row_dup.id == score_row.id

        # 2. Register Q2b Target + dated SeriesBinding + Institution for SBER
        sber_inst = Institution(
            slug="sberbank",
            name="ПАО Сбербанк",
            kind="corporate",
            country="RU",
            aliases=["Сбербанк России"],
            external_ids={"emitent_id": "3043"},
        )
        sber_target = Target(
            id="RU.MOEX.SBER",
            kind="equity",
            name="Sberbank Common",
            region="RU",
            asset_class="equity",
            unit="RUB",
            sign_convention="positive_up",
            reference_period="spot",
            meta={"ticker": "SBER", "emitent_id": 3043},
        )
        session.add_all([sber_inst, sber_target])
        session.flush()
        session.add(
            SeriesBinding(
                target_id=sber_target.id,
                vendor="moex",
                symbol="SBER",
                calc="raw",
                valid_from=date(2020, 1, 1),
                valid_to=None,
            )
        )
        session.flush()

        matched_res = resolve_disclosure_entity(
            session,
            ticker="SBER",
            emitent_id=3043,
            issuer_text="ПАО Сбербанк",
            as_of_date=date(2026, 6, 25),
        )
        assert matched_res.resolution_status == "matched"
        assert matched_res.target_id == "RU.MOEX.SBER"
        assert matched_res.institution_id == sber_inst.id
        assert matched_res.unresolved_target_text is None

        # Dated binding window: before valid_from (e.g. 2018-01-01), falls back to Target ID match;
        # if two conflicting targets share an undated alias, it must report 'ambiguous' and never guess!
        ambig_t1 = Target(
            id="RU.LOOKALIKE.1",
            kind="equity",
            name="Lookalike 1",
            region="RU",
            asset_class="equity",
            meta={"ticker": "LKAL"},
        )
        ambig_t2 = Target(
            id="RU.LOOKALIKE.2",
            kind="equity",
            name="Lookalike 2",
            region="RU",
            asset_class="equity",
            meta={"ticker": "LKAL"},
        )
        session.add_all([ambig_t1, ambig_t2])
        session.flush()

        ambig_res = resolve_disclosure_entity(
            session,
            ticker="LKAL",
            emitent_id=99999,
            issuer_text="ПАО Лукалайк",
            as_of_date=date(2026, 6, 25),
        )
        assert ambig_res.resolution_status == "ambiguous"
        assert ambig_res.target_id is None
        assert ambig_res.unresolved_target_text == "LKAL (ПАО Лукалайк)"
        assert set(ambig_res.candidate_target_ids) == {"RU.LOOKALIKE.1", "RU.LOOKALIKE.2"}


@pytest.mark.db
def test_custom_q2b_resolver_hook_and_batch_scoring(pg: Engine) -> None:
    with Session(pg) as session, session.begin():
        source = Source(slug="edisclosure", name="e-disclosure", source_type="edisclosure")
        target = Target(
            id="RU.MOEX.GAZP",
            kind="equity",
            name="Gazprom",
            region="RU",
            asset_class="equity",
        )
        session.add_all([source, target])
        session.flush()

        doc = Document(
            source_id=source.id,
            title="Решения совета директоров (наблюдательного совета)",
            clean_text="Совет директоров рекомендует дивиденды 25 руб.",
            published_at=datetime(2026, 6, 24, 15, 5, tzinfo=UTC),
            meta={
                "external_id": "edisclosure:emitent:934:GazpEvt01",
                "ticker": "GAZP",
                "tickers": ["GAZP"],
                "filing_ids_by_ticker": {"GAZP": "GAZP_GazpEvt01"},
                "emitent_id": 934,
                "issuer_text": "ПАО «Газпром»",
                "summary": "Совет директоров рекомендует дивиденды 25 руб.",
                "body": "2.2. Совет директоров рекомендует дивиденды 25 руб.",
                "filing_type": "board_decision",
            },
        )
        session.add(doc)
        session.flush()

        def _custom_q2b_resolver(**kwargs: Any) -> RegistryResolution:
            assert kwargs["ticker"] == "GAZP"
            return RegistryResolution(
                target_id="RU.MOEX.GAZP",
                institution_id=None,
                unresolved_target_text=None,
                resolution_status="matched",
                resolution_source="custom_q2b_hook",
                candidate_target_ids=("RU.MOEX.GAZP",),
            )

        counts = score_edisclosure_documents(
            session,
            registry_resolver=_custom_q2b_resolver,
        )
        assert counts == {
            "documents_scanned": 1,
            "scores_created": 1,
            "scores_existing": 0,
        }
        stored = session.scalar(
            select(DisclosureScore).where(DisclosureScore.document_id == doc.id)
        )
        assert stored is not None
        assert stored.target_id == "RU.MOEX.GAZP"
        assert stored.filing_key == "GAZP_GazpEvt01"
        assert stored.scorer == "rules"
        assert stored.scorer_version == "rules_v1"
        assert stored.data["registry_resolution"]["source"] == "custom_q2b_hook"


@pytest.mark.db
def test_date_only_filing_score_persistence_uses_next_trading_date(pg: Engine) -> None:
    with Session(pg) as session, session.begin():
        source = Source(slug="edisclosure", name="e-disclosure", source_type="edisclosure")
        session.add(source)
        session.flush()

        # Date-only "24.06.2026" stored per Q1a at 2026-06-24 00:00:00+00:00
        doc = Document(
            source_id=source.id,
            title="Решения совета директоров (наблюдательного совета)",
            clean_text="Совет директоров рекомендует дивиденды 35 руб.",
            published_at=datetime(2026, 6, 24, 0, 0, tzinfo=UTC),
            published_at_tz="date_only:Europe/Moscow",
            meta={
                "external_id": "edisclosure:emitent:3043:DateOnlyEvt01",
                "ticker": "SBER",
                "tickers": ["SBER"],
                "filing_ids_by_ticker": {"SBER": "SBER_DateOnlyEvt01"},
                "emitent_id": 3043,
                "issuer_text": "ПАО Сбербанк",
                "summary": "Совет директоров рекомендует дивиденды 35 руб.",
                "body": "2.2. Совет директоров рекомендует дивиденды 35 руб.",
                "filing_type": "board_decision",
                "published_at_date_only": True,
            },
        )
        session.add(doc)
        session.flush()

        observed_as_of: list[date | None] = []

        def _spy_resolver(**kwargs: Any) -> RegistryResolution:
            observed_as_of.append(kwargs.get("as_of_date"))
            return RegistryResolution(
                target_id=None,
                institution_id=None,
                unresolved_target_text="SBER",
                resolution_status="unmapped",
                resolution_source="spy",
                candidate_target_ids=(),
            )

        score_row, created = score_and_persist_filing(
            session,
            document_id=doc.id,
            filing_key="SBER_DateOnlyEvt01",
            ticker="SBER",
            title=doc.title or "",
            summary="Совет директоров рекомендует дивиденды 35 руб.",
            body="2.2. Совет директоров рекомендует дивиденды 35 руб.",
            filing_type="board_decision",
            emitent_id=3043,
            issuer_text="ПАО Сбербанк",
            published_at=doc.published_at,
            registry_resolver=_spy_resolver,
        )
        assert created is True
        assert score_row.data["trading_date"] == "2026-06-25"
        assert observed_as_of == [date(2026, 6, 25)]


@pytest.mark.db
def test_resolve_disclosure_entity_rejects_non_ru_lookalikes_and_expired_binding_windows(
    pg: Engine,
) -> None:
    with Session(pg) as session, session.begin():
        # 1. Non-RU lookalikes: US AT&T ("T"), OpenFIGI US equity, and region=None target ("HEAD")
        us_att = Target(
            id="T",
            kind="equity",
            name="AT&T Inc.",
            region="US",
            asset_class="equity",
            meta={"ticker": "T", "exchange": "NYSE"},
        )
        openfigi_us = Target(
            id="STOCK:BBG000BMNNQ9",
            kind="equity",
            name="AT&T OpenFIGI",
            region=None,
            asset_class="equity",
            meta={"ticker": "T", "exchange": "US"},
        )
        region_none_head = Target(
            id="HEAD",
            kind="equity",
            name="Unscoped HEAD Target",
            region=None,
            asset_class="equity",
            meta={"ticker": "HEAD"},
        )
        session.add_all([us_att, openfigi_us, region_none_head])
        session.flush()
        session.add(
            SeriesBinding(
                target_id=us_att.id,
                vendor="yahoo",
                symbol="T",
                calc="raw",
                valid_from=date(2000, 1, 1),
                valid_to=None,
            )
        )
        session.flush()

        res_t_non_ru = resolve_disclosure_entity(
            session,
            ticker="T",
            emitent_id=29519,
            issuer_text="МКПАО «Т-Технологии»",
            as_of_date=date(2026, 6, 25),
        )
        assert res_t_non_ru.resolution_status == "unmapped"
        assert res_t_non_ru.target_id is None

        res_head_non_ru = resolve_disclosure_entity(
            session,
            ticker="HEAD",
            emitent_id=39912,
            issuer_text="МКПАО «Хэдхантер»",
            as_of_date=date(2026, 6, 25),
        )
        assert res_head_non_ru.resolution_status == "unmapped"
        assert res_head_non_ru.target_id is None

        # 2. Dated SeriesBinding windows on a Russian target (TCSG -> T rename on 2024-06-05)
        ru_t_target = Target(
            id="RU.MOEX.T",
            kind="equity",
            name="T-Technologies",
            region="RU",
            asset_class="equity",
            meta={"ticker": "T", "tickers": ["TCSG", "T"], "emitent_id": 29519},
        )
        session.add(ru_t_target)
        session.flush()
        session.add_all(
            [
                SeriesBinding(
                    target_id=ru_t_target.id,
                    vendor="moex",
                    symbol="TCSG",
                    calc="raw",
                    valid_from=date(2020, 1, 1),
                    valid_to=date(2024, 6, 4),
                ),
                SeriesBinding(
                    target_id=ru_t_target.id,
                    vendor="moex",
                    symbol="T",
                    calc="raw",
                    valid_from=date(2024, 6, 5),
                    valid_to=None,
                ),
            ]
        )
        session.flush()

        # TCSG on 2024-05-01 (inside window) -> matched
        res_tcsg_active = resolve_disclosure_entity(
            session,
            ticker="TCSG",
            emitent_id=29519,
            issuer_text="МКПАО «Т-Технологии»",
            as_of_date=date(2024, 5, 1),
        )
        assert res_tcsg_active.resolution_status == "matched"
        assert res_tcsg_active.target_id == "RU.MOEX.T"
        assert res_tcsg_active.resolution_source == "series_bindings"

        # TCSG on 2025-01-01 (after valid_to) -> must NOT fall through to Target.meta["tickers"]
        res_tcsg_expired = resolve_disclosure_entity(
            session,
            ticker="TCSG",
            emitent_id=29519,
            issuer_text="МКПАО «Т-Технологии»",
            as_of_date=date(2025, 1, 1),
        )
        assert res_tcsg_expired.resolution_status == "unmapped"
        assert res_tcsg_expired.target_id is None
        assert res_tcsg_expired.resolution_source == "unmapped"

        # T on 2024-05-01 (before valid_from) -> must NOT fall through to Target.id / meta["ticker"]
        res_t_before = resolve_disclosure_entity(
            session,
            ticker="T",
            emitent_id=29519,
            issuer_text="МКПАО «Т-Технологии»",
            as_of_date=date(2024, 5, 1),
        )
        assert res_t_before.resolution_status == "unmapped"
        assert res_t_before.target_id is None
        assert res_t_before.resolution_source == "unmapped"

        # T on 2025-01-01 (inside window) -> matched to RU.MOEX.T (never US AT&T)
        res_t_active = resolve_disclosure_entity(
            session,
            ticker="T",
            emitent_id=29519,
            issuer_text="МКПАО «Т-Технологии»",
            as_of_date=date(2025, 1, 1),
        )
        assert res_t_active.resolution_status == "matched"
        assert res_t_active.target_id == "RU.MOEX.T"
        assert res_t_active.resolution_source == "series_bindings"
