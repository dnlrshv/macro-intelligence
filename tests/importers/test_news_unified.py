"""Tests for ``mi import news-unified``: parquet ingestion, source mapping, Q1a time/clusters, BackfillRange resume, and data-root guard."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.cli import app
from mi.core.doc_time import effective_availability
from mi.core.guard import DataRootError
from mi.core.ids import sha256_bytes
from mi.core.settings import Settings, get_settings
from mi.db.models import (
    BackfillRange,
    Blob,
    Chunk,
    Document,
    Event,
    LicenseClass,
    PublishedAtConfidence,
    Source,
)
from mi.retrieval import SearchFilters, search

runner = CliRunner()


def _write_parquet(path: Path, rows: list[dict[str, Any]], *, legacy_8col: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if legacy_8col:
        cols = [
            "id",
            "source",
            "title",
            "summary",
            "url",
            "published",
            "raw_text",
            "published_date",
        ]
        normalized = [{k: row.get(k) for k in cols} for row in rows]
    else:
        cols = [
            "id",
            "source",
            "title",
            "summary",
            "article_body",
            "url",
            "published",
            "published_ts_utc",
            "raw_text",
            "published_date",
        ]
        normalized = [{k: row.get(k) for k in cols} for row in rows]
    table = pa.Table.from_pylist(normalized)
    pq.write_table(table, path)
    return path


@pytest.mark.db
def test_news_unified_imports_parquet_into_documents_blobs_and_chunks(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    from mi.importers.news_unified import import_news_unified

    parquet_dir = tmp_path / "news_unified"
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)

    # Day 1: legacy 8-column schema (no article_body, no published_ts_utc)
    _write_parquet(
        parquet_dir / "2026-02-10.parquet",
        [
            {
                "id": "ria-0001",
                "source": "RIA News Archive",
                "title": "Банк России сохранил ключевую ставку на уровне 21%",
                "summary": "Совет директоров ЦБ РФ принял решение сохранить ставку.",
                "url": "https://ria.ru/20260210/cbr-rate-1.html",
                "published": datetime(2026, 2, 10, 10, 30, tzinfo=UTC),
                "raw_text": (
                    "Банк России сохранил ключевую ставку на уровне 21%\n"
                    "Совет директоров ЦБ РФ принял решение сохранить ставку."
                ),
                "published_date": date(2026, 2, 10),
            }
        ],
        legacy_8col=True,
    )

    # Day 2: full 10-column schema with article_body and published_ts_utc
    _write_parquet(
        parquet_dir / "2026-05-15.parquet",
        [
            {
                "id": "ved-0002",
                "source": "Vedomosti News",
                "title": "Минфин разместил ОФЗ на 95 млрд рублей",
                "summary": "Краткий анонс аукциона Минфина.",
                "article_body": (
                    "Министерство финансов РФ на аукционах в среду разместило облигации "
                    "федерального займа (ОФЗ) двух выпусков суммарно на 95 млрд рублей при "
                    "высоком спросе со стороны банков."
                ),
                "url": "https://www.vedomosti.ru/finance/news/2026/05/15/minfin-ofz",
                "published": datetime(2026, 5, 15, 14, 15, tzinfo=UTC),
                "published_ts_utc": datetime(2026, 5, 15, 14, 15, tzinfo=UTC),
                "raw_text": (
                    "Минфин разместил ОФЗ на 95 млрд рублей\n"
                    "Министерство финансов РФ на аукционах в среду разместило облигации "
                    "федерального займа (ОФЗ) двух выпусков суммарно на 95 млрд рублей при "
                    "высоком спросе со стороны банков."
                ),
                "published_date": date(2026, 5, 15),
            }
        ],
    )

    res = import_news_unified(pg, settings, parquet_dir, now=now)
    assert res.new == 2
    assert res.seen == 2
    assert res.invalid == 0
    assert res.ranges_done == 2

    with Session(pg) as s:
        docs = list(s.scalars(select(Document).order_by(Document.published_at)))
        assert len(docs) == 2
        d1, d2 = docs
        assert d1.meta["external_id"] == "ria-0001"
        assert d1.backfill is True
        assert d1.lang == "ru"
        assert "Совет директоров ЦБ РФ" in (d1.clean_text or "")

        assert d2.meta["external_id"] == "ved-0002"
        assert "95 млрд рублей" in (d2.clean_text or "")
        assert d2.blob_sha is not None

        for doc in docs:
            assert doc.blob_sha is not None
            blob = s.get(Blob, doc.blob_sha)
            assert blob is not None
            blob_path = settings.data_root / blob.uri
            assert blob_path.is_file()
            assert blob_path.resolve().is_relative_to(settings.data_root.resolve())
            assert sha256_bytes(blob_path.read_bytes()) == doc.blob_sha
            chunk_count = s.scalar(
                select(func.count()).select_from(Chunk).where(Chunk.document_id == doc.id)
            )
            assert chunk_count and chunk_count >= 1

        ev = s.scalar(select(Event).where(Event.kind == "import.news_unified"))
        assert ev is not None
        assert ev.payload["new"] == 2

    # Shared chunking makes imported RSS documents immediately searchable via mi.retrieval.search
    hits = search(pg, "Минфин ОФЗ 95 млрд", filters=SearchFilters(as_of=now))
    assert len(hits) >= 1
    assert hits[0].document.title == "Минфин разместил ОФЗ на 95 млрд рублей"


@pytest.mark.db
def test_news_unified_idempotent_rerun_and_content_revision(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    from mi.importers.news_unified import import_news_unified

    parquet_dir = tmp_path / "news_unified"
    t1 = datetime(2026, 11, 10, 9, 0, tzinfo=UTC)
    t2 = datetime(2026, 11, 11, 9, 0, tzinfo=UTC)

    _write_parquet(
        parquet_dir / "2026-06-01.parquet",
        [
            {
                "id": "kom-100",
                "source": "Kommersant Main",
                "title": "Экспорт нефти вырос в мае",
                "summary": "Предварительная оценка поставок.",
                "article_body": "",
                "url": "https://www.kommersant.ru/doc/100",
                "published": datetime(2026, 6, 1, 8, 0, tzinfo=UTC),
                "published_ts_utc": datetime(2026, 6, 1, 8, 0, tzinfo=UTC),
                "raw_text": "Экспорт нефти вырос в мае\nПредварительная оценка поставок.",
                "published_date": date(2026, 6, 1),
            }
        ],
    )

    first = import_news_unified(pg, settings, parquet_dir, now=t1)
    assert first.new == 1 and first.ranges_done == 1

    # Re-run without changes skips the completed input slice by its digest.
    second = import_news_unified(pg, settings, parquet_dir, now=t1)
    assert second.new == 0 and second.updated == 0 and second.unchanged == 0
    assert second.ranges_skipped == 1 and second.ranges_done == 0

    # Re-run with rescan=True verifies row content and still writes nothing duplicate
    third = import_news_unified(pg, settings, parquet_dir, rescan=True, now=t1)
    assert third.new == 0 and third.updated == 0 and third.unchanged == 1

    # Enrich article_body for the same external_id and rescan -> creates revision v2
    _write_parquet(
        parquet_dir / "2026-06-01.parquet",
        [
            {
                "id": "kom-100",
                "source": "Kommersant Main",
                "title": "Экспорт нефти вырос в мае",
                "summary": "Предварительная оценка поставок.",
                "article_body": "Полный текст статьи с уточнёнными данными Минэнерго за май.",
                "url": "https://www.kommersant.ru/doc/100",
                "published": datetime(2026, 6, 1, 8, 0, tzinfo=UTC),
                "published_ts_utc": datetime(2026, 6, 1, 8, 0, tzinfo=UTC),
                "raw_text": (
                    "Экспорт нефти вырос в мае\n"
                    "Полный текст статьи с уточнёнными данными Минэнерго за май."
                ),
                "published_date": date(2026, 6, 1),
            }
        ],
    )
    fourth = import_news_unified(pg, settings, parquet_dir, rescan=True, now=t2)
    assert fourth.new == 0 and fourth.updated == 1

    with Session(pg) as s:
        assert s.scalar(select(func.count()).select_from(Document)) == 1
        doc = s.scalar(select(Document))
        assert doc is not None
        assert doc.content_version == 2
        assert doc.edited_at is None  # archive ingestion is not a publisher edit
        assert doc.available_at == t2
        assert len(doc.meta.get("revisions", [])) == 1
        assert doc.meta["revisions"][0]["version"] == 1
        assert "уточнёнными данными Минэнерго" in (doc.clean_text or "")


@pytest.mark.db
def test_news_unified_maps_registry_sources_promotes_tier_stubs_and_creates_missing_rss_sources(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    from mi.importers.news_unified import import_news_unified

    # Seed: (1) an existing non-stub registry source (wsj_markets, my_pick=True)
    #       (2) a tier-only stub from `mi collect import-sources` (tier-interfax-general)
    with Session(pg) as s, s.begin():
        wsj = Source(
            slug="wsj_markets",
            name="WSJ Markets",
            url="https://www.wsj.com/news/markets",
            source_type="web",
            license_class=LicenseClass.PREMIUM,
            region_tags=["us", "US"],
            asset_tags=["equities"],
            type_tags=["news"],
            tier=5,
            my_pick=True,
            enabled=True,
            config={"access_mode": "authenticated_manual"},
        )
        stub = Source(
            slug="tier-interfax-general",
            name="Interfax General",
            url=None,
            source_type="news",
            license_class=LicenseClass.UNKNOWN,
            region_tags=[],
            asset_tags=[],
            type_tags=[],
            tier=1,
            enabled=False,
            config={"stub": True, "tier": {"name": "tier_1_wire", "weight": 1.5}},
        )
        s.add_all([wsj, stub])

    parquet_dir = tmp_path / "news_unified"
    _write_parquet(
        parquet_dir / "2026-07-01.parquet",
        [
            {
                "id": "wsj-1",
                "source": "WSJ Markets",
                "title": "Treasury Yields Edge Lower Ahead of Payrolls",
                "summary": "Ten-year yields slipped in morning trading.",
                "article_body": "",
                "url": "https://www.wsj.com/articles/treasury-yields-1",
                "published": datetime(2026, 7, 1, 13, 0, tzinfo=UTC),
                "published_ts_utc": datetime(2026, 7, 1, 13, 0, tzinfo=UTC),
                "raw_text": "Treasury Yields Edge Lower Ahead of Payrolls\nTen-year yields slipped.",
                "published_date": date(2026, 7, 1),
            },
            {
                "id": "ifx-1",
                "source": "Interfax General",
                "title": "Инфляция в РФ за неделю составила 0.12%",
                "summary": "Росстат опубликовал недельные данные.",
                "article_body": "",
                "url": "https://www.interfax.ru/business/900001",
                "published": datetime(2026, 7, 1, 16, 0, tzinfo=UTC),
                "published_ts_utc": datetime(2026, 7, 1, 16, 0, tzinfo=UTC),
                "raw_text": "Инфляция в РФ за неделю составила 0.12%\nРосстат опубликовал данные.",
                "published_date": date(2026, 7, 1),
            },
            {
                "id": "p1-1",
                "source": "1Prime News",
                "title": "Рубль укрепился на торгах Московской биржи",
                "summary": "Курс юаня снизился к закрытию.",
                "article_body": "",
                "url": "https://1prime.ru/20260701/rub-1.html",
                "published": datetime(2026, 7, 1, 15, 30, tzinfo=UTC),
                "published_ts_utc": datetime(2026, 7, 1, 15, 30, tzinfo=UTC),
                "raw_text": "Рубль укрепился на торгах Московской биржи\nКурс юаня снизился.",
                "published_date": date(2026, 7, 1),
            },
            {
                "id": "rt-1",
                "source": "RT Russian",
                "title": "Обзор международных рынков энергоносителей",
                "summary": "Краткая сводка.",
                "article_body": "",
                "url": "https://russian.rt.com/business/news/1",
                "published": datetime(2026, 7, 1, 17, 0, tzinfo=UTC),
                "published_ts_utc": datetime(2026, 7, 1, 17, 0, tzinfo=UTC),
                "raw_text": "Обзор международных рынков энергоносителей\nКраткая сводка.",
                "published_date": date(2026, 7, 1),
            },
            {
                "id": "unk-1",
                "source": "Regional Macro Wire",
                "title": "Baltic Dry Index Climbs 3%",
                "summary": "Capesize rates led the gain.",
                "article_body": "",
                "url": "https://example.org/rss/items/1",
                "published": datetime(2026, 7, 1, 18, 0, tzinfo=UTC),
                "published_ts_utc": datetime(2026, 7, 1, 18, 0, tzinfo=UTC),
                "raw_text": "Baltic Dry Index Climbs 3%\nCapesize rates led the gain.",
                "published_date": date(2026, 7, 1),
            },
        ],
    )

    res = import_news_unified(
        pg, settings, parquet_dir, now=datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    )
    assert res.new == 5

    with Session(pg) as s:
        sources = {src.name: src for src in s.scalars(select(Source))}
        assert len(sources) == 5

        # Existing non-stub registry source preserved intact
        wsj_row = sources["WSJ Markets"]
        assert wsj_row.slug == "wsj_markets"
        assert wsj_row.source_type == "web"
        assert wsj_row.my_pick is True
        assert wsj_row.config["access_mode"] == "authenticated_manual"

        # Tier-stub promoted in place to RSS with feed URL, tier=1, Russia tags, MSK timezone
        ifx_row = sources["Interfax General"]
        assert ifx_row.source_type == "rss"
        assert ifx_row.url == "https://www.interfax.ru/rss.asp"
        assert ifx_row.tier == 1
        assert "russia" in ifx_row.region_tags
        assert "rss" in ifx_row.type_tags
        assert ifx_row.license_class is LicenseClass.PUBLIC
        assert ifx_row.config.get("stub") is not True
        assert ifx_row.config.get("timezone") == "Europe/Moscow"

        # Missing known Russian RSS sources created with exact tiers & tags
        p1_row = sources["1Prime News"]
        assert p1_row.source_type == "rss"
        assert p1_row.tier == 1
        assert "russia" in p1_row.region_tags
        assert p1_row.url == "https://1prime.ru/export/rss2/index.xml"

        rt_row = sources["RT Russian"]
        assert rt_row.source_type == "rss"
        assert rt_row.tier == 4
        assert "russia" in rt_row.region_tags

        # Unknown RSS source created with default tier=3 and rss tags
        unk_row = sources["Regional Macro Wire"]
        assert unk_row.source_type == "rss"
        assert unk_row.tier == 3
        assert "rss" in unk_row.type_tags


@pytest.mark.db
def test_news_unified_q1a_time_contract_publisher_tz_and_prospective_availability(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    from mi.importers.news_unified import import_news_unified

    parquet_dir = tmp_path / "news_unified"
    import_time = datetime(2026, 11, 12, 15, 0, tzinfo=UTC)

    _write_parquet(
        parquet_dir / "2026-05-19.parquet",
        [
            # 1) Naive timestamp on a Russian feed -> interpreted as Europe/Moscow (10:30 MSK = 07:30 UTC)
            {
                "id": "msk-naive",
                "source": "TASS All News",
                "title": "ЦБ опубликовал резюме обсуждения ключевой ставки",
                "summary": "Документ опубликован утром в Москве.",
                "article_body": "",
                "url": "https://tass.ru/ekonomika/1",
                "published": "2026-05-19T10:30:00",
                "published_ts_utc": None,
                "raw_text": "ЦБ опубликовал резюме обсуждения ключевой ставки",
                "published_date": date(2026, 5, 19),
            },
            # 2) Date-only record (published missing, only published_date) -> date_only provenance, MEDIUM confidence
            {
                "id": "date-only",
                "source": "WSJ World",
                "title": "Global Trade Volumes Stabilize in Second Quarter",
                "summary": "Container throughput held steady.",
                "article_body": "",
                "url": "https://www.wsj.com/articles/trade-volumes-2",
                "published": None,
                "published_ts_utc": None,
                "raw_text": "Global Trade Volumes Stabilize in Second Quarter",
                "published_date": date(2026, 5, 19),
            },
            # 3) Out-of-bounds future timestamp -> clamped to published_at=None, confidence=UNKNOWN
            {
                "id": "bad-future",
                "source": "Lenta News",
                "title": "Статья с ошибочной датой публикации в далёком будущем",
                "summary": "Тест проверки границ дат.",
                "article_body": "",
                "url": "https://lenta.ru/news/2026/05/19/future/",
                "published": "2099-01-01T00:00:00Z",
                "published_ts_utc": None,
                "raw_text": "Статья с ошибочной датой публикации в далёком будущем",
                "published_date": date(2026, 5, 19),
            },
        ],
    )

    res = import_news_unified(pg, settings, parquet_dir, now=import_time)
    assert res.new == 3

    with Session(pg) as s:
        by_ext = {d.meta["external_id"]: d for d in s.scalars(select(Document))}

        d_msk = by_ext["msk-naive"]
        assert d_msk.published_at == datetime(2026, 5, 19, 7, 30, tzinfo=UTC)
        assert d_msk.published_at_tz == "Europe/Moscow"
        assert d_msk.published_at_confidence is PublishedAtConfidence.HIGH
        # Historical import today is NEVER prospectively available in the past before MI ingestion!
        assert d_msk.ingested_at == import_time
        assert d_msk.available_at == import_time
        assert effective_availability(d_msk).prospective_available_at >= import_time

        d_date = by_ext["date-only"]
        assert d_date.published_at == datetime(2026, 5, 19, 0, 0, tzinfo=UTC)
        assert (d_date.published_at_tz or "").startswith("date_only")
        assert d_date.published_at_confidence is PublishedAtConfidence.MEDIUM
        eff = effective_availability(d_date)
        assert eff.anchors_next_session_open is True

        d_bad = by_ext["bad-future"]
        assert d_bad.published_at is None
        assert d_bad.published_at_confidence is PublishedAtConfidence.UNKNOWN


@pytest.mark.db
def test_news_unified_assigns_cross_source_story_clusters(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    from mi.importers.news_unified import import_news_unified

    parquet_dir = tmp_path / "news_unified"
    shared_body = (
        "Совет директоров Банка России принял решение повысить ключевую ставку на 100 б.п. "
        "до 19,00% годовых на фоне сохраняющегося инфляционного давления и роста кредитования."
    )
    _write_parquet(
        parquet_dir / "2026-09-13.parquet",
        [
            {
                "id": "tass-cbr",
                "source": "TASS All News",
                "title": "ТАСС: Банк России повысил ключевую ставку до 19% годовых",
                "summary": shared_body,
                "article_body": shared_body,
                "url": "https://tass.ru/ekonomika/2001",
                "published": datetime(2026, 9, 13, 10, 30, tzinfo=UTC),
                "published_ts_utc": datetime(2026, 9, 13, 10, 30, tzinfo=UTC),
                "raw_text": f"ТАСС: Банк России повысил ключевую ставку до 19% годовых\n{shared_body}",
                "published_date": date(2026, 9, 13),
            },
            {
                "id": "ria-cbr",
                "source": "RIA News Archive",
                "title": "Банк России повысил ключевую ставку до 19% годовых — РИА Новости",
                "summary": shared_body,
                "article_body": shared_body,
                "url": "https://ria.ru/20260913/cbr-2001.html",
                "published": datetime(2026, 9, 13, 10, 33, tzinfo=UTC),
                "published_ts_utc": datetime(2026, 9, 13, 10, 33, tzinfo=UTC),
                "raw_text": f"Банк России повысил ключевую ставку до 19% годовых\n{shared_body}",
                "published_date": date(2026, 9, 13),
            },
            {
                "id": "other-story",
                "source": "Interfax General",
                "title": "Новатэк увеличил добычу газа в третьем квартале на 4%",
                "summary": "Производственные показатели компании выросли за счет новых мощностей.",
                "article_body": "",
                "url": "https://www.interfax.ru/business/2002",
                "published": datetime(2026, 9, 13, 11, 0, tzinfo=UTC),
                "published_ts_utc": datetime(2026, 9, 13, 11, 0, tzinfo=UTC),
                "raw_text": "Новатэк увеличил добычу газа в третьем квартале на 4%",
                "published_date": date(2026, 9, 13),
            },
        ],
    )

    import_news_unified(pg, settings, parquet_dir, now=datetime(2026, 11, 12, 12, 0, tzinfo=UTC))

    with Session(pg) as s:
        by_ext = {d.meta["external_id"]: d for d in s.scalars(select(Document))}
        assert len(by_ext) == 3
        assert by_ext["tass-cbr"].id != by_ext["ria-cbr"].id
        assert by_ext["tass-cbr"].story_cluster_id is not None
        assert by_ext["tass-cbr"].story_cluster_id.startswith("sc1:")
        assert by_ext["tass-cbr"].story_cluster_id == by_ext["ria-cbr"].story_cluster_id
        assert by_ext["other-story"].story_cluster_id != by_ext["tass-cbr"].story_cluster_id


@pytest.mark.db
def test_news_unified_backfill_range_resumability_and_incremental_growth(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    from mi.importers.news_unified import import_news_unified

    parquet_dir = tmp_path / "news_unified"
    d1 = date(2026, 8, 1)
    d2 = date(2026, 8, 2)
    d3 = date(2026, 8, 3)

    for day, ext_id in ((d1, "a1"), (d2, "a2"), (d3, "a3")):
        _write_parquet(
            parquet_dir / f"{day.isoformat()}.parquet",
            [
                {
                    "id": ext_id,
                    "source": "Kommersant Money",
                    "title": f"Финансовый обзор за {day.isoformat()}",
                    "summary": "Ежедневная сводка долгового рынка.",
                    "article_body": "",
                    "url": f"https://www.kommersant.ru/doc/{ext_id}",
                    "published": datetime(day.year, day.month, day.day, 9, 0, tzinfo=UTC),
                    "published_ts_utc": datetime(day.year, day.month, day.day, 9, 0, tzinfo=UTC),
                    "raw_text": f"Финансовый обзор за {day.isoformat()}",
                    "published_date": day,
                }
            ],
        )

    # First import only d1 and d2 (--until 2026-08-02)
    r1 = import_news_unified(pg, settings, parquet_dir, until=d2)
    assert r1.new == 2 and r1.ranges_done == 2

    # Simulate an interrupted/failed checkpoint on d2 (mark d2 as 'failed' and delete its doc),
    # while leaving d1 in 'done' (even if we inspect skipped count on resume).
    with Session(pg) as s, s.begin():
        src = s.scalar(select(Source).where(Source.name == "Kommersant Money"))
        assert src is not None
        br_d2 = s.scalar(
            select(BackfillRange).where(
                BackfillRange.source_id == src.id, BackfillRange.date_from == d2
            )
        )
        assert br_d2 is not None
        br_d2.state = "failed"
        doc_d2 = s.scalar(select(Document).where(Document.url.endswith("/a2")))
        assert doc_d2 is not None
        s.delete(doc_d2)

    # Resume skips the unchanged completed slice and retries the failed slice.
    r2 = import_news_unified(pg, settings, parquet_dir)
    assert r2.ranges_skipped == 1
    assert r2.ranges_done == 2
    assert r2.new == 2 and r2.unchanged == 0

    with Session(pg) as s:
        ranges = list(s.scalars(select(BackfillRange).order_by(BackfillRange.date_from)))
        assert [(r.date_from, r.state, r.documents_seen) for r in ranges] == [
            (d1, "done", 1),
            (d2, "done", 1),
            (d3, "done", 1),
        ]

    # Incremental daily append: d3's parquet grows from 1 item to 2 items on the next trading-bot sync
    _write_parquet(
        parquet_dir / f"{d3.isoformat()}.parquet",
        [
            {
                "id": "a3",
                "source": "Kommersant Money",
                "title": f"Финансовый обзор за {d3.isoformat()}",
                "summary": "Ежедневная сводка долгового рынка.",
                "article_body": "",
                "url": "https://www.kommersant.ru/doc/a3",
                "published": datetime(2026, 8, 3, 9, 0, tzinfo=UTC),
                "published_ts_utc": datetime(2026, 8, 3, 9, 0, tzinfo=UTC),
                "raw_text": f"Финансовый обзор за {d3.isoformat()}",
                "published_date": d3,
            },
            {
                "id": "a3-late",
                "source": "Kommersant Money",
                "title": "Вечерний выпуск: итоги торгов на Мосбирже",
                "summary": "Индекс Мосбиржи закрылся ростом.",
                "article_body": "",
                "url": "https://www.kommersant.ru/doc/a3-late",
                "published": datetime(2026, 8, 3, 18, 0, tzinfo=UTC),
                "published_ts_utc": datetime(2026, 8, 3, 18, 0, tzinfo=UTC),
                "raw_text": "Вечерний выпуск: итоги торгов на Мосбирже",
                "published_date": d3,
            },
        ],
    )
    r3 = import_news_unified(pg, settings, parquet_dir)
    assert r3.ranges_skipped == 2
    assert r3.ranges_done == 1
    assert r3.new == 1 and r3.unchanged == 1

    with Session(pg) as s:
        br_d3 = s.scalar(select(BackfillRange).where(BackfillRange.date_from == d3))
        assert br_d3 is not None
        assert br_d3.state == "done" and br_d3.documents_seen == 2 and br_d3.documents_new == 2


@pytest.mark.db
def test_news_unified_checkpoint_handles_batch_files_and_equal_count_rewrites(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    from mi.importers.news_unified import import_news_unified

    parquet_dir = tmp_path / "news_unified_batches"
    day = date(2026, 9, 4)

    def row(ext_id: str, body: str = "") -> dict[str, Any]:
        return {
            "id": ext_id,
            "source": "Kommersant Money",
            "title": f"Report {ext_id}",
            "summary": "Brief summary",
            "article_body": body,
            "url": f"https://www.kommersant.ru/doc/{ext_id}",
            "published": datetime(2026, 9, 4, 9, 0, tzinfo=UTC),
            "published_ts_utc": datetime(2026, 9, 4, 9, 0, tzinfo=UTC),
            "raw_text": f"Report {ext_id}",
            "published_date": day,
        }

    _write_parquet(parquet_dir / "part-0001.parquet", [row("batch-a")])
    _write_parquet(parquet_dir / "part-0002.parquet", [row("batch-b")])
    first = import_news_unified(pg, settings, parquet_dir)
    assert first.new == 2

    with Session(pg) as s:
        assert set(s.scalars(select(Document.meta["external_id"].astext))) == {
            "batch-a",
            "batch-b",
        }

    # Same filename and row count, but enriched content must still be imported.
    enriched = "Full article body with materially more detail than the teaser."
    _write_parquet(parquet_dir / "part-0001.parquet", [row("batch-a", enriched)])
    second = import_news_unified(pg, settings, parquet_dir)
    assert second.ranges_skipped == 1
    assert second.ranges_done == 1
    assert second.updated == 1
    with Session(pg) as s:
        doc = s.scalar(select(Document).where(Document.meta["external_id"].astext == "batch-a"))
        assert doc is not None and enriched in (doc.clean_text or "")


@pytest.mark.db
def test_news_unified_groups_source_name_variants_and_drops_unsafe_urls(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    from mi.importers.news_unified import import_news_unified

    day = date(2026, 10, 2)
    parquet_dir = tmp_path / "source_variants"
    rows = []
    for ext_id, source, url in (
        ("tass-a", "TASS ALL NEWS", "javascript:alert(1)"),
        ("tass-b", "TASS All News", "https://tass.ru/story/b?utm_source=archive"),
        ("tass-c", "TASS All News", "https://tass.ru/story/c"),
    ):
        rows.append(
            {
                "id": ext_id,
                "source": source,
                "title": f"Report {ext_id}",
                "summary": "Brief summary",
                "article_body": "",
                "url": url,
                "published": datetime(2026, 10, 2, 9, 0, tzinfo=UTC),
                "published_date": day,
            }
        )
    _write_parquet(parquet_dir / "batch.parquet", rows)

    result = import_news_unified(pg, settings, parquet_dir)
    assert result.new == 3 and result.ranges_done == 1
    with Session(pg) as session:
        docs = list(session.scalars(select(Document).order_by(Document.url.nulls_first())))
        assert len(docs) == 3
        assert sum(doc.url is None for doc in docs) == 1
        assert len({doc.source_id for doc in docs}) == 1
        checkpoint = session.scalar(select(BackfillRange))
        assert checkpoint is not None and checkpoint.documents_seen == 3


@pytest.mark.db
def test_news_unified_concurrent_runs_upsert_backfill_checkpoint_atomically(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from mi.importers.news_unified import import_news_unified

    parquet_dir = tmp_path / "concurrent_import"
    day = date(2026, 10, 3)
    _write_parquet(
        parquet_dir / "batch.parquet",
        [
            {
                "id": "concurrent-row",
                "source": "TASS All News",
                "title": "Concurrent source report",
                "summary": "A stable summary",
                "article_body": "",
                "url": "https://tass.ru/story/concurrent",
                "published": datetime(2026, 10, 3, 9, 0, tzinfo=UTC),
                "published_date": day,
            }
        ],
    )
    with Session(pg) as session, session.begin():
        session.add(
            Source(
                slug="tass_all_news",
                name="TASS All News",
                url="https://tass.ru",
                source_type="rss",
                config={"news_unified_source": "TASS All News"},
            )
        )

    ready = Barrier(2)

    def run_import():
        from mi.ops.window import override_window

        ready.wait()
        # Isolate concurrent checkpoint upserts from the CLI's main-thread deadline.
        with override_window():
            return import_news_unified(pg, settings, parquet_dir)

    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(lambda _index: run_import(), range(2)))

    assert all(result.ranges_failed == 0 and not result.errors for result in runs)
    with Session(pg) as session:
        assert session.scalar(select(func.count()).select_from(Document)) == 1
        checkpoint = session.scalar(select(BackfillRange))
        assert checkpoint is not None and checkpoint.state == "done"


@pytest.mark.db
def test_news_unified_cli_and_data_root_guard(
    pg: Engine, scratch_dsn: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from mi.importers.news_unified import import_news_unified

    parquet_dir = tmp_path / "news_unified"
    _write_parquet(
        parquet_dir / "2026-10-01.parquet",
        [
            {
                "id": "cli-1",
                "source": "Moscow Times",
                "title": "Russian Manufacturing PMI Holds Above 50",
                "summary": "Output expanded modestly in September.",
                "article_body": "",
                "url": "https://www.themoscowtimes.com/2026/10/01/pmi-1",
                "published": datetime(2026, 10, 1, 9, 0, tzinfo=UTC),
                "published_ts_utc": datetime(2026, 10, 1, 9, 0, tzinfo=UTC),
                "raw_text": "Russian Manufacturing PMI Holds Above 50",
                "published_date": date(2026, 10, 1),
            }
        ],
    )

    # Guarded MI_DATA_ROOT: unmounted/unmarked data root is refused before writing anything
    unsafe_root = tmp_path / "unmounted_root"
    unsafe_settings = Settings(data_root=unsafe_root, allow_any_data_root=False)
    with pytest.raises(DataRootError):
        import_news_unified(pg, unsafe_settings, parquet_dir)
    assert not unsafe_root.exists()

    try:
        # CLI refuses unsafe data root with exit code 2
        monkeypatch.setenv("MI_PG_DSN", scratch_dsn)
        monkeypatch.setenv("MI_DATA_ROOT", str(unsafe_root))
        monkeypatch.delenv("MI_ALLOW_ANY_DATA_ROOT", raising=False)
        get_settings.cache_clear()
        bad_guard = runner.invoke(app, ["import", "news-unified", str(parquet_dir)])
        assert bad_guard.exit_code == 2 and "data root refused" in bad_guard.output
        assert not unsafe_root.exists()

        # CLI succeeds with valid data root in test env (MI_ALLOW_ANY_DATA_ROOT=1 for tmp_path)
        safe_root = tmp_path / "safe_root"
        monkeypatch.setenv("MI_DATA_ROOT", str(safe_root))
        monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
        get_settings.cache_clear()

        missing_dir = runner.invoke(app, ["import", "news-unified", str(tmp_path / "nope")])
        assert missing_dir.exit_code == 2

        ok = runner.invoke(
            app,
            [
                "import",
                "news-unified",
                str(parquet_dir),
                "--since",
                "2026-10-01",
                "--until",
                "2026-10-05",
            ],
        )
        assert ok.exit_code == 0, ok.output
        payload = json.loads(ok.output)
        assert payload["new"] == 1
        assert payload["ranges_done"] == 1
    finally:
        get_settings.cache_clear()
