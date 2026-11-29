"""Tests for Q1a-doc-time: document time & revision contract, publisher timezone rules,
effective availability & next-session-open anchoring, cross-source story clustering,
shared chunking across all collectors/importers, and chunk backfill CLI."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from mi.backfill.anchors import Anchor, import_anchors
from mi.cli import app
from mi.collectors.blobs import BlobStore
from mi.collectors.email.allowlist import parse_allowlist
from mi.collectors.email.collector import collect_email
from mi.collectors.email.settings import ImapSettings
from mi.collectors.http import HttpResponse, Validators
from mi.collectors.parse import parse_html
from mi.collectors.sources import SourceRef
from mi.collectors.web import WebCollector
from mi.core.chunking import backfill_chunks
from mi.core.clusters import (
    assign_story_cluster,
    normalize_story_title,
    stories_match,
    story_fingerprint,
)
from mi.core.doc_time import (
    anchor_session_open,
    effective_availability,
    parse_timestamp_with_provenance,
    parse_utc,
    resolve_publisher_timezone,
)
from mi.core.settings import Settings, get_settings
from mi.db import migrate
from mi.db.engine import make_engine
from mi.db.models import Chunk, Document, Event, LicenseClass, PublishedAtConfidence, Source
from mi.importers.custom import (
    SourceContext,
    import_jsonl,
    sponsr_post,
    telegram_post,
)
from mi.importers.legacy import import_legacy
from mi.retrieval import search as retrieval_search
from tests.collectors.conftest import make_pdf
from tests.collectors.email.conftest import SENDERS, eml, plain_factory, unique_id
from tests.collectors.email.fake_imap import FakeImapServer, FakeMailState
from tests.db.conftest import pg_dsn, scratch_dsn  # noqa: F401
from tests.importers import legacy_fixture as lf


@pytest.fixture
def pg(scratch_dsn: str) -> Iterator[Engine]:  # noqa: F811
    migrate.upgrade(scratch_dsn)
    eng = make_engine(scratch_dsn)
    yield eng
    eng.dispose()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    root = tmp_path / "data"
    root.mkdir()
    return Settings(data_root=root, allow_any_data_root=True)


# ---------------------------------------------------------------------------
# 1. Publisher timezone rules & explicit timezone provenance
# ---------------------------------------------------------------------------


def test_publisher_timezone_overrides_and_msk_for_russian_feeds() -> None:
    # Default unconfigured source: naive timestamps are interpreted as UTC ("naive_utc").
    assert resolve_publisher_timezone("ecb_press", {}) is None
    naive_default = parse_timestamp_with_provenance("2026-05-19T10:30:00")
    assert naive_default is not None
    assert naive_default.value == datetime(2026, 5, 19, 10, 30, tzinfo=UTC)
    assert naive_default.tz_provenance == "naive_utc"
    assert naive_default.date_only is False

    # Known Russian feeds automatically resolve to Europe/Moscow (MSK, UTC+3).
    for slug in (
        "tass",
        "ria",
        "interfax",
        "rbc",
        "kommersant",
        "vedomosti",
        "moex",
        "edisclosure",
        "tass_macro",
    ):
        assert resolve_publisher_timezone(slug, {}) == "Europe/Moscow"

    # Explicit config overrides (MSK alias, IANA timezone, or russian_feed / use_msk flags).
    assert resolve_publisher_timezone("custom_feed", {"timezone": "MSK"}) == "Europe/Moscow"
    assert (
        resolve_publisher_timezone("custom_feed", {"default_tz": "Europe/Moscow"})
        == "Europe/Moscow"
    )
    assert resolve_publisher_timezone("custom_feed", {"use_msk": True}) == "Europe/Moscow"
    assert resolve_publisher_timezone("custom_feed", {"russian_feed": True}) == "Europe/Moscow"
    assert (
        resolve_publisher_timezone("custom_feed", {"extract": {"timezone": "MSK"}})
        == "Europe/Moscow"
    )

    # Naive timestamp under MSK override converts 10:30 MSK -> 07:30 UTC with Europe/Moscow provenance.
    msk_parsed = parse_timestamp_with_provenance("2026-05-19T10:30:00", default_tz="MSK")
    assert msk_parsed is not None
    assert msk_parsed.value == datetime(2026, 5, 19, 7, 30, tzinfo=UTC)
    assert msk_parsed.tz_provenance == "Europe/Moscow"
    assert msk_parsed.date_only is False
    assert parse_utc("2026-05-19T10:30:00", default_tz="MSK") == datetime(
        2026, 5, 19, 7, 30, tzinfo=UTC
    )

    # Russian dot-separated datetime and date-only strings.
    dot_dt = parse_timestamp_with_provenance("19.05.2026 10:30", default_tz="Europe/Moscow")
    assert dot_dt is not None
    assert dot_dt.value == datetime(2026, 5, 19, 7, 30, tzinfo=UTC)
    assert dot_dt.tz_provenance == "Europe/Moscow"
    assert dot_dt.date_only is False

    dot_date = parse_timestamp_with_provenance("19.05.2026", default_tz="Europe/Moscow")
    assert dot_date is not None
    assert dot_date.value == datetime(2026, 5, 19, 0, 0, tzinfo=UTC)
    assert dot_date.tz_provenance == "date_only:Europe/Moscow"
    assert dot_date.date_only is True

    # Explicit timezone offset in input always wins over default_tz override.
    explicit_utc = parse_timestamp_with_provenance(
        "2026-05-19T10:30:00Z", default_tz="Europe/Moscow"
    )
    assert explicit_utc is not None
    assert explicit_utc.value == datetime(2026, 5, 19, 10, 30, tzinfo=UTC)
    assert explicit_utc.tz_provenance == "UTC"

    explicit_ny = parse_timestamp_with_provenance(
        "2026-05-19T08:00:00-04:00", default_tz="Europe/Moscow"
    )
    assert explicit_ny is not None
    assert explicit_ny.value == datetime(2026, 5, 19, 12, 0, tzinfo=UTC)
    assert explicit_ny.tz_provenance == "-04:00"


def test_html_and_custom_parsers_respect_publisher_timezone_and_revision_fields() -> None:
    now = datetime(2026, 5, 20, 12, 0, tzinfo=UTC)
    html_bytes = (
        b"<html><head>"
        b'<meta property="article:published_time" content="2026-05-19T10:00:00">'
        b'<meta property="article:modified_time" content="2026-05-19T12:15:00">'
        b"<title>CBR rate decision</title></head>"
        b"<body><article><p>The Bank of Russia held the key rate.</p></article></body></html>"
    )
    parsed_msk = parse_html(
        html_bytes, url="https://rbc.ru/news/1", now=now, default_tz="Europe/Moscow"
    )
    assert parsed_msk.published_at == datetime(2026, 5, 19, 7, 0, tzinfo=UTC)
    assert parsed_msk.published_at_confidence is PublishedAtConfidence.HIGH
    assert parsed_msk.published_at_tz == "Europe/Moscow"
    assert parsed_msk.published_at_date_only is False
    assert parsed_msk.edited_at == datetime(2026, 5, 19, 9, 15, tzinfo=UTC)

    # Telegram post with MSK default_tz, edit_date, and forward_origin_at.
    tg_ctx = SourceContext(
        slug="tg_rusfeed",
        fmt="telegram",
        url="https://t.me/s/rusfeed",
        language="ru",
        authors=["RusFeed"],
        telegram_channel="rusfeed",
        default_tz="Europe/Moscow",
    )
    post = telegram_post(
        {
            "id": 42,
            "date": "2026-05-19T11:00:00",
            "edit_date": "2026-05-19T11:30:00",
            "forward_origin": {"date": "2026-05-19T10:45:00"},
            "first_seen_at": "2026-05-19T11:05:00",
            "text": "ЦБ сохранил ключевую ставку\nПодробности в пресс-релизе.",
        },
        tg_ctx,
    )
    assert post is not None
    assert post.published_at == datetime(2026, 5, 19, 8, 0, tzinfo=UTC)
    assert post.published_at_tz == "Europe/Moscow"
    assert post.edited_at == datetime(2026, 5, 19, 8, 30, tzinfo=UTC)
    assert post.forward_origin_at == datetime(2026, 5, 19, 7, 45, tzinfo=UTC)
    assert post.first_seen_at == datetime(2026, 5, 19, 8, 5, tzinfo=UTC)

    # Sponsr post with date-only date string records date_only provenance.
    sp_ctx = SourceContext(
        slug="crimsonanalytics",
        fmt="sponsr",
        url="https://sponsr.ru/crimsonanalytics/",
        language="ru",
        authors=["Crimson"],
        default_tz="Europe/Moscow",
    )
    sp = sponsr_post(
        {
            "id": 99,
            "date": "2026-05-19",
            "updated_at": "2026-05-19T15:00:00",
            "title": "Обзор",
            "available": True,
            "html": "<p>Текст обзора</p>",
            "url": "https://sponsr.ru/crimsonanalytics/99/",
        },
        sp_ctx,
    )
    assert sp is not None
    assert sp.published_at_date_only is True
    assert sp.published_at_tz == "date_only:Europe/Moscow"
    assert sp.edited_at == datetime(2026, 5, 19, 12, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# 2. Effective availability & next-trading-session-open anchoring
# ---------------------------------------------------------------------------


def test_date_only_and_low_confidence_timestamps_anchor_to_next_trading_session_open() -> None:
    # MOEX session opens at 10:00 MSK (07:00 UTC) on Tue 2026-05-19, Wed 2026-05-20, Thu 2026-05-21.
    moex_opens = [
        datetime(2026, 5, 19, 7, 0, tzinfo=UTC),
        datetime(2026, 5, 20, 7, 0, tzinfo=UTC),
        datetime(2026, 5, 21, 7, 0, tzinfo=UTC),
    ]

    # 1) High-confidence intraday pre-market publication (09:30 MSK = 06:30 UTC on 2026-05-19)
    # anchors to the SAME day's 10:00 MSK (07:00 UTC) session open.
    intraday_high = effective_availability(
        published_at=datetime(2026, 5, 19, 6, 30, tzinfo=UTC),
        published_at_confidence=PublishedAtConfidence.HIGH,
        published_at_tz="Europe/Moscow",
        first_seen_at=datetime(2026, 5, 19, 6, 31, tzinfo=UTC),
        ingested_at=datetime(2026, 5, 19, 6, 31, tzinfo=UTC),
        available_at=datetime(2026, 5, 19, 6, 31, tzinfo=UTC),
        market_tz="Europe/Moscow",
    )
    assert intraday_high.anchors_next_session_open is False
    assert anchor_session_open(intraday_high, moex_opens, market_tz="Europe/Moscow") == datetime(
        2026, 5, 19, 7, 0, tzinfo=UTC
    )

    # 2) Date-only publication on 2026-05-19 (stored as 2026-05-19 00:00 UTC) MUST NOT anchor
    # to 2026-05-19's 07:00 UTC open; it anchors to the NEXT trading session open (2026-05-20).
    date_only_avail = effective_availability(
        published_at=datetime(2026, 5, 19, 0, 0, tzinfo=UTC),
        published_at_confidence=PublishedAtConfidence.MEDIUM,
        published_at_tz="date_only:Europe/Moscow",
        first_seen_at=datetime(2026, 5, 19, 6, 0, tzinfo=UTC),
        ingested_at=datetime(2026, 5, 19, 6, 0, tzinfo=UTC),
        available_at=datetime(2026, 5, 19, 6, 0, tzinfo=UTC),
        market_tz="Europe/Moscow",
    )
    assert date_only_avail.date_only is True
    assert date_only_avail.anchors_next_session_open is True
    assert anchor_session_open(date_only_avail, moex_opens, market_tz="Europe/Moscow") == datetime(
        2026, 5, 20, 7, 0, tzinfo=UTC
    )

    # 3) Low-confidence timestamp at 06:15 UTC on 2026-05-19 (before 07:00 UTC open)
    # also anchors to the NEXT session open (2026-05-20 07:00 UTC).
    low_conf_avail = effective_availability(
        published_at=datetime(2026, 5, 19, 6, 15, tzinfo=UTC),
        published_at_confidence=PublishedAtConfidence.LOW,
        published_at_tz="Europe/Moscow",
        first_seen_at=datetime(2026, 5, 19, 6, 15, tzinfo=UTC),
        ingested_at=datetime(2026, 5, 19, 6, 15, tzinfo=UTC),
        available_at=datetime(2026, 5, 19, 6, 15, tzinfo=UTC),
        market_tz="Europe/Moscow",
    )
    assert low_conf_avail.anchors_next_session_open is True
    assert anchor_session_open(low_conf_avail, moex_opens, market_tz="Europe/Moscow") == datetime(
        2026, 5, 20, 7, 0, tzinfo=UTC
    )

    # 4) Unknown-confidence (published_at=None, first_seen_at=2026-05-19 06:15 UTC)
    # also anchors to the NEXT session open (2026-05-20 07:00 UTC).
    unknown_conf_avail = effective_availability(
        published_at=None,
        published_at_confidence=PublishedAtConfidence.UNKNOWN,
        published_at_tz=None,
        first_seen_at=datetime(2026, 5, 19, 6, 15, tzinfo=UTC),
        ingested_at=datetime(2026, 5, 19, 6, 15, tzinfo=UTC),
        available_at=datetime(2026, 5, 19, 6, 15, tzinfo=UTC),
        market_tz="Europe/Moscow",
    )
    assert unknown_conf_avail.anchors_next_session_open is True
    assert anchor_session_open(
        unknown_conf_avail, moex_opens, market_tz="Europe/Moscow"
    ) == datetime(2026, 5, 20, 7, 0, tzinfo=UTC)

    # 5) Content edited after the 2026-05-20 open (at 2026-05-20 08:30 UTC) anchors to 2026-05-21.
    edited_avail = effective_availability(
        published_at=datetime(2026, 5, 19, 6, 30, tzinfo=UTC),
        published_at_confidence=PublishedAtConfidence.HIGH,
        published_at_tz="Europe/Moscow",
        first_seen_at=datetime(2026, 5, 19, 6, 31, tzinfo=UTC),
        ingested_at=datetime(2026, 5, 20, 8, 30, tzinfo=UTC),
        available_at=datetime(2026, 5, 20, 8, 30, tzinfo=UTC),
        edited_at=datetime(2026, 5, 20, 8, 30, tzinfo=UTC),
        content_version=2,
        market_tz="Europe/Moscow",
    )
    assert anchor_session_open(edited_avail, moex_opens, market_tz="Europe/Moscow") == datetime(
        2026, 5, 21, 7, 0, tzinfo=UTC
    )


def test_recovered_content_today_is_never_prospectively_available_in_the_past() -> None:
    past_pub = datetime(2025, 3, 4, 9, 30, tzinfo=UTC)
    past_seen = datetime(2025, 3, 4, 10, 0, tzinfo=UTC)
    imported_today = datetime(2026, 11, 11, 18, 0, tzinfo=UTC)

    avail = effective_availability(
        published_at=past_pub,
        published_at_confidence=PublishedAtConfidence.HIGH,
        published_at_tz="Europe/Moscow",
        first_seen_at=past_seen,
        ingested_at=imported_today,
        available_at=imported_today,
        backfill=True,
    )
    assert avail.prospective_available_at == imported_today
    assert avail.is_prospective_as_of(datetime(2025, 3, 5, 12, 0, tzinfo=UTC)) is False
    assert avail.is_prospective_as_of(datetime(2026, 11, 11, 17, 59, tzinfo=UTC)) is False
    assert avail.is_prospective_as_of(imported_today) is True

    sessions_2025 = [
        datetime(2025, 3, 5, 7, 0, tzinfo=UTC),
        datetime(2025, 3, 6, 7, 0, tzinfo=UTC),
    ]
    # Prospective-only anchor query as of 2025-03-05 refuses content ingested in 2026.
    assert (
        anchor_session_open(
            avail,
            sessions_2025,
            as_of=datetime(2025, 3, 5, 12, 0, tzinfo=UTC),
            prospective_only=True,
        )
        is None
    )


# ---------------------------------------------------------------------------
# 3. Cross-source story clustering (unit + DB)
# ---------------------------------------------------------------------------


def test_story_cluster_matching_normalizes_agency_prefixes_and_near_duplicate_text() -> None:
    t0 = datetime(2026, 5, 19, 8, 0, tzinfo=UTC)
    body_tass = (
        "МОСКВА, 19 мая. /ТАСС/. Банк России принял решение сохранить ключевую ставку "
        "на уровне 16,00% годовых. Инфляционное давление постепенно ослабевает, однако "
        "остается повышенным на фоне внутреннего спроса."
    )
    body_ria = (
        "МОСКВА, 19 мая — РИА Новости. Банк России принял решение сохранить ключевую ставку "
        "на уровне 16,00% годовых. Инфляционное давление постепенно ослабевает, однако "
        "остается повышенным на фоне внутреннего спроса. Подписывайтесь на наш канал."
    )
    body_other = (
        "Совет директоров Газпрома рекомендовал не выплачивать финальные дивиденды "
        "по итогам 2025 года на фоне инвестиционной программы и долговой нагрузки."
    )

    assert normalize_story_title(
        "[ТАСС] МОЛНИЯ: Банк России сохранил ключевую ставку на уровне 16%"
    ) == normalize_story_title("Банк России сохранил ключевую ставку на уровне 16% (копия)")

    fp_tass = story_fingerprint(
        "[ТАСС] МОЛНИЯ: Банк России сохранил ключевую ставку на уровне 16%",
        body_tass,
    )
    fp_ria = story_fingerprint(
        "РИА Новости: Банк России сохранил ключевую ставку на уровне 16% (repost)",
        body_ria,
    )
    fp_other = story_fingerprint(
        "Совет директоров Газпрома рекомендовал не выплачивать дивиденды",
        body_other,
    )

    assert stories_match(fp_tass, fp_ria, time_a=t0, time_b=t0 + timedelta(hours=4)) is True
    # Outside the 72-hour window: must not merge into the same event cluster.
    assert stories_match(fp_tass, fp_ria, time_a=t0, time_b=t0 + timedelta(days=10)) is False
    # Different story at the same timestamp: must not match.
    assert stories_match(fp_tass, fp_other, time_a=t0, time_b=t0) is False


@pytest.mark.db
def test_cross_source_story_clusters_group_reposts_and_preserve_every_sighting(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    t_pub = datetime(2026, 5, 19, 8, 0, tzinfo=UTC)
    t_ingest = datetime(2026, 5, 19, 9, 0, tzinfo=UTC)

    with Session(pg) as session, session.begin():
        for slug, name, stype, url, fmt in (
            ("tass", "TASS", "telegram", "https://t.me/s/tass_agency", "telegram"),
            ("ria", "RIA Novosti", "telegram", "https://t.me/s/rian_ru", "telegram"),
            ("tg_markettwits", "MarketTwits", "telegram", "https://t.me/s/markettwits", "telegram"),
        ):
            session.add(
                Source(
                    slug=slug,
                    name=name,
                    url=url,
                    source_type=stype,
                    license_class=LicenseClass.PUBLIC,
                    config={"jsonl_format": fmt, "language": "ru", "timezone": "MSK"},
                )
            )

    story_body = (
        "Банк России сохранил ключевую ставку на уровне 16% годовых\n"
        "Совет директоров Банка России 19 мая 2026 года принял решение сохранить ключевую "
        "ставку на уровне 16,00% годовых. Годовая инфляция замедлилась, но инфляционные "
        "ожидания населения и бизнеса остаются повышенными."
    )
    for idx, (slug, prefix, suffix) in enumerate(
        (
            ("tass", "[ТАСС] ", "\nИсточник: ТАСС"),
            ("ria", "МОЛНИЯ: ", "\nПодписаться на РИА"),
            ("tg_markettwits", "СРОЧНО: ", ""),
        ),
        start=1,
    ):
        FirstLine, rest = story_body.split("\n", 1)
        rec = {
            "id": 500 + idx,
            "date": "2026-05-19T11:00:00",  # 11:00 MSK -> 08:00 UTC
            "text": f"{prefix}{FirstLine}\n{rest}{suffix}",
        }
        p = tmp_path / f"{slug}.jsonl"
        p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
        res = import_jsonl(pg, settings, p, slug, now=t_ingest + timedelta(minutes=idx))
        assert res["new"] == 1

    # Also import a distinct story and a much later repost outside the 72h window.
    later_rec = {
        "id": 900,
        "date": "2026-06-15T11:00:00",
        "text": story_body,
    }
    other_rec = {
        "id": 901,
        "date": "2026-05-19T11:05:00",
        "text": "Лукойл опубликовал отчетность по МСФО за первый квартал\nВыручка выросла на 12 процентов.",
    }
    p_extra = tmp_path / "tass_extra.jsonl"
    p_extra.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (later_rec, other_rec)) + "\n",
        encoding="utf-8",
    )
    import_jsonl(pg, settings, p_extra, "tass", now=datetime(2026, 6, 15, 10, 0, tzinfo=UTC))

    with Session(pg) as session:
        docs = list(
            session.scalars(
                select(Document)
                .join(Source)
                .where(Source.slug.in_(["tass", "ria", "tg_markettwits"]))
            )
        )
    # Every sighting row is kept in documents (3 reposts + 1 later + 1 distinct = 5 rows).
    assert len(docs) == 5

    reposts = [d for d in docs if d.meta["external_id"] in {"501", "502", "503"}]
    assert len(reposts) == 3
    cluster_ids = {d.story_cluster_id for d in reposts}
    assert len(cluster_ids) == 1
    shared_cluster = next(iter(cluster_ids))
    assert shared_cluster is not None and shared_cluster.startswith("sc1:")

    # All 3 reposts converted 11:00 MSK -> 08:00 UTC with Europe/Moscow provenance.
    for d in reposts:
        assert d.published_at == t_pub
        assert d.published_at_tz == "Europe/Moscow"

    later_doc = next(d for d in docs if d.meta["external_id"] == "900")
    other_doc = next(d for d in docs if d.meta["external_id"] == "901")
    assert later_doc.story_cluster_id != shared_cluster
    assert other_doc.story_cluster_id != shared_cluster


@pytest.mark.db
def test_custom_import_forwarded_sightings_use_forward_origin_for_story_clustering(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    with Session(pg) as session, session.begin():
        for slug, name, url in (
            ("tass_fwd", "TASS", "https://t.me/s/tass_fwd"),
            ("ria_fwd", "RIA", "https://t.me/s/ria_fwd"),
            ("tg_fwd", "Forward Channel", "https://t.me/s/tg_fwd"),
        ):
            session.add(
                Source(
                    slug=slug,
                    name=name,
                    url=url,
                    source_type="telegram",
                    license_class=LicenseClass.PUBLIC,
                    config={"jsonl_format": "telegram", "language": "ru", "timezone": "MSK"},
                )
            )

    # Case A: original story at 2026-05-10 08:00 UTC, forwarded 5 days later (outside 48h of published_at)
    # with forward_origin_at = 2026-05-10 08:05 UTC.
    story_a = (
        "Минфин разместил ОФЗ на 85 миллиардов рублей при высоком спросе\n"
        "Министерство финансов России провело аукцион по размещению облигаций федерального "
        "займа с постоянным купонным доходом, спрос превысил предложение в два раза."
    )
    p_orig_a = tmp_path / "orig_a.jsonl"
    p_orig_a.write_text(
        json.dumps(
            {
                "id": 1001,
                "date": "2026-05-10T11:00:00",  # 08:00 UTC
                "text": f"[ТАСС] {story_a}",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    import_jsonl(pg, settings, p_orig_a, "tass_fwd", now=datetime(2026, 5, 10, 9, 0, tzinfo=UTC))

    p_fwd_a = tmp_path / "fwd_a.jsonl"
    p_fwd_a.write_text(
        json.dumps(
            {
                "id": 2001,
                "date": "2026-05-15T15:00:00",  # 5 days later: 2026-05-15 12:00 UTC
                "forward_origin": {"date": "2026-05-10T11:05:00"},  # 2026-05-10 08:05 UTC
                "text": f"МОЛНИЯ: {story_a}\nИсточник: ТАСС",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    import_jsonl(pg, settings, p_fwd_a, "tg_fwd", now=datetime(2026, 5, 15, 13, 0, tzinfo=UTC))

    # Case B: forwarded custom sighting imported FIRST (published 2026-05-18, forward_date 2026-05-12),
    # followed by the original story published on 2026-05-12.
    story_b = (
        "Новатэк увеличил добычу природного газа во втором квартале на 6 процентов\n"
        "Добыча углеводородов компании выросла за счет запуска новых мощностей на Гыдане."
    )
    p_fwd_b = tmp_path / "fwd_b.jsonl"
    p_fwd_b.write_text(
        json.dumps(
            {
                "id": 2002,
                "date": "2026-05-18T14:00:00",  # 2026-05-18 11:00 UTC
                "forward_date": "2026-05-12T13:00:00",  # 2026-05-12 10:00 UTC
                "text": f"СРОЧНО: {story_b}",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    import_jsonl(pg, settings, p_fwd_b, "tg_fwd", now=datetime(2026, 5, 18, 12, 0, tzinfo=UTC))

    p_orig_b = tmp_path / "orig_b.jsonl"
    p_orig_b.write_text(
        json.dumps(
            {
                "id": 3001,
                "date": "2026-05-12T13:10:00",  # 2026-05-12 10:10 UTC
                "text": f"[РИА] {story_b}\nПодписывайтесь на РИА",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    import_jsonl(pg, settings, p_orig_b, "ria_fwd", now=datetime(2026, 5, 18, 12, 5, tzinfo=UTC))

    with Session(pg) as session:
        by_ext = {
            d.meta["external_id"]: d
            for d in session.scalars(
                select(Document)
                .join(Source)
                .where(Source.slug.in_(["tass_fwd", "ria_fwd", "tg_fwd"]))
            )
        }
    assert by_ext["1001"].story_cluster_id == by_ext["2001"].story_cluster_id
    assert by_ext["2002"].story_cluster_id == by_ext["3001"].story_cluster_id
    assert by_ext["1001"].story_cluster_id != by_ext["2002"].story_cluster_id


@pytest.mark.db
def test_story_cluster_candidate_selection_uses_event_time_proximity_and_resists_crowding(
    pg: Engine,
) -> None:
    from mi.core.ids import sha256_text

    # - 300 historical posts with old published_at (months ago) but recent first_seen_at (import time)
    # - 300 old-origin forwards with old forward_origin_at (months ago) but recent published_at & first_seen_at
    # - 300 older in-window posts from a busy feed near ref_time - 47h
    # - 1 live story published 15 minutes before ref_time
    # - 1 exact text match published 40 hours before ref_time (behind the 300 busy-feed posts)
    ref_time = datetime(2026, 5, 25, 12, 0, tzinfo=UTC)
    old_pub = datetime(2026, 1, 15, 10, 0, tzinfo=UTC)
    live_story_text = (
        "Совет директоров Сбербанка рекомендовал рекордные дивиденды за 2025 год "
        "в размере 35 рублей на одну обыкновенную и привилегированную акцию."
    )
    exact_story_text = (
        "Экспорт нефти из российских портов Балтики на прошлой неделе сохранился "
        "на стабильном уровне несмотря на плановые ремонтные работы."
    )

    with Session(pg) as session, session.begin():
        busy_src = Source(
            slug="busy_wire",
            name="Busy Wire",
            url="https://t.me/s/busy_wire",
            source_type="telegram",
            license_class=LicenseClass.PUBLIC,
            config={"jsonl_format": "telegram", "language": "ru", "timezone": "MSK"},
        )
        session.add(busy_src)
        session.flush()

        noise_rows = []
        for i in range(300):
            # Historical import: published months ago, first_seen_at right before ref_time.
            noise_rows.append(
                Document(
                    source_id=busy_src.id,
                    title=f"Историческая сводка #{i}",
                    clean_text=f"Архивная новость номер {i} за январь.",
                    published_at=old_pub + timedelta(minutes=i),
                    published_at_confidence=PublishedAtConfidence.HIGH,
                    first_seen_at=ref_time - timedelta(minutes=30) + timedelta(seconds=i),
                    ingested_at=ref_time - timedelta(minutes=30),
                    available_at=ref_time - timedelta(minutes=30),
                    story_cluster_id=f"sc1:hist{i:012d}",
                )
            )
            # Old-origin forward: published_at & first_seen_at near ref_time, forward_origin_at months ago.
            noise_rows.append(
                Document(
                    source_id=busy_src.id,
                    title=f"Старый репост #{i}",
                    clean_text=f"Пересланное архивное сообщение номер {i}.",
                    published_at=ref_time - timedelta(minutes=25) + timedelta(seconds=i),
                    published_at_confidence=PublishedAtConfidence.HIGH,
                    forward_origin_at=old_pub + timedelta(minutes=i),
                    first_seen_at=ref_time - timedelta(minutes=25) + timedelta(seconds=i),
                    ingested_at=ref_time - timedelta(minutes=25),
                    available_at=ref_time - timedelta(minutes=25),
                    story_cluster_id=f"sc1:oldf{i:012d}",
                )
            )
            # Busy publisher in-window noise near ref_time - 47h (oldest in window).
            early_win = ref_time - timedelta(hours=47) + timedelta(minutes=i * 2)
            noise_rows.append(
                Document(
                    source_id=busy_src.id,
                    title=f"Лента новостей выпуск #{i}",
                    clean_text=f"Регулярное сообщение информагентства номер {i} о торгах.",
                    published_at=early_win,
                    published_at_confidence=PublishedAtConfidence.HIGH,
                    first_seen_at=early_win,
                    ingested_at=early_win,
                    available_at=early_win,
                    story_cluster_id=f"sc1:busy{i:012d}",
                )
            )
        session.add_all(noise_rows)
        session.flush()

        # Exact-text seed at ref_time - 40h (even when >250 newer posts exist closer to ref_time).
        exact_seed_time = ref_time - timedelta(hours=40)
        exact_seed_cluster = "sc1:exactseed0000001"
        session.add(
            Document(
                source_id=busy_src.id,
                title="Экспорт нефти из портов Балтики сохранился на стабильном уровне",
                clean_text=exact_story_text,
                text_sha256=sha256_text(exact_story_text),
                published_at=exact_seed_time,
                published_at_confidence=PublishedAtConfidence.HIGH,
                first_seen_at=exact_seed_time,
                ingested_at=exact_seed_time,
                available_at=exact_seed_time,
                story_cluster_id=exact_seed_cluster,
            )
        )

        # Live seed 15 minutes before ref_time.
        live_seed_time = ref_time - timedelta(minutes=15)
        live_seed_cluster = "sc1:liveseed00000001"
        session.add(
            Document(
                source_id=busy_src.id,
                title="[ТАСС] Совет директоров Сбербанка рекомендовал рекордные дивиденды за 2025 год",
                clean_text=live_story_text,
                text_sha256=sha256_text(live_story_text),
                published_at=live_seed_time,
                published_at_confidence=PublishedAtConfidence.HIGH,
                first_seen_at=live_seed_time,
                ingested_at=live_seed_time,
                available_at=live_seed_time,
                story_cluster_id=live_seed_cluster,
            )
        )

        # Forwarded seed whose forward_origin_at is 10m before ref_time, but published_at and
        # first_seen_at are 5 days after ref_time (after all 900 noise rows).
        fwd_story_text = (
            "Газпром нефть запустила новую установку гидроочистки топлива на Омском НПЗ "
            "мощностью более двух миллионов тонн в год."
        )
        fwd_origin_time = ref_time - timedelta(minutes=10)
        fwd_later_time = ref_time + timedelta(days=5)
        fwd_seed_cluster = "sc1:fwdseed000000001"
        session.add(
            Document(
                source_id=busy_src.id,
                title="[Интерфакс] Газпром нефть запустила новую установку гидроочистки на Омском НПЗ",
                clean_text=fwd_story_text,
                text_sha256=sha256_text(fwd_story_text),
                published_at=fwd_later_time,
                published_at_confidence=PublishedAtConfidence.HIGH,
                forward_origin_at=fwd_origin_time,
                first_seen_at=fwd_later_time,
                ingested_at=fwd_later_time,
                available_at=fwd_later_time,
                story_cluster_id=fwd_seed_cluster,
            )
        )

    with Session(pg) as session:
        # Near-duplicate live repost at ref_time must find the live seed from 15m ago.
        matched_live = assign_story_cluster(
            session,
            title="МОЛНИЯ: Совет директоров Сбербанка рекомендовал рекордные дивиденды за 2025 год",
            clean_text=f"{live_story_text}\nПодписывайтесь на наш канал.",
            published_at=ref_time,
            first_seen_at=ref_time,
            ingested_at=ref_time,
        )
        assert matched_live == live_seed_cluster

        # Sighting at ref_time must also match the forwarded seed via forward_origin_at proximity.
        matched_fwd = assign_story_cluster(
            session,
            title="СРОЧНО: Газпром нефть запустила новую установку гидроочистки на Омском НПЗ",
            clean_text=f"{fwd_story_text}\nИсточник: Интерфакс",
            published_at=ref_time,
            first_seen_at=ref_time,
            ingested_at=ref_time,
        )
        assert matched_fwd == fwd_seed_cluster

        # Exact text match at ref_time must find the seed from 40h ago despite >300 closer rows.
        matched_exact = assign_story_cluster(
            session,
            title="Экспорт нефти из портов Балтики сохранился на стабильном уровне",
            clean_text=exact_story_text,
            published_at=ref_time,
            first_seen_at=ref_time,
            ingested_at=ref_time,
        )
        assert matched_exact == exact_seed_cluster


# ---------------------------------------------------------------------------
# 4. Time & revision contract + shared chunking across all collectors/importers
# ---------------------------------------------------------------------------


class _FakeWebClient:
    def __init__(self, responses: dict[str, HttpResponse]) -> None:
        self._responses = responses

    def get(
        self, url: str, validators: Validators | None = None, *, discover: bool = False
    ) -> HttpResponse:
        return self._responses[url]

    def close(self) -> None:
        pass


@pytest.mark.db
def test_document_time_revisions_and_shared_chunking_across_all_write_paths(
    pg: Engine, settings: Settings, tmp_path: Path
) -> None:
    # --- A. WebCollector: insert + content revision + chunking + retrieval ---
    t_web_1 = datetime(2026, 5, 19, 9, 0, tzinfo=UTC)
    t_web_2 = datetime(2026, 5, 20, 14, 0, tzinfo=UTC)
    cat_url = "https://research.example.com/cat/"
    art_url = "https://research.example.com/articles/rate-outlook"

    with Session(pg) as session, session.begin():
        web_source = Source(
            slug="rbc",
            name="RBC Research",
            url=cat_url,
            source_type="web",
            license_class=LicenseClass.PUBLIC,
            config={"extract": {"capture_articles": True}, "language": "en"},
        )
        session.add(web_source)
        session.flush()
        web_ref = SourceRef.from_row(web_source)

    cat_resp = HttpResponse(
        requested_url=cat_url,
        final_url=cat_url,
        status_code=200,
        headers={"content-type": "text/html", "etag": '"cat-1"'},
        content=f'<html><body><a href="{art_url}">Rate outlook</a></body></html>'.encode(),
    )
    art_v1 = HttpResponse(
        requested_url=art_url,
        final_url=art_url,
        status_code=200,
        headers={"content-type": "text/html", "etag": '"art-v1"'},
        content=(
            b"<html><head>"
            b'<meta property="article:published_time" content="2026-05-19T10:30:00">'
            b"<title>Rate Outlook Report</title></head>"
            b"<body><article><p>Alphauniquev1token central bank easing trajectory.</p></article></body></html>"
        ),
    )
    blobs = BlobStore(settings)
    res_v1 = WebCollector(
        pg,
        web_ref,
        blobs,
        client=_FakeWebClient({cat_url: cat_resp, art_url: art_v1}),
        now=lambda: t_web_1,
    ).run()
    assert res_v1.status == "ok" and res_v1.stats.documents_new == 1

    with Session(pg) as session:
        web_doc = session.scalar(select(Document).where(Document.source_id == web_ref.id))
        assert web_doc is not None
        # "rbc" is a Russian feed slug -> naive 10:30 is parsed as Europe/Moscow (07:30 UTC).
        assert web_doc.published_at == datetime(2026, 5, 19, 7, 30, tzinfo=UTC)
        assert web_doc.published_at_tz == "Europe/Moscow"
        assert web_doc.first_seen_at == t_web_1
        assert web_doc.ingested_at == t_web_1
        assert web_doc.available_at == t_web_1
        assert web_doc.content_version == 1
        assert web_doc.edited_at is None
        assert web_doc.story_cluster_id is not None
        v1_blob_sha = web_doc.blob_sha
        v1_text_sha = web_doc.text_sha256
        web_chunks_v1 = list(
            session.scalars(
                select(Chunk).where(Chunk.document_id == web_doc.id).order_by(Chunk.ord)
            )
        )
        assert len(web_chunks_v1) == 1
        assert "Alphauniquev1token" in web_chunks_v1[0].text

    hits_v1 = retrieval_search(pg, "Alphauniquev1token")
    assert [h.document_id for h in hits_v1] == [web_doc.id]

    # Revise the article at the same URL: content_version increments, edited_at and revisions recorded,
    # and chunks are updated in place.
    cat_resp_2 = HttpResponse(
        requested_url=cat_url,
        final_url=cat_url,
        status_code=200,
        headers={"content-type": "text/html", "etag": '"cat-2"'},
        content=cat_resp.content,
    )
    art_v2 = HttpResponse(
        requested_url=art_url,
        final_url=art_url,
        status_code=200,
        headers={"content-type": "text/html", "etag": '"art-v2"'},
        content=(
            b"<html><head>"
            b'<meta property="article:published_time" content="2026-05-19T10:30:00">'
            b'<meta property="article:modified_time" content="2026-05-20T16:00:00">'
            b"<title>Rate Outlook Report (Revised)</title></head>"
            b"<body><article><p>Betauniquev2token updated central bank forecast.</p></article></body></html>"
        ),
    )
    res_v2 = WebCollector(
        pg,
        web_ref,
        blobs,
        client=_FakeWebClient({cat_url: cat_resp_2, art_url: art_v2}),
        now=lambda: t_web_2,
    ).run()
    assert res_v2.status == "ok" and res_v2.stats.documents_updated == 1

    with Session(pg) as session:
        web_doc_v2 = session.get(Document, web_doc.id)
        assert web_doc_v2 is not None
        assert web_doc_v2.content_version == 2
        # 16:00 MSK -> 13:00 UTC
        assert web_doc_v2.edited_at == datetime(2026, 5, 20, 13, 0, tzinfo=UTC)
        assert web_doc_v2.first_seen_at == t_web_1
        assert web_doc_v2.available_at == t_web_2
        assert len(web_doc_v2.meta["revisions"]) == 1
        rev = web_doc_v2.meta["revisions"][0]
        assert rev["version"] == 1
        assert rev["blob_sha"] == v1_blob_sha
        assert rev["text_sha256"] == v1_text_sha

    assert retrieval_search(pg, "Alphauniquev1token") == []
    assert [h.document_id for h in retrieval_search(pg, "Betauniquev2token")] == [web_doc.id]

    # --- B. Custom JSONL importer (Telegram with forward_origin_at, edit_date, revision, chunks) ---
    with Session(pg) as session, session.begin():
        session.add(
            Source(
                slug="tg_custom_test",
                name="TG Custom",
                url="https://t.me/s/custom_test",
                source_type="telegram",
                license_class=LicenseClass.PUBLIC,
                config={"jsonl_format": "telegram", "language": "en", "timezone": "Europe/Moscow"},
            )
        )

    tg_path = tmp_path / "tg.jsonl"
    tg_t1 = datetime(2026, 5, 21, 10, 0, tzinfo=UTC)
    tg_t2 = datetime(2026, 5, 21, 12, 0, tzinfo=UTC)
    tg_path.write_text(
        json.dumps(
            {
                "id": 77,
                "date": "2026-05-19T12:00:00",  # 09:00 UTC
                "forward_date": "2026-05-19T11:15:00",  # 08:15 UTC
                "first_seen_at": "2026-05-19T12:05:00",  # 09:05 UTC
                "text": "Gammauniquetg1token original forwarded dispatch.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    import_jsonl(pg, settings, tg_path, "tg_custom_test", now=tg_t1)

    with Session(pg) as session:
        tg_doc = session.scalar(
            select(Document).join(Source).where(Source.slug == "tg_custom_test")
        )
        assert tg_doc is not None
        assert tg_doc.published_at == datetime(2026, 5, 19, 9, 0, tzinfo=UTC)
        assert tg_doc.published_at_tz == "Europe/Moscow"
        assert tg_doc.forward_origin_at == datetime(2026, 5, 19, 8, 15, tzinfo=UTC)
        assert tg_doc.first_seen_at == datetime(2026, 5, 19, 9, 5, tzinfo=UTC)
        assert tg_doc.ingested_at == tg_t1
        assert tg_doc.available_at == tg_t1
        assert tg_doc.content_version == 1

    # Point-in-time retrieval guard: imported on 2026-05-21, so not prospectively available on 2026-05-19!
    assert (
        retrieval_search(
            pg,
            "Gammauniquetg1token",
            filters={"as_of": datetime(2026, 5, 19, 23, 0, tzinfo=UTC)},
        )
        == []
    )
    assert [
        h.document_id
        for h in retrieval_search(
            pg,
            "Gammauniquetg1token",
            filters={"as_of": datetime(2026, 5, 21, 10, 0, tzinfo=UTC)},
        )
    ] == [tg_doc.id]

    # Update the Telegram post with an edit_date.
    tg_path.write_text(
        json.dumps(
            {
                "id": 77,
                "date": "2026-05-19T12:00:00",
                "edit_date": "2026-05-21T14:30:00",  # 11:30 UTC
                "forward_date": "2026-05-19T11:15:00",
                "first_seen_at": "2026-05-19T12:05:00",
                "text": "Deltauniquetg2token edited forwarded dispatch.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    import_jsonl(pg, settings, tg_path, "tg_custom_test", now=tg_t2)

    with Session(pg) as session:
        tg_doc_v2 = session.get(Document, tg_doc.id)
        assert tg_doc_v2 is not None
        assert tg_doc_v2.content_version == 2
        assert tg_doc_v2.edited_at == datetime(2026, 5, 21, 11, 30, tzinfo=UTC)
        assert tg_doc_v2.ingested_at == tg_t2
        assert tg_doc_v2.available_at == tg_t2
        assert len(tg_doc_v2.meta["revisions"]) == 1
        assert tg_doc_v2.meta["revisions"][0]["version"] == 1

    assert retrieval_search(pg, "Gammauniquetg1token") == []
    assert [h.document_id for h in retrieval_search(pg, "Deltauniquetg2token")] == [tg_doc.id]

    # --- C. Email collector: insert + chunking + retrieval ---
    mail = FakeMailState()
    inbox = mail.folder("INBOX")
    inbox.uidvalidity = 111
    mid = unique_id("db.com")
    inbox.add(eml("db_research_html_pdf.eml", message_id=mid))
    with FakeImapServer(mail) as srv:
        imap_cfg = ImapSettings(
            host="127.0.0.1",
            port=srv.port,
            user=mail.user,
            password=mail.password,
            folders=("INBOX",),
        )
        email_res = collect_email(
            pg,
            imap_cfg,
            parse_allowlist(SENDERS),
            settings=settings,
            imap_factory=plain_factory,
            now=lambda: datetime(2026, 10, 28, 12, 0, tzinfo=UTC),
        )
    assert email_res.errors == []
    email_hits = retrieval_search(pg, "steepens")
    assert len(email_hits) >= 1

    # --- D. Anchor backfill: date-only provenance + chunking + retrieval ---
    anchor_url = "https://anchor.example.com/2025-outlook.pdf"
    anchor_pdf = make_pdf("Epsilonuniqueanchortoken annual macro outlook.", title="Anchor Outlook")
    anchor = Anchor(
        id="test-anchor-2025-year-ahead",
        publisher="Test Central Bank",
        authors=("Monetary Policy Dept",),
        published_at=date(2025, 1, 15),
        doc_type="pdf",
        horizon="year-ahead",
        url=anchor_url,
        tier=1,
        my_pick=True,
        source="test-anchor",
        license_class=LicenseClass.PUBLIC,
        regions=("US",),
    )
    anchor_resp = HttpResponse(
        requested_url=anchor_url,
        final_url=anchor_url,
        status_code=200,
        headers={"content-type": "application/pdf", "etag": '"anc-1"'},
        content=anchor_pdf,
    )
    anchor_results = import_anchors(
        pg,
        settings=settings,
        anchors=(anchor,),
        client=_FakeWebClient({anchor_url: anchor_resp}),
    )
    assert len(anchor_results) == 1 and anchor_results[0].status == "ok"

    with Session(pg) as session:
        anchor_doc = session.scalar(
            select(Document).join(Source).where(Source.slug == "test-anchor")
        )
        assert anchor_doc is not None
        assert anchor_doc.published_at_tz == "date_only"
        assert effective_availability(anchor_doc).anchors_next_session_open is True

    anchor_hits = retrieval_search(pg, "Epsilonuniqueanchortoken")
    assert [h.document_id for h in anchor_hits] == [anchor_doc.id]

    # --- E. Legacy importer: primary doc without research_doc_chunks + recovered text guard ---
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    doc_no_chunks = lf.Doc(
        "cbr_analytics",
        "nochunks",
        title="Legacy report without pre-split chunks",
        paragraphs=["Zetauniquelegacytoken paragraph one.", "Paragraph two of legacy report."],
        write_parsed=False,
        write_sections=False,
        first_collected_at=datetime(2026, 5, 20, 8, 0),
    )
    fx = lf.build(legacy_dir, [doc_no_chunks])
    # Remove any pre-populated research_doc_chunks rows in the DuckDB clone.
    import duckdb

    with duckdb.connect(str(fx.duckdb)) as con:
        con.execute("DELETE FROM research_doc_chunks")

    # First import at t_leg_1 when parsed files are missing (clean_text is None).
    t_leg_1 = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    import_legacy(pg, fx.duckdb, fx.archive_root, config_dir=fx.config_dir, now=t_leg_1)

    # Later at t_leg_2, parsed text is recovered on disk and re-imported.
    t_leg_2 = datetime(2026, 11, 11, 15, 0, tzinfo=UTC)
    lf.write_parsed(fx, doc_no_chunks)
    stats_leg = import_legacy(pg, fx.duckdb, fx.archive_root, config_dir=fx.config_dir, now=t_leg_2)
    assert stats_leg.documents_imported == 1 and stats_leg.chunks >= 1

    with Session(pg) as session:
        leg_doc = session.scalar(
            select(Document).join(Source).where(Source.slug == "cbr_analytics")
        )
        assert leg_doc is not None
        assert leg_doc.first_seen_at == datetime(2026, 5, 20, 8, 0, tzinfo=UTC)
        assert leg_doc.ingested_at == t_leg_2
        # Recovered text at t_leg_2 must not be available in the past!
        assert leg_doc.available_at == t_leg_2
        assert effective_availability(leg_doc).is_prospective_as_of(t_leg_1) is False
        assert effective_availability(leg_doc).is_prospective_as_of(t_leg_2) is True

    assert (
        retrieval_search(
            pg,
            "Zetauniquelegacytoken",
            filters={"as_of": datetime(2026, 6, 2, 0, 0, tzinfo=UTC)},
        )
        == []
    )
    assert [
        h.document_id
        for h in retrieval_search(
            pg,
            "Zetauniquelegacytoken",
            filters={"as_of": t_leg_2},
        )
    ] == [leg_doc.id]


# ---------------------------------------------------------------------------
# 5. Backfill chunks function & CLI (`mi backfill chunks`)
# ---------------------------------------------------------------------------


@pytest.mark.db
def test_backfill_chunks_function_and_cli_populate_unchunked_documents(
    pg: Engine,
    scratch_dsn: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with Session(pg) as session, session.begin():
        s1 = Source(slug="unchunked-a", name="Unchunked A", source_type="web")
        s2 = Source(slug="unchunked-b", name="Unchunked B", source_type="web")
        session.add_all([s1, s2])
        session.flush()
        d1 = Document(
            source_id=s1.id,
            title="Unchunked doc 1",
            clean_text="First paragraph with Etauniquebackfilltoken1.\n\nSecond paragraph.",
        )
        d2 = Document(
            source_id=s2.id,
            title="Unchunked doc 2",
            clean_text="Another document with Thetauniquebackfilltoken2.",
        )
        session.add_all([d1, d2])
        session.flush()
        d1_id, d2_id = d1.id, d2.id
        # Ensure zero chunks exist initially.
        session.execute(delete(Chunk).where(Chunk.document_id.in_([d1_id, d2_id])))

    assert retrieval_search(pg, "Etauniquebackfilltoken1") == []
    assert retrieval_search(pg, "Thetauniquebackfilltoken2") == []

    # Run `mi backfill chunks --source unchunked-a` via CLI.
    monkeypatch.setenv("MI_PG_DSN", scratch_dsn)
    # Retrieval already loaded the premium policy into the process-wide settings cache.
    get_settings.cache_clear()
    runner = CliRunner()
    cli_res = runner.invoke(app, ["backfill", "chunks", "--source", "unchunked-a"])
    assert cli_res.exit_code == 0, cli_res.output
    payload_a = json.loads(cli_res.stdout.strip())
    assert payload_a == {
        "source": "unchunked-a",
        "documents_scanned": 1,
        "documents_chunked": 1,
        "chunks_created": 2,
    }

    assert [h.document_id for h in retrieval_search(pg, "Etauniquebackfilltoken1")] == [d1_id]
    assert retrieval_search(pg, "Thetauniquebackfilltoken2") == []

    # Run `mi backfill chunks` across all remaining sources.
    cli_all = runner.invoke(app, ["backfill", "chunks"])
    assert cli_all.exit_code == 0, cli_all.output
    payload_all = json.loads(cli_all.stdout.strip())
    assert payload_all == {
        "source": None,
        "documents_scanned": 1,
        "documents_chunked": 1,
        "chunks_created": 1,
    }
    assert [h.document_id for h in retrieval_search(pg, "Thetauniquebackfilltoken2")] == [d2_id]

    # Verify exact offsets on all backfilled chunks and audit event creation.
    with Session(pg) as session:
        for doc_id in (d1_id, d2_id):
            doc = session.get(Document, doc_id)
            assert doc is not None and doc.clean_text is not None
            chunks = list(
                session.scalars(
                    select(Chunk).where(Chunk.document_id == doc_id).order_by(Chunk.ord)
                )
            )
            assert chunks
            for c in chunks:
                assert doc.clean_text[c.char_start : c.char_end] == c.text
        events = list(session.scalars(select(Event).where(Event.kind == "backfill.chunks")))
        assert len(events) == 2

    # Re-running when all documents already have chunks is an idempotent no-op.
    again = backfill_chunks(pg)
    assert again["documents_scanned"] == 0 and again["documents_chunked"] == 0
