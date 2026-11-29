"""Telegram preview pagination through the default daily collector."""

from datetime import UTC, datetime

import httpx
import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.http import PoliteClient
from mi.collectors.scheduler import schedule_day, work
from mi.collectors.telegram import collect_telegram_source
from mi.core.settings import Settings
from mi.db.models import Document, Job, SourceCoverage

from .conftest import add_source

pytestmark = pytest.mark.db

NOW = datetime(2026, 11, 14, 12, tzinfo=UTC)
PREVIEW_URL = "https://t.me/s/macro_chan"


def preview(ids: list[int], before: int | None = None, *, media_only: bool = False) -> str:
    posts = "".join(
        f'<div data-post="macro_chan/{post_id}">'
        + ("" if media_only else f'<div class="tgme_widget_message_text">Post {post_id}</div>')
        + f'<time datetime="{NOW.isoformat()}"></time></div>'
        for post_id in ids
    )
    more = (
        f'<a class="tme_messages_more" href="/s/macro_chan?before={before}">Previous messages</a>'
        if before is not None
        else ""
    )
    return f'<html><div class="tgme_channel_info">Macro</div>{posts}{more}</html>'


def test_worker_collects_all_telegram_pages_before_completing_daily_job(
    engine: Engine, settings: Settings
) -> None:
    ref = add_source(
        engine,
        "tg_pagination",
        None,
        source_type="telegram",
        config={"access_mode": "public_http", "channel": "macro_chan"},
    )
    pages = {PREVIEW_URL: preview([21, 22], 21), f"{PREVIEW_URL}?before=21": preview([19, 20])}
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, text=pages[str(request.url)])

    schedule_day(engine, NOW.date(), enabled_kinds=["telegram"])
    result = work(
        engine,
        settings=settings,
        enabled_kinds=["telegram"],
        client_factory=lambda _: PoliteClient(
            delay_seconds=0, transport=httpx.MockTransport(handler)
        ),
    )
    [collected] = result.results
    assert collected.status == "ok", collected.error
    with Session(engine) as session:
        docs = list(session.scalars(select(Document).where(Document.source_id == ref.id)))
        assert {doc.meta["external_id"] for doc in docs} == {"19", "20", "21", "22"}
        coverage = session.get(SourceCoverage, ref.id)
        assert coverage.last_status == "ok"
        assert coverage.last_pages_fetched == 2
        assert coverage.last_documents_new == 4
        assert [
            job.state.value
            for job in session.scalars(select(Job).where(Job.kind == "collect.telegram"))
        ] == ["done"]
    assert requested == list(pages)
    assert collected.stats.documents_seen == 4

    # The daily job is idempotent, so the first visit must finish all pages.
    again = schedule_day(engine, NOW.date(), enabled_kinds=["telegram"])
    assert again.already_queued == [ref.slug]
    assert work(engine, settings=settings, enabled_kinds=["telegram"]).results == []
    assert requested == list(pages)


def test_telegram_pagination_crosses_media_only_pages_and_deduplicates_overlaps(
    engine: Engine, settings: Settings
) -> None:
    ref = add_source(engine, "tg_overlap", PREVIEW_URL, source_type="telegram")
    pages = {
        PREVIEW_URL: preview([21, 22], 21),
        f"{PREVIEW_URL}?before=21": preview([20], 20, media_only=True),
        f"{PREVIEW_URL}?before=20": preview([18, 19], 18),
        f"{PREVIEW_URL}?before=18": preview([17, 18]),
    }
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, text=pages[str(request.url)])

    with PoliteClient(delay_seconds=0, transport=httpx.MockTransport(handler)) as client:
        result = collect_telegram_source(
            engine, ref, BlobStore(settings), client=client, now=lambda: NOW
        )
    assert result.status == "ok", result.error
    assert requested == list(pages)
    assert result.stats.pages_fetched == 4
    assert result.stats.documents_seen == result.stats.documents_new == 5
    assert result.stats.documents_unchanged == result.stats.documents_updated == 0
    with Session(engine) as session:
        docs = list(session.scalars(select(Document).where(Document.source_id == ref.id)))
        assert {doc.meta["external_id"] for doc in docs} == {"17", "18", "19", "21", "22"}


@pytest.mark.parametrize("failure", ["http", "repeated_cursor"])
def test_telegram_incomplete_pagination_is_not_reported_healthy(
    engine: Engine, settings: Settings, failure: str
) -> None:
    ref = add_source(engine, "tg_incomplete", PREVIEW_URL, source_type="telegram")
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        assert len(requested) <= 2, "pagination failed to detect a repeated cursor"
        if not request.url.query:
            return httpx.Response(200, text=preview([21, 22], 21))
        if failure == "http":
            return httpx.Response(403)
        return httpx.Response(200, text=preview([19, 20], 21))

    with PoliteClient(delay_seconds=0, transport=httpx.MockTransport(handler)) as client:
        result = collect_telegram_source(
            engine, ref, BlobStore(settings), client=client, now=lambda: NOW
        )
    assert result.status == "error"
    assert result.error
    assert len(requested) == 2
    with Session(engine) as session:
        coverage = session.get(SourceCoverage, ref.id)
        assert coverage.last_status == "error"
        assert coverage.last_success_at is None


@pytest.mark.parametrize("interrupt", [False, True], ids=["two-days", "partial-retry"])
def test_daily_telegram_frontier_crosses_new_media_gaps_without_rewriting_history(
    engine: Engine, settings: Settings, monkeypatch: pytest.MonkeyPatch, interrupt: bool
) -> None:
    from datetime import timedelta

    ref = add_source(engine, "tg_daily", PREVIEW_URL, source_type="telegram")
    pages = {
        PREVIEW_URL: preview(list(range(31, 41)), 31),
        f"{PREVIEW_URL}?before=31": preview(list(range(21, 31)), 21),
        f"{PREVIEW_URL}?before=21": preview(list(range(11, 21)), 11),
        f"{PREVIEW_URL}?before=11": preview(list(range(1, 11))),
    }
    requested: list[str] = []
    writes: list[bytes] = []
    original_put = BlobStore.put

    def tracked_put(self, session, content, mime):
        writes.append(content)
        return original_put(self, session, content, mime)

    monkeypatch.setattr(BlobStore, "put", tracked_put)
    fail_url: str | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested.append(url)
        if url == fail_url:
            return httpx.Response(503)
        assert url in pages, f"requested history outside the completed frontier/lookback: {url}"
        return httpx.Response(200, text=pages[url])

    def collect(day: datetime):
        with PoliteClient(delay_seconds=0, transport=httpx.MockTransport(handler)) as client:
            return collect_telegram_source(
                engine, ref, BlobStore(settings), client=client, now=lambda: day
            )

    first = collect(NOW)
    assert first.status == "ok", first.error
    assert first.stats.documents_new == len(writes) == 40
    assert requested == list(pages)
    requested.clear()
    writes.clear()

    # Several new pages, including a full media-only gap ABOVE the old high ID (40).
    # Keep old-page fixtures too: a full-history implementation must visibly fail this test.
    pages.update(
        {
            PREVIEW_URL: preview(list(range(81, 86)), 81),
            f"{PREVIEW_URL}?before=81": preview(list(range(71, 81)), 71, media_only=True),
            f"{PREVIEW_URL}?before=71": preview(list(range(61, 71)), 61),
            f"{PREVIEW_URL}?before=61": preview(list(range(51, 61)), 51),
            f"{PREVIEW_URL}?before=51": preview(list(range(41, 51)), 41),
            f"{PREVIEW_URL}?before=41": preview(list(range(31, 41)), 31),
        }
    )
    expected_urls = [PREVIEW_URL, *[f"{PREVIEW_URL}?before={i}" for i in (81, 71, 61, 51, 41, 31)]]
    if interrupt:
        fail_url = f"{PREVIEW_URL}?before=71"
        failed = collect(NOW + timedelta(days=1))
        assert failed.status == "error"
        assert failed.stats.documents_new == 5
        # The first page is durable even though later pagination failed.
        with Session(engine) as session:
            ids = set(session.scalars(select(Document.meta["external_id"].astext)))
            assert set(map(str, range(81, 86))) <= ids
            coverage = session.get(SourceCoverage, ref.id)
            assert coverage.last_status == "error"
            assert coverage.last_success_at == NOW
        assert len(writes) == 5
        requested.clear()
        fail_url = None

    second = collect(NOW + timedelta(days=1))
    assert second.status == "ok", second.error
    assert requested == expected_urls
    assert second.stats.documents_new == (30 if interrupt else 35)
    # Exactly the new text posts were written, including those saved before an interruption.
    assert len(writes) == 35
    with Session(engine) as session:
        docs = list(session.scalars(select(Document).where(Document.source_id == ref.id)))
        assert {int(doc.meta["external_id"]) for doc in docs} == set(range(1, 71)) | set(
            range(81, 86)
        )
        assert all(not doc.meta.get("revisions") for doc in docs)
        coverage = session.get(SourceCoverage, ref.id)
        assert coverage.last_status == "ok" and coverage.last_pages_fetched == 7
        assert coverage.total_documents_new == 75

    # Day 3: the successful frontier is now 85; only its 20-ID edit window is revisited.
    requested.clear()
    writes.clear()
    pages[f"{PREVIEW_URL}?before=71"] = preview(list(range(61, 71)), 61).replace(
        "Post 68", "Edited 68"
    )
    third = collect(NOW + timedelta(days=2))
    assert third.status == "ok", third.error
    assert requested == expected_urls[:3]
    assert third.stats.documents_new == 0 and third.stats.documents_updated == 1
    assert len(writes) == 1
    writes.clear()
    assert collect(NOW + timedelta(days=3)).status == "ok"
    assert writes == []


def test_telegram_initial_partial_run_does_not_establish_a_completed_frontier(
    engine: Engine, settings: Settings
) -> None:
    ref = add_source(engine, "tg_bootstrap", PREVIEW_URL, source_type="telegram")
    fail = True
    requested = []
    pages = {
        PREVIEW_URL: preview(list(range(51, 61)), 51),
        f"{PREVIEW_URL}?before=51": preview(list(range(21, 51)), 21),
        f"{PREVIEW_URL}?before=21": preview(list(range(1, 21))),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested.append(url)
        if fail and request.url.query:
            return httpx.Response(503)
        return httpx.Response(200, text=pages[url])

    with PoliteClient(delay_seconds=0, transport=httpx.MockTransport(handler)) as client:
        failed = collect_telegram_source(engine, ref, BlobStore(settings), client=client)
        assert failed.status == "error" and failed.stats.documents_new == 10
        fail = False
        requested.clear()
        retried = collect_telegram_source(engine, ref, BlobStore(settings), client=client)
    assert retried.status == "ok", retried.error
    assert retried.stats.documents_new == 50 and retried.stats.documents_unchanged == 10
    assert requested == list(pages)


def test_preview_and_mtproto_share_document_revision_chunk_and_time_contracts(
    engine: Engine, settings: Settings
) -> None:
    from dataclasses import replace
    from datetime import timedelta

    from mi.collectors.telegram import TelegramCollector
    from mi.db.models import Chunk, TelegramChannelState

    from .test_telegram_collector import (
        FakeChannelTelethonClient,
        _seed_secondary_session,
        make_fake_message,
    )

    ref = add_source(
        engine,
        "tg_shared_storage",
        PREVIEW_URL,
        source_type="telegram",
        config={"access_mode": "public_http", "channel": "macro_chan"},
    )
    body = preview([41])
    with PoliteClient(
        delay_seconds=0,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, text=body)),
    ) as client:
        first = collect_telegram_source(
            engine, ref, BlobStore(settings), client=client, now=lambda: NOW
        )
        assert first.status == "ok", first.error
        with Session(engine) as session:
            [doc] = list(session.scalars(select(Document).where(Document.source_id == ref.id)))
            doc_id, original_sha, original_blob = doc.id, doc.text_sha256, doc.blob_sha
            assert doc.content_version == 1
            assert doc.story_cluster_id is not None
            assert doc.first_seen_at == doc.ingested_at == doc.available_at == NOW
            assert doc.published_at == NOW and doc.published_at_tz is not None
            assert session.scalars(select(Chunk.text).where(Chunk.document_id == doc.id)).all() == [
                "Post 41"
            ]
            assert session.get(TelegramChannelState, ref.id) is None

        body = body.replace("Post 41", "Edited 41")
        edited_at = NOW + timedelta(days=1)
        second = collect_telegram_source(
            engine, ref, BlobStore(settings), client=client, now=lambda: edited_at
        )
        assert second.status == "ok" and second.stats.documents_updated == 1
        with Session(engine) as session:
            doc = session.get(Document, doc_id)
            assert doc.content_version == 2
            assert doc.first_seen_at == doc.published_at == NOW
            assert doc.ingested_at == doc.available_at == doc.edited_at == edited_at
            revision = doc.meta["revisions"][0]
            assert revision["version"] == 1 and revision["text_sha256"] == original_sha
            assert revision["blob_sha"] == original_blob
            assert original_blob in doc.meta["previous_blob_shas"]
            assert session.scalars(select(Chunk.text).where(Chunk.document_id == doc.id)).all() == [
                "Edited 41"
            ]
            assert session.get(TelegramChannelState, ref.id) is None

    _seed_secondary_session(settings.data_root)
    native_at = NOW + timedelta(days=2)
    fake = FakeChannelTelethonClient(
        {"macro_chan": [make_fake_message(41, "MTProto edit 41", published_at=NOW)]}
    )
    native = TelegramCollector(
        engine,
        replace(ref, config={**ref.config, "access_mode": "telegram_mtproto"}),
        BlobStore(settings),
        client_factory=lambda *_: fake,
        now=lambda: native_at,
        sleep=lambda _: None,
    ).run()
    assert native.status == "ok", native.error
    with Session(engine) as session:
        [doc] = list(session.scalars(select(Document).where(Document.source_id == ref.id)))
        assert doc.id == doc_id and doc.content_version == 3
        assert doc.first_seen_at == doc.published_at == NOW
        assert doc.available_at == native_at
        assert [rev["version"] for rev in doc.meta["revisions"]] == [1, 2]
        assert session.scalars(select(Chunk.text).where(Chunk.document_id == doc.id)).all() == [
            "MTProto edit 41"
        ]
        assert session.get(TelegramChannelState, ref.id).last_message_id == 41


@pytest.mark.parametrize("raw_time", [None, "2099-01-01T00:00:00Z"])
def test_preview_does_not_invent_publication_time(
    engine: Engine, settings: Settings, raw_time: str | None
) -> None:
    from mi.db.models import PublishedAtConfidence

    ref = add_source(engine, "tg_unknown_time", PREVIEW_URL, source_type="telegram")
    body = preview([41]).replace(
        f'<time datetime="{NOW.isoformat()}"></time>',
        f'<time datetime="{raw_time}"></time>' if raw_time else "",
    )
    with PoliteClient(
        delay_seconds=0, transport=httpx.MockTransport(lambda _: httpx.Response(200, text=body))
    ) as client:
        result = collect_telegram_source(
            engine, ref, BlobStore(settings), client=client, now=lambda: NOW
        )
    assert result.status == "ok", result.error
    with Session(engine) as session:
        [doc] = list(session.scalars(select(Document).where(Document.source_id == ref.id)))
        assert doc.published_at is None
        assert doc.published_at_confidence == PublishedAtConfidence.UNKNOWN
        assert doc.published_at_tz is None
        assert doc.first_seen_at == doc.ingested_at == doc.available_at == NOW


@pytest.mark.parametrize(
    ("raw_time", "expected_time", "expected_tz", "expected_confidence"),
    [
        ("2026-11-14T15:00:00+03:00", NOW, "+03:00", "high"),
        ("2026-11-14", datetime(2026, 11, 14, tzinfo=UTC), "date_only:Europe/Moscow", "medium"),
    ],
)
def test_preview_keeps_publisher_timezone_and_date_only_provenance(
    engine: Engine,
    settings: Settings,
    raw_time: str,
    expected_time: datetime,
    expected_tz: str,
    expected_confidence: str,
) -> None:
    ref = add_source(
        engine,
        "tg_provenance",
        PREVIEW_URL,
        source_type="telegram",
        config={"timezone": "Europe/Moscow"},
    )
    body = preview([41]).replace(NOW.isoformat(), raw_time)
    with PoliteClient(
        delay_seconds=0, transport=httpx.MockTransport(lambda _: httpx.Response(200, text=body))
    ) as client:
        result = collect_telegram_source(
            engine, ref, BlobStore(settings), client=client, now=lambda: NOW
        )
    assert result.status == "ok", result.error
    with Session(engine) as session:
        [doc] = list(session.scalars(select(Document).where(Document.source_id == ref.id)))
        assert doc.published_at == expected_time
        assert doc.published_at_tz == expected_tz
        assert doc.published_at_confidence.value == expected_confidence
        assert doc.meta["published_at_raw"] == raw_time
        assert bool(doc.meta.get("published_at_date_only")) == (expected_confidence == "medium")
