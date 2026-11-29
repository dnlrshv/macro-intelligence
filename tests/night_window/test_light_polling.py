"""Recorded feed/channel responses; no upstream or loopback HTTP requests."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.http import HttpResponse
from mi.collectors.rss import RssCollector
from mi.collectors.scheduler import work
from mi.collectors.sources import SourceRef
from mi.db.models import Document, Job, JobState
from mi.ops.window import WindowClosed, collector_work
from tests.night_window.test_lifecycle import NIGHT, ready, source

pytestmark = pytest.mark.db
FEED = b"""<rss version="2.0"><channel><title>News</title><item><guid>item-1</guid>
<title>Policy news</title><link>https://example.org/article</link><description>Short feed summary.</description>
<pubDate>Sun, 15 Nov 2026 11:55:00 GMT</pubDate></item></channel></rss>"""
ARTICLE = (
    b"<html><head><title>Policy news</title></head><body><article><p>"
    + b"A central bank announced a detailed monetary policy decision. " * 50
    + b"</p></article></body></html>"
)


class RecordedClient:
    def __init__(self):
        self.calls = []

    def get(self, url, validators=None, **kwargs):
        self.calls.append(url)
        assert url in {"https://example.org/feed", "https://example.org/article"}
        body, mime = (
            (FEED, "application/rss+xml") if url.endswith("feed") else (ARTICLE, "text/html")
        )
        return HttpResponse(url, url, 200, {"content-type": mime, "etag": '"v1"'}, body)

    def close(self):
        pass


def test_rss_daytime_captures_timestamp_queues_fulltext_then_night_fetches_without_feed(
    engine, clock, settings
):
    row = source(engine, "rss", fetch_full_text=True, request_delay_seconds=0)
    ref = SourceRef.from_row(row)
    client = RecordedClient()
    first = RssCollector(
        engine, ref, BlobStore(settings), client=client, now=lambda: clock[0]
    ).run()
    assert first.status == "ok" and first.stats.documents_new == 1
    assert client.calls == [row.url]
    with Session(engine) as session:
        doc = session.scalar(select(Document))
        doc_id, published, seen = doc.id, doc.published_at, doc.first_seen_at
        assert published == datetime(2026, 11, 15, 11, 55, tzinfo=UTC)
        assert not doc.meta["full_text_fetched"]
        job = session.scalar(select(Job))
        assert job.kind == "collect.rss-fulltext" and job.state == JobState.QUEUED
        assert job.run_after > clock[0]
    # A retry cannot poll again in the same hour, even through a different collector instance.
    with pytest.raises(WindowClosed, match="hour"):
        RssCollector(engine, ref, BlobStore(settings), client=client).run()
    assert client.calls == [row.url]
    clock[0] = NIGHT + timedelta(days=1)
    ready(engine)
    result = work(
        engine,
        settings=settings,
        enabled_kinds=["rss"],
        client_factory=lambda _: client,
        now=lambda: clock[0],
    )
    assert len(result.results) == 1
    assert client.calls == [row.url, "https://example.org/article"]
    with Session(engine) as session:
        doc = session.get(Document, doc_id)
        assert doc.meta["full_text_fetched"]
        assert doc.published_at == published and doc.first_seen_at == seen
        assert doc.content_version == 2
        assert session.scalar(select(func.count()).select_from(Document)) == 1
        assert session.scalar(select(Job.state)) == JobState.DONE
    assert not work(
        engine, settings=settings, enabled_kinds=["rss"], client_factory=lambda _: client
    ).results
    assert len(client.calls) == 2


def test_rss_fulltext_queue_is_idempotent_across_hourly_polls(engine, clock, settings):
    row = source(engine, "rss", fetch_full_text=True, request_delay_seconds=0)
    client = RecordedClient()
    for _ in range(2):
        RssCollector(
            engine,
            SourceRef.from_row(row),
            BlobStore(settings),
            client=client,
            now=lambda: clock[0],
        ).run()
        clock[0] += timedelta(hours=1)
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Job)) == 1
        assert session.scalar(select(func.count()).select_from(Document)) == 1
    assert client.calls == [row.url, row.url]


@pytest.mark.parametrize("kind", ["rss", "telegram"])
def test_light_poll_rate_is_durable_and_off_flag_blocks_before_poll(
    engine, clock, settings, monkeypatch, kind
):
    row = source(engine, kind)
    ref = SourceRef.from_row(row)
    with collector_work(engine, ref, kind):
        pass
    with pytest.raises(WindowClosed, match="hour"), collector_work(engine, ref, kind):
        pytest.fail("second daytime poll ran")
    clock[0] += timedelta(hours=1)
    with collector_work(engine, ref, kind):
        pass
    monkeypatch.setenv(f"MI_COLLECT_DAYTIME_{kind.upper()}", "off")
    clock[0] += timedelta(hours=1)
    with pytest.raises(WindowClosed), collector_work(engine, ref, kind):
        pytest.fail("daytime off ignored")


@pytest.mark.parametrize("mode", ["playwright", "curl_cffi", "browser", "premium"])
def test_authenticated_or_browser_feed_cannot_use_daytime_exception(engine, clock, settings, mode):
    row = source(engine, "rss", access_mode=mode)
    with pytest.raises(WindowClosed), collector_work(engine, SourceRef.from_row(row), "rss"):
        pytest.fail("heavy feed ran during daytime")


def test_telegram_daytime_native_poll_never_starts_history_or_advances_backfill_frontier(
    engine, clock, settings, monkeypatch
):
    from types import SimpleNamespace

    from mi.collectors.telegram.collector import TelegramCollector, parse_telegram_config

    row = source(engine, "telegram", channel="q8a_channel", access_mode="telegram_mtproto")
    collector = TelegramCollector(engine, SourceRef.from_row(row), BlobStore(settings))
    collector._cfg = parse_telegram_config(collector.source)
    calls = []

    class Runner:
        def get_messages(self, *args, **kwargs):
            calls.append(kwargs)
            return []

    def no_history(*args, **kwargs):
        pytest.fail("daytime Telegram poll started history/backfill or advanced its cursor")

    monkeypatch.setattr(collector, "_run_backfill_pass", no_history)
    monkeypatch.setattr(collector, "_run_incremental_pass", no_history)
    monkeypatch.setattr(collector, "_persist_progress", no_history)
    state = SimpleNamespace(backfill_completed_at=None, backfill_floor_id=123, last_message_id=999)
    collector._paginate_and_store(Runner(), state, clock[0])
    assert len(calls) == 1 and calls[0]["offset_id"] == 0


def test_owner_feed_override_cannot_turn_light_poll_into_browser_or_authenticated_fetch(
    engine, clock, settings, monkeypatch
):
    from types import SimpleNamespace

    row = source(engine, "rss")
    collector = RssCollector(
        engine, SourceRef.from_row(row), BlobStore(settings), client=RecordedClient()
    )
    monkeypatch.setattr(
        collector,
        "_build_runtime_config",
        lambda: SimpleNamespace(crawl=SimpleNamespace(access_mode="public_cffi", headers={})),
    )
    with pytest.raises(WindowClosed, match="browser"):
        collector.run()
    assert collector._client.calls == []


def test_premium_feed_never_uses_daytime_light_exception(engine, clock, settings):
    from mi.db.models import LicenseClass, Source

    row = source(engine, "rss")
    with Session(engine) as session, session.begin():
        session.get(Source, row.id).license_class = LicenseClass.PREMIUM
    row.license_class = LicenseClass.PREMIUM
    client = RecordedClient()
    with pytest.raises(WindowClosed, match="premium"):
        RssCollector(engine, SourceRef.from_row(row), BlobStore(settings), client=client).run()
    assert client.calls == []


def test_fulltext_failure_retains_same_pending_job_for_retry(engine, clock, settings):
    row = source(engine, "rss", fetch_full_text=True, request_delay_seconds=0)
    client = RecordedClient()
    RssCollector(
        engine, SourceRef.from_row(row), BlobStore(settings), client=client, now=lambda: clock[0]
    ).run()
    with Session(engine) as session:
        job_id = session.scalar(select(Job.id))
    ready(engine)
    clock[0] = NIGHT + timedelta(days=1)

    class FailingClient(RecordedClient):
        def get(self, url, validators=None, **kwargs):
            raise OSError("recorded temporary article failure")

    result = work(
        engine, settings=settings, enabled_kinds=["rss"], client_factory=lambda _: FailingClient()
    )
    assert result.results[0].status == "error"
    with Session(engine) as session:
        assert session.get(Job, job_id).state == JobState.QUEUED
        assert session.scalar(select(func.count()).select_from(Job)) == 1
    ready(engine)
    work(engine, settings=settings, enabled_kinds=["rss"], client_factory=lambda _: client)
    with Session(engine) as session:
        assert session.get(Job, job_id).state == JobState.DONE
        assert session.scalar(select(Document)).meta["full_text_fetched"]


def test_changed_feed_item_really_fetches_revised_article_after_daytime_preserved_body(
    engine, clock, settings, monkeypatch
):
    row = source(engine, "rss", fetch_full_text=True, request_delay_seconds=0)
    ref = SourceRef.from_row(row)
    client = RecordedClient()
    clock[0] = NIGHT
    first = RssCollector(
        engine, ref, BlobStore(settings), client=client, now=lambda: clock[0]
    ).run()
    assert first.stats.documents_new == 1
    with Session(engine) as session:
        old = session.scalar(select(Document))
        doc_id, seen = old.id, old.first_seen_at
        assert old.meta["full_text_fetched"]
    clock[0] = NIGHT.replace(hour=12)
    monkeypatch.setattr(
        "tests.night_window.test_light_polling.FEED",
        FEED.replace(b"Short feed summary.", b"A revised policy summary."),
    )
    RssCollector(engine, ref, BlobStore(settings), client=client, now=lambda: clock[0]).run()
    assert len(client.calls) == 3  # day poll fetched the feed only
    monkeypatch.setattr(
        "tests.night_window.test_light_polling.ARTICLE",
        ARTICLE.replace(b"A central bank announced", b"Revised monetary guidance confirmed"),
    )
    ready(engine)
    clock[0] = NIGHT + timedelta(days=1)
    work(engine, settings=settings, enabled_kinds=["rss"], client_factory=lambda _: client)
    with Session(engine) as session:
        doc = session.get(Document, doc_id)
        assert "Revised monetary guidance" in doc.clean_text
        assert doc.first_seen_at == seen
        assert doc.content_version == 2
        assert session.scalar(select(Job.state)) == JobState.DONE


def test_actual_telegram_daytime_poll_preserves_publication_time_and_night_fills_history(
    engine, clock, settings, monkeypatch
):
    from types import SimpleNamespace

    from mi.collectors.telegram import collector as module
    from mi.db.models import Source, TelegramChannelState
    from tests.collectors.test_telegram_collector import (
        FakeChannelTelethonClient,
        make_fake_message,
    )

    row = source(
        engine, "telegram", channel="q8a_channel", access_mode="telegram_mtproto", page_size=2
    )
    row.url = "https://t.me/q8a_channel"
    with Session(engine) as session, session.begin():
        session.get(Source, row.id).url = row.url
    messages = [
        make_fake_message(
            i, f"Recorded channel news {i}", published_at=clock[0] - timedelta(minutes=i)
        )
        for i in [1, 2, 3]
    ]
    client = FakeChannelTelethonClient({"q8a_channel": messages})
    monkeypatch.setattr(
        module,
        "load_telegram_session",
        lambda *args, **kwargs: SimpleNamespace(
            api_hash="fixture", session_string="fixture", api_id=1
        ),
    )
    ref = SourceRef.from_row(row)
    result = module.TelegramCollector(
        engine, ref, BlobStore(settings), client=client, now=lambda: clock[0], sleep=lambda _: None
    ).run()
    assert result.status == "ok" and result.stats.documents_new == 2
    assert len(client.iter_calls) == 1
    with Session(engine) as session:
        docs = list(session.scalars(select(Document)))
        captured = {d.id: (d.published_at, d.first_seen_at) for d in docs}
        assert {d.published_at for d in docs} == {messages[1].date, messages[2].date}
        state = session.get(TelegramChannelState, row.id)
        assert state.backfill_completed_at is None and state.last_message_id is None
    clock[0] = NIGHT + timedelta(days=1)
    result = module.TelegramCollector(
        engine,
        ref,
        BlobStore(settings),
        client=client,
        now=lambda: clock[0],
        sleep=lambda _: None,
        jitter=lambda: 0,
    ).run()
    assert result.status == "ok" and result.stats.documents_new == 1
    with Session(engine) as session:
        docs = list(session.scalars(select(Document)))
        assert len(docs) == 3
        for doc in docs:
            if doc.id in captured:
                assert (doc.published_at, doc.first_seen_at) == captured[doc.id]
        assert session.get(TelegramChannelState, row.id).backfill_completed_at is not None


def test_explicit_rss_backfill_cannot_use_light_exception(engine, clock, settings):
    row = source(engine, "rss")
    client = RecordedClient()
    with pytest.raises(WindowClosed, match="backfill"):
        RssCollector(
            engine, SourceRef.from_row(row), BlobStore(settings), client=client, backfill=True
        ).run()
    assert client.calls == []


def preview_page(post_id, older=False):
    return (
        f'<div class="tgme_widget_message" data-post="q8a_channel/{post_id}">'
        f'<div class="tgme_widget_message_text">Recorded preview news {post_id}</div>'
        '<a class="tgme_widget_message_date"><time datetime="2026-11-15T11:55:00+00:00"></time></a></div>'
        + ('<a class="tme_messages_more" href="?before=3">Older</a>' if older else "")
    )


def test_public_preview_light_poll_records_coverage_without_advancing_incomplete_frontier(
    engine, clock, settings
):
    from mi.collectors.telegram.preview import collect_telegram_source
    from mi.db.models import Event, SourceCoverage

    row = source(engine, "telegram", channel="q8a_channel", access_mode="public_http")
    ref = SourceRef.from_row(row)
    from dataclasses import replace

    ref = replace(ref, url="https://t.me/s/q8a_channel")

    class Client:
        def __init__(self):
            self.calls = []

        def get(self, url, *args, **kwargs):
            self.calls.append(url)
            body = preview_page(2) if "before=" in url else preview_page(3, older=True)
            return HttpResponse(url, url, 200, {"content-type": "text/html"}, body.encode())

        def close(self):
            pass

    client = Client()
    result = collect_telegram_source(
        engine, ref, BlobStore(settings), client=client, now=lambda: clock[0]
    )
    assert result.status == "ok" and result.stats.documents_new == 1
    assert len(client.calls) == 1
    with Session(engine) as session:
        assert session.get(SourceCoverage, row.id).last_status == "ok"
        assert not list(
            session.scalars(select(Event).where(Event.kind == "collector.telegram.completed"))
        )
    clock[0] = NIGHT + timedelta(days=1)
    result = collect_telegram_source(
        engine, ref, BlobStore(settings), client=client, now=lambda: clock[0]
    )
    assert result.status == "ok" and result.stats.documents_new == 1
    assert len(client.calls) == 3
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Document)) == 2
        assert list(
            session.scalars(select(Event).where(Event.kind == "collector.telegram.completed"))
        )


def test_native_http_fallback_daytime_posts_are_live_not_backfill(engine, clock, settings):
    from dataclasses import replace

    from mi.collectors.telegram.collector import TelegramCollector

    row = source(engine, "telegram", channel="q8a_channel", access_mode="public_http")
    ref = replace(SourceRef.from_row(row), url="https://t.me/s/q8a_channel")
    result = TelegramCollector(
        engine,
        ref,
        BlobStore(settings),
        fallback_http_get=lambda _: preview_page(3),
        now=lambda: clock[0],
    ).run()
    assert result.status == "ok" and result.stats.documents_new == 1
    with Session(engine) as session:
        doc = session.scalar(select(Document))
        assert not doc.backfill
        assert doc.published_at == datetime(2026, 11, 15, 11, 55, tzinfo=UTC)
