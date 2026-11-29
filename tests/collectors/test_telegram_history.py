"""Resumable full-history walk over t.me/s previews (inline pages, no network)."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.http import PoliteClient
from mi.collectors.scheduler import collector_kind_for_source, schedule_day
from mi.collectors.sources import SourceRef
from mi.collectors.telegram import history as history_module
from mi.collectors.telegram.collector import telegram_collectable
from mi.collectors.telegram.history import (
    STOP_ALREADY_COMPLETE,
    STOP_BOT_CHALLENGE,
    STOP_COMPLETED,
    STOP_ERROR,
    STOP_FEED_ERROR,
    STOP_HTTP_FAILURES,
    STOP_INTERRUPTED,
    STOP_PAGE_LIMIT,
    STOP_RATE_LIMITED,
    TELEGRAM_HISTORY_CHANNELS,
    HistoryLockedError,
    HistoryLockLost,
    HistoryPage,
    TelegramHistoryChannel,
    history_fetcher,
    run_telegram_history,
    sync_telegram_history_sources,
)
from mi.collectors.telegram.preview import collect_telegram_source
from mi.core.settings import Settings
from mi.db.models import Document, Event, Source, SourceCoverage, TelegramChannelState

from .conftest import add_source

pytestmark = pytest.mark.db

CHANNEL = "hist_chan"
BASE = f"https://t.me/s/{CHANNEL}"
RUN_START = datetime(2026, 11, 27, 1, tzinfo=UTC)


def posted_at(post_id: int) -> datetime:
    """Synthetic post time: post 1 on 2017-11-09, one hour per id."""
    return datetime(2017, 11, 9, tzinfo=UTC) + timedelta(hours=post_id)


def page(ids: list[int], before: int | None, *, media_only: frozenset[int] = frozenset()) -> str:
    posts = "".join(
        f'<div class="tgme_widget_message" data-post="{CHANNEL}/{i}">'
        + (
            '<div class="message_media_not_supported">Please open Telegram</div>'
            if i in media_only
            else f'<div class="tgme_widget_message_text">History post {i}</div>'
        )
        + '<span class="tgme_widget_message_views">1.5K</span>'
        f'<span class="tgme_widget_message_meta"><a class="tgme_widget_message_date">'
        f'<time datetime="{posted_at(i).isoformat()}"></time></a></span></div>'
        for i in ids
    )
    older = (
        f'<a class="tme_messages_more" href="/s/{CHANNEL}?before={before}" '
        f'data-before="{before}"></a>'
        if before is not None
        else ""
    )
    # Every page below the newest also links to newer posts; that is never a cursor.
    newer = f'<a class="tme_messages_more" href="/s/{CHANNEL}?after={max(ids)}"></a>'
    return f'<html><div class="tgme_channel_info">Hist</div>{older}{posts}{newer}</html>'


def below_first_post() -> str:
    """What t.me/s serves below a channel's first post: the header, no posts, no pagination."""
    return '<html><div class="tgme_channel_info">Hist</div></html>'


def history_pages(media_only: frozenset[int] = frozenset()) -> dict[str, str]:
    """Posts 1..40, ten per page, newest first, then the end-of-history confirmation."""
    return {
        BASE: page(list(range(31, 41)), 31, media_only=media_only),
        f"{BASE}?before=31": page(list(range(21, 31)), 21, media_only=media_only),
        f"{BASE}?before=21": page(list(range(11, 21)), 11, media_only=media_only),
        f"{BASE}?before=11": page(list(range(1, 11)), None, media_only=media_only),
        f"{BASE}?before=1": below_first_post(),
    }


class Clock:
    """Advances one minute per reading, so each page gets its own storage time."""

    def __init__(self, start: datetime = RUN_START) -> None:
        self.moment = start

    def __call__(self) -> datetime:
        self.moment += timedelta(minutes=1)
        return self.moment


@pytest.fixture
def source(engine: Engine) -> SourceRef:
    return add_source(
        engine,
        "tgp_hist_chan",
        BASE,
        source_type="telegram",
        config={"access_mode": "public_http", "channel": CHANNEL},
    )


def client_for(pages: dict[str, str], requested: list[str], **kw) -> PoliteClient:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested.append(url)
        hook = kw.get("hook")
        if hook is not None and (response := hook(url)) is not None:
            return response
        return httpx.Response(200, text=pages[url])

    return PoliteClient(delay_seconds=0, retries=0, transport=httpx.MockTransport(handler))


def walk(
    engine: Engine,
    source: SourceRef,
    settings: Settings,
    client: PoliteClient,
    *,
    clock: Callable[[], datetime] | None = None,
    **kw,
):
    return run_telegram_history(
        engine,
        source,
        BlobStore(settings),
        client=client,
        now=clock or Clock(),
        sleep=kw.pop("sleep", lambda _s: None),
        **kw,
    )


def docs(engine: Engine, source: SourceRef) -> list[Document]:
    with Session(engine) as session:
        return list(session.scalars(select(Document).where(Document.source_id == source.id)))


def state(engine: Engine, source: SourceRef) -> TelegramChannelState:
    with Session(engine) as session:
        row = session.get(TelegramChannelState, source.id)
        assert row is not None
        session.expunge(row)
        return row


def test_full_walk_stores_backfill_documents_with_point_in_time_dates(
    engine: Engine, settings: Settings, source: SourceRef
) -> None:
    pages = history_pages()
    requested: list[str] = []
    clock = Clock()
    seen: list[HistoryPage] = []
    with client_for(pages, requested) as client:
        result = walk(engine, source, settings, client, clock=clock, on_page=seen.append)

    assert result.status == "ok" and result.stop == STOP_COMPLETED, result.error
    assert requested == list(pages)
    # Four pages plus the request confirming nothing is below post 1.
    assert result.stats.pages_fetched == 5 and result.stats.documents_new == 40
    assert [p.cursor for p in seen] == [31, 21, 11, None]
    assert [p.oldest_post_id for p in seen] == [31, 21, 11, 1]
    stored = docs(engine, source)
    assert sorted(int(d.meta["external_id"]) for d in stored) == list(range(1, 41))
    for doc in stored:
        post_id = int(doc.meta["external_id"])
        assert doc.backfill is True and doc.meta["backfill"] is True
        # PIT: published_at is the Telegram post time; available_at is when it was stored.
        assert doc.published_at == posted_at(post_id)
        assert doc.available_at == doc.first_seen_at == doc.ingested_at
        assert RUN_START < doc.available_at <= clock.moment
        assert doc.available_at > doc.published_at
        assert doc.meta["views"] == 1500 and doc.meta["views_raw"] == "1.5K"
    # Later pages are stored later: available_at follows the walk, not the run's start.
    by_id = {int(d.meta["external_id"]): d.available_at for d in stored}
    assert by_id[1] > by_id[40]

    row = state(engine, source)
    assert row.backfill_completed_at is not None and row.status == "ok"
    assert row.backfill_floor_id == 1 and row.last_message_id == 40
    assert row.stop_reason == "history completed"
    with Session(engine) as session:
        frontier = session.scalars(
            select(Event.payload["high_id"].astext).where(
                Event.kind == "collector.telegram.completed",
                Event.entity_id.like(f"{source.id}:%"),
            )
        ).all()
        assert frontier == ["40"]
        coverage = session.get(SourceCoverage, source.id)
        assert coverage.last_status == "ok" and coverage.last_documents_new == 40


@pytest.mark.parametrize("kill_after", [1, 2, 3])
def test_walk_killed_after_a_page_resumes_from_the_stored_cursor(
    engine: Engine, settings: Settings, source: SourceRef, kill_after: int
) -> None:
    pages = history_pages()
    requested: list[str] = []

    def kill(progress: HistoryPage) -> None:
        if progress.page == kill_after:
            raise KeyboardInterrupt

    with client_for(pages, requested) as client, pytest.raises(KeyboardInterrupt):
        walk(engine, source, settings, client, on_page=kill)
    assert requested == list(pages)[:kill_after]
    cursor = [31, 21, 11][kill_after - 1]
    row = state(engine, source)
    assert row.backfill_floor_id == cursor and row.backfill_completed_at is None
    assert (
        row.status == "ok" and row.stop_reason == f"history {STOP_INTERRUPTED}: KeyboardInterrupt"
    )
    assert len(docs(engine, source)) == 10 * kill_after

    requested.clear()
    with client_for(pages, requested) as client:
        resumed = walk(engine, source, settings, client)
    assert resumed.stop == STOP_COMPLETED, resumed.error
    # Resumes at the stored cursor: no page above it is fetched again.
    assert requested == list(pages)[kill_after:]
    assert resumed.stats.documents_new == 40 - 10 * kill_after
    assert resumed.stats.documents_unchanged == 0
    stored = docs(engine, source)
    assert len(stored) == len({d.meta["external_id"] for d in stored}) == 40
    assert state(engine, source).backfill_completed_at is not None


def test_walk_cut_mid_page_refetches_that_page_without_duplicates(
    engine: Engine, settings: Settings, source: SourceRef, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = history_pages()
    requested: list[str] = []
    original_put = BlobStore.put
    puts = {"n": 0}

    def put(self, session, content, mime):
        puts["n"] += 1
        if puts["n"] == 15:  # the 5th post of the second page
            raise KeyboardInterrupt
        return original_put(self, session, content, mime)

    monkeypatch.setattr(BlobStore, "put", put)
    with client_for(pages, requested) as client, pytest.raises(KeyboardInterrupt):
        walk(engine, source, settings, client)
    assert state(engine, source).backfill_floor_id == 31  # page 2 never checkpointed
    assert len(docs(engine, source)) == 14

    monkeypatch.setattr(BlobStore, "put", original_put)
    requested.clear()
    with client_for(pages, requested) as client:
        resumed = walk(engine, source, settings, client)
    assert resumed.stop == STOP_COMPLETED
    assert requested == list(pages)[1:]
    assert resumed.stats.documents_unchanged == 4 and resumed.stats.documents_new == 26
    stored = docs(engine, source)
    assert len(stored) == len({d.meta["external_id"] for d in stored}) == 40


def test_completed_walk_is_not_repeated_until_restart(
    engine: Engine, settings: Settings, source: SourceRef
) -> None:
    pages = history_pages()
    requested: list[str] = []
    with client_for(pages, requested) as client:
        assert walk(engine, source, settings, client).stop == STOP_COMPLETED
        requested.clear()
        again = walk(engine, source, settings, client)
        assert again.stop == STOP_ALREADY_COMPLETE and requested == []
        restarted = walk(engine, source, settings, client, restart=True)
    assert restarted.stop == STOP_COMPLETED
    assert requested == list(pages)
    assert restarted.stats.documents_new == 0 and restarted.stats.documents_unchanged == 40
    assert len(docs(engine, source)) == 40


def test_max_pages_stops_resumably(engine: Engine, settings: Settings, source: SourceRef) -> None:
    pages = history_pages()
    requested: list[str] = []
    with client_for(pages, requested) as client:
        first = walk(engine, source, settings, client, max_pages=2)
        assert first.stop == STOP_PAGE_LIMIT and first.status == "ok"
        assert first.cursor == 21
        assert state(engine, source).stop_reason == "history page_limit"
        second = walk(engine, source, settings, client, max_pages=2)
    assert second.stop == STOP_COMPLETED
    assert requested == list(pages)


def test_cursor_that_does_not_move_back_stops_with_a_resumable_error(
    engine: Engine, settings: Settings, source: SourceRef
) -> None:
    pages = history_pages()
    good = pages[f"{BASE}?before=21"]
    # Page 3 points at itself: following it would loop forever.
    pages[f"{BASE}?before=21"] = page(list(range(11, 21)), 21)
    requested: list[str] = []
    with client_for(pages, requested) as client:
        stopped = walk(engine, source, settings, client)
    assert stopped.stop == STOP_FEED_ERROR and stopped.status == "error"
    assert "did not move" in (stopped.error or "")
    row = state(engine, source)
    assert row.status == "error" and row.backfill_floor_id == 21
    assert row.backfill_completed_at is None and row.stop_reason.startswith("history feed_error")
    # Nothing of the bad page was stored; a fixed page resumes there.
    assert len(docs(engine, source)) == 20

    pages[f"{BASE}?before=21"] = good
    requested.clear()
    with client_for(pages, requested) as client:
        resumed = walk(engine, source, settings, client)
    assert resumed.stop == STOP_COMPLETED
    assert requested[0] == f"{BASE}?before=21"
    assert state(engine, source).status == "ok"


def test_bot_challenge_stops_immediately_and_keeps_the_cursor(
    engine: Engine, settings: Settings, source: SourceRef
) -> None:
    pages = history_pages()
    requested: list[str] = []

    def challenge(url: str) -> httpx.Response | None:
        if url.endswith("before=21"):
            return httpx.Response(403, headers={"cf-mitigated": "challenge"}, text="")
        return None

    with client_for(pages, requested, hook=challenge) as client:
        result = walk(engine, source, settings, client)
    assert result.stop == STOP_BOT_CHALLENGE and result.status == "error"
    assert requested == list(pages)[:3]
    row = state(engine, source)
    assert row.backfill_floor_id == 21 and row.status == "error"
    assert row.stop_reason.startswith("history bot_challenge")
    with Session(engine) as session:
        assert session.get(SourceCoverage, source.id).last_status == "error"


def test_repeated_http_failures_back_off_then_stop(
    engine: Engine, settings: Settings, source: SourceRef
) -> None:
    pages = history_pages()
    requested: list[str] = []
    sleeps: list[float] = []

    def failing(url: str) -> httpx.Response | None:
        return httpx.Response(503) if url.endswith("before=31") else None

    with client_for(pages, requested, hook=failing) as client:
        result = walk(
            engine,
            source,
            settings,
            client,
            sleep=sleeps.append,
            max_consecutive_failures=3,
            failure_backoff_seconds=10,
        )
    assert result.stop == STOP_HTTP_FAILURES and result.status == "error"
    assert requested == [BASE] + [f"{BASE}?before=31"] * 3
    assert sleeps == [10, 20]
    assert state(engine, source).backfill_floor_id == 31


def test_transient_failure_retries_the_same_page(
    engine: Engine, settings: Settings, source: SourceRef
) -> None:
    pages = history_pages()
    requested: list[str] = []
    failed: set[str] = set()

    def once(url: str) -> httpx.Response | None:
        if url.endswith("before=21") and url not in failed:
            failed.add(url)
            return httpx.Response(429, headers={"retry-after": "0"})
        return None

    with client_for(pages, requested, hook=once) as client:
        result = walk(engine, source, settings, client)
    assert result.stop == STOP_COMPLETED
    assert requested.count(f"{BASE}?before=21") == 2
    assert len(docs(engine, source)) == 40


def test_media_only_posts_are_counted_not_stored(
    engine: Engine, settings: Settings, source: SourceRef
) -> None:
    pages = history_pages(media_only=frozenset({5, 25}))
    with client_for(pages, []) as client:
        result = walk(engine, source, settings, client)
    assert result.stop == STOP_COMPLETED
    assert result.media_only == 2 and result.no_text == 0
    assert result.stats.documents_new == 38
    assert {d.meta["external_id"] for d in docs(engine, source)} == {
        str(i) for i in range(1, 41) if i not in {5, 25}
    }


def test_daily_preview_collector_continues_from_the_history_frontier(
    engine: Engine, settings: Settings, source: SourceRef
) -> None:
    pages = history_pages()
    with client_for(pages, []) as client:
        assert walk(engine, source, settings, client).stop == STOP_COMPLETED
    newer = {
        BASE: page(list(range(41, 46)), 41),
        f"{BASE}?before=41": pages[BASE],
        f"{BASE}?before=31": pages[f"{BASE}?before=31"],
    }
    requested: list[str] = []
    with client_for(newer, requested) as client:
        daily = collect_telegram_source(
            engine, source, BlobStore(settings), client=client, now=lambda: RUN_START
        )
    assert daily.status == "ok", daily.error
    # Down to the frontier (40) and its 20-id edit lookback only, never the whole history.
    assert requested == list(newer)
    assert daily.stats.documents_new == 5
    by_id = {int(d.meta["external_id"]): d for d in docs(engine, source)}
    assert by_id[45].backfill is False and by_id[40].backfill is True


def test_history_sources_are_created_once_and_never_scheduled(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = sync_telegram_history_sources(engine)
    assert first.created == [c.source_slug for c in TELEGRAM_HISTORY_CHANNELS]
    assert first.created == [
        "tgp_markettwits",
        "tgp_interfaxonline",
        "tgp_rbc_news",
        "tgp_prime1",
        "tgp_tass_agency",
        "tgp_bbbreaking",
    ]
    again = sync_telegram_history_sources(engine)
    assert again.created == [] and len(again.updated) == 6
    add_source(engine, "tgp_taken", "https://example.com/feed", source_type="web")
    clash = sync_telegram_history_sources(
        engine, (TelegramHistoryChannel("taken", "Taken", slug="tgp_taken"),)
    )
    assert clash.protected == ["tgp_taken"]

    with Session(engine) as session:
        rows = list(session.scalars(select(Source).where(Source.slug.like("tgp\\_%"))))
        tg_rows = [r for r in rows if r.source_type == "telegram"]
        assert len(tg_rows) == 6
        for row in tg_rows:
            assert row.enabled is True and row.url == f"https://t.me/s/{row.config['channel']}"
            assert row.config["access_mode"] == "public_http"
            assert row.config["collector_kind"] == "telegram_history"
            assert collector_kind_for_source(row) is None
            assert telegram_collectable(row) is False
        assert session.scalar(select(func.count()).select_from(TelegramChannelState)) == 0

    # Even with the telegram collector kind switched on, no job is enqueued for them.
    monkeypatch.setenv("MI_COLLECT_ENABLE_TELEGRAM", "1")
    scheduled = schedule_day(engine, RUN_START.date(), enabled_kinds=["telegram"])
    assert not {r.slug for r in tg_rows} & set(scheduled.enqueued)


def test_history_pacing_reaches_the_http_client(settings: Settings) -> None:
    import uuid

    from mi.collectors.fetchers import build_fetcher
    from mi.collectors.sources import CrawlConfig, SourceConfigError
    from mi.db.models import LicenseClass

    cfg = CrawlConfig.from_config(
        {"request_delay_seconds": 2.0, "request_jitter_seconds": 3.0}, BASE
    )
    ref = SourceRef(uuid.uuid4(), "tgp_x", "x", BASE, LicenseClass.PUBLIC, {}, "telegram")
    client = build_fetcher(cfg, ref, settings.data_root)
    try:
        assert isinstance(client, PoliteClient)
        assert client.delay_seconds == 2.0 and client.jitter_seconds == 3.0
    finally:
        client.close()
    assert CrawlConfig.from_config({}, BASE).jitter_seconds == 0.0
    with pytest.raises(SourceConfigError, match="request_jitter_seconds"):
        CrawlConfig.from_config({"request_jitter_seconds": -1}, BASE)


# --- Review fixes: completion, frontier, errors, retries, lock, source sync -----------------


def frontier_events(engine: Engine, source: SourceRef) -> list[str]:
    with Session(engine) as session:
        return list(
            session.scalars(
                select(Event.payload["high_id"].astext).where(
                    Event.kind == "collector.telegram.completed",
                    Event.entity_id.like(f"{source.id}:%"),
                )
            )
        )


def test_empty_page_mid_walk_is_a_resumable_gap_not_the_end(
    engine: Engine, settings: Settings, source: SourceRef
) -> None:
    pages = history_pages()
    good = pages[f"{BASE}?before=21"]
    pages[f"{BASE}?before=21"] = below_first_post()  # throttled/empty answer, header only
    # The page holding the stored post 21 shows older posts exist: the empty page is a gap.
    pages[f"{BASE}?before=22"] = page(list(range(12, 22)), 12)
    requested: list[str] = []
    with client_for(pages, requested) as client:
        result = walk(engine, source, settings, client)
    assert result.stop == STOP_FEED_ERROR and result.status == "error"
    assert "neither posts nor an older-page link" in (result.error or "")
    assert requested == [BASE, f"{BASE}?before=31", f"{BASE}?before=21", f"{BASE}?before=22"]
    row = state(engine, source)
    assert row.backfill_completed_at is None and row.backfill_floor_id == 21
    assert frontier_events(engine, source) == []

    pages[f"{BASE}?before=21"] = good
    with client_for(pages, []) as client:
        assert walk(engine, source, settings, client).stop == STOP_COMPLETED
    assert len(docs(engine, source)) == 40


def test_page_missing_its_older_link_mid_walk_is_not_completion(
    engine: Engine, settings: Settings, source: SourceRef
) -> None:
    pages = history_pages()
    good = pages[f"{BASE}?before=21"]
    # Posts 11..20 but only the newer-page link (markup change): older posts still exist.
    pages[f"{BASE}?before=21"] = page(list(range(11, 21)), None)
    requested: list[str] = []
    with client_for(pages, requested) as client:
        result = walk(engine, source, settings, client)
    assert result.stop == STOP_FEED_ERROR
    assert "older posts exist" in (result.error or "")
    # The confirmation request (?before=11) found posts 1..10, so nothing is marked complete.
    assert requested == [BASE, f"{BASE}?before=31", f"{BASE}?before=21", f"{BASE}?before=11"]
    row = state(engine, source)
    assert row.backfill_completed_at is None and row.status == "error"
    assert row.backfill_floor_id == 11  # posts down to 11 are stored; resume below them
    assert frontier_events(engine, source) == []

    pages[f"{BASE}?before=21"] = good
    requested.clear()
    with client_for(pages, requested) as client:
        resumed = walk(engine, source, settings, client)
    assert resumed.stop == STOP_COMPLETED
    assert requested == [f"{BASE}?before=11", f"{BASE}?before=1"]
    assert len(docs(engine, source)) == 40


@pytest.mark.parametrize(
    "confirmation",
    ["", page(list(range(1, 5)), None)],
    ids=["no-preview", "older-posts"],
)
def test_oldest_page_completes_only_when_confirmed(
    engine: Engine, settings: Settings, source: SourceRef, confirmation: str
) -> None:
    pages = {BASE: page(list(range(5, 11)), None), f"{BASE}?before=5": confirmation}
    with client_for(pages, []) as client:
        result = walk(engine, source, settings, client)
    assert result.stop == STOP_FEED_ERROR
    assert state(engine, source).backfill_completed_at is None
    # Now the true end: below post 5 is empty, and the page holding post 5 has nothing older.
    pages[f"{BASE}?before=5"] = below_first_post()
    pages[f"{BASE}?before=6"] = page([5], None)
    requested: list[str] = []
    with client_for(pages, requested) as client:
        done = walk(engine, source, settings, client)
    assert done.stop == STOP_COMPLETED and done.completed_at is not None
    # Resumes at the stored floor; the empty page there is confirmed by the page holding it.
    assert requested == [f"{BASE}?before=5", f"{BASE}?before=6"]
    assert state(engine, source).backfill_completed_at is not None
    assert frontier_events(engine, source) == ["10"]


@pytest.mark.parametrize(("lowest", "ok"), [(21, False), (1, True)])
def test_daily_collector_ends_on_a_newer_only_page_only_at_its_frontier(
    engine: Engine, settings: Settings, lowest: int, ok: bool
) -> None:
    ref = add_source(engine, f"tg_daily_end_{lowest}", BASE, source_type="telegram")
    pages = {
        BASE: page(list(range(31, 41)), 31),
        f"{BASE}?before=31": page(list(range(lowest, 31)), None),  # newer-page link only
    }
    with client_for(pages, []) as client:
        result = collect_telegram_source(
            engine, ref, BlobStore(settings), client=client, now=lambda: RUN_START
        )
    assert (result.status == "ok") is ok, result.error
    # No completed frontier unless the walk really reached the bottom.
    assert bool(frontier_events(engine, ref)) is ok


def test_interrupt_after_completion_keeps_completion_and_frontier(
    engine: Engine, settings: Settings, source: SourceRef
) -> None:
    def kill_on_last(progress: HistoryPage) -> None:
        if progress.cursor is None:
            raise KeyboardInterrupt

    with client_for(history_pages(), []) as client, pytest.raises(KeyboardInterrupt):
        walk(engine, source, settings, client, on_page=kill_on_last)
    row = state(engine, source)
    assert row.backfill_completed_at is not None
    assert row.stop_reason == "history completed" and row.status == "ok"
    assert frontier_events(engine, source) == ["40"]  # committed with the completion


def test_completed_state_without_a_frontier_gets_it_idempotently(
    engine: Engine, settings: Settings, source: SourceRef
) -> None:
    # A crash of an older build between completion and the frontier write.
    with Session(engine) as session, session.begin():
        session.add(
            TelegramChannelState(
                source_id=source.id,
                channel=CHANNEL,
                last_message_id=40,
                backfill_floor_id=1,
                backfill_completed_at=RUN_START,
                status="ok",
            )
        )
    requested: list[str] = []
    with client_for(history_pages(), requested) as client:
        for _ in range(2):
            assert walk(engine, source, settings, client).stop == STOP_ALREADY_COMPLETE
    assert requested == []
    assert frontier_events(engine, source) == ["40"]


def test_unexpected_error_records_an_error_stop_and_reraises(
    engine: Engine, settings: Settings, source: SourceRef, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_store = history_module.store_page_posts
    calls = {"n": 0}

    def store(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("disk full")
        return real_store(*args, **kwargs)

    monkeypatch.setattr(history_module, "store_page_posts", store)
    with client_for(history_pages(), []) as client, pytest.raises(RuntimeError, match="disk"):
        walk(engine, source, settings, client)
    row = state(engine, source)
    assert row.status == "error" and row.backfill_completed_at is None
    # Recorded by type only: an exception message can carry SQL, parameters or post text.
    assert row.stop_reason == f"history {STOP_ERROR}: RuntimeError"
    assert row.backfill_floor_id == 31  # page 1 stays durable
    with Session(engine) as session:
        assert session.get(SourceCoverage, source.id).last_status == "error"


def production_client(monkeypatch: pytest.MonkeyPatch, handler) -> list[PoliteClient]:
    """Make the walk build its own client (as in production), over a mock transport."""
    built: list[PoliteClient] = []

    def build(cfg, ref, data_root):
        client = history_fetcher(cfg, ref, data_root, transport=httpx.MockTransport(handler))
        built.append(client)
        return client

    monkeypatch.setattr(history_module, "history_fetcher", build)
    return built


@pytest.mark.parametrize(("asked", "stops"), [("30", False), ("3600", True)])
def test_walk_honours_retry_after_without_client_retries(
    engine: Engine,
    settings: Settings,
    source: SourceRef,
    monkeypatch: pytest.MonkeyPatch,
    asked: str,
    stops: bool,
) -> None:
    pages = history_pages()
    requested: list[str] = []
    limited: set[str] = set()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested.append(url)
        if url.endswith("before=21") and url not in limited:
            limited.add(url)
            return httpx.Response(429, headers={"retry-after": asked})
        return httpx.Response(200, text=pages[url])

    built = production_client(monkeypatch, handler)
    sleeps: list[float] = []
    result = run_telegram_history(
        engine,
        source,
        BlobStore(settings),
        delay_seconds=0,
        jitter_seconds=0,
        now=Clock(),
        sleep=sleeps.append,
        failure_backoff_seconds=1,
    )
    [client] = built
    assert client._retries == 0 and client.delay_seconds == 0
    # One wire request per walk-level attempt: a 429 is never hammered by client retries.
    if stops:
        assert result.stop == STOP_RATE_LIMITED and result.status == "error"
        assert requested.count(f"{BASE}?before=21") == 1 and sleeps == []
        assert state(engine, source).backfill_floor_id == 21
    else:
        assert result.stop == STOP_COMPLETED
        assert requested.count(f"{BASE}?before=21") == 2
        assert sleeps == [30.0]  # what Telegram asked, not the shorter walk backoff


def _terminate_lock_holder(engine: Engine, source: SourceRef) -> None:
    key = f"mi.collect.telegram-history:{source.id}"
    with engine.connect() as conn:
        pids = (
            conn.execute(
                text(
                    """
                SELECT l.pid FROM pg_locks l, (SELECT hashtextextended(:k, 0) AS h) s
                WHERE l.locktype = 'advisory' AND l.granted AND l.objsubid = 1
                  AND l.classid = ((s.h >> 32) & 4294967295)::oid
                  AND l.objid = (s.h & 4294967295)::oid
                  AND l.database = (SELECT oid FROM pg_database
                                    WHERE datname = current_database())
                """
                ),
                {"k": key},
            )
            .scalars()
            .all()
        )
        assert len(pids) == 1
        conn.execute(text("SELECT pg_terminate_backend(:p)"), {"p": pids[0]})
        for _ in range(100):
            alive = conn.execute(
                text("SELECT count(*) FROM pg_stat_activity WHERE pid = :p"), {"p": pids[0]}
            ).scalar_one()
            if not alive:
                break

            time.sleep(0.05)


def test_a_second_walk_of_the_same_source_is_refused(
    engine: Engine, settings: Settings, source: SourceRef
) -> None:
    key = f"mi.collect.telegram-history:{source.id}"
    with engine.connect() as holder:
        holder.execute(text("SELECT pg_advisory_lock(hashtextextended(:k, 0))"), {"k": key})
        with client_for(history_pages(), []) as client, pytest.raises(HistoryLockedError):
            walk(engine, source, settings, client)
        holder.execute(text("SELECT pg_advisory_unlock(hashtextextended(:k, 0))"), {"k": key})


def test_lost_lock_connection_stops_the_walk_without_masking_the_cause(
    engine: Engine, settings: Settings, source: SourceRef
) -> None:
    requested: list[str] = []

    def drop_lock(progress: HistoryPage) -> None:
        if progress.page == 1:
            _terminate_lock_holder(engine, source)

    with client_for(history_pages(), requested) as client, pytest.raises(HistoryLockLost):
        walk(engine, source, settings, client, on_page=drop_lock)
    assert requested == [BASE]  # never fetched another page without the lock
    row = state(engine, source)
    assert row.status == "error" and row.stop_reason.startswith("history error: HistoryLockLost")
    assert row.backfill_floor_id == 31
    # No driver message (SQL text, parameters) is persisted anywhere for the lost lock.
    with Session(engine) as session:
        persisted = [row.stop_reason] + [
            str(e.payload)
            for e in session.scalars(select(Event).where(Event.entity_id == str(source.id)))
        ]
    assert not any("[SQL:" in t or "[parameters:" in t for t in persisted)


def test_source_sync_never_retakes_handed_over_or_foreign_rows(engine: Engine) -> None:
    sync_telegram_history_sources(engine)
    with Session(engine) as session, session.begin():
        row = session.scalar(select(Source).where(Source.slug == "tgp_rbc_news"))
        row.config = {k: v for k, v in row.config.items() if k != "collector_kind"}
    live = add_source(
        engine,
        "tg_markettwits",
        "https://t.me/s/markettwits",
        source_type="telegram",
        config={"access_mode": "public_http", "channel": "markettwits"},
    )

    again = sync_telegram_history_sources(engine)
    assert again.protected == ["tgp_rbc_news"] and len(again.updated) == 5
    live_spec = (TelegramHistoryChannel("markettwits", "MT", slug="tg_markettwits"),)
    assert sync_telegram_history_sources(engine, live_spec).protected == ["tg_markettwits"]
    with Session(engine) as session:
        handed = session.scalar(select(Source).where(Source.slug == "tgp_rbc_news"))
        assert "collector_kind" not in handed.config
        assert "collector_kind" not in session.get(Source, live.id).config

    forced = sync_telegram_history_sources(
        engine, (TelegramHistoryChannel("rbc_news", "RBC"),), force=True
    )
    assert forced.updated == ["tgp_rbc_news"]
    add_source(engine, "tgp_webby", "https://example.com/", source_type="web")
    web_spec = (TelegramHistoryChannel("webby", "W", slug="tgp_webby"),)
    assert sync_telegram_history_sources(engine, web_spec, force=True).protected == ["tgp_webby"]
