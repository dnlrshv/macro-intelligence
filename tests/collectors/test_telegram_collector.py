"""Unit and Postgres integration tests for the Q1c-telethon collector.

All tests mock Telethon (and HTTP for the ``t.me/s/`` fallback) and make zero network calls.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import Engine, select
from typer.testing import CliRunner

from mi.cli import app
from mi.collectors.blobs import BlobStore
from mi.collectors.scheduler import TELEGRAM_JOB_KIND, schedule_day, work
from mi.collectors.sources import SourceConfigError
from mi.collectors.telegram import (
    ALERT_EVENT_KIND,
    AUTH_STOP_STATUS,
    BAN_STOP_STATUS,
    FLOOD_WAIT_EVENT_KIND,
    FLOOD_WAIT_STATUS,
    JITTER_MAX_SECONDS,
    JITTER_MIN_SECONDS,
    TelegramAlert,
    TelegramCollector,
    TelegramSessionLockError,
    collect_telegram_now,
    default_page_jitter,
    normalize_telethon_message,
    parse_tme_s_html,
    reset_telegram_stop_states,
    resolve_backfill_days,
    resolve_telegram_channel,
    save_telegram_session,
    session_lock,
    telegram_collectable,
)
from mi.core.settings import Settings, get_settings
from mi.db.engine import session_factory
from mi.db.models import (
    Chunk,
    Document,
    Event,
    Job,
    JobState,
    PublishedAtConfidence,
    Source,
    SourceCoverage,
    TelegramChannelState,
)

from .conftest import add_source

FAKE_SESSION_STRING = "1BVtsOHwBu7fakeTelethonSessionStringValueForTestingOnly0123456789abcdef"
FAKE_API_ID = 24681012
FAKE_API_HASH = "0123456789abcdef0123456789abcdef"


# --- Mock Telethon exceptions & messages -------------------------------------------------------


class AuthKeyUnregisteredError(Exception):
    """Simulates ``telethon.errors.AuthKeyUnregisteredError``."""


class UserDeactivatedBanError(Exception):
    """Simulates ``telethon.errors.UserDeactivatedBanError``."""


class ChannelBannedError(Exception):
    """Simulates ``telethon.errors.ChannelBannedError``."""


class FakeFloodWaitError(Exception):
    """Simulates ``telethon.errors.FloodWaitError`` carrying a ``seconds`` deadline."""

    def __init__(self, seconds: int) -> None:
        super().__init__(f"A wait of {seconds} seconds is required")
        self.seconds = seconds


FloodWaitError = FakeFloodWaitError


def make_fake_message(
    msg_id: int,
    text: str,
    *,
    published_at: datetime,
    edit_date: datetime | None = None,
    views: int | None = 1200,
    fwd_from: Any = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=msg_id,
        message=text,
        text=text,
        date=published_at,
        edit_date=edit_date,
        views=views,
        fwd_from=fwd_from,
        action=None,
    )


class FakeChannelTelethonClient:
    """Offline mock Telethon client serving preconfigured channel messages by page."""

    def __init__(
        self,
        channels: dict[str, list[SimpleNamespace]] | None = None,
        *,
        authorized: bool = True,
        user_id: int = 777001,
        is_bot: bool = False,
        error_on_iter: BaseException | None = None,
        on_iter_callback: Any = None,
    ) -> None:
        self.channels = {k.lower(): list(v) for k, v in (channels or {}).items()}
        self.authorized = authorized
        self.user_id = user_id
        self.is_bot = is_bot
        self.error_on_iter = error_on_iter
        self.on_iter_callback = on_iter_callback
        self.connect_calls = 0
        self.disconnect_calls = 0
        self.iter_calls: list[dict[str, Any]] = []
        self.session = SimpleNamespace(save=lambda: FAKE_SESSION_STRING)

    def connect(self) -> None:
        self.connect_calls += 1

    def disconnect(self) -> None:
        self.disconnect_calls += 1

    def is_user_authorized(self) -> bool:
        return self.authorized

    def get_me(self) -> SimpleNamespace:
        return SimpleNamespace(
            id=self.user_id,
            username="mi_secondary_reader",
            bot=self.is_bot,
            phone="+15558675309",
        )

    def iter_messages(
        self,
        entity: str,
        *,
        limit: int = 100,
        offset_id: int = 0,
        min_id: int = 0,
    ) -> Iterable[SimpleNamespace]:
        self.iter_calls.append(
            {"entity": entity, "limit": limit, "offset_id": offset_id, "min_id": min_id}
        )
        if self.on_iter_callback is not None:
            self.on_iter_callback(entity, limit, offset_id, min_id)
        if self.error_on_iter is not None:
            raise self.error_on_iter
        msgs = sorted(
            self.channels.get(entity.lower(), []),
            key=lambda m: m.id,
            reverse=True,
        )
        filtered = [
            m
            for m in msgs
            if (offset_id <= 0 or m.id < offset_id) and (min_id <= 0 or m.id > min_id)
        ]
        return filtered[:limit]


def _seed_secondary_session(data_root: Path, *, user_id: int = 777001) -> Path:
    return save_telegram_session(
        data_root,
        session_string=FAKE_SESSION_STRING,
        api_id=FAKE_API_ID,
        api_hash=FAKE_API_HASH,
        user_id=user_id,
        username="mi_secondary_reader",
    )


def _settings(data_root: Path, dsn: str = "postgresql+psycopg://localhost/mi") -> Settings:
    return Settings(pg_dsn=dsn, data_root=data_root, allow_any_data_root=True)


# --- Pure unit tests (no DB required) ----------------------------------------------------------


def test_resolve_telegram_channel_and_source_registry_handles() -> None:
    row_s = Source(
        slug="tg_s",
        name="tg_s",
        source_type="telegram",
        url="https://t.me/s/Market_Twits?before=100",
        enabled=True,
        config={},
    )
    assert resolve_telegram_channel(row_s) == "market_twits"
    assert telegram_collectable(row_s)

    row_direct = Source(
        slug="tg_direct",
        name="tg_direct",
        source_type="telegram",
        url="https://t.me/macro_alpha",
        enabled=True,
        config={},
    )
    assert resolve_telegram_channel(row_direct) == "macro_alpha"
    assert telegram_collectable(row_direct)

    row_cfg = Source(
        slug="tg_cfg",
        name="tg_cfg",
        source_type="telegram",
        url=None,
        enabled=True,
        config={"channel": "@Macro_Desk_RU"},
    )
    assert resolve_telegram_channel(row_cfg) == "macro_desk_ru"
    assert telegram_collectable(row_cfg)

    # Channel-less telegram source stub is not collectable and raises SourceConfigError on resolve.
    row_empty = Source(
        slug="tg_empty",
        name="tg_empty",
        source_type="telegram",
        url=None,
        enabled=True,
        config={},
    )
    assert not telegram_collectable(row_empty)
    with pytest.raises(SourceConfigError, match=r"requires config\.channel"):
        resolve_telegram_channel(row_empty)

    # Reserved paths like https://t.me/joinchat are rejected.
    row_reserved = Source(
        slug="tg_join",
        name="tg_join",
        source_type="telegram",
        url="https://t.me/joinchat",
        enabled=True,
        config={},
    )
    assert not telegram_collectable(row_reserved)


def test_backfill_days_capped_at_365_and_configurable() -> None:
    assert resolve_backfill_days({}) == 365
    assert resolve_backfill_days({"backfill_days": 30}) == 30
    assert resolve_backfill_days(90, {"backfill_days": 30}) == 90
    assert resolve_backfill_days({"backfill_days": 365}) == 365
    # Values above 365 are capped at 365.
    assert resolve_backfill_days({"backfill_days": 500}) == 365

    with pytest.raises(SourceConfigError, match="between 1 and 365"):
        resolve_backfill_days({"backfill_days": 0})
    with pytest.raises(SourceConfigError, match="integer"):
        resolve_backfill_days({"backfill_days": True})


def test_default_page_jitter_stays_within_2_to_5_seconds() -> None:
    samples = [default_page_jitter() for _ in range(50)]
    assert all(JITTER_MIN_SECONDS <= s <= JITTER_MAX_SECONDS for s in samples)
    assert JITTER_MIN_SECONDS == 2.0
    assert JITTER_MAX_SECONDS == 5.0


def test_parse_tme_s_html_extracts_posts_views_and_forwards() -> None:
    sample_html = """
    <div class="tgme_widget_message" data-post="market_twits/501">
      <div class="tgme_widget_message_forwarded_from">
        <span class="tgme_widget_message_forwarded_from_name">CBR Press</span>
      </div>
      <div class="tgme_widget_message_text">Key rate held at 21.00% after board meeting.</div>
      <span class="tgme_widget_message_views">14.2K</span>
      <time datetime="2026-11-10T10:30:00+00:00"></time>
    </div>
    <div class="tgme_widget_message" data-post="market_twits/502">
      <div class="tgme_widget_message_text">OFZ yields moved lower across the curve.</div>
      <span class="tgme_widget_message_views">850</span>
      <time datetime="2026-11-11T14:00:00+00:00"></time>
    </div>
    """
    raw_posts = parse_tme_s_html(sample_html, "market_twits")
    posts = [
        normalize_telethon_message(m, channel="market_twits")
        for m in sorted(raw_posts, key=lambda r: int(r["id"]))
    ]
    assert all(p is not None for p in posts)
    p0, p1 = posts[0], posts[1]
    assert p0 is not None and p1 is not None
    assert [p0.post_id, p1.post_id] == [501, 502]
    assert p0.views == 14200
    assert p0.forward_origin == {"from_name": "CBR Press"}
    assert "Key rate held at 21.00%" in p0.clean_text
    assert p1.views == 850
    assert p1.url == "https://t.me/market_twits/502"


# --- Postgres integration tests ----------------------------------------------------------------


def test_initial_backfill_respects_365_day_cap_and_configurable_window(
    engine: Engine, tmp_path: Path
) -> None:
    _seed_secondary_session(tmp_path)
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)

    # Source 1 uses default 365-day backfill; Source 2 configures backfill_days=30.
    ref_365 = add_source(
        engine,
        "tg_default_365",
        "https://t.me/s/channel_365",
        source_type="telegram",
    )
    ref_30 = add_source(
        engine,
        "tg_short_30",
        "https://t.me/s/channel_30",
        source_type="telegram",
        config={"channel": "channel_30", "backfill_days": 30},
    )

    fake_client = FakeChannelTelethonClient(
        {
            "channel_365": [
                make_fake_message(
                    10, "Too old (400 days ago)", published_at=now - timedelta(days=400)
                ),
                make_fake_message(
                    20, "Within 365d (200 days ago)", published_at=now - timedelta(days=200)
                ),
                make_fake_message(
                    30, "Recent post (2 days ago)", published_at=now - timedelta(days=2)
                ),
            ],
            "channel_30": [
                make_fake_message(
                    100, "Older than 30d (45 days ago)", published_at=now - timedelta(days=45)
                ),
                make_fake_message(
                    110, "Within 30d (10 days ago)", published_at=now - timedelta(days=10)
                ),
            ],
        }
    )

    blobs = BlobStore(_settings(tmp_path))
    res_365 = TelegramCollector(
        engine,
        ref_365,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()
    assert res_365.status == "ok"
    assert res_365.stats.documents_new == 2
    assert res_365.stats.skipped_cutoff == 1
    assert res_365.stats.last_message_id == 30

    res_30 = TelegramCollector(
        engine,
        ref_30,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()
    assert res_30.status == "ok"
    assert res_30.stats.documents_new == 1
    assert res_30.stats.skipped_cutoff == 1
    assert res_30.stats.last_message_id == 110


@pytest.mark.parametrize("backfill_days", [30, 365])
@pytest.mark.parametrize("poll_transport", ["telethon", "http"])
def test_repeated_polls_keep_excluded_history_outside_backfill_window(
    engine: Engine, tmp_path: Path, backfill_days: int, poll_transport: str
) -> None:
    _seed_secondary_session(tmp_path)
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    source = add_source(
        engine,
        "tg_repeat_cutoff",
        "https://t.me/s/repeat_cutoff",
        source_type="telegram",
        config={"backfill_days": backfill_days, "tme_s_fallback": True},
    )
    old_date = now - timedelta(days=backfill_days + 35)
    messages = [
        make_fake_message(1, "Excluded history", published_at=old_date),
        make_fake_message(2, "Recent post", published_at=now - timedelta(days=1)),
    ]
    client = FakeChannelTelethonClient({"repeat_cutoff": messages})
    blobs = BlobStore(_settings(tmp_path))
    initial = TelegramCollector(
        engine, source, blobs, client=client, now=lambda: now, sleep=lambda _s: None
    ).run()
    assert initial.status == "ok"
    assert initial.stats.documents_new == 1
    assert initial.stats.skipped_cutoff == 1

    poll_time = now + timedelta(minutes=1)
    messages[0].message = messages[0].text = "Edited excluded history"
    messages[0].edit_date = poll_time
    messages[1].message = messages[1].text = "Edited recent post"
    messages[1].edit_date = poll_time
    # Even an unseen ID above the cursor must obey the configured publication cutoff.
    messages.append(make_fake_message(3, "Old post with higher ID", published_at=old_date))
    client.channels["repeat_cutoff"] = messages
    if poll_transport == "http":
        client.error_on_iter = FakeFloodWaitError(60)
    preview = "".join(
        f'<div class="tgme_widget_message" data-post="repeat_cutoff/{msg.id}">'
        f'<div class="tgme_widget_message_text">{msg.message}</div>'
        f'<time datetime="{msg.date.isoformat()}"></time></div>'
        for msg in messages
    )
    for visit in range(2):
        result = TelegramCollector(
            engine,
            source,
            blobs,
            client=client,
            fallback_http_get=lambda _url: preview,
            now=lambda visit=visit: poll_time + timedelta(seconds=visit),
            sleep=lambda _s: None,
        ).run()
        assert result.status == "ok"
        assert result.stats.documents_new == 0
        assert result.stats.skipped_cutoff == 2
        with session_factory(engine)() as session:
            docs = session.scalars(select(Document).where(Document.source_id == source.id)).all()
            assert [doc.meta["external_id"] for doc in docs] == ["2"]
            assert docs[0].clean_text == "Edited recent post"
            assert docs[0].backfill is True


@pytest.mark.parametrize("edit_lookback", [2, None], ids=["small-lookback", "default-lookback"])
def test_flood_wait_preview_gap_is_recovered_by_mtproto(
    engine: Engine, tmp_path: Path, edit_lookback: int | None
) -> None:
    _seed_secondary_session(tmp_path)
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    config = {"tme_s_fallback": True, "page_size": 2}
    if edit_lookback is not None:
        config["edit_lookback"] = edit_lookback
    source = add_source(
        engine,
        "tg_preview_gap",
        "https://t.me/s/preview_gap",
        source_type="telegram",
        config=config,
    )
    messages = [make_fake_message(1, "Initial post", published_at=now)]
    client = FakeChannelTelethonClient({"preview_gap": messages})
    blobs = BlobStore(_settings(tmp_path))
    initial = TelegramCollector(
        engine, source, blobs, client=client, now=lambda: now, sleep=lambda _s: None
    ).run()
    assert initial.status == "ok"
    assert initial.stats.last_message_id == 1

    newest_id = 10 if edit_lookback == 2 else 110
    client.channels["preview_gap"].extend(
        make_fake_message(pid, f"Upstream post {pid}", published_at=now)
        for pid in range(2, newest_id + 1)
    )
    client.error_on_iter = FakeFloodWaitError(60)
    preview = "".join(
        f'<div class="tgme_widget_message" data-post="preview_gap/{pid}">'
        f'<div class="tgme_widget_message_text">Upstream post {pid}</div>'
        f'<time datetime="{now.isoformat()}"></time></div>'
        for pid in (newest_id - 1, newest_id)
    )
    # The first fallback follows a live FloodWait; the second honors its persisted deadline.
    for seconds in (1, 10):
        fallback = TelegramCollector(
            engine,
            source,
            blobs,
            client=client,
            fallback_http_get=lambda _url: preview,
            now=lambda seconds=seconds: now + timedelta(seconds=seconds),
            sleep=lambda _s: None,
        ).run()
        assert fallback.status == "ok"
        assert fallback.stats.last_message_id == 1
        assert client.connect_calls == 2
        with session_factory(engine)() as session:
            state = session.get(TelegramChannelState, source.id)
            assert state is not None
            assert state.last_message_id == 1
            assert state.backfill_floor_id == 1
            assert state.backfill_completed_at == now
            assert state.flood_wait_until == now + timedelta(seconds=61)
            ids = session.scalars(
                select(Document.meta["external_id"].astext).where(Document.source_id == source.id)
            ).all()
            assert sorted(map(int, ids)) == [1, newest_id - 1, newest_id]

    client.error_on_iter = None
    client.iter_calls.clear()
    recovered = TelegramCollector(
        engine,
        source,
        blobs,
        client=client,
        now=lambda: now + timedelta(seconds=62),
        sleep=lambda _s: None,
    ).run()
    assert recovered.status == "ok"
    assert recovered.stats.documents_new == newest_id - 3
    assert recovered.stats.last_message_id == newest_id
    assert client.iter_calls[0]["min_id"] == 0
    with session_factory(engine)() as session:
        docs = session.scalars(select(Document).where(Document.source_id == source.id)).all()
        assert sorted(int(doc.meta["external_id"]) for doc in docs) == list(range(1, newest_id + 1))
        assert all(doc.content_version == 1 for doc in docs)
        state = session.get(TelegramChannelState, source.id)
        assert state is not None
        assert state.flood_wait_until is None
        assert state.status == "ok"


def test_fallback_does_not_move_unfinished_backfill_floor(engine: Engine, tmp_path: Path) -> None:
    _seed_secondary_session(tmp_path)
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    source = add_source(
        engine,
        "tg_preview_floor",
        "https://t.me/s/preview_floor",
        source_type="telegram",
        config={"page_size": 2, "edit_lookback": 2, "tme_s_fallback": True},
    )

    def interrupt_backfill(_entity: str, _limit: int, offset_id: int, _min_id: int) -> None:
        if offset_id == 5:
            raise FakeFloodWaitError(60)

    client = FakeChannelTelethonClient(
        {
            "preview_floor": [
                make_fake_message(pid, f"Post {pid}", published_at=now) for pid in range(1, 7)
            ]
        },
        on_iter_callback=interrupt_backfill,
    )
    blobs = BlobStore(_settings(tmp_path))
    # A sparse preview includes an older post beyond the pending backfill floor.
    preview = (
        '<div class="tgme_widget_message" data-post="preview_floor/1">'
        '<div class="tgme_widget_message_text">Post 1</div>'
        f'<time datetime="{now.isoformat()}"></time></div>'
    )
    interrupted = TelegramCollector(
        engine,
        source,
        blobs,
        client=client,
        fallback_http_get=lambda _url: preview,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()
    assert interrupted.status == "ok"
    assert interrupted.stats.documents_new == 3
    with session_factory(engine)() as session:
        state = session.get(TelegramChannelState, source.id)
        assert state is not None
        assert state.last_message_id == 6
        assert state.backfill_floor_id == 5
        assert state.backfill_completed_at is None
        assert state.flood_wait_until == now + timedelta(seconds=60)

    client.on_iter_callback = None
    client.iter_calls.clear()
    recovered = TelegramCollector(
        engine,
        source,
        blobs,
        client=client,
        now=lambda: now + timedelta(seconds=61),
        sleep=lambda _s: None,
    ).run()
    assert recovered.status == "ok"
    assert recovered.stats.documents_new == 3
    assert client.iter_calls[0]["offset_id"] == 5
    with session_factory(engine)() as session:
        ids = session.scalars(
            select(Document.meta["external_id"].astext).where(Document.source_id == source.id)
        ).all()
        assert sorted(map(int, ids)) == list(range(1, 7))
        state = session.get(TelegramChannelState, source.id)
        assert state is not None
        assert state.backfill_floor_id == 1
        assert state.backfill_completed_at == now + timedelta(seconds=61)


def test_per_channel_cursor_persists_and_prevents_refetching_old_messages(
    engine: Engine, tmp_path: Path
) -> None:
    _seed_secondary_session(tmp_path)
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    source = add_source(
        engine,
        "tg_cursor",
        "https://t.me/s/cursor_chan",
        source_type="telegram",
    )

    channel_msgs = [
        make_fake_message(1, "Very old message on channel", published_at=now - timedelta(days=20)),
        make_fake_message(201, "First recent message", published_at=now - timedelta(hours=5)),
        make_fake_message(202, "Second recent message", published_at=now - timedelta(hours=4)),
        make_fake_message(203, "Third recent message", published_at=now - timedelta(hours=3)),
    ]
    fake_client = FakeChannelTelethonClient({"cursor_chan": channel_msgs})
    blobs = BlobStore(_settings(tmp_path))

    # Run 1: initial backfill from min_id=0 sets cursor to 203 and floor to 1.
    r1 = TelegramCollector(
        engine,
        source,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()
    assert r1.status == "ok"
    assert r1.stats.documents_new == 4
    assert r1.stats.last_message_id == 203
    assert fake_client.iter_calls[-1]["min_id"] == 0

    with session_factory(engine)() as session:
        state = session.scalar(
            select(TelegramChannelState).where(TelegramChannelState.source_id == source.id)
        )
        assert state is not None
        assert state.last_message_id == 203
        assert state.backfill_floor_id == 1
        assert state.backfill_completed_at == now

    # Run 2: two new messages arrive; collector queries with lookback min_id=103 (preventing
    # refetch of message 1) and only ingests new/edited posts (204, 205).
    fake_client.channels["cursor_chan"].extend(
        [
            make_fake_message(204, "Fourth recent message", published_at=now - timedelta(hours=2)),
            make_fake_message(205, "Fifth recent message", published_at=now - timedelta(hours=1)),
        ]
    )
    r2 = TelegramCollector(
        engine,
        source,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()
    assert r2.status == "ok"
    assert fake_client.iter_calls[-1]["min_id"] == 103
    assert r2.stats.documents_new == 2
    assert r2.stats.documents_seen == 2
    assert r2.stats.last_message_id == 205

    with session_factory(engine)() as session:
        state = session.scalar(
            select(TelegramChannelState).where(TelegramChannelState.source_id == source.id)
        )
        assert state is not None
        assert state.last_message_id == 205


def test_inter_page_jitter_2_to_5_seconds_between_pages(engine: Engine, tmp_path: Path) -> None:
    _seed_secondary_session(tmp_path)
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    source = add_source(
        engine,
        "tg_paged",
        "https://t.me/s/paged_chan",
        source_type="telegram",
        config={"channel": "paged_chan", "page_size": 2},
    )

    msgs = [
        make_fake_message(i, f"Message #{i} body text", published_at=now - timedelta(hours=10 - i))
        for i in range(1, 6)
    ]
    fake_client = FakeChannelTelethonClient({"paged_chan": msgs})
    slept: list[float] = []

    res = TelegramCollector(
        engine,
        source,
        BlobStore(_settings(tmp_path)),
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: now,
        sleep=slept.append,
    ).run()

    assert res.status == "ok"
    assert res.stats.documents_new == 5
    # 5 messages with page_size=2 -> 3 page fetches ([5,4], [3,2], [1]) -> 2 inter-page sleeps.
    assert res.stats.pages_fetched == 3
    assert len(slept) == 2
    assert res.stats.page_jitter_seconds == slept
    assert all(JITTER_MIN_SECONDS <= delay <= JITTER_MAX_SECONDS for delay in slept)


def test_post_fields_edit_date_forward_origin_views_and_q1a_contract(
    engine: Engine, tmp_path: Path
) -> None:
    _seed_secondary_session(tmp_path)
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)

    ref_alpha = add_source(
        engine,
        "tg_alpha",
        "https://t.me/s/alpha_macro",
        source_type="telegram",
    )
    ref_beta = add_source(
        engine,
        "tg_beta",
        "https://t.me/s/beta_macro",
        source_type="telegram",
    )

    pub_time = datetime(2026, 11, 11, 9, 0, tzinfo=UTC)
    edit_time = datetime(2026, 11, 11, 10, 15, tzinfo=UTC)
    fwd_time = datetime(2026, 11, 11, 8, 30, tzinfo=UTC)
    fwd_info = SimpleNamespace(
        from_name="Ministry of Finance",
        date=fwd_time,
        channel_post=77,
        from_id=SimpleNamespace(channel_id=987654321),
    )

    shared_story_headline = (
        "Central Bank announces emergency FX repo auction facility for November settlement"
    )
    msg_alpha = make_fake_message(
        501,
        f"{shared_story_headline}\n\nFull details of the allotment schedule and collateral haircut.",
        published_at=pub_time,
        edit_date=edit_time,
        views=4250,
        fwd_from=fwd_info,
    )
    msg_beta = make_fake_message(
        901,
        f"{shared_story_headline}\n\nFull details of the allotment schedule and collateral haircut.",
        published_at=pub_time + timedelta(hours=2),
        views=1900,
    )

    fake_client = FakeChannelTelethonClient({"alpha_macro": [msg_alpha], "beta_macro": [msg_beta]})
    blobs = BlobStore(_settings(tmp_path))

    r_alpha = TelegramCollector(
        engine,
        ref_alpha,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()
    r_beta = TelegramCollector(
        engine,
        ref_beta,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()
    assert r_alpha.status == "ok"
    assert r_beta.status == "ok"

    with session_factory(engine)() as session:
        doc_alpha = session.scalar(select(Document).where(Document.source_id == ref_alpha.id))
        doc_beta = session.scalar(select(Document).where(Document.source_id == ref_beta.id))
        assert doc_alpha is not None
        assert doc_beta is not None

        # Verify publication date, edit_date, forward origin, and views.
        assert doc_alpha.published_at == pub_time
        assert doc_alpha.published_at_confidence == PublishedAtConfidence.HIGH
        assert doc_alpha.edited_at == edit_time
        assert doc_alpha.forward_origin_at == fwd_time
        assert doc_alpha.meta["views"] == 4250
        assert doc_alpha.meta["forward_origin"] == {
            "from_name": "Ministry of Finance",
            "date": fwd_time.isoformat(),
            "channel_post": 77,
            "from_id": 987654321,
        }
        assert doc_alpha.meta["external_id"] == "501"
        assert doc_alpha.url == "https://t.me/alpha_macro/501"
        assert doc_alpha.content_version == 1

        # Verify Q1a chunks and story cluster assignment.
        chunks = session.scalars(
            select(Chunk).where(Chunk.document_id == doc_alpha.id).order_by(Chunk.ord)
        ).all()
        assert len(chunks) >= 1
        assert "Central Bank announces emergency FX repo" in chunks[0].text
        assert doc_alpha.story_cluster_id is not None
        assert doc_alpha.story_cluster_id == doc_beta.story_cluster_id

        initial_text_sha = doc_alpha.text_sha256

    # Now simulate an edit to message 501 (updated text, edit_date, and views) and re-collect
    # WITHOUT resetting last_message_id: normal incremental polling must revisit recent posts.
    new_edit_time = datetime(2026, 11, 11, 14, 0, tzinfo=UTC)
    fake_client.channels["alpha_macro"] = [
        make_fake_message(
            501,
            f"{shared_story_headline}\n\nUPDATED: Allotment raised to 500 billion rubles.",
            published_at=pub_time,
            edit_date=new_edit_time,
            views=9800,
            fwd_from=fwd_info,
        )
    ]
    with session_factory(engine)() as session:
        st = session.scalar(
            select(TelegramChannelState).where(TelegramChannelState.source_id == ref_alpha.id)
        )
        assert st is not None
        assert st.last_message_id == 501

    r_edit = TelegramCollector(
        engine,
        ref_alpha,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()
    assert r_edit.status == "ok"
    assert r_edit.stats.documents_updated == 1

    with session_factory(engine)() as session:
        doc_alpha_v2 = session.scalar(select(Document).where(Document.source_id == ref_alpha.id))
        assert doc_alpha_v2 is not None
        assert doc_alpha_v2.content_version == 2
        assert doc_alpha_v2.edited_at == new_edit_time
        assert doc_alpha_v2.meta["views"] == 9800
        assert len(doc_alpha_v2.meta["revisions"]) == 1
        assert doc_alpha_v2.meta["revisions"][0]["version"] == 1
        assert doc_alpha_v2.meta["revisions"][0]["text_sha256"] == initial_text_sha


def test_persistent_flood_wait_deadline_honored_across_runs_and_scheduler(
    engine: Engine, tmp_path: Path
) -> None:
    _seed_secondary_session(tmp_path)
    current_now = datetime.now(UTC).replace(microsecond=0)
    source = add_source(
        engine,
        "tg_flood",
        "https://t.me/s/flood_chan",
        source_type="telegram",
    )

    fake_client = FakeChannelTelethonClient(
        {"flood_chan": [make_fake_message(1, "Post after flood wait", published_at=current_now)]},
        error_on_iter=FloodWaitError(180),
    )
    blobs = BlobStore(_settings(tmp_path))

    # 1. First visit hits FloodWaitError(180) and records flood_wait_until in DB.
    r1 = TelegramCollector(
        engine,
        source,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: current_now,
        sleep=lambda _s: None,
    ).run()
    expected_deadline = current_now + timedelta(seconds=180)
    assert r1.status == FLOOD_WAIT_STATUS
    assert r1.flood_wait_until == expected_deadline
    assert fake_client.connect_calls == 1

    with session_factory(engine)() as session:
        state = session.scalar(
            select(TelegramChannelState).where(TelegramChannelState.source_id == source.id)
        )
        assert state is not None
        assert state.status == FLOOD_WAIT_STATUS
        assert state.flood_wait_until == expected_deadline
        fw_event = session.scalar(
            select(Event)
            .where(Event.kind == FLOOD_WAIT_EVENT_KIND)
            .order_by(Event.id.desc())
            .limit(1)
        )
        assert fw_event is not None
        assert fw_event.payload["wait_seconds"] == 180

    # 2. Second visit 60s later (before deadline) MUST NOT call Telethon at all.
    current_now = current_now + timedelta(seconds=60)
    fake_client.error_on_iter = None
    r2 = TelegramCollector(
        engine,
        source,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: current_now,
        sleep=lambda _s: None,
    ).run()
    assert r2.status == FLOOD_WAIT_STATUS
    assert r2.flood_wait_until == expected_deadline
    assert fake_client.connect_calls == 1  # unchanged: zero new Telethon connections!

    # 3. Scheduler work() before deadline defers job.run_after to expected_deadline.
    sched = schedule_day(engine, date(2026, 11, 12), enabled_kinds=["telegram"])
    assert sched.enqueued == ["tg_flood"]
    work_out = work(
        engine,
        enabled_kinds=["telegram"],
        settings=_settings(tmp_path),
        telegram_client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: current_now,
    )
    assert len(work_out.results) == 1
    assert work_out.results[0].status == FLOOD_WAIT_STATUS
    assert fake_client.connect_calls == 1  # still zero new Telethon calls!

    with session_factory(engine)() as session:
        job = session.scalar(select(Job).where(Job.kind == TELEGRAM_JOB_KIND))
        assert job is not None
        assert job.state == JobState.QUEUED
        assert job.run_after == expected_deadline

    # 4. Once clock advances past expected_deadline, collection runs and clears flood_wait_until.
    current_now = expected_deadline + timedelta(seconds=1)
    r3 = TelegramCollector(
        engine,
        source,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: current_now,
        sleep=lambda _s: None,
    ).run()
    assert r3.status == "ok"
    assert r3.stats.documents_new == 1
    assert fake_client.connect_calls == 2

    with session_factory(engine)() as session:
        state = session.scalar(
            select(TelegramChannelState).where(TelegramChannelState.source_id == source.id)
        )
        assert state is not None
        assert state.status == "ok"
        assert state.flood_wait_until is None


def test_auth_and_ban_errors_set_explicit_stop_states_alert_and_never_retry_loop(
    engine: Engine, tmp_path: Path
) -> None:
    _seed_secondary_session(tmp_path)
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)

    ref_auth = add_source(
        engine,
        "tg_auth_fail",
        "https://t.me/s/auth_chan",
        source_type="telegram",
    )
    ref_ban = add_source(
        engine,
        "tg_ban_fail",
        "https://t.me/s/ban_chan",
        source_type="telegram",
    )

    alerts: list[TelegramAlert] = []
    auth_client = FakeChannelTelethonClient(error_on_iter=AuthKeyUnregisteredError("key revoked"))
    ban_client = FakeChannelTelethonClient(error_on_iter=ChannelBannedError("channel banned"))
    blobs = BlobStore(_settings(tmp_path))

    # 1. Auth error sets status='auth_error', emits alert event + hook, and never retries.
    res_auth_1 = TelegramCollector(
        engine,
        ref_auth,
        blobs,
        client_factory=lambda _s, _i, _h: auth_client,
        alert_hook=alerts.append,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()
    assert res_auth_1.status == AUTH_STOP_STATUS
    assert auth_client.connect_calls == 1
    assert len(alerts) == 1
    assert alerts[0].stop_state == AUTH_STOP_STATUS
    assert alerts[0].slug == "tg_auth_fail"

    # Subsequent visit does not touch Telethon (no retry loop).
    res_auth_2 = TelegramCollector(
        engine,
        ref_auth,
        blobs,
        client_factory=lambda _s, _i, _h: auth_client,
        alert_hook=alerts.append,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()
    assert res_auth_2.status == AUTH_STOP_STATUS
    assert auth_client.connect_calls == 1

    # Clear account-wide auth stop before testing channel-specific ban stop on ref_ban.
    reset_telegram_stop_states(engine, now=now)

    # 2. Ban error sets status='banned', emits alert event + hook, and never retries.
    res_ban_1 = TelegramCollector(
        engine,
        ref_ban,
        blobs,
        client_factory=lambda _s, _i, _h: ban_client,
        alert_hook=alerts.append,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()
    assert res_ban_1.status == BAN_STOP_STATUS
    assert ban_client.connect_calls == 1
    assert len(alerts) == 2
    assert alerts[1].stop_state == BAN_STOP_STATUS

    res_ban_2 = TelegramCollector(
        engine,
        ref_ban,
        blobs,
        client_factory=lambda _s, _i, _h: ban_client,
        alert_hook=alerts.append,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()
    assert res_ban_2.status == BAN_STOP_STATUS
    assert ban_client.connect_calls == 1

    # Trigger auth error on ref_auth again so both auth_error and banned are persisted.
    TelegramCollector(
        engine,
        ref_auth,
        blobs,
        client_factory=lambda _s, _i, _h: auth_client,
        alert_hook=alerts.append,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()
    assert auth_client.connect_calls == 2

    # Verify DB state and alert events.
    with session_factory(engine)() as session:
        st_auth = session.scalar(
            select(TelegramChannelState).where(TelegramChannelState.source_id == ref_auth.id)
        )
        st_ban = session.scalar(
            select(TelegramChannelState).where(TelegramChannelState.source_id == ref_ban.id)
        )
        assert st_auth is not None and st_auth.status == AUTH_STOP_STATUS
        assert st_ban is not None and st_ban.status == BAN_STOP_STATUS

        alert_events = session.scalars(select(Event).where(Event.kind == ALERT_EVENT_KIND)).all()
        assert len(alert_events) >= 2

    # 3. Scheduler work() marks stopped channel jobs as BLOCKED (no retry loop).
    schedule_day(engine, date(2026, 11, 12), enabled_kinds=["telegram"])
    work(
        engine,
        enabled_kinds=["telegram"],
        settings=_settings(tmp_path),
        telegram_client_factory=lambda _s, _i, _h: auth_client,
        now=lambda: now,
    )
    with session_factory(engine)() as session:
        jobs = session.scalars(select(Job).where(Job.kind == TELEGRAM_JOB_KIND)).all()
        assert len(jobs) == 2
        assert all(j.state == JobState.BLOCKED for j in jobs)
    assert auth_client.connect_calls == 2

    # 4. reset_telegram_stop_states clears auth_error (used after re-login) while keeping banned
    # unless reset_banned=True.
    cleared = reset_telegram_stop_states(engine, now=now + timedelta(minutes=5))
    assert cleared == 1
    with session_factory(engine)() as session:
        st_auth_after = session.scalar(
            select(TelegramChannelState).where(TelegramChannelState.source_id == ref_auth.id)
        )
        st_ban_after = session.scalar(
            select(TelegramChannelState).where(TelegramChannelState.source_id == ref_ban.id)
        )
        assert st_auth_after is not None and st_auth_after.status == "ok"
        assert st_ban_after is not None and st_ban_after.status == BAN_STOP_STATUS


def test_collector_holds_fcntl_session_lock_during_visit(engine: Engine, tmp_path: Path) -> None:
    _seed_secondary_session(tmp_path)
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    source = add_source(
        engine,
        "tg_lock",
        "https://t.me/s/lock_chan",
        source_type="telegram",
    )

    lock_checked_inside_iter = False

    def verify_lock_held(*_args: Any) -> None:
        nonlocal lock_checked_inside_iter
        with (
            pytest.raises(TelegramSessionLockError, match="already locked"),
            session_lock(tmp_path),
        ):
            pass
        lock_checked_inside_iter = True

    fake_client = FakeChannelTelethonClient(
        {"lock_chan": [make_fake_message(1, "Locked visit message", published_at=now)]},
        on_iter_callback=verify_lock_held,
    )
    blobs = BlobStore(_settings(tmp_path))
    res = TelegramCollector(
        engine,
        source,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()
    assert res.status == "ok"
    assert lock_checked_inside_iter

    # If another process holds the lock externally, run() refuses immediately without calling Telethon.
    with session_lock(tmp_path):
        res_locked = TelegramCollector(
            engine,
            source,
            blobs,
            client_factory=lambda _s, _i, _h: fake_client,
            now=lambda: now,
            sleep=lambda _s: None,
        ).run()
    assert res_locked.status == "error"
    assert res_locked.error is not None and res_locked.error.startswith("lock:")
    assert fake_client.connect_calls == 1  # did not connect while locked


def test_tme_s_public_http_fallback_collects_without_telethon_session(
    engine: Engine, tmp_path: Path
) -> None:
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    source = add_source(
        engine,
        "tg_http_fallback",
        "https://t.me/s/fallback_chan",
        source_type="telegram",
        config={"access_mode": "public_http"},
    )

    html_page = """
    <html><body>
      <div class="tgme_widget_message" data-post="fallback_chan/701">
        <div class="tgme_widget_message_text">Fallback HTTP post from public t.me/s preview.</div>
        <span class="tgme_widget_message_views">3.5K</span>
        <time datetime="2026-11-11T15:00:00+00:00"></time>
      </div>
    </body></html>
    """
    requested_urls: list[str] = []

    def fake_http_get(url: str) -> str:
        requested_urls.append(url)
        return html_page

    res = TelegramCollector(
        engine,
        source,
        BlobStore(_settings(tmp_path)),
        fallback_http_get=fake_http_get,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()

    assert requested_urls == ["https://t.me/s/fallback_chan"]
    assert res.status == "ok"
    assert res.stats.documents_new == 1
    assert res.stats.last_message_id is None

    with session_factory(engine)() as session:
        doc = session.scalar(select(Document).where(Document.source_id == source.id))
        assert doc is not None
        assert doc.meta["external_id"] == "701"
        assert doc.url == "https://t.me/fallback_chan/701"
        assert doc.meta["views"] == 3500
        state = session.get(TelegramChannelState, source.id)
        assert state is not None
        assert state.last_message_id is None
        assert state.backfill_floor_id is None
        assert state.backfill_completed_at is None

    repeat = TelegramCollector(
        engine,
        source,
        BlobStore(_settings(tmp_path)),
        fallback_http_get=fake_http_get,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()
    assert repeat.status == "ok"
    assert repeat.stats.documents_seen == 0
    assert repeat.stats.documents_new == 0
    assert repeat.stats.last_message_id is None

    html_page = html_page.replace("fallback_chan/701", "fallback_chan/702")
    arrival = TelegramCollector(
        engine,
        source,
        BlobStore(_settings(tmp_path)),
        fallback_http_get=fake_http_get,
        now=lambda: now + timedelta(minutes=1),
        sleep=lambda _s: None,
    ).run()
    assert arrival.status == "ok"
    assert arrival.stats.documents_new == 1
    assert arrival.stats.last_message_id is None
    with session_factory(engine)() as session:
        docs = session.scalars(
            select(Document).where(Document.source_id == source.id).order_by(Document.url)
        ).all()
        assert [doc.meta["external_id"] for doc in docs] == ["701", "702"]
        assert [doc.backfill for doc in docs] == [True, False]


def test_scheduler_and_cli_collect_telegram_end_to_end(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_secondary_session(tmp_path)
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    add_source(
        engine,
        "tg_cli_chan",
        "https://t.me/s/cli_chan",
        source_type="telegram",
    )

    fake_client = FakeChannelTelethonClient(
        {
            "cli_chan": [
                make_fake_message(
                    301,
                    "CLI and scheduler integration post body.",
                    published_at=now - timedelta(hours=1),
                    views=640,
                )
            ]
        }
    )

    # Test collect_telegram_now directly first.
    results = collect_telegram_now(
        engine,
        ["tg_cli_chan"],
        settings=_settings(tmp_path, str(engine.url)),
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: now,
        sleep=lambda _s: None,
    )
    assert len(results) == 1
    assert results[0].status == "ok"
    assert results[0].stats.documents_new == 1

    with session_factory(engine)() as session:
        cov = session.scalar(select(SourceCoverage))
        assert cov is not None
        assert cov.last_status == "ok"
        assert cov.total_documents_new == 1

    # Test CLI `mi collect telegram --json`
    monkeypatch.setenv("MI_PG_DSN", engine.url.render_as_string(hide_password=False))
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    get_settings.cache_clear()
    monkeypatch.setattr(
        "mi.collectors.telegram.collector.default_telethon_client_factory",
        lambda _s, _i, _h: fake_client,
    )

    runner = CliRunner()
    try:
        cli_res = runner.invoke(app, ["collect", "telegram", "-s", "tg_cli_chan", "--json"])
    finally:
        get_settings.cache_clear()
    assert cli_res.exit_code == 0, cli_res.output
    assert '"slug": "tg_cli_chan"' in cli_res.output
    assert '"cursor": 301' in cli_res.output
    assert FAKE_SESSION_STRING not in cli_res.output
    assert FAKE_API_HASH not in cli_res.output


def _valid_telethon_string_session() -> str:
    """Construct a syntactically valid Telethon StringSession without network access."""
    from telethon.crypto import AuthKey
    from telethon.sessions import StringSession

    sess = StringSession()
    sess.set_dc(2, "149.154.167.50", 443)
    sess.auth_key = AuthKey(b"a" * 256)
    return sess.save()


def test_real_telethon_disconnect_closes_transport_and_tasks_on_owning_loop() -> None:
    import asyncio
    import socket

    from telethon.network.connection import ConnectionTcpFull

    from mi.collectors.telegram import SyncTelethonRunner, default_telethon_client_factory

    client = default_telethon_client_factory(
        _valid_telethon_string_session(), FAKE_API_ID, FAKE_API_HASH
    )
    runner = SyncTelethonRunner(client)
    owned_socket, peer_socket = socket.socketpair()
    background_tasks: list[asyncio.Task[Any]] = []
    transport_socket: Any = None

    async def idle() -> None:
        await asyncio.Event().wait()

    async def connect_offline() -> None:
        nonlocal transport_socket
        client._loop = asyncio.get_running_loop()
        connection = ConnectionTcpFull("127.0.0.1", 0, 2, loggers=client._log)
        connection._reader, connection._writer = await asyncio.open_connection(sock=owned_socket)
        transport_socket = connection._writer.get_extra_info("socket")
        connection._connected = True
        client._sender._connection = connection
        client._sender._user_connected = True
        # Use real Telethon cleanup for connection, sender, and update tasks.
        for owner, name in (
            (connection, "_send_task"),
            (connection, "_recv_task"),
            (client._sender, "_send_loop_handle"),
            (client._sender, "_recv_loop_handle"),
            (client, "_updates_handle"),
            (client, "_keepalive_handle"),
        ):
            task = asyncio.create_task(idle())
            background_tasks.append(task)
            setattr(owner, name, task)
        await asyncio.sleep(0)

    client.connect = connect_offline
    # Telethon's synchronous disconnect consults the currently running/current loop.
    # Keep an unrelated current loop present to expose invocation outside the runner loop.
    previous_policy = asyncio.get_event_loop_policy()
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
    other_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(other_loop)
    try:
        runner.connect()
        owning_loop = client._loop
        assert owning_loop is not other_loop
        assert transport_socket.fileno() >= 0
        assert all(not task.done() for task in background_tasks)
        runner.disconnect()
        assert owning_loop.is_closed()
        assert transport_socket.fileno() == -1
        assert all(task.done() for task in background_tasks)
        assert client._sender._connection is None
        assert not client._event_handler_tasks
        assert not asyncio.all_tasks(owning_loop)
        assert not other_loop.is_closed()
        assert asyncio.get_event_loop_policy().get_event_loop() is other_loop
    finally:
        peer_socket.close()
        owned_socket.close()
        runner.disconnect()
        other_loop.close()
        asyncio.set_event_loop_policy(previous_policy)


def _attach_offline_telethon_transport(
    client: Any,
    send_handler: Any,
    *,
    user_id: int = 777001,
) -> None:
    """Wire a real ``telethon.TelegramClient`` to an in-memory fake sender (zero network calls)."""
    import asyncio as _asyncio

    from telethon.tl import types

    async def fake_connect() -> None:
        client._loop = _asyncio.get_running_loop()
        client._authorized = True

    async def fake_disconnect() -> None:
        return None

    async def fake_is_authorized() -> bool:
        return True

    async def fake_get_me() -> Any:
        return types.User(id=user_id, is_self=True, bot=False, username="mi_secondary_reader")

    async def fake_get_input_entity(_peer: Any) -> Any:
        return types.InputPeerChannel(channel_id=111222, access_hash=333444)

    client.connect = fake_connect
    client.disconnect = fake_disconnect
    client.is_user_authorized = fake_is_authorized
    client.get_me = fake_get_me
    client.get_input_entity = fake_get_input_entity
    client._sender.send = send_handler


def test_default_telethon_client_factory_disables_internal_flood_sleep_and_updates(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio as _asyncio

    from telethon import TelegramClient
    from telethon import errors as te
    from telethon.sessions import StringSession

    from mi.collectors.telegram import SyncTelethonRunner, default_telethon_client_factory

    valid_session = _valid_telethon_string_session()
    save_telegram_session(
        tmp_path,
        session_string=valid_session,
        api_id=FAKE_API_ID,
        api_hash=FAKE_API_HASH,
        user_id=777001,
        username="mi_secondary_reader",
    )
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    source = add_source(
        engine,
        "tg_real_client_flood",
        "https://t.me/s/real_flood_chan",
        source_type="telegram",
    )

    real_client = default_telethon_client_factory(valid_session, FAKE_API_ID, FAKE_API_HASH)
    assert isinstance(real_client, TelegramClient)
    assert isinstance(real_client.session, StringSession)
    assert real_client.flood_sleep_threshold == 0
    assert real_client._request_retries == 1
    assert real_client._raise_last_call_error is True
    assert real_client._no_updates is True

    async_sleeps: list[float] = []

    async def record_async_sleep(delay: float, *_args: Any, **_kwargs: Any) -> None:
        async_sleeps.append(delay)

    monkeypatch.setattr(_asyncio, "sleep", record_async_sleep)

    sender_calls = 0

    def fail_with_short_flood_wait(req: Any, ordered: bool = False) -> Any:
        nonlocal sender_calls
        _ = ordered
        sender_calls += 1
        fut = _asyncio.get_running_loop().create_future()
        fut.set_exception(te.FloodWaitError(request=req, capture=42))
        return fut

    _attach_offline_telethon_transport(real_client, fail_with_short_flood_wait)

    res = TelegramCollector(
        engine,
        source,
        BlobStore(_settings(tmp_path)),
        client_factory=lambda _s, _i, _h: real_client,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()

    expected_deadline = now + timedelta(seconds=42)
    assert sender_calls == 1
    assert async_sleeps == []
    assert res.status == FLOOD_WAIT_STATUS
    assert res.flood_wait_until == expected_deadline

    with session_factory(engine)() as session:
        state = session.get(TelegramChannelState, source.id)
        assert state is not None
        assert state.status == FLOOD_WAIT_STATUS
        assert state.flood_wait_until == expected_deadline
        fw_event = session.scalar(
            select(Event)
            .where(Event.kind == FLOOD_WAIT_EVENT_KIND, Event.entity_id == str(source.id))
            .order_by(Event.id.desc())
            .limit(1)
        )
        assert fw_event is not None
        assert fw_event.payload["wait_seconds"] == 42

    # Verify raise_last_call_error=True surfaces TimedOutError rather than ValueError.
    timeout_client = default_telethon_client_factory(valid_session, FAKE_API_ID, FAKE_API_HASH)

    def fail_with_timeout(req: Any, ordered: bool = False) -> Any:
        _ = ordered
        fut = _asyncio.get_running_loop().create_future()
        fut.set_exception(te.TimedOutError(request=req, message="Timeout"))
        return fut

    _attach_offline_telethon_transport(timeout_client, fail_with_timeout)
    runner = SyncTelethonRunner(timeout_client)
    try:
        runner.connect()
        with pytest.raises(te.TimedOutError):
            runner.get_messages("real_flood_chan", limit=10)
    finally:
        runner.disconnect()


def test_page_size_capped_at_100_and_real_client_fetches_one_rpc_per_page_with_jitter(
    engine: Engine, tmp_path: Path
) -> None:
    import asyncio as _asyncio

    from telethon.tl import types

    from mi.collectors.telegram import default_telethon_client_factory, parse_telegram_config

    valid_session = _valid_telethon_string_session()
    save_telegram_session(
        tmp_path,
        session_string=valid_session,
        api_id=FAKE_API_ID,
        api_hash=FAKE_API_HASH,
        user_id=777001,
        username="mi_secondary_reader",
    )
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    source = add_source(
        engine,
        "tg_real_paged",
        "https://t.me/s/real_paged_chan",
        source_type="telegram",
        config={"channel": "real_paged_chan", "page_size": 3},
    )

    for bad_size in (0, -1, 101, 500, True):
        with pytest.raises(SourceConfigError, match="page_size"):
            parse_telegram_config(source, page_size_override=bad_size)  # type: ignore[arg-type]

    real_client = default_telethon_client_factory(valid_session, FAKE_API_ID, FAKE_API_HASH)
    peer = types.PeerChannel(channel_id=111222)
    chat = types.Channel(
        id=111222,
        title="Real Paged",
        photo=types.ChatPhotoEmpty(),
        date=now,
        username="real_paged_chan",
    )

    slices = [
        [
            types.Message(id=5, peer_id=peer, date=now - timedelta(minutes=1), message="Post 5"),
            types.MessageEmpty(id=4, peer_id=None),
            types.Message(id=3, peer_id=peer, date=now - timedelta(minutes=3), message="Post 3"),
        ],
        [
            types.Message(id=2, peer_id=peer, date=now - timedelta(minutes=4), message="Post 2"),
            types.Message(id=1, peer_id=peer, date=now - timedelta(minutes=5), message="Post 1"),
        ],
    ]
    call_trace: list[str] = []
    slept: list[float] = []

    def serve_slices(_req: Any, ordered: bool = False) -> Any:
        _ = ordered
        idx = sum(1 for item in call_trace if item == "rpc")
        call_trace.append("rpc")
        msgs = slices[idx] if idx < len(slices) else []
        fut = _asyncio.get_running_loop().create_future()
        fut.set_result(
            types.messages.ChannelMessages(
                pts=1,
                count=5,
                messages=msgs,
                topics=[],
                chats=[chat],
                users=[],
            )
        )
        return fut

    def record_sleep(delay: float) -> None:
        slept.append(delay)
        call_trace.append("jitter")

    _attach_offline_telethon_transport(real_client, serve_slices)

    res = TelegramCollector(
        engine,
        source,
        BlobStore(_settings(tmp_path)),
        client_factory=lambda _s, _i, _h: real_client,
        now=lambda: now,
        sleep=record_sleep,
    ).run()

    assert res.status == "ok"
    assert res.stats.documents_new == 4
    assert res.stats.skipped_empty == 1
    assert res.stats.pages_fetched == 2
    assert call_trace == ["rpc", "jitter", "rpc"]
    assert len(slept) == 1
    assert JITTER_MIN_SECONDS <= slept[0] <= JITTER_MAX_SECONDS


def test_real_telethon_ban_freeze_auth_and_flood_errors_classified_and_never_retry_looped(
    engine: Engine, tmp_path: Path
) -> None:
    from telethon import errors as te
    from telethon.errors.common import AuthKeyNotFound

    from mi.collectors.telegram import (
        classify_stop_error,
        flood_wait_seconds,
        is_session_password_needed,
    )

    assert is_session_password_needed(te.SessionPasswordNeededError(request=None)) is True
    assert classify_stop_error(te.ChannelPrivateError(request=None)) == (BAN_STOP_STATUS, False)
    assert classify_stop_error(te.ChannelBannedError(request=None)) == (BAN_STOP_STATUS, False)
    assert classify_stop_error(te.UserBannedInChannelError(request=None)) == (
        BAN_STOP_STATUS,
        False,
    )
    assert flood_wait_seconds(te.FrozenMethodInvalidError(request=None)) is None
    assert classify_stop_error(te.FrozenMethodInvalidError(request=None)) == (
        BAN_STOP_STATUS,
        True,
    )
    assert classify_stop_error(te.PeerFloodError(request=None)) == (BAN_STOP_STATUS, True)
    assert classify_stop_error(te.InputUserDeactivatedError(request=None)) == (
        BAN_STOP_STATUS,
        True,
    )
    assert classify_stop_error(te.UserDeactivatedError(request=None)) == (BAN_STOP_STATUS, True)
    assert classify_stop_error(te.UserDeactivatedBanError(request=None)) == (BAN_STOP_STATUS, True)
    assert classify_stop_error(te.PhoneNumberBannedError(request=None)) == (BAN_STOP_STATUS, True)
    assert classify_stop_error(te.ActiveUserRequiredError(request=None)) == (
        AUTH_STOP_STATUS,
        True,
    )
    assert classify_stop_error(AuthKeyNotFound()) == (AUTH_STOP_STATUS, True)
    assert classify_stop_error(te.AuthKeyUnregisteredError(request=None)) == (
        AUTH_STOP_STATUS,
        True,
    )
    assert classify_stop_error(te.AuthKeyDuplicatedError(request=None)) == (
        AUTH_STOP_STATUS,
        True,
    )
    assert classify_stop_error(te.SessionRevokedError(request=None)) == (AUTH_STOP_STATUS, True)

    assert flood_wait_seconds(te.FloodWaitError(request=None, capture=42)) == 42
    assert flood_wait_seconds(te.FloodPremiumWaitError(request=None, capture=35)) == 35
    assert flood_wait_seconds(te.FloodTestPhoneWaitError(request=None, capture=25)) == 25
    assert flood_wait_seconds(te.TakeoutInitDelayError(request=None, capture=300)) == 300
    assert flood_wait_seconds(te.TwoFaConfirmWaitError(request=None, capture=120)) == 120
    assert flood_wait_seconds(te.SlowModeWaitError(request=None, capture=15)) == 15

    # End-to-end scheduler check: ChannelPrivateError (channel-scoped ban), FloodPremiumWaitError
    # (persistent FloodWait deadline), and FrozenMethodInvalidError / PeerFloodError /
    # ActiveUserRequiredError (account-wide stops) are classified properly and never retry-looped.
    _seed_secondary_session(tmp_path)
    now = datetime.now(UTC).replace(microsecond=0)
    # Slug order: 1_priv runs first (channel ban), 2_fprem runs second (75s FloodWait), then after
    # advancing past the 75s deadline 3_frozen runs and triggers an account-wide freeze stop.
    src_priv = add_source(engine, "tg_1_priv", "https://t.me/s/priv_chan", source_type="telegram")
    src_flood_prem = add_source(
        engine, "tg_2_fprem", "https://t.me/s/fprem_chan", source_type="telegram"
    )
    src_frozen = add_source(
        engine, "tg_3_frozen", "https://t.me/s/frozen_chan", source_type="telegram"
    )

    clients = {
        "priv_chan": FakeChannelTelethonClient(error_on_iter=te.ChannelPrivateError(request=None)),
        "fprem_chan": FakeChannelTelethonClient(
            error_on_iter=te.FloodPremiumWaitError(request=None, capture=75)
        ),
        "frozen_chan": FakeChannelTelethonClient(
            error_on_iter=te.FrozenMethodInvalidError(request=None)
        ),
    }

    class MultiplexedClient(FakeChannelTelethonClient):
        def __init__(self, by_chan: dict[str, FakeChannelTelethonClient]) -> None:
            super().__init__()
            self._by_chan = by_chan

        def iter_messages(
            self, entity: str, *, limit: int = 100, offset_id: int = 0, min_id: int = 0
        ) -> Iterable[SimpleNamespace]:
            return self._by_chan[entity.lower()].iter_messages(
                entity, limit=limit, offset_id=offset_id, min_id=min_id
            )

    alerts: list[TelegramAlert] = []
    schedule_day(engine, now.date(), enabled_kinds=["telegram"])
    work(
        engine,
        enabled_kinds=["telegram"],
        settings=_settings(tmp_path),
        telegram_client_factory=lambda _s, _i, _h: MultiplexedClient(clients),
        telegram_alert_hook=alerts.append,
        now=lambda: now,
    )

    with session_factory(engine)() as session:
        st_priv = session.get(TelegramChannelState, src_priv.id)
        st_fprem = session.get(TelegramChannelState, src_flood_prem.id)
        assert st_priv is not None and st_priv.status == BAN_STOP_STATUS
        assert st_priv.stop_reason is not None and not st_priv.stop_reason.startswith("[account]")
        assert st_fprem is not None
        assert st_fprem.flood_wait_until == now + timedelta(seconds=75)
        jobs_by_slug = {
            j.payload["slug"]: j
            for j in session.scalars(select(Job).where(Job.kind == TELEGRAM_JOB_KIND))
        }
        assert jobs_by_slug["tg_1_priv"].state == JobState.BLOCKED
        assert jobs_by_slug["tg_2_fprem"].state == JobState.QUEUED
        assert jobs_by_slug["tg_2_fprem"].run_after == now + timedelta(seconds=75)
        # tg_3_frozen respected the shared-session FloodWait deadline from tg_2_fprem!
        assert jobs_by_slug["tg_3_frozen"].state == JobState.QUEUED
        assert jobs_by_slug["tg_3_frozen"].run_after == now + timedelta(seconds=75)
    assert len(alerts) == 1

    # Advance past the 75s deadline so tg_2_fprem and tg_3_frozen become claimable in queue.
    later = now + timedelta(seconds=76)
    with session_factory(engine)() as session, session.begin():
        for j in session.scalars(
            select(Job).where(Job.kind == TELEGRAM_JOB_KIND, Job.state == JobState.QUEUED)
        ):
            j.run_after = now
    clients["fprem_chan"] = FakeChannelTelethonClient({"fprem_chan": []})
    work(
        engine,
        enabled_kinds=["telegram"],
        settings=_settings(tmp_path),
        telegram_client_factory=lambda _s, _i, _h: MultiplexedClient(clients),
        telegram_alert_hook=alerts.append,
        now=lambda: later,
    )

    with session_factory(engine)() as session:
        st_frozen = session.get(TelegramChannelState, src_frozen.id)
        assert st_frozen is not None and st_frozen.status == BAN_STOP_STATUS
        assert st_frozen.stop_reason is not None and st_frozen.stop_reason.startswith("[account]")
        jobs_by_slug = {
            j.payload["slug"]: j
            for j in session.scalars(select(Job).where(Job.kind == TELEGRAM_JOB_KIND))
        }
        assert jobs_by_slug["tg_2_fprem"].state == JobState.DONE
        assert jobs_by_slug["tg_3_frozen"].state == JobState.BLOCKED
    assert len(alerts) == 2


def test_nul_and_control_characters_sanitized_in_post_text_title_and_forward_origin(
    engine: Engine, tmp_path: Path
) -> None:
    _seed_secondary_session(tmp_path)
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    source = add_source(
        engine,
        "tg_nul_sanitize",
        "https://t.me/s/nul_sanitize_chan",
        source_type="telegram",
        config={
            "channel": "nul_sanitize_chan",
            "language": "ru\x07\u200b",
            "authors": ["Macro\x07Desk\u200b"],
        },
    )

    fwd_info = SimpleNamespace(
        from_name="Ministry\x00of\x07Finance\u202e",
        post_author="Editor\x00\x1bOne",
        date=now - timedelta(hours=2),
        channel_post=12,
        from_id="chan\x00_peer",
    )
    nul_only_in_text_post = make_fake_message(
        200,
        "Pure\x00NUL\x00byte post without surrogates",
        published_at=now - timedelta(hours=2),
    )
    dirty_post = make_fake_message(
        201,
        "Headline\x00with\x07control\u200bchars\ud800!\n\nBody\x00line\x1fwith\x7fpayload.",
        published_at=now - timedelta(hours=1),
        fwd_from=fwd_info,
    )
    control_only_post = make_fake_message(
        202,
        "\x00\x07\u200b\r\n\x1f   ",
        published_at=now - timedelta(minutes=30),
    )
    fake_client = FakeChannelTelethonClient(
        {"nul_sanitize_chan": [nul_only_in_text_post, dirty_post, control_only_post]}
    )

    res = TelegramCollector(
        engine,
        source,
        BlobStore(_settings(tmp_path)),
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()

    assert res.status == "ok", res.error
    assert res.stats.documents_new == 2
    assert res.stats.skipped_empty == 1
    assert res.stats.last_message_id == 202

    with session_factory(engine)() as session:
        docs = {
            d.meta["external_id"]: d
            for d in session.scalars(select(Document).where(Document.source_id == source.id))
        }
        assert set(docs) == {"200", "201"}
        assert docs["200"].clean_text == "PureNULbyte post without surrogates"
        doc = docs["201"]
        assert doc is not None
        assert "\x00" not in doc.clean_text
        assert "\x07" not in doc.clean_text
        assert "\u200b" not in doc.clean_text
        assert "Headlinewithcontrolchars" in doc.title
        assert "Bodylinewithpayload." in doc.clean_text
        assert doc.lang == "ru"
        assert doc.authors == ["MacroDesk"]
        assert doc.meta["forward_origin"]["from_name"] == "MinistryofFinance"
        assert doc.meta["forward_origin"]["post_author"] == "EditorOne"
        assert doc.meta["forward_origin"]["from_id"] == "chan_peer"
        chunks = session.scalars(select(Chunk).where(Chunk.document_id == doc.id)).all()
        assert len(chunks) == 1
        assert "\x00" not in chunks[0].text


def test_per_message_error_isolation_and_sql_parameter_non_leakage(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg.errors
    from sqlalchemy.exc import DataError

    _seed_secondary_session(tmp_path)
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    source = add_source(
        engine,
        "tg_isolation",
        "https://t.me/s/isolation_chan",
        source_type="telegram",
    )

    msgs = [
        make_fake_message(301, "First valid post body", published_at=now - timedelta(hours=4)),
        make_fake_message(
            302,
            "SENSITIVE_UNTRUSTED_BODY_SECRET_TOKEN_999",
            published_at=now - timedelta(hours=3),
        ),
        SimpleNamespace(
            id=303,
            message="Post with corrupt timestamp",
            text="Post with corrupt timestamp",
            date="not-a-valid-date-303",
            edit_date=None,
            views=10,
            fwd_from=None,
        ),
        make_fake_message(304, "Fourth valid post body", published_at=now - timedelta(hours=1)),
    ]
    fake_client = FakeChannelTelethonClient({"isolation_chan": msgs})
    blobs = BlobStore(_settings(tmp_path))

    orig_store = TelegramCollector._store_post
    fail_302 = True

    def flaky_store(self: TelegramCollector, post: Any, *, is_backfill: bool) -> None:
        if fail_302 and post.post_id == 302:
            driver_err = psycopg.errors.CharacterNotInRepertoire(
                "invalid byte sequence for encoding UTF8: SENSITIVE_UNTRUSTED_BODY_SECRET_TOKEN_999"
            )
            raise DataError(
                "INSERT INTO documents (clean_text) VALUES (%(clean_text)s)",
                {"clean_text": post.clean_text},
                driver_err,
            )
        return orig_store(self, post, is_backfill=is_backfill)

    monkeypatch.setattr(TelegramCollector, "_store_post", flaky_store)

    r1 = TelegramCollector(
        engine,
        source,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()

    # Posts 301 and 304 stored despite 302 DB error and 303 parse error; cursor held at 301 so 302 retries.
    assert r1.status == "partial"
    assert r1.stats.documents_new == 2
    assert r1.stats.last_message_id == 301
    assert r1.error is not None
    assert "DataError" in r1.error

    with session_factory(engine)() as session:
        ext_ids = sorted(
            d.meta["external_id"]
            for d in session.scalars(select(Document).where(Document.source_id == source.id))
        )
        assert ext_ids == ["301", "304"]
        st = session.get(TelegramChannelState, source.id)
        cov = session.get(SourceCoverage, source.id)
        assert st is not None and st.last_message_id == 301
        for surface in (
            r1.error or "",
            " ".join(r1.stats.errors),
            st.stop_reason or "",
            (cov.last_error if cov else "") or "",
        ):
            assert "SENSITIVE_UNTRUSTED_BODY_SECRET_TOKEN_999" not in surface
            assert "INSERT INTO documents" not in surface
            assert "[SQL:" not in surface
            assert "[parameters:" not in surface
            assert "not-a-valid-date-303" not in surface

    # Once 302 transient DB error clears, next run ingests 302 and advances cursor past malformed 303 to 304.
    fail_302 = False
    r2 = TelegramCollector(
        engine,
        source,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: now + timedelta(minutes=5),
        sleep=lambda _s: None,
    ).run()
    assert r2.stats.documents_new == 1
    assert r2.stats.last_message_id == 304
    with session_factory(engine)() as session:
        ext_ids = sorted(
            d.meta["external_id"]
            for d in session.scalars(select(Document).where(Document.source_id == source.id))
        )
        assert ext_ids == ["301", "302", "304"]


def test_incremental_edit_lookback_detects_edits_at_and_below_cursor_without_inflating_unchanged(
    engine: Engine, tmp_path: Path
) -> None:
    _seed_secondary_session(tmp_path)
    now = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    source = add_source(
        engine,
        "tg_edit_lookback",
        "https://t.me/s/edit_lookback_chan",
        source_type="telegram",
        config={"channel": "edit_lookback_chan", "edit_lookback": 10},
    )

    initial_msgs = [
        make_fake_message(400, "Old post outside lookback", published_at=now - timedelta(days=5)),
        *[
            make_fake_message(
                pid, f"Original post {pid} content", published_at=now - timedelta(hours=510 - pid)
            )
            for pid in range(500, 506)
        ],
    ]
    fake_client = FakeChannelTelethonClient({"edit_lookback_chan": initial_msgs})
    blobs = BlobStore(_settings(tmp_path))

    r1 = TelegramCollector(
        engine,
        source,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: now,
        sleep=lambda _s: None,
    ).run()
    assert r1.status == "ok"
    assert r1.stats.documents_new == 7
    assert r1.stats.last_message_id == 505

    # Edit post 505 (at saved cursor) with edit_date and post 502 (below cursor) without edit_date.
    edit_ts = now + timedelta(minutes=10)
    updated_msgs = []
    for m in initial_msgs:
        if m.id == 505:
            updated_msgs.append(
                make_fake_message(
                    505,
                    "Edited post 505 content at cursor",
                    published_at=m.date,
                    edit_date=edit_ts,
                    views=2500,
                )
            )
        elif m.id == 502:
            updated_msgs.append(
                make_fake_message(
                    502,
                    "Edited post 502 content below cursor",
                    published_at=m.date,
                    edit_date=None,
                    views=1800,
                )
            )
        else:
            updated_msgs.append(m)
    fake_client.channels["edit_lookback_chan"] = updated_msgs
    fake_client.iter_calls.clear()

    r2 = TelegramCollector(
        engine,
        source,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: edit_ts,
        sleep=lambda _s: None,
    ).run()
    assert r2.status == "ok"
    assert fake_client.iter_calls == [
        {"entity": "edit_lookback_chan", "limit": 100, "offset_id": 0, "min_id": 495}
    ]
    assert r2.stats.documents_new == 0
    assert r2.stats.documents_updated == 2
    assert r2.stats.documents_unchanged == 0
    assert r2.stats.documents_seen == 2
    assert r2.stats.last_message_id == 505

    with session_factory(engine)() as session:
        docs = {
            int(d.meta["external_id"]): d
            for d in session.scalars(select(Document).where(Document.source_id == source.id))
        }
        assert docs[505].content_version == 2
        assert docs[505].edited_at == edit_ts
        assert len(docs[505].meta["revisions"]) == 1
        assert docs[502].content_version == 2
        assert len(docs[502].meta["revisions"]) == 1
        assert docs[504].content_version == 1


def test_interrupted_backfill_checkpoints_and_resumes_from_backfill_floor_id_across_flood_wait(
    engine: Engine, tmp_path: Path
) -> None:
    _seed_secondary_session(tmp_path)
    t0 = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    source = add_source(
        engine,
        "tg_resume_backfill",
        "https://t.me/s/resume_backfill_chan",
        source_type="telegram",
        config={"channel": "resume_backfill_chan", "page_size": 2, "edit_lookback": 2},
    )

    msgs = [
        make_fake_message(100, "Older than 365 days", published_at=t0 - timedelta(days=400)),
        *[
            make_fake_message(
                pid,
                f"Backfill wire post {pid}",
                published_at=t0 - timedelta(days=110 - pid),
            )
            for pid in range(101, 107)
        ],
    ]

    flood_on_offset_103 = True

    def interrupt_on_third_page(_entity: str, _limit: int, offset_id: int, _min_id: int) -> None:
        if flood_on_offset_103 and offset_id == 103:
            raise FakeFloodWaitError(60)

    fake_client = FakeChannelTelethonClient(
        {"resume_backfill_chan": msgs},
        on_iter_callback=interrupt_on_third_page,
    )
    blobs = BlobStore(_settings(tmp_path))
    slept: list[float] = []

    # Run 1: fetches [106, 105] (offset_id=0) and [104, 103] (offset_id=105), then hits FloodWait on offset_id=103.
    r1 = TelegramCollector(
        engine,
        source,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: t0,
        sleep=slept.append,
    ).run()
    assert r1.status == FLOOD_WAIT_STATUS
    assert r1.stats.documents_new == 4

    with session_factory(engine)() as session:
        st1 = session.get(TelegramChannelState, source.id)
        assert st1 is not None
        assert st1.last_message_id == 106
        assert st1.backfill_floor_id == 103
        assert st1.backfill_completed_at is None
        assert st1.flood_wait_until == t0 + timedelta(seconds=60)

    # New post 107 arrives while waiting out the 60s FloodWait.
    flood_on_offset_103 = False
    t1 = t0 + timedelta(seconds=61)
    fake_client.channels["resume_backfill_chan"].append(
        make_fake_message(107, "Breaking post during FloodWait", published_at=t1)
    )
    fake_client.iter_calls.clear()
    slept.clear()

    r2 = TelegramCollector(
        engine,
        source,
        blobs,
        client_factory=lambda _s, _i, _h: fake_client,
        now=lambda: t1,
        sleep=slept.append,
    ).run()
    assert r2.status == "ok", r2.error
    # First RPC of Run 2 MUST resume downward from offset_id=103 (never re-fetching 106..103 from 0),
    # then hit cutoff on offset_id=101, then catch up head at offset_id=0 for post 107!
    assert fake_client.iter_calls[0] == {
        "entity": "resume_backfill_chan",
        "limit": 2,
        "offset_id": 103,
        "min_id": 0,
    }
    assert fake_client.iter_calls[1] == {
        "entity": "resume_backfill_chan",
        "limit": 2,
        "offset_id": 101,
        "min_id": 0,
    }
    assert fake_client.iter_calls[2] == {
        "entity": "resume_backfill_chan",
        "limit": 2,
        "offset_id": 0,
        "min_id": 104,
    }
    # Every page boundary slept 2-5s jitter (including between downward completion and head catch-up).
    assert len(slept) == len(fake_client.iter_calls) - 1
    assert all(JITTER_MIN_SECONDS <= s <= JITTER_MAX_SECONDS for s in slept)

    with session_factory(engine)() as session:
        docs = {
            int(d.meta["external_id"]): d
            for d in session.scalars(select(Document).where(Document.source_id == source.id))
        }
        assert set(docs) == {101, 102, 103, 104, 105, 106, 107}
        assert all(docs[pid].backfill is True for pid in range(101, 107))
        assert docs[107].backfill is False
        st2 = session.get(TelegramChannelState, source.id)
        assert st2 is not None
        assert st2.last_message_id == 107
        assert st2.backfill_floor_id == 101
        assert st2.backfill_completed_at == t1
        assert st2.status == "ok"
        assert st2.flood_wait_until is None


def test_tme_s_fallback_and_public_http_registry_wiring_with_telethon_and_stops(
    engine: Engine, tmp_path: Path
) -> None:
    t0 = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    blobs = BlobStore(_settings(tmp_path))

    # 1. Imported registry source with access_mode='public_http': uses t.me/s/ when no session
    # exists WITHOUT poisoning backfill_completed_at, then uses Telethon once a session is enrolled.
    src_pub = add_source(
        engine,
        "tg_pub_wire",
        "https://t.me/s/pub_wire",
        source_type="telegram",
        config={"access_mode": "public_http"},
    )
    http_hits: list[str] = []

    def serve_preview(post_id: int, text_body: str, chan: str = "pub_wire") -> str:
        return f"""
        <html><body>
          <div class="tgme_widget_message" data-post="{chan}/{post_id}">
            <div class="tgme_widget_message_text">{text_body}</div>
            <span class="tgme_widget_message_views">1.2K</span>
            <time datetime="2026-11-12T10:00:00+00:00"></time>
          </div>
        </body></html>
        """

    r_no_sess = TelegramCollector(
        engine,
        src_pub,
        blobs,
        fallback_http_get=lambda url: (
            http_hits.append(url) or serve_preview(701, "Web preview 701")
        ),
        now=lambda: t0,
        sleep=lambda _s: None,
    ).run()
    assert r_no_sess.status == "ok"
    assert r_no_sess.stats.documents_new == 1
    assert len(http_hits) == 1

    with session_factory(engine)() as session:
        st_pub = session.get(TelegramChannelState, src_pub.id)
        assert st_pub is not None
        assert st_pub.last_message_id is None
        assert st_pub.backfill_floor_id is None
        assert st_pub.backfill_completed_at is None

    # Enroll secondary Telethon session: public_http row now uses Telethon and performs 365d backfill!
    _seed_secondary_session(tmp_path)
    telethon_pub_client = FakeChannelTelethonClient(
        {
            "pub_wire": [
                make_fake_message(
                    650, "Historical post 100d ago", published_at=t0 - timedelta(days=100)
                ),
                make_fake_message(
                    701, "Web preview 701", published_at=datetime(2026, 11, 12, 10, 0, tzinfo=UTC)
                ),
                make_fake_message(702, "New MTProto post 702", published_at=t0),
            ]
        }
    )
    http_hits.clear()
    t1 = t0 + timedelta(minutes=5)
    r_with_sess = TelegramCollector(
        engine,
        src_pub,
        blobs,
        client_factory=lambda _s, _i, _h: telethon_pub_client,
        fallback_http_get=lambda url: http_hits.append(url) or "",
        now=lambda: t1,
        sleep=lambda _s: None,
    ).run()
    assert r_with_sess.status == "ok"
    assert http_hits == []
    assert telethon_pub_client.connect_calls == 1
    assert r_with_sess.stats.documents_new == 2  # 650 + 702 (701 already stored)

    with session_factory(engine)() as session:
        st_pub2 = session.get(TelegramChannelState, src_pub.id)
        assert st_pub2 is not None
        assert st_pub2.last_message_id == 702
        assert st_pub2.backfill_floor_id == 650
        assert st_pub2.backfill_completed_at == t1

    # 2. telegram_mtproto with tme_s_fallback=True falls back on live & persisted FloodWait
    # while preserving flood_wait_until in telegram_channel_state.
    src_fb = add_source(
        engine,
        "tg_mtproto_fb",
        "https://t.me/s/fb_chan",
        source_type="telegram",
        config={"access_mode": "telegram_mtproto", "tme_s_fallback": True},
    )
    flood_client = FakeChannelTelethonClient(error_on_iter=FakeFloodWaitError(90))
    t2 = t1 + timedelta(minutes=5)
    r_fb1 = TelegramCollector(
        engine,
        src_fb,
        blobs,
        client_factory=lambda _s, _i, _h: flood_client,
        fallback_http_get=lambda url: (
            http_hits.append(url) or serve_preview(801, "Fallback during FloodWait 801", "fb_chan")
        ),
        now=lambda: t2,
        sleep=lambda _s: None,
    ).run()
    assert r_fb1.status == "ok"
    assert r_fb1.stats.documents_new == 1
    assert flood_client.connect_calls == 1
    assert http_hits == ["https://t.me/s/fb_chan"]

    with session_factory(engine)() as session:
        st_fb = session.get(TelegramChannelState, src_fb.id)
        assert st_fb is not None
        assert st_fb.flood_wait_until == t2 + timedelta(seconds=90)
        assert st_fb.last_message_id is None
        assert st_fb.backfill_floor_id is None

    # Follow-up visit 10s later (still inside 90s FloodWait) skips Telethon and uses t.me/s/.
    t3 = t2 + timedelta(seconds=10)
    r_fb2 = TelegramCollector(
        engine,
        src_fb,
        blobs,
        client_factory=lambda _s, _i, _h: flood_client,
        fallback_http_get=lambda url: (
            http_hits.append(url) or serve_preview(802, "Fallback during FloodWait 802", "fb_chan")
        ),
        now=lambda: t3,
        sleep=lambda _s: None,
    ).run()
    assert r_fb2.status == "ok"
    assert r_fb2.stats.documents_new == 1
    assert flood_client.connect_calls == 1  # did NOT reconnect during active FloodWait!
    with session_factory(engine)() as session:
        st_fb2 = session.get(TelegramChannelState, src_fb.id)
        assert st_fb2 is not None
        assert st_fb2.flood_wait_until == t2 + timedelta(seconds=90)
        assert st_fb2.last_message_id is None
        assert st_fb2.backfill_floor_id is None

    # 3. Account-wide MTProto stop does NOT block public_http / tme_s_fallback sources.
    src_strict = add_source(
        engine,
        "tg_strict_mtproto",
        "https://t.me/s/strict_chan",
        source_type="telegram",
        config={"access_mode": "telegram_mtproto", "tme_s_fallback": False},
    )
    t4 = t2 + timedelta(seconds=100)
    ban_acct_client = FakeChannelTelethonClient(
        error_on_iter=UserDeactivatedBanError("account deactivated")
    )
    r_strict = TelegramCollector(
        engine,
        src_strict,
        blobs,
        client_factory=lambda _s, _i, _h: ban_acct_client,
        now=lambda: t4,
        sleep=lambda _s: None,
    ).run()
    assert r_strict.status == BAN_STOP_STATUS
    assert r_strict.stopped is True

    r_pub_under_ban = TelegramCollector(
        engine,
        src_pub,
        blobs,
        client_factory=lambda _s, _i, _h: ban_acct_client,
        fallback_http_get=lambda url: (
            http_hits.append(url) or serve_preview(703, "Public preview during MTProto ban 703")
        ),
        now=lambda: t4 + timedelta(seconds=5),
        sleep=lambda _s: None,
    ).run()
    assert r_pub_under_ban.status == "ok"
    assert r_pub_under_ban.stats.documents_new == 1
    assert ban_acct_client.connect_calls == 1  # src_pub skipped stopped MTProto session!
    with session_factory(engine)() as session:
        st_strict = session.get(TelegramChannelState, src_strict.id)
        assert st_strict is not None and st_strict.status == BAN_STOP_STATUS


def test_telegram_login_recovers_account_ban_requeues_blocked_jobs_and_avoids_coverage_inflation(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.collectors.test_telegram_session import (
        FAKE_CODE,
        FAKE_PHONE,
        FakeLoginTelethonClient,
    )

    _seed_secondary_session(tmp_path, user_id=777001)
    day1 = date(2026, 11, 12)
    day2 = date(2026, 11, 13)
    t_day1 = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    t_day2 = datetime(2026, 11, 13, 12, 0, tzinfo=UTC)

    src_chan = add_source(
        engine, "tg_1_chan_ban", "https://t.me/s/chan_ban_only", source_type="telegram"
    )
    src_acct = add_source(
        engine, "tg_2_acct_ban", "https://t.me/s/acct_ban_chan", source_type="telegram"
    )

    class BanMultiplexClient(FakeChannelTelethonClient):
        def iter_messages(
            self, entity: str, *, limit: int = 100, offset_id: int = 0, min_id: int = 0
        ) -> Iterable[SimpleNamespace]:
            _ = (limit, offset_id, min_id)
            if entity.lower() == "chan_ban_only":
                raise ChannelBannedError("banned from channel")
            raise UserDeactivatedBanError("secondary account banned")

    # Day 1: both channels hit stops (1 channel-scoped, 1 account-wide) -> jobs BLOCKED, failures=1.
    schedule_day(engine, day1, enabled_kinds=["telegram"])
    work(
        engine,
        enabled_kinds=["telegram"],
        settings=_settings(tmp_path),
        telegram_client_factory=lambda _s, _i, _h: BanMultiplexClient(),
        now=lambda: t_day1,
    )
    with session_factory(engine)() as session:
        cov1_acct = session.get(SourceCoverage, src_acct.id)
        cov1_chan = session.get(SourceCoverage, src_chan.id)
        assert cov1_acct is not None and cov1_acct.consecutive_failures == 1
        assert cov1_chan is not None and cov1_chan.consecutive_failures == 1

    # Day 2 while still stopped: jobs park BLOCKED immediately WITHOUT inflating consecutive_failures!
    schedule_day(engine, day2, enabled_kinds=["telegram"])
    work(
        engine,
        enabled_kinds=["telegram"],
        settings=_settings(tmp_path),
        telegram_client_factory=lambda _s, _i, _h: BanMultiplexClient(),
        now=lambda: t_day2,
    )
    with session_factory(engine)() as session:
        cov2_acct = session.get(SourceCoverage, src_acct.id)
        cov2_chan = session.get(SourceCoverage, src_chan.id)
        assert cov2_acct is not None and cov2_acct.consecutive_failures == 1
        assert cov2_chan is not None and cov2_chan.consecutive_failures == 1
        day2_jobs = {
            j.payload["slug"]: j
            for j in session.scalars(
                select(Job).where(
                    Job.kind == TELEGRAM_JOB_KIND, Job.payload["day"].astext == day2.isoformat()
                )
            )
        }
        assert day2_jobs["tg_1_chan_ban"].state == JobState.BLOCKED
        assert day2_jobs["tg_2_acct_ban"].state == JobState.BLOCKED

    # Operator enrolls a NEW secondary account (user_id=888002 != 777001) via `mi collect telegram-login`.
    monkeypatch.setenv("MI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MI_ALLOW_ANY_DATA_ROOT", "1")
    monkeypatch.setenv("MI_TELEGRAM_API_ID", str(FAKE_API_ID))
    monkeypatch.setenv("MI_TELEGRAM_API_HASH", FAKE_API_HASH)
    monkeypatch.setenv("MI_PG_DSN", engine.url.render_as_string(hide_password=False))
    new_login_client = FakeLoginTelethonClient(user_id=888002, username="fresh_secondary")
    monkeypatch.setattr(
        "mi.collectors.telegram.login.default_telethon_client_factory",
        lambda _s, _i, _h: new_login_client,
    )

    get_settings.cache_clear()
    runner = CliRunner()
    try:
        login_res = runner.invoke(
            app, ["collect", "telegram-login"], input=f"y\n{FAKE_PHONE}\n{FAKE_CODE}\n"
        )
    finally:
        get_settings.cache_clear()
    assert login_res.exit_code == 0, login_res.output

    # [account] ban on src_acct is cleared and its Day 2 blocked job is requeued; channel ban on src_chan stays.
    with session_factory(engine)() as session:
        st_acct = session.get(TelegramChannelState, src_acct.id)
        st_chan = session.get(TelegramChannelState, src_chan.id)
        assert st_acct is not None and st_acct.status == "ok"
        assert st_chan is not None and st_chan.status == BAN_STOP_STATUS
        day2_jobs = {
            j.payload["slug"]: j
            for j in session.scalars(
                select(Job).where(
                    Job.kind == TELEGRAM_JOB_KIND, Job.payload["day"].astext == day2.isoformat()
                )
            )
        }
        assert day2_jobs["tg_2_acct_ban"].state == JobState.QUEUED
        assert day2_jobs["tg_1_chan_ban"].state == JobState.BLOCKED

    # Draining queue immediately collects src_acct on the new secondary session!
    good_client = FakeChannelTelethonClient(
        {"acct_ban_chan": [make_fake_message(901, "Recovered post 901", published_at=t_day2)]},
        user_id=888002,
    )
    work(
        engine,
        enabled_kinds=["telegram"],
        settings=_settings(tmp_path),
        telegram_client_factory=lambda _s, _i, _h: good_client,
        now=lambda: t_day2 + timedelta(minutes=5),
    )
    with session_factory(engine)() as session:
        day2_acct_job = session.scalar(
            select(Job).where(
                Job.kind == TELEGRAM_JOB_KIND,
                Job.payload["day"].astext == day2.isoformat(),
                Job.payload["slug"].astext == "tg_2_acct_ban",
            )
        )
        assert day2_acct_job is not None and day2_acct_job.state == JobState.DONE

    # Explicit `--reset-banned` also clears channel-scoped bans and requeues src_chan's blocked job.
    get_settings.cache_clear()
    try:
        login_res_2 = runner.invoke(
            app,
            ["collect", "telegram-login", "--reset-banned"],
            input=f"y\n{FAKE_PHONE}\n{FAKE_CODE}\n",
        )
    finally:
        get_settings.cache_clear()
    assert login_res_2.exit_code == 0, login_res_2.output
    with session_factory(engine)() as session:
        st_chan2 = session.get(TelegramChannelState, src_chan.id)
        assert st_chan2 is not None and st_chan2.status == "ok"
        day2_chan_job = session.scalar(
            select(Job).where(
                Job.kind == TELEGRAM_JOB_KIND,
                Job.payload["day"].astext == day2.isoformat(),
                Job.payload["slug"].astext == "tg_1_chan_ban",
            )
        )
        assert day2_chan_job is not None and day2_chan_job.state == JobState.QUEUED
