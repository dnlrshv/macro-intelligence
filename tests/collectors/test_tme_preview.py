"""The shared t.me/s preview parser, on a synthetic page with the live markup (no network)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from mi.collectors.telegram.collector import normalize_telethon_message, parse_tme_s_html
from mi.collectors.telegram.preview import (
    _previous_page_url,
    _TelegramFeedError,
    parse_channel_posts,
    parse_preview_page,
)
from mi.collectors.telegram.tme_preview import parse_compact_count, parse_preview_messages

PAGE = (Path(__file__).parents[1] / "fixtures" / "telegram" / "preview_page.html").read_text(
    encoding="utf-8"
)
URL = "https://t.me/s/synth_news?before=508"


def _by_id() -> dict[int, object]:
    return {m.post_id: m for m in parse_preview_messages(PAGE, "synth_news")}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("850", 850),
        ("1.2K", 1200),
        ("14.2K", 14200),
        ("1.15K", 1150),
        ("3.4M", 3_400_000),
        ("1,234", 1234),
        ("2B", 2_000_000_000),
        ("", None),
        (None, None),
        ("n/a", None),
    ],
)
def test_compact_counts_parse_to_integers(raw: str | None, expected: int | None) -> None:
    assert parse_compact_count(raw) == expected


def test_parser_reads_every_post_field_the_preview_exposes() -> None:
    posts = _by_id()
    assert sorted(posts) == [501, 502, 503, 504, 506, 507]

    edited = posts[501]
    assert edited.datetime_raw == "2017-11-09T10:15:42+00:00"
    assert edited.edited is True
    assert edited.views == 1200 and edited.views_raw == "1.2K"
    assert edited.media == ("photo",)
    # The outbound link is kept (Telegram's double-escaped query fixed); #hashtag search is not.
    assert edited.links == ("https://example.com/press/rate?utm_source=telegram&utm_medium=post",)
    assert edited.text.splitlines() == [
        "💥#RATES",
        "Central bank: key rate held at 16%, statement here.",
        "Second paragraph.",
    ]

    forwarded = posts[502]
    assert forwarded.edited is False
    assert forwarded.views == 3_400_000 and forwarded.views_raw == "3.4M"
    assert forwarded.forward == {
        "from_name": "Synth Wire",
        "from_url": "https://t.me/SynthWire/23990",
        "from_channel": "SynthWire",
        "channel_post": 23990,
    }
    # A media_not_supported_cont fallback next to text is not the post's media.
    assert forwarded.media == ()

    reply = posts[503]
    assert reply.reply_to_id == 501 and reply.reply_to_url == "https://t.me/synth_news/501"
    assert reply.text == "Follow-up: the decision was unanimous."  # no quoted reply text
    assert reply.views == 850

    album = posts[504]
    assert album.text == "Album caption appears once.\n@synth_news"  # nested text blocks once
    assert album.media == ("album", "photo")
    assert album.views == 14200

    media_only = posts[506]
    assert media_only.text == "" and not media_only.has_text
    assert media_only.media == ("unsupported",)

    preview = posts[507]
    assert preview.links == ("https://t.me/other_chan/42",)
    assert preview.views == 150_000
    assert preview.datetime_raw == "2017-11-09T15:22:31+00:00"  # not the video duration <time>


def test_metadata_omits_absent_fields_and_never_invents_edit_or_forward_times() -> None:
    posts = _by_id()
    assert posts[501].metadata() == {
        "views": 1200,
        "views_raw": "1.2K",
        "edited": True,
        "links": ["https://example.com/press/rate?utm_source=telegram&utm_medium=post"],
        "media": ["photo"],
    }
    meta = posts[502].metadata()
    assert meta["forward_origin"]["channel_post"] == 23990
    assert not {"edit_date", "edited_at", "edited"} & set(meta)
    assert "date" not in meta["forward_origin"]


def test_hidden_forward_sender_still_marks_the_post_as_forwarded() -> None:
    html = PAGE.replace(
        '<a class="tgme_widget_message_forwarded_from_name" href="https://t.me/SynthWire/23990">'
        '<span dir="auto">Synth Wire</span></a>',
        '<span class="tgme_widget_message_forwarded_from_name"><span dir="auto"></span></span>',
    )
    assert _by_id_from(html)[502].forward == {"from_name": None}


def _by_id_from(html: str) -> dict[int, object]:
    return {m.post_id: m for m in parse_preview_messages(html, "synth_news")}


def test_channel_posts_keep_text_posts_and_skip_media_only() -> None:
    started = datetime(2026, 11, 27, tzinfo=UTC)
    posts = parse_channel_posts(
        PAGE, "synth_news", requested_url=URL, final_url=URL, started=started
    )
    assert [p.post_id for p, _, _ in posts] == ["501", "502", "503", "504", "507"]
    first, confidence, raw = posts[0]
    assert first.published_at == datetime(2017, 11, 9, 10, 15, 42, tzinfo=UTC)
    assert confidence.value == "high" and raw == "2017-11-09T10:15:42+00:00"
    assert first.source_url == "https://t.me/synth_news/501"
    assert first.metadata["views"] == 1200 and first.metadata["edited"] is True
    # The page itself still reports the media-only post for run statistics.
    page = parse_preview_page(PAGE, "synth_news", requested_url=URL, final_url=URL)
    assert [m.post_id for m in page if not m.has_text] == [506]


def test_mtproto_fallback_reads_the_same_parser_in_its_legacy_record_shape() -> None:
    records = parse_tme_s_html(PAGE, "synth_news")
    assert [r["id"] for r in records] == [507, 504, 503, 502, 501]
    assert records[3] == {
        "id": 502,
        "date": "2017-11-09T11:00:00+00:00",
        "text": "Forwarded wire item about bond yields.",
        "views": 3_400_000,
        "fwd_from": {"from_name": "Synth Wire"},
    }
    reply = normalize_telethon_message(records[2], channel="synth_news")
    assert reply is not None and reply.clean_text == "Follow-up: the decision was unanimous."


def test_older_page_cursor_ignores_the_newer_page_link_and_must_decrease() -> None:
    assert _previous_page_url(PAGE, URL) == "https://t.me/s/synth_news?before=501"
    # The channel's first page has only the ?after= link: the walk ends there.
    first_page = PAGE.replace('href="/s/synth_news?before=501"', 'href="/s/synth_news?after=1"')
    assert _previous_page_url(first_page, URL) is None
    # A caller that cannot tell the first page from a lost link gets an error, not the end.
    with pytest.raises(_TelegramFeedError, match="only a newer-page link"):
        _previous_page_url(first_page, URL, end_ok=False)
    no_links = first_page.replace("tme_messages_more", "unrelated_more")
    assert _previous_page_url(no_links, URL, end_ok=False) is None
    with pytest.raises(_TelegramFeedError, match="did not move"):
        _previous_page_url(PAGE, "https://t.me/s/synth_news?before=501")
    with pytest.raises(_TelegramFeedError, match="left the channel"):
        _previous_page_url(
            PAGE.replace('href="/s/synth_news?before=501"', 'href="/s/elsewhere?before=1"'), URL
        )


def test_a_textless_twin_never_hides_a_post_with_text() -> None:
    twin = '<div class="tgme_widget_message_reply" data-post="synth_news/503"></div>'
    html = PAGE.replace("<section", twin + "<section", 1)
    reply = _by_id_from(html)[503]
    assert reply.text == "Follow-up: the decision was unanimous."
    # Classless minimal pages (recorded fixtures) still parse, first text wins on collisions.
    minimal = (
        '<div data-post="synth_news/9"></div>'
        '<div data-post="synth_news/9"><div class="tgme_widget_message_text">B</div></div>'
        '<div data-post="synth_news/8"><div class="tgme_widget_message_text">A</div></div>'
    )
    assert [(m.post_id, m.text) for m in parse_preview_messages(minimal, "synth_news")] == [
        (9, "B"),
        (8, "A"),
    ]
