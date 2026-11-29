"""The one parser for public ``https://t.me/s/<channel>`` web preview pages.

Both the public-preview collector (:mod:`mi.collectors.telegram.preview`, daily and full-history
walks) and the MTProto collector's ``t.me/s`` fallback (:func:`parse_tme_s_html`) read pages
through :func:`parse_preview_messages`, so the two paths see the same posts, text and metadata.

The preview exposes less than MTProto: no edit time (only an "edited" marker), no forward time
and only abbreviated view counts ("1.2K"). Nothing here invents a missing value.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup, Tag

from mi.importers.custom import html_to_text

_TEXT = "tgme_widget_message_text"
_REPLY = "tgme_widget_message_reply"
_TME_HOSTS = frozenset({"t.me", "www.t.me", "telegram.me", "www.telegram.me"})
_POST_PATH_RE = re.compile(r"^/(?:s/)?([A-Za-z0-9_]{3,64})/(\d+)/?$")
_COUNT_RE = re.compile(r"^(\d+(?:\.\d+)?)([KMB]?)$")
_COUNT_SCALE = {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}
# "edited" in the English preview; "изменено" when Telegram serves the Russian locale.
_EDITED_MARKERS = ("edited", "изменено")
# Media markers in the post body, in output order. Link-preview media are not the post's own.
_MEDIA_SELECTORS: tuple[tuple[str, str], ...] = (
    ("album", ".tgme_widget_message_grouped_wrap"),
    ("photo", ".tgme_widget_message_photo_wrap"),
    ("video", ".tgme_widget_message_video_player, .tgme_widget_message_video_wrap"),
    ("round_video", ".tgme_widget_message_roundvideo_player"),
    ("voice", ".tgme_widget_message_voice_player"),
    ("document", ".tgme_widget_message_document"),
    ("poll", ".tgme_widget_message_poll"),
    ("sticker", ".tgme_widget_message_sticker_wrap"),
    ("location", ".tgme_widget_message_location_wrap"),
    ("unsupported", ".message_media_not_supported"),
)


@dataclass(frozen=True)
class PreviewMessage:
    """One ``[data-post]`` widget of a preview page, as published (no derived values)."""

    post_id: int
    datetime_raw: str | None  # the post's own ``time[datetime]``, verbatim
    text: str  # cleaned message text (reply quotes excluded); "" for media-only posts
    edited: bool
    views: int | None
    views_raw: str | None
    forward: dict[str, Any] | None
    reply_to_id: int | None  # an earlier post of the same channel
    reply_to_url: str | None
    links: tuple[str, ...]
    media: tuple[str, ...]

    @property
    def has_text(self) -> bool:
        return bool(self.text)

    def metadata(self) -> dict[str, Any]:
        """Document ``meta`` fields for this post; absent values are omitted, not nulled."""
        meta: dict[str, Any] = {}
        if self.views is not None:
            meta["views"] = self.views
        if self.views_raw:
            meta["views_raw"] = self.views_raw
        if self.edited:
            meta["edited"] = True
        if self.forward:
            meta["forward_origin"] = dict(self.forward)
        if self.reply_to_id is not None:
            meta["reply_to_id"] = self.reply_to_id
        if self.reply_to_url:
            meta["reply_to_url"] = self.reply_to_url
        if self.links:
            meta["links"] = list(self.links)
        if self.media:
            meta["media"] = list(self.media)
        return meta


def parse_compact_count(raw: str | None) -> int | None:
    """``"850"`` -> 850, ``"14.2K"`` -> 14200, ``"3.4M"`` -> 3400000; ``None`` if unreadable."""
    if not raw:
        return None
    cleaned = raw.replace(",", "").replace("\xa0", "").replace(" ", "").strip().upper()
    match = _COUNT_RE.match(cleaned)
    if match is None:
        return None
    return round(float(match.group(1)) * _COUNT_SCALE[match.group(2)])


def _in_reply(el: Tag) -> bool:
    return el.find_parent(class_=_REPLY) is not None


def _owner_post_id(raw: str, channel: str) -> int | None:
    owner, _, raw_id = raw.strip().rpartition("/")
    if owner.strip().lstrip("@").lower() != channel.lower() or not raw_id.isdigit():
        return None
    post_id = int(raw_id)
    return post_id if post_id > 0 else None


def tme_post_ref(url: str | None) -> tuple[str, int] | None:
    """``(channel, post_id)`` of a ``https://t.me/<channel>/<id>`` link, else ``None``."""
    if not url:
        return None
    parts = urlsplit(url)
    if (parts.hostname or "").lower() not in _TME_HOSTS:
        return None
    match = _POST_PATH_RE.match(parts.path)
    if match is None:
        return None
    return match.group(1), int(match.group(2))


def _href(el: Tag | None, base_url: str) -> str | None:
    if el is None or not el.get("href"):
        return None
    raw = str(el["href"]).strip()
    # Telegram double-escapes query separators in post links ("&amp;amp;").
    target = urljoin(base_url, html.unescape(raw) if "&amp;" in raw else raw)
    return target if urlsplit(target).scheme in {"http", "https"} else None


def _top_level_text_elements(widget: Tag) -> list[Tag]:
    """Message text blocks, without reply quotes; a block nested in another counts once."""
    return [
        el
        for el in widget.select(f".{_TEXT}")
        if not _in_reply(el) and el.find_parent(class_=_TEXT) is None
    ]


def _post_time(widget: Tag) -> str | None:
    candidates = widget.select(".tgme_widget_message_date time[datetime]") or widget.select(
        "time[datetime]"
    )
    for time_el in candidates:
        if _in_reply(time_el):
            continue
        raw = str(time_el.get("datetime") or "").strip()
        if raw:
            return raw
    return None


def _edited(widget: Tag) -> bool:
    for meta in widget.select(".tgme_widget_message_meta"):
        if _in_reply(meta):
            continue
        own = " ".join(
            str(part)
            for part in meta.find_all(string=True)
            if part.find_parent(class_="tgme_widget_message_date") is None
        ).lower()
        if any(marker in own for marker in _EDITED_MARKERS):
            return True
    return False


def _forward(widget: Tag, base_url: str) -> dict[str, Any] | None:
    block = next(
        (el for el in widget.select(".tgme_widget_message_forwarded_from") if not _in_reply(el)),
        None,
    )
    if block is None:
        return None
    name_el = block.select_one(".tgme_widget_message_forwarded_from_name")
    name = " ".join(name_el.get_text(" ", strip=True).split()) if name_el is not None else ""
    link_el = (
        name_el if name_el is not None and name_el.name == "a" else block.select_one("a[href]")
    )
    url = _href(link_el, base_url)
    info: dict[str, Any] = {}
    if name:
        info["from_name"] = name
    if url:
        info["from_url"] = url
        ref = tme_post_ref(url)
        if ref is not None:
            info["from_channel"], info["channel_post"] = ref
        elif (parts := urlsplit(url)).hostname in _TME_HOSTS and parts.path.strip("/"):
            info["from_channel"] = parts.path.strip("/").split("/", 1)[0]
    # A hidden or deleted sender still marks the post as forwarded.
    return info or {"from_name": None}


def _links(text_els: list[Tag], widget: Tag, channel: str, base_url: str) -> tuple[str, ...]:
    found: list[str] = []
    anchors = [a for el in text_els for a in el.select("a[href]")]
    anchors += [
        a for a in widget.select("a.tgme_widget_message_link_preview[href]") if not _in_reply(a)
    ]
    for anchor in anchors:
        url = _href(anchor, base_url)
        if url is None:
            continue
        parts = urlsplit(url)
        # Hashtag/cashtag search inside the preview itself is navigation, not an outbound link.
        if (
            (parts.hostname or "").lower() in _TME_HOSTS
            and parts.path.rstrip("/").lower() == f"/s/{channel.lower()}"
            and parts.query.startswith("q=")
        ):
            continue
        if url not in found:
            found.append(url)
    return tuple(found)


def _media(widget: Tag) -> tuple[str, ...]:
    kinds = []
    for kind, selector in _MEDIA_SELECTORS:
        # ``media_not_supported_cont`` is the alternative rendering of a post that has text
        # (shown to clients without some feature, e.g. custom emoji), not the post's media.
        if any(
            not _in_reply(el) and el.find_parent(class_="media_not_supported_cont") is None
            for el in widget.select(selector)
        ):
            kinds.append(kind)
    return tuple(kinds)


def page_post_ids(raw_html: str | BeautifulSoup, channel: str) -> list[int]:
    """Every post id of ``channel`` on the page, text or not, in page order."""
    soup = raw_html if isinstance(raw_html, BeautifulSoup) else BeautifulSoup(raw_html, "lxml")
    ids = []
    for widget in soup.select("[data-post]"):
        post_id = _owner_post_id(str(widget.get("data-post") or ""), channel)
        if post_id is not None:
            ids.append(post_id)
    return ids


def has_channel_chrome(soup: BeautifulSoup) -> bool:
    return soup.select_one(".tgme_channel_info, .tgme_page_title, .tgme_header") is not None


def _widgets(soup: BeautifulSoup) -> list[Tag]:
    """Post widgets: the ``.tgme_widget_message`` elements where the page has them (live
    markup), else every ``[data-post]`` element (minimal recorded/synthetic pages)."""
    return soup.select(".tgme_widget_message[data-post]") or soup.select("[data-post]")


def _message(widget: Tag, post_id: int, channel: str, base: str) -> PreviewMessage:
    text_els = _top_level_text_elements(widget)
    text = html_to_text("\n".join(el.decode_contents() for el in text_els)) if text_els else ""
    views_el = next(
        (el for el in widget.select(".tgme_widget_message_views") if not _in_reply(el)), None
    )
    views_raw = views_el.get_text(strip=True) if views_el is not None else None
    reply_url = _href(widget.select_one(f"a.{_REPLY}[href]"), base)
    reply_ref = tme_post_ref(reply_url)
    return PreviewMessage(
        post_id=post_id,
        datetime_raw=_post_time(widget),
        text="\n".join(line.strip() for line in text.splitlines() if line.strip()),
        edited=_edited(widget),
        views=parse_compact_count(views_raw),
        views_raw=views_raw or None,
        forward=_forward(widget, base),
        reply_to_id=(
            reply_ref[1]
            if reply_ref is not None and reply_ref[0].lower() == channel.lower()
            else None
        ),
        reply_to_url=reply_url,
        links=_links(text_els, widget, channel, base),
        media=_media(widget),
    )


def parse_preview_messages(
    raw_html: str | BeautifulSoup, channel: str, *, base_url: str | None = None
) -> list[PreviewMessage]:
    """All of ``channel``'s posts on a preview page, one per id, in page order.

    When an id occurs more than once the first element with text wins, so a textless twin
    (an embedded or repeated widget) cannot hide a post. Media-only and service posts are
    returned too, with ``text == ""``; callers decide.
    """
    soup = raw_html if isinstance(raw_html, BeautifulSoup) else BeautifulSoup(raw_html, "lxml")
    base = base_url or f"https://t.me/s/{channel}"
    by_id: dict[int, PreviewMessage] = {}
    for widget in _widgets(soup):
        post_id = _owner_post_id(str(widget.get("data-post") or ""), channel)
        if post_id is None:
            continue
        current = by_id.get(post_id)
        if current is not None and current.has_text:
            continue
        message = _message(widget, post_id, channel, base)
        if current is None or message.has_text:
            by_id[post_id] = message  # a replacement keeps the first occurrence's position
    return list(by_id.values())
