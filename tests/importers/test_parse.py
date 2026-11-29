"""Record parsing and rendering (no database)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mi.importers import custom
from mi.importers.custom import (
    ImportSourceError,
    SourceContext,
    parse_utc,
    read_posts,
    render_html,
    sponsr_post,
    telegram_channel,
    telegram_post,
    write_blob,
)
from tests.importers.helpers import FIXTURES

SPONSR = SourceContext(
    slug="s",
    fmt="sponsr",
    url="https://sponsr.ru/crimsonanalytics/",
    language="ru",
    authors=["A"],
)
TELEGRAM = SourceContext(
    slug="t",
    fmt="telegram",
    url="https://t.me/s/ProfitKing",
    language="ru",
    authors=["A"],
    telegram_channel="ProfitKing",
)


def _counts() -> dict[str, int]:
    return dict.fromkeys(("seen", "invalid", "empty", "rejected"), 0)


def test_parse_utc_naive_is_utc_and_aware_is_converted() -> None:
    assert parse_utc("2025-03-04T09:30:00") == datetime(2025, 3, 4, 9, 30, tzinfo=UTC)
    assert parse_utc("2025-03-04T09:30:00+03:00") == datetime(2025, 3, 4, 6, 30, tzinfo=UTC)
    assert parse_utc("2025-03-04T09:30:00+03:00").utcoffset().total_seconds() == 0
    assert parse_utc("2025-03-04T09:30:00Z") == datetime(2025, 3, 4, 9, 30, tzinfo=UTC)
    with pytest.raises(ValueError):
        parse_utc("yesterday")


def test_sponsr_post_normalises_record() -> None:
    post = sponsr_post(
        {
            "id": 5,
            "date": "2025-03-04T09:30:00",
            "title": "  T  ",
            "available": True,
            "html": "<p>x</p>",
            "url": "https://sponsr.ru/crimsonanalytics/5/",
            "tags": ["a"],
            "views": 3,
            "level_id": 1,
            "updated_at": "u",
            "content_type": "post",
        },
        SPONSR,
    )
    assert post is not None
    assert post.post_id == "5"
    assert post.title == "T"
    assert post.body_html == "<p>x</p>"  # preserved verbatim
    assert post.source_url == "https://sponsr.ru/crimsonanalytics/5/"
    assert post.published_at == datetime(2025, 3, 4, 9, 30, tzinfo=UTC)
    assert post.metadata["tags"] == ["a"]
    assert post.metadata["original_updated_at"] == "u"


@pytest.mark.parametrize(
    "overrides",
    [{"available": False}, {"available": None}, {"html": ""}, {"html": " \n\t"}, {"html": None}],
)
def test_sponsr_unavailable_or_blank_is_skipped(overrides: dict[str, object]) -> None:
    record = {
        "id": 1,
        "date": "2025-01-01T00:00:00",
        "available": True,
        "html": "<p>x</p>",
        "url": "https://sponsr.ru/crimsonanalytics/1/",
        **overrides,
    }
    assert sponsr_post(record, SPONSR) is None


def test_telegram_post_title_paragraphs_url_and_escaping() -> None:
    post = telegram_post(
        {
            "id": "0104",
            "date": "2026-02-12T14:36:27+00:00",
            "views": "1K",
            "text": " a <b>&</b>\n\n  b \n",
        },
        TELEGRAM,
    )
    assert post is not None
    assert post.post_id == "104"  # canonical decimal string
    assert post.title == "a <b>&</b>"
    assert post.body_html == "<p>a &lt;b&gt;&amp;&lt;/b&gt;</p>\n<p>b</p>"
    assert post.source_url == "https://t.me/ProfitKing/104"
    assert post.clean_text == "a <b>&</b>\nb"


def test_telegram_title_truncated_to_200_chars() -> None:
    post = telegram_post(
        {"id": 1, "date": "2026-01-01T00:00:00", "text": "Я" * 300 + "\nx"}, TELEGRAM
    )
    assert post is not None
    assert post.title == "Я" * 200


@pytest.mark.parametrize("text", ["", "   \n\t "])
def test_telegram_blank_text_is_skipped(text: str) -> None:
    assert telegram_post({"id": 1, "date": "2026-01-01T00:00:00", "text": text}, TELEGRAM) is None


def test_telegram_channel_comes_from_registered_source_url() -> None:
    assert telegram_channel("https://t.me/s/ProfitKing") == "ProfitKing"
    assert telegram_channel("https://t.me/s/ProfitKing/") == "ProfitKing"
    for bad in (None, "", "https://t.me/ProfitKing", "https://example.com/s/x", "https://t.me/s/"):
        with pytest.raises(ImportSourceError):
            telegram_channel(bad)


def test_render_html_is_deterministic_and_escapes_title() -> None:
    post = telegram_post({"id": 1, "date": "2026-01-01T00:00:00", "text": "<i>x</i>"}, TELEGRAM)
    assert post is not None
    first = render_html(post, "ru")
    assert first == render_html(post, "ru")
    assert b"<title>&lt;i&gt;x&lt;/i&gt;</title>" in first
    assert b'<html lang="ru">' in first
    assert b"<script" not in first


def test_html_to_text_drops_scripts_and_tags() -> None:
    text = custom.html_to_text(
        "<p>Курс <b>рубля</b> &amp; ставка</p><script>alert(1)</script><p>B</p>"
    )
    assert text == "Курс рубля & ставка\nB"


def test_read_posts_sponsr_fixture_counts() -> None:
    counts = _counts()
    posts = list(read_posts(FIXTURES / "sponsr.jsonl", SPONSR, counts))
    assert [p.post_id for p in posts] == ["1001", "1002", "1008"]
    # blank line ignored; 1003 unavailable + 1004 blank html = empty; 1005 no url, 1006 bad
    # date, "not json" and a JSON array = invalid; 1007 foreign host = rejected
    assert counts == {"seen": 10, "invalid": 4, "empty": 2, "rejected": 1}
    by_id = {p.post_id: p for p in posts}
    assert by_id["1001"].published_at == datetime(2025, 3, 4, 9, 30, tzinfo=UTC)
    assert by_id["1002"].published_at == datetime(2025, 3, 6, 9, 0, tzinfo=UTC)
    assert by_id["1008"].published_at == datetime(2025, 3, 12, 2, 0, tzinfo=UTC)
    assert by_id["1001"].title == "Рубль и ставка"


def test_read_posts_telegram_fixture_counts() -> None:
    counts = _counts()
    posts = list(read_posts(FIXTURES / "telegram.jsonl", TELEGRAM, counts))
    assert [p.post_id for p in posts] == ["101", "104", "107"]
    assert counts == {"seen": 9, "invalid": 4, "empty": 2, "rejected": 0}
    by_id = {p.post_id: p for p in posts}
    assert by_id["101"].title == "SBER <b>buy</b> & hold"
    assert "&lt;script&gt;" in by_id["101"].body_html
    assert "<script" not in by_id["101"].body_html
    assert by_id["104"].title == "Х" * 200
    assert by_id["104"].published_at == datetime(2026, 2, 15, 9, 0, tzinfo=UTC)
    assert by_id["107"].published_at == datetime(2026, 2, 18, 1, 30, tzinfo=UTC)
    # fields in a record never pick the url or the source
    assert by_id["107"].source_url == "https://t.me/ProfitKing/107"


def test_read_posts_invalid_utf8_line_is_counted(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    good = json.dumps({"id": 1, "date": "2026-01-01T00:00:00", "text": "ok"}).encode()
    path.write_bytes(b"\xff\xfe{}\n" + good + b"\n")
    counts = _counts()
    assert [p.post_id for p in read_posts(path, TELEGRAM, counts)] == ["1"]
    assert counts["invalid"] == 1


def test_write_blob_is_atomic_and_never_rewrites(tmp_path: Path) -> None:
    data = b"<html>x</html>"
    sha = custom.sha256_bytes(data)
    assert write_blob(tmp_path, sha, data) is True
    target = tmp_path / custom.blob_relpath(sha)
    assert target.read_bytes() == data
    before = target.stat().st_mtime_ns
    assert write_blob(tmp_path, sha, data) is False
    assert target.stat().st_mtime_ns == before
    assert [p.name for p in target.parent.iterdir()] == [target.name]  # no temp leftovers


def test_write_blob_replaces_same_size_corrupt_blob(tmp_path: Path) -> None:
    data = b"<html>good</html>"
    sha = custom.sha256_bytes(data)
    target = tmp_path / custom.blob_relpath(sha)
    target.parent.mkdir(parents=True)
    target.write_bytes(b"<html>evil</html>")  # same length, different content
    assert len(target.read_bytes()) == len(data)
    assert write_blob(tmp_path, sha, data) is True
    assert target.read_bytes() == data
    assert [p.name for p in target.parent.iterdir()] == [target.name]


def test_write_blob_refuses_symlink_target(tmp_path: Path) -> None:
    data = b"x"
    sha = custom.sha256_bytes(data)
    target = tmp_path / custom.blob_relpath(sha)
    target.parent.mkdir(parents=True)
    outside = tmp_path / "outside"
    target.symlink_to(outside)
    with pytest.raises(ImportSourceError):
        write_blob(tmp_path, sha, data)
    assert not outside.exists()


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_write_blob_refuses_symlinked_parent_dir(tmp_path: Path, depth: int) -> None:
    data = b"x"
    sha = custom.sha256_bytes(data)
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    parts = Path(custom.blob_relpath(sha)).parts[:depth]
    link = root.joinpath(*parts)
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside)
    with pytest.raises(ImportSourceError):
        write_blob(root, sha, data)
    assert list(outside.iterdir()) == []


def test_write_blob_allows_symlinked_root(tmp_path: Path) -> None:
    data = b"x"
    sha = custom.sha256_bytes(data)
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    assert write_blob(link, sha, data) is True
    assert (real / custom.blob_relpath(sha)).read_bytes() == data
