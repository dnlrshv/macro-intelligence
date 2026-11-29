"""Pure mapping rules: dates, confidence, blob/parsed paths, chunk offsets, ids."""

from __future__ import annotations

import json
import shutil
import unicodedata
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import pytest

from mi.core.ids import sha256_text
from mi.importers.legacy import mapping
from mi.importers.legacy.mapping import (
    chunk_uuid,
    confidence_label,
    decide_publication,
    deterministic_uuid,
    document_uuid,
    locate_chunk,
    map_chunks,
    map_document,
    parsed_dir,
    raw_blob_path,
    read_parsed_text,
    reject_reason,
)
from mi.importers.legacy.reader import LegacyChunk, open_clone
from tests.importers import legacy_fixture as lf

NOW = datetime(2026, 10, 28, 12, 0, tzinfo=UTC)
FIRST_SEEN = datetime(2026, 5, 20, 8, 0, tzinfo=UTC)


# --- publication dates (reject < 1990 and > now + 2 days, mark low confidence) -------------


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        (datetime(1989, 12, 31, 23, 59, 59, tzinfo=UTC), "before_1990"),
        (datetime(1, 1, 1, tzinfo=UTC), "before_1990"),
        (datetime(1990, 1, 1, tzinfo=UTC), None),
        (datetime(2026, 5, 20, 8, 0, tzinfo=UTC), None),
    ],
)
def test_lower_bound_is_1990(value: datetime, reason: str | None) -> None:
    assert reject_reason(value, now=NOW, first_seen_at=NOW) == reason


def test_upper_bound_is_now_plus_two_days() -> None:
    edge = NOW + timedelta(days=2)
    assert reject_reason(edge, now=NOW, first_seen_at=NOW) is None
    assert reject_reason(edge + timedelta(seconds=1), now=NOW, first_seen_at=NOW) == "future"


def test_date_far_after_first_seen_is_rejected_for_the_db_constraint() -> None:
    late = FIRST_SEEN + timedelta(days=3)
    assert reject_reason(late, now=NOW, first_seen_at=FIRST_SEEN) == "after_first_seen"
    ok = FIRST_SEEN + timedelta(days=2)
    assert reject_reason(ok, now=NOW, first_seen_at=FIRST_SEEN) is None


@pytest.mark.parametrize(
    "bad", [datetime(1, 1, 1), datetime(1989, 1, 1), datetime(2099, 1, 1), datetime(2026, 11, 5)]
)
def test_rejected_date_is_not_published_at_and_is_low_confidence(bad: datetime) -> None:
    decision = decide_publication([("x", bad, 1.0)], now=NOW, first_seen_at=FIRST_SEEN)
    assert decision.confidence == "low"
    assert decision.published_at != bad.replace(tzinfo=UTC)
    assert decision.published_at == FIRST_SEEN  # collection time stands in for the date
    assert decision.rejected[0]["value"] == bad.replace(tzinfo=UTC).isoformat()


def test_first_valid_candidate_wins_and_rejects_are_recorded() -> None:
    decision = decide_publication(
        [
            ("parsed", datetime(1, 1, 1), 1.0),
            ("collector", datetime(2026, 5, 19), 0.8),
        ],
        now=NOW,
        first_seen_at=FIRST_SEEN,
    )
    assert decision.published_at == datetime(2026, 5, 19, tzinfo=UTC)
    assert decision.confidence == "medium"
    assert [r["origin"] for r in decision.rejected] == ["parsed"]


def test_no_date_at_all_is_unknown() -> None:
    decision = decide_publication([("a", None, None)], now=NOW, first_seen_at=FIRST_SEEN)
    assert (decision.published_at, decision.confidence, decision.rejected) == (None, "unknown", [])


@pytest.mark.parametrize(
    ("score", "label"),
    [
        (1.0, "high"),
        (0.9, "high"),
        (0.8, "medium"),
        (0.5, "medium"),
        (0.49, "low"),
        (None, "medium"),
    ],
)
def test_confidence_label(score: float | None, label: str) -> None:
    assert confidence_label(score) == label


# --- ids ---------------------------------------------------------------------------------


def test_ids_are_deterministic_and_v7_shaped() -> None:
    a = document_uuid("cbr_analytics", lf.sha("a"))
    assert a == document_uuid("cbr_analytics", lf.sha("a"))
    assert a != document_uuid("aton", lf.sha("a"))
    assert a.version == 7 and a.variant == uuid.RFC_4122
    assert chunk_uuid(a, 0) != chunk_uuid(a, 1)
    assert deterministic_uuid("x") == deterministic_uuid("x")


# --- blob and parsed paths ---------------------------------------------------------------


def test_blob_path_is_under_the_archive_root(tmp_path: Path) -> None:
    h = lf.sha("a")
    assert raw_blob_path(tmp_path, f"{h[:2]}/{h[2:4]}/{h}", h) == tmp_path / h[:2] / h[2:4] / h


@pytest.mark.parametrize("local", ["/Volumes/old/raw/aa/bb/x", "../../etc/passwd", ""])
def test_absolute_or_escaping_local_path_falls_back_to_content_address(
    tmp_path: Path, local: str
) -> None:
    h = lf.sha("a")
    assert raw_blob_path(tmp_path, local, h) == tmp_path / h[:2] / h[2:4] / h


def test_parsed_uri_is_rerooted_under_the_archive_root(tmp_path: Path) -> None:
    h = lf.sha("a")
    uri = f"file:///Volumes/old-archive/research/parsed/{h}/parser%3Dpdf/version%3D1"
    assert parsed_dir(tmp_path, uri, h) == tmp_path / "parsed" / h / "parser=pdf" / "version=1"
    assert parsed_dir(tmp_path, None, h) is None
    assert parsed_dir(tmp_path, "s3://bucket/parsed", h) is None
    assert parsed_dir(tmp_path, f"file:///x/parsed/{h}/../../etc", h) is None


def test_parsed_uri_outside_the_archive_root_is_refused(tmp_path: Path) -> None:
    h = lf.sha("a")
    root = tmp_path / "archive"
    outside = tmp_path / "elsewhere"
    inside = root / "custom"
    for directory in (root, outside, inside):
        directory.mkdir(exist_ok=True)
    # outside the legacy layout, an existing absolute path counts only inside the root
    assert parsed_dir(root, str(outside), h) is None
    assert parsed_dir(root, outside.as_uri(), h) is None
    assert parsed_dir(root, f"{inside}/../../elsewhere", h) is None
    assert parsed_dir(root, str(inside), h) == inside
    # a symlink under the root must not lead out of it
    (root / "parsed").mkdir()
    (root / "parsed" / h).symlink_to(outside, target_is_directory=True)
    assert parsed_dir(root, f"file:///old/parsed/{h}/parser=pdf", h) is None


def test_blob_paths_symlinked_out_of_the_archive_root_are_refused(tmp_path: Path) -> None:
    h = lf.sha("a")
    local = f"{h[:2]}/{h[2:4]}/{h}"
    root = tmp_path / "archive"
    blob = root / local
    blob.parent.mkdir(parents=True)
    secret = tmp_path / "outside" / "secret.bin"
    secret.parent.mkdir()
    # a local path leading out through a symlinked directory falls back to the content address
    (root / "inbox").symlink_to(secret.parent, target_is_directory=True)
    assert raw_blob_path(root, "inbox/x.pdf", h) == blob
    # ... which must not lead out either, whether or not its target exists yet
    blob.symlink_to(secret)
    assert raw_blob_path(root, local, h) is None
    assert raw_blob_path(root, "inbox/x.pdf", h) is None
    secret.write_bytes(b"x")
    assert raw_blob_path(root, local, h) is None
    # ... nor through another symlink inside the root, or a symlinked directory on the way
    (root / "hop").symlink_to(secret)
    blob.unlink()
    blob.symlink_to(root / "hop")
    assert raw_blob_path(root, local, h) is None
    blob.unlink()
    blob.parent.rmdir()
    blob.parent.symlink_to(secret.parent, target_is_directory=True)
    assert raw_blob_path(root, local, h) is None


def test_blob_paths_may_be_symlinks_that_stay_inside_the_archive_root(tmp_path: Path) -> None:
    h = lf.sha("a")
    local = f"{h[:2]}/{h[2:4]}/{h}"
    root = tmp_path / "archive"
    blob = root / local
    blob.parent.mkdir(parents=True)
    (root / "store.bin").write_bytes(b"x")
    blob.symlink_to(root / "store.bin")
    assert raw_blob_path(root, local, h) == blob  # its place in the archive, not the target
    # a root reached through a symlink (another mount point) is the same root
    mount = tmp_path / "mount"
    mount.symlink_to(root, target_is_directory=True)
    assert raw_blob_path(mount, local, h) == mount / local


def test_unresolvable_paths_are_unusable_not_fatal(tmp_path: Path) -> None:
    h = lf.sha("a")
    local = f"{h[:2]}/{h[2:4]}/{h}"
    uri = f"file:///old/parsed/{h}/parser=pdf"
    # a NUL byte, a malformed URI
    assert raw_blob_path(tmp_path, "inbox/x\x00.pdf", h) == tmp_path / local
    assert parsed_dir(tmp_path, uri.replace("=", "%00"), h) is None
    assert parsed_dir(tmp_path, uri.replace("///", "//["), h) is None
    # symlink loops: a link to itself, two links to each other
    (tmp_path / local).parent.mkdir(parents=True)
    (tmp_path / local).symlink_to(tmp_path / local)
    assert raw_blob_path(tmp_path, local, h) is None
    (tmp_path / "parsed").mkdir()
    (tmp_path / "parsed" / h).symlink_to(tmp_path / "parsed" / "other")
    (tmp_path / "parsed" / "other").symlink_to(tmp_path / "parsed" / h)
    assert parsed_dir(tmp_path, uri, h) is None


# --- parsed text -------------------------------------------------------------------------


def _write_article(directory: Path, article: dict, md: str | None = None) -> None:
    directory.mkdir(parents=True)
    (directory / "article.json").write_text(json.dumps(article), encoding="utf-8")
    if md is not None:
        (directory / "article.md").write_text(md, encoding="utf-8")


def _link(path: Path, target: Path) -> None:
    """Replace ``path`` with a symlink to ``target``."""
    path.unlink(missing_ok=True)
    path.symlink_to(target)


LEAKED_ARTICLE = {"title": "LEAKED", "sections": [{"blocks": [{"text": "LEAKED"}]}]}


def test_text_is_rebuilt_like_the_legacy_parser_and_hash_verified(tmp_path: Path) -> None:
    text = "Head\n\nOne.\n\nTwo."
    _write_article(
        tmp_path / "p",
        {
            "title": "T",
            "clean_text_hash": sha256_text(text),
            "sections": [
                {
                    "heading": "Head",
                    "blocks": [{"type": "paragraph", "text": "One."}, {"text": "Two."}],
                }
            ],
        },
    )
    parsed = read_parsed_text(tmp_path / "p")
    assert parsed is not None
    assert (parsed.text, parsed.source, parsed.hash_matches) == (text, "article.json", True)
    assert parsed.legacy_hash == sha256_text(text)


def test_caption_variant_matches_the_legacy_hash(tmp_path: Path) -> None:
    text = "Head\n\nFigure 1\nA caption."
    _write_article(
        tmp_path / "p",
        {
            "clean_text_hash": sha256_text(text),
            "sections": [
                {
                    "heading": "Head",
                    "blocks": [{"type": "figure", "text": "Figure 1", "caption": "A caption."}],
                }
            ],
        },
    )
    parsed = read_parsed_text(tmp_path / "p")
    assert parsed is not None and parsed.hash_matches and parsed.text == text


def test_hash_mismatch_is_reported_not_hidden(tmp_path: Path) -> None:
    _write_article(
        tmp_path / "p",
        {"clean_text_hash": "0" * 64, "sections": [{"heading": "H", "blocks": [{"text": "x"}]}]},
    )
    parsed = read_parsed_text(tmp_path / "p")
    assert parsed is not None and parsed.hash_matches is False


def test_markdown_is_used_when_article_json_is_unusable(tmp_path: Path) -> None:
    directory = tmp_path / "p"
    directory.mkdir()
    (directory / "article.json").write_text("{", encoding="utf-8")
    (directory / "article.md").write_text("# T\n\nBody\n", encoding="utf-8")
    parsed = read_parsed_text(directory)
    assert parsed is not None and parsed.source == "article.md" and parsed.text == "# T\n\nBody\n"
    assert read_parsed_text(tmp_path / "absent") is None
    assert read_parsed_text(None) is None


@pytest.mark.parametrize(
    ("article", "expected"),
    [
        (
            {"sections": [None, 3, "x", {"heading": "H", "blocks": [None, 7, {"text": "ok"}]}]},
            "H\n\nok",
        ),
        ({"sections": [{"heading": "H", "blocks": "not a list"}, {"blocks": [{"text": 5}]}]}, "H"),
        ({"sections": {"heading": "H"}}, ""),
        ({"sections": None}, ""),
    ],
)
def test_malformed_article_structure_is_skipped_not_fatal(
    tmp_path: Path, article: dict, expected: str
) -> None:
    _write_article(tmp_path / "p", article)
    parsed = read_parsed_text(tmp_path / "p")
    assert parsed is not None and parsed.text == expected


def test_a_json_without_usable_text_falls_through_when_text_is_required(tmp_path: Path) -> None:
    directory = tmp_path / "p"
    _write_article(directory, {"sections": [None, {"blocks": [{"text": 5}]}]}, md="# T\n\nBody\n")
    # the default keeps reporting what article.json holds, even when that is nothing ...
    default = read_parsed_text(directory)
    assert default is not None and default.source == "article.json" and default.text == ""
    # ... but a caller that needs text moves on to article.md
    required = read_parsed_text(directory, require_text=True)
    assert required is not None and required.source == "article.md" and required.text.strip()
    (directory / "article.md").write_text(" \n\x00\n", encoding="utf-8")
    assert read_parsed_text(directory, require_text=True) is None
    (directory / "article.md").unlink()
    assert read_parsed_text(directory, require_text=True) is None


def _read(directory: Path, archive_root: Path | None = None) -> tuple[str, str] | None:
    """(source, text) of what ``read_parsed_text`` finds, or None."""
    parsed = read_parsed_text(directory, archive_root=archive_root)
    return (parsed.source, parsed.text) if parsed else None


def test_parsed_files_symlinked_out_of_the_archive_root_are_not_read(tmp_path: Path) -> None:
    root = tmp_path / "archive"
    directory = root / "parsed" / lf.sha("a")
    _write_article(directory, {"sections": [{"blocks": [{"text": "Inside."}]}]}, md="Inside.\n")
    outside = tmp_path / "outside"
    _write_article(outside, LEAKED_ARTICLE, md="LEAKED\n")
    assert _read(directory, archive_root=root) == ("article.json", "Inside.")
    # article.json leads out of the root: it is skipped and the article.md inside is read
    _link(directory / "article.json", outside / "article.json")
    assert _read(directory, archive_root=root) == _read(directory) == ("article.md", "Inside.\n")
    # ... also when it gets there through another symlink inside the root
    (root / "hop.json").symlink_to(outside / "article.json")
    _link(directory / "article.json", root / "hop.json")
    assert _read(directory, archive_root=root) == ("article.md", "Inside.\n")
    _link(directory / "article.md", outside / "article.md")
    assert _read(directory, archive_root=root) is None
    assert _read(directory) is None


def test_parsed_files_may_be_symlinks_that_stay_inside_the_archive_root(tmp_path: Path) -> None:
    root = tmp_path / "archive"
    directory = root / "parsed" / lf.sha("a")
    _write_article(directory, {"sections": []}, md="Inside.\n")
    _write_article(root / "shared", {"sections": [{"blocks": [{"text": "Shared."}]}]})
    _link(directory / "article.json", root / "shared" / "article.json")
    assert _read(directory, archive_root=root) == ("article.json", "Shared.")
    # a root reached through a symlink (another mount point) is the same root
    mount = tmp_path / "mount"
    mount.symlink_to(root, target_is_directory=True)
    assert _read(mount / "parsed" / lf.sha("a"), archive_root=mount) == ("article.json", "Shared.")
    # without an archive root the directory itself is the boundary
    assert _read(directory) == ("article.md", "Inside.\n")
    # a symlink loop is unreadable, not an error
    _link(directory / "article.json", directory / "article.json")
    assert _read(directory, archive_root=root) == ("article.md", "Inside.\n")


# --- chunk offsets -----------------------------------------------------------------------

TEXT = "Intro\n\nInflation slowed to 8.1 percent.\n\nThe key rate stays."


def test_chunk_offsets_are_exact_slices() -> None:
    span = locate_chunk(TEXT, "Inflation slowed to 8.1 percent.")
    assert span is not None and TEXT[span[0] : span[1]] == "Inflation slowed to 8.1 percent."


def test_chunk_search_goes_forward_but_can_look_back() -> None:
    assert locate_chunk(TEXT, "Intro", cursor=10) == (0, 5)  # not found ahead: falls back to 0
    first = TEXT.index("The key")
    assert locate_chunk(TEXT, "key", cursor=first) == (first + 4, first + 7)


def test_whitespace_differences_still_give_an_exact_span_of_the_text() -> None:
    span = locate_chunk(TEXT, "Intro Inflation   slowed\nto 8.1 percent.")
    assert span == (0, TEXT.index("percent.") + len("percent."))


def test_nfc_form_is_matched() -> None:
    text = unicodedata.normalize("NFC", "Café opens")
    decomposed = unicodedata.normalize("NFD", "Café opens")
    assert locate_chunk(text, decomposed) == (0, len(text))


def test_missing_chunk_is_not_located() -> None:
    assert locate_chunk(TEXT, "Table 1\n\nCPI | 8.1") is None
    assert locate_chunk(TEXT, "   ") is None


def test_map_chunks_orders_slices_and_counts_unlocated() -> None:
    chunks = [
        LegacyChunk("c3", 3, None, "Table 9"),
        LegacyChunk("c2", 2, None, "The key rate stays."),
        LegacyChunk("c1", 1, None, "Intro\n\nInflation slowed to 8.1 percent."),
    ]
    mapped, unlocated = map_chunks(TEXT, chunks)
    assert unlocated == 1
    assert [(c.ord, c.char_start) for c in mapped] == [(0, 0), (1, TEXT.index("The key"))]
    assert all(TEXT[c.char_start : c.char_end] == c.text for c in mapped)


# --- whole-document mapping --------------------------------------------------------------


def _load(fx: lf.Fixture) -> dict[tuple[str, str], object]:
    with open_clone(fx.duckdb) as clone:
        return {
            (d.source_id, d.content_hash): d
            for b in clone.documents(datetime(1900, 1, 1), 50)
            for d in b
        }


def test_first_seen_comes_from_first_collected_at(fx: lf.Fixture) -> None:
    docs = _load(fx)
    mapped = map_document(
        docs[("cbr_analytics", lf.sha("a"))], archive_root=fx.archive_root, now=NOW
    )
    assert mapped.row["first_seen_at"] == datetime(2026, 5, 20, 8, 0, tzinfo=UTC)
    assert mapped.row["available_at"] == mapped.row["ingested_at"] == NOW
    # no first_collected_at anywhere: collected_at is the fallback
    h = map_document(docs[("tg_unlisted", lf.sha("h"))], archive_root=fx.archive_root, now=NOW)
    assert h.row["first_seen_at"] == datetime(2026, 6, 1, 9, 0, tzinfo=UTC)


def test_document_row_for_a_fully_parsed_document(fx: lf.Fixture) -> None:
    doc = _load(fx)[("cbr_analytics", lf.sha("a"))]
    mapped = map_document(doc, archive_root=fx.archive_root, now=NOW)
    row = mapped.row
    text = lf.clean_text(lf.DEFAULT_DOCS[0])
    assert row["clean_text"] == text
    assert row["text_sha256"] == sha256_text(text)
    assert row["published_at"] == datetime(2026, 5, 19, 9, 30, tzinfo=UTC)
    assert row["published_at_confidence"] == "high"
    assert row["url"] == "https://www.cbr.ru/a.pdf"
    assert row["authors"] == ["Research Dept"]
    assert row["backfill"] is True
    assert row["blob_sha"] == lf.sha("a")
    legacy = row["meta"]["legacy"]
    assert legacy["clean_text_hash_match"] is True and legacy["text_source"] == "article.json"
    assert [c.char_start for c in mapped.chunks] == [0, text.index("The key")]
    assert mapped.chunks_unlocated == 1


def test_blob_is_a_uri_reference_not_a_copy(fx: lf.Fixture) -> None:
    doc = _load(fx)[("cbr_analytics", lf.sha("a"))]
    before = sorted(p for p in fx.archive_root.rglob("*"))
    mapped = map_document(doc, archive_root=fx.archive_root, now=NOW)
    assert mapped.blob is not None
    h = lf.sha("a")
    assert mapped.blob["uri"] == (fx.archive_root / h[:2] / h[2:4] / h).as_uri()
    assert mapped.blob["size_bytes"] == 100 and mapped.blob["mime"] == "application/pdf"
    assert sorted(p for p in fx.archive_root.rglob("*")) == before  # nothing was written


def test_unknown_size_and_missing_file_means_no_blob_link(fx: lf.Fixture) -> None:
    mapped = map_document(_load(fx)[("aton", lf.sha("c"))], archive_root=fx.archive_root, now=NOW)
    assert mapped.blob is None and mapped.row["blob_sha"] is None
    assert mapped.row["meta"]["legacy"]["content_hash"] == lf.sha("c")


def test_a_blob_symlinked_out_of_the_archive_root_is_not_linked(
    fx: lf.Fixture, tmp_path: Path
) -> None:
    secret = tmp_path / "outside" / "secret.bin"
    secret.parent.mkdir()
    secret.write_bytes(b"x" * 4321)
    docs = _load(fx)
    # c has no size in the clone, so it would come from the file; a has one
    for source, label in (("aton", "c"), ("cbr_analytics", "a")):
        fx.blob_path(label).parent.mkdir(parents=True)
        fx.blob_path(label).symlink_to(secret)
        mapped = map_document(docs[(source, lf.sha(label))], archive_root=fx.archive_root, now=NOW)
        assert mapped.blob is None and mapped.row["blob_sha"] is None
        assert mapped.row["meta"]["legacy"]["blob_linked"] is False


def test_an_unsized_blob_is_sized_from_its_file_inside_the_archive_root(fx: lf.Fixture) -> None:
    key = ("aton", lf.sha("c"))  # no size in the clone
    path = fx.blob_path("c")
    path.mkdir(parents=True)  # a directory where the blob belongs is not the blob
    assert map_document(_load(fx)[key], archive_root=fx.archive_root, now=NOW).blob is None
    path.rmdir()
    (fx.archive_root / "store.bin").write_bytes(b"y" * 77)
    path.symlink_to(fx.archive_root / "store.bin")  # a symlink that stays inside the root
    mapped = map_document(_load(fx)[key], archive_root=fx.archive_root, now=NOW)
    assert mapped.blob == {
        "sha256": lf.sha("c"),
        "uri": path.as_uri(),
        "size_bytes": 77,
        "mime": "application/pdf",
    }


def test_secondary_observation_has_text_but_no_chunks(fx: lf.Fixture) -> None:
    mapped = map_document(_load(fx)[("aton", lf.sha("a"))], archive_root=fx.archive_root, now=NOW)
    assert mapped.row["clean_text"] and not mapped.manages_chunks and mapped.chunks == []
    assert mapped.row["title"] == "Inflation report (aton copy)"
    assert mapped.id != document_uuid("cbr_analytics", lf.sha("a"))


def test_mapper_module_exposes_the_bounds() -> None:
    assert datetime(1990, 1, 1, tzinfo=UTC) == mapping.MIN_PUBLISHED_AT
    assert timedelta(days=2) == mapping.MAX_FUTURE


def _fingerprint_of(fx: lf.Fixture, key: tuple[str, str]) -> str:
    return map_document(_load(fx)[key], archive_root=fx.archive_root, now=NOW).fingerprint


def test_fingerprint_follows_parsed_text_content_not_its_length(fx: lf.Fixture) -> None:
    key = ("cbr_analytics", lf.sha("a"))
    before = _fingerprint_of(fx, key)
    assert _fingerprint_of(fx, key) == before  # stable while nothing changes
    path = fx.parsed_dir(lf.DEFAULT_DOCS[0]) / "article.json"
    original = path.read_text(encoding="utf-8")
    corrected = original.replace("8.1 percent", "9.1 percent")  # same length, other text
    assert corrected != original and len(corrected) == len(original)
    path.write_text(corrected, encoding="utf-8")
    assert _fingerprint_of(fx, key) != before


def test_fingerprint_follows_section_and_chunk_content_not_their_length(fx: lf.Fixture) -> None:
    key = ("tg_unlisted", lf.sha("h"))  # parsed files gone: text comes from the clone
    before = _fingerprint_of(fx, key)
    con = duckdb.connect(str(fx.duckdb))
    sections = con.execute(
        "SELECT section_id, text FROM research_doc_sections WHERE document_id = 'doc-tg_unlisted-h'"
    ).fetchall()
    chunks = con.execute(
        "SELECT chunk_id, text FROM research_doc_chunks WHERE document_id = 'doc-tg_unlisted-h'"
    ).fetchall()
    assert sections and chunks
    swapped = lambda t: t[::-1]  # noqa: E731 - same length, different content
    con.execute(
        "UPDATE research_doc_sections SET text = ? WHERE section_id = ?",
        [swapped(sections[0][1]), sections[0][0]],
    )
    con.close()
    after_sections = _fingerprint_of(fx, key)
    assert after_sections != before
    con = duckdb.connect(str(fx.duckdb))
    con.execute(
        "UPDATE research_doc_chunks SET text = ? WHERE chunk_id = ?",
        [swapped(chunks[0][1]), chunks[0][0]],
    )
    con.close()
    assert _fingerprint_of(fx, key) != after_sections


def test_fingerprint_follows_the_source_language_fallback(fx: lf.Fixture) -> None:
    doc = _load(fx)[("cbr_analytics", lf.sha("a"))]

    def of(language: str | None) -> str:
        return map_document(
            doc, archive_root=fx.archive_root, now=NOW, source_language=language
        ).fingerprint

    assert of("en") == of("en")
    assert of("en") != of("ru")
    assert of("en") != of(None)


def test_fingerprint_follows_a_raw_blob_that_appears_later(fx: lf.Fixture) -> None:
    key = ("aton", lf.sha("c"))  # no size in the clone and no file: nothing to link yet
    before = map_document(_load(fx)[key], archive_root=fx.archive_root, now=NOW)
    assert before.blob is None
    fx.blob_path("c").parent.mkdir(parents=True)
    fx.blob_path("c").write_bytes(b"y" * 77)
    after = map_document(_load(fx)[key], archive_root=fx.archive_root, now=NOW)
    assert after.blob is not None and after.blob["size_bytes"] == 77
    assert after.fingerprint != before.fingerprint


def test_source_language_is_the_fallback_only_for_documents_without_their_own(
    tmp_path: Path,
) -> None:
    fx = lf.build(tmp_path, [lf.Doc("cbr_analytics", "n", paragraphs=["Body."], language=None)])
    doc = _load(fx)[("cbr_analytics", lf.sha("n"))]
    mapped = map_document(doc, archive_root=fx.archive_root, now=NOW, source_language="ru")
    assert mapped.row["lang"] == "ru"


def test_unusable_article_json_falls_back_to_markdown_then_sections(fx: lf.Fixture) -> None:
    doc = lf.DEFAULT_DOCS[0]
    directory = fx.parsed_dir(doc)
    (directory / "article.json").write_text(json.dumps({"sections": [None, 3]}), encoding="utf-8")
    key = ("cbr_analytics", lf.sha("a"))
    mapped = map_document(_load(fx)[key], archive_root=fx.archive_root, now=NOW)
    assert mapped.text_state == "loaded" and mapped.row["meta"]["legacy"]["text_source"] == (
        "article.md"
    )
    assert "Inflation slowed" in mapped.row["clean_text"]
    (directory / "article.md").unlink()
    mapped = map_document(_load(fx)[key], archive_root=fx.archive_root, now=NOW)
    assert mapped.row["meta"]["legacy"]["text_source"] == "sections"
    assert mapped.row["clean_text"] and mapped.chunks


def test_parsed_files_outside_the_archive_root_are_not_read(fx: lf.Fixture, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "article.json").write_text(
        json.dumps({"sections": [{"blocks": [{"text": "LEAKED"}]}]}), encoding="utf-8"
    )
    con = duckdb.connect(str(fx.duckdb))
    con.execute(
        "UPDATE research_doc_documents SET parsed_uri = ? WHERE document_id = ?",
        [str(outside), "doc-cbr_analytics-a"],
    )
    con.close()
    mapped = map_document(
        _load(fx)[("cbr_analytics", lf.sha("a"))], archive_root=fx.archive_root, now=NOW
    )
    assert "LEAKED" not in (mapped.row["clean_text"] or "")
    assert mapped.row["meta"]["legacy"]["text_source"] == "sections"


def test_parsed_files_symlinked_out_of_the_archive_root_are_not_mapped(
    fx: lf.Fixture, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    _write_article(outside, LEAKED_ARTICLE, md="LEAKED\n")
    directory = fx.parsed_dir(lf.DEFAULT_DOCS[0])
    key = ("cbr_analytics", lf.sha("a"))
    _link(directory / "article.json", outside / "article.json")
    mapped = map_document(_load(fx)[key], archive_root=fx.archive_root, now=NOW)
    assert mapped.row["meta"]["legacy"]["text_source"] == "article.md"  # the one inside the root
    assert "Inflation slowed" in mapped.row["clean_text"]
    assert "LEAKED" not in json.dumps(mapped.row, default=str)
    _link(directory / "article.md", outside / "article.md")
    mapped = map_document(_load(fx)[key], archive_root=fx.archive_root, now=NOW)
    assert mapped.row["meta"]["legacy"]["text_source"] == "sections"
    assert "LEAKED" not in json.dumps(mapped.row, default=str)


def test_a_parsed_directory_symlink_loop_falls_back_to_sections(fx: lf.Fixture) -> None:
    directory = fx.parsed_dir(lf.DEFAULT_DOCS[0])
    shutil.rmtree(directory)
    directory.symlink_to(directory)
    mapped = map_document(
        _load(fx)[("cbr_analytics", lf.sha("a"))], archive_root=fx.archive_root, now=NOW
    )
    assert mapped.text_state == "loaded"
    assert mapped.row["meta"]["legacy"]["text_source"] == "sections"
    assert mapped.row["clean_text"] == lf.clean_text(lf.DEFAULT_DOCS[0]) and mapped.chunks


def test_malformed_article_maps_to_a_document_with_the_text_it_has(fx: lf.Fixture) -> None:
    doc = lf.DEFAULT_DOCS[0]
    (fx.parsed_dir(doc) / "article.json").write_text(
        json.dumps({"sections": [None, {"heading": "Kept", "blocks": [None, {"text": "Body."}]}]}),
        encoding="utf-8",
    )
    mapped = map_document(
        _load(fx)[("cbr_analytics", lf.sha("a"))], archive_root=fx.archive_root, now=NOW
    )
    assert mapped.row["clean_text"] == "Kept\n\nBody."
