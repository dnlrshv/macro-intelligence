"""End-to-end import into Postgres (needs MI_TEST_PG_DSN)."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pytest
import yaml
from sqlalchemy import Engine, text

from mi.collectors.registry import import_registry
from mi.collectors.sources import CrawlConfig
from mi.core.ids import sha256_text
from mi.importers.legacy import ImportStats, import_legacy
from mi.importers.legacy import load as load_module
from mi.importers.legacy.mapping import document_uuid
from mi.retrieval import search
from tests.importers import legacy_fixture as lf

pytestmark = pytest.mark.db

NOW = datetime(2026, 10, 28, 12, 0, tzinfo=UTC)
A = "cbr_analytics"
A_ID = "doc-cbr_analytics-a"


def run(engine: Engine, fx: lf.Fixture, **kwargs: Any) -> ImportStats:
    kwargs.setdefault("config_dir", fx.config_dir)
    kwargs.setdefault("now", NOW)
    return import_legacy(engine, fx.duckdb, fx.archive_root, **kwargs)


def rows(engine: Engine, sql: str, **params: Any) -> list[Any]:
    with engine.connect() as conn:
        return list(conn.execute(text(sql), params).mappings())


def doc(engine: Engine, source: str, label: str) -> dict[str, Any]:
    (row,) = rows(
        engine, "SELECT * FROM documents WHERE id = :id", id=document_uuid(source, lf.sha(label))
    )
    return dict(row)


def counts(engine: Engine) -> dict[str, int]:
    return {
        t: rows(engine, f"SELECT count(*) AS n FROM {t}")[0]["n"]
        for t in ("sources", "blobs", "documents", "chunks")
    }


def tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def file_state(path: Path) -> tuple[str, int]:
    return hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns


# --- mapping into sources / blobs / documents / chunks -----------------------------------


def test_sources_are_created_with_inferred_country_language_tags_tier(
    pg: Engine, fx: lf.Fixture
) -> None:
    run(pg, fx)
    by_slug = {r["slug"]: r for r in rows(pg, "SELECT * FROM sources")}
    assert set(by_slug) == {"cbr_analytics", "aton", "tg_unlisted"}
    cbr = by_slug["cbr_analytics"]
    assert cbr["tier"] == 1 and cbr["region_tags"] == ["ru", "russia"]
    assert cbr["type_tags"] == ["macro", "central_bank"]
    assert cbr["config"]["country"] == "RU" and cbr["config"]["language"] == "en"
    assert cbr["url"] == "https://www.cbr.ru/analytics/"
    assert by_slug["aton"]["tier"] == 2 and by_slug["aton"]["config"]["language"] == "ru"
    tg = by_slug["tg_unlisted"]  # not in the yaml: from the clone
    assert tg["tier"] == 2 and tg["source_type"] == "telegram" and tg["config"]["language"] == "ru"


@pytest.mark.parametrize("with_config_dir", [True, False])
def test_legacy_import_preserves_registered_collector_config_and_refreshes_language(
    pg: Engine, tmp_path: Path, with_config_dir: bool
) -> None:
    fx = lf.build(tmp_path, [lf.Doc(A, "n", paragraphs=["Body."], language=None)])
    with duckdb.connect(str(fx.duckdb)) as clone:
        clone.execute(
            "INSERT INTO research_sources VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                A,
                "CBR",
                "CBR",
                "web",
                "public_http",
                True,
                "https://www.cbr.ru/analytics/",
                "RU",
                "en",
                "[]",
            ],
        )
    live_registry = tmp_path / "live_registry.yaml"
    live_registry.write_text(
        yaml.safe_dump(
            {
                "sources": [
                    {
                        "source_id": A,
                        "base_url": "https://www.cbr.ru/analytics/",
                        "source_type": "web",
                        "access_mode": "public_http",
                        "enabled": True,
                        "language": "de",
                        "extract": {
                            "link_allow": [r".*cbr\.ru/analytics/.*", r".*\.pdf$"],
                            "link_deny": [".*/private/.*"],
                            "capture_articles": True,
                            "reverse_link_order": True,
                        },
                        "request_headers": {"X-Source": "cbr"},
                        "request_delay_seconds": 2.5,
                        "request_timeout_seconds": 45,
                        "user_agent": "mi-regression/1",
                        "verify_tls": False,
                        "metadata": {"owner": "collector"},
                    }
                ]
            }
        )
    )
    assert import_registry(pg, live_registry).created == 1
    (registered,) = rows(pg, "SELECT id, config FROM sources WHERE slug = :slug", slug=A)
    collector_config = registered["config"]
    before = CrawlConfig.from_config(collector_config)
    preserved = {k: v for k, v in collector_config.items() if k != "language"}

    def assert_config(language: str) -> None:
        (current,) = rows(pg, "SELECT id, config FROM sources WHERE slug = :slug", slug=A)
        assert current["id"] == registered["id"]
        config = current["config"]
        assert {k: config.get(k) for k in preserved} == preserved
        assert CrawlConfig.from_config(config) == replace(before, language=language)
        assert config["legacy_source_id"] == A
        assert config["in_registry"] is with_config_dir
        assert doc(pg, A, "n")["lang"] == language

    config_dir = fx.config_dir if with_config_dir else None
    assert run(pg, fx, config_dir=config_dir).documents_imported == 1
    assert_config("en")
    assert run(pg, fx, config_dir=config_dir).documents_unchanged == 1
    assert_config("en")

    source_yaml = fx.config_dir / "research_document_sources.yaml"
    source_yaml.write_text(source_yaml.read_text().replace("language: en", "language: ru"))
    with duckdb.connect(str(fx.duckdb)) as clone:
        clone.execute("UPDATE research_sources SET language = 'ru' WHERE source_id = ?", [A])
    assert run(pg, fx, config_dir=config_dir).documents_imported == 1
    assert_config("ru")
    assert run(pg, fx, config_dir=config_dir).documents_unchanged == 1
    assert_config("ru")


def test_documents_carry_first_seen_confidence_and_provenance(pg: Engine, fx: lf.Fixture) -> None:
    stats = run(pg, fx)
    assert stats.documents_seen == len(lf.DEFAULT_DOCS) and stats.errors == []
    a = doc(pg, A, "a")
    assert a["first_seen_at"] == datetime(2026, 5, 20, 8, 0, tzinfo=UTC)  # first_collected_at
    assert a["available_at"] == a["ingested_at"] == NOW
    assert a["published_at"] == datetime(2026, 5, 19, 9, 30, tzinfo=UTC)
    assert a["published_at_confidence"] == "high"
    assert a["title"] == "Inflation report" and a["lang"] == "en" and a["backfill"] is True
    assert a["authors"] == ["Research Dept"]
    expected = lf.clean_text(lf.DEFAULT_DOCS[0])
    assert a["clean_text"] == expected and a["text_sha256"] == sha256_text(expected)
    assert a["meta"]["legacy"]["clean_text_hash_match"] is True
    e = doc(pg, A, "e")  # collector date only
    assert e["published_at"] == datetime(2026, 5, 18, tzinfo=UTC)
    assert e["published_at_confidence"] == "medium" and e["clean_text"] is None
    ancient = doc(pg, A, "i")  # no date at all
    assert ancient["published_at"] is None and ancient["published_at_confidence"] == "unknown"
    assert ancient["first_seen_at"] == datetime(2025, 1, 1, tzinfo=UTC)
    # no first_collected_at: collected_at
    assert doc(pg, "tg_unlisted", "h")["first_seen_at"] == datetime(2026, 6, 1, 9, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("source", "label", "reason"),
    [
        (A, "b", "before_1990"),  # year 0001
        ("aton", "c", "future"),  # 2099
        ("aton", "d", "before_1990"),  # 1985
        (A, "g", "after_first_seen"),  # would violate ck_documents_published_at_bounds
    ],
)
def test_bad_publication_dates_are_rejected_and_low_confidence(
    pg: Engine, fx: lf.Fixture, source: str, label: str, reason: str
) -> None:
    stats = run(pg, fx)
    row = doc(pg, source, label)
    assert row["published_at_confidence"] == "low"
    assert row["published_at"] == row["first_seen_at"]  # never the bad date
    (rejected,) = row["meta"]["legacy"]["published_at_rejected"][-1:]
    assert rejected["reason"] == reason
    assert stats.dates_rejected >= 4


def test_every_stored_publication_date_is_within_bounds(pg: Engine, fx: lf.Fixture) -> None:
    run(pg, fx)
    bad = rows(
        pg,
        "SELECT title FROM documents WHERE published_at < '1990-01-01' OR published_at > :limit",
        limit=datetime(2026, 10, 30, 12, 0, tzinfo=UTC),
    )
    assert bad == []


def test_blobs_reference_the_archive_by_uri_and_nothing_is_copied(
    pg: Engine, fx: lf.Fixture
) -> None:
    before = tree(fx.archive_root)
    run(pg, fx)
    assert tree(fx.archive_root) == before
    h = lf.sha("a")
    (blob,) = rows(pg, "SELECT * FROM blobs WHERE sha256 = :h", h=h)
    assert blob["uri"] == (fx.archive_root / h[:2] / h[2:4] / h).as_uri()
    assert blob["size_bytes"] == 100 and blob["mime"] == "application/pdf"
    assert doc(pg, A, "a")["blob_sha"] == h and doc(pg, "aton", "a")["blob_sha"] == h
    # one blob shared by two sources' documents; the unsized, absent file gets no blob
    assert counts(pg)["blobs"] == len({d.content_hash for d in lf.DEFAULT_DOCS}) - 1
    assert doc(pg, "aton", "c")["blob_sha"] is None


def test_chunks_have_exact_offsets_into_the_stored_text(pg: Engine, fx: lf.Fixture) -> None:
    stats = run(pg, fx)
    a = doc(pg, A, "a")
    chunks = rows(pg, "SELECT * FROM chunks WHERE document_id = :d ORDER BY ord", d=a["id"])
    assert [c["text"] for c in chunks] == [
        "Overview\n\nInflation slowed to 8.1 percent.",
        "The key rate stays at 16 percent.",
    ]
    for c in chunks:
        assert a["clean_text"][c["char_start"] : c["char_end"]] == c["text"]
    assert a["text_sha256"] == sha256_text(a["clean_text"])
    assert stats.chunks_unlocated == 1  # the table chunk is not part of the text
    (secondary_chunks,) = rows(
        pg, "SELECT count(*) AS n FROM chunks WHERE document_id = :d", d=doc(pg, "aton", "a")["id"]
    )
    assert secondary_chunks["n"] == 0


def test_text_falls_back_to_legacy_sections_when_parsed_files_are_gone(
    pg: Engine, fx: lf.Fixture
) -> None:
    run(pg, fx)
    h = doc(pg, "tg_unlisted", "h")
    assert h["clean_text"] == "Overview\n\nPost body."
    assert h["meta"]["legacy"]["text_source"] == "sections"


# --- idempotent -------------------------------------------------------------------------


def test_historical_legacy_text_is_not_searchable_before_mi_ingestion(
    pg: Engine, tmp_path: Path
) -> None:
    fx = lf.build(tmp_path, [lf.Doc(A, "availability", paragraphs=["Quartzbaseline evidence."])])
    assert run(pg, fx).documents_imported == 1
    row = doc(pg, A, "availability")
    assert row["first_seen_at"] < NOW
    assert search(pg, "quartzbaseline", {"as_of": NOW - timedelta(microseconds=1)}) == []
    hits = search(pg, "quartzbaseline", {"as_of": NOW})
    assert [h.document_id for h in hits] == [row["id"]]
    assert hits[0].document.available_at == row["ingested_at"] == NOW


@pytest.mark.parametrize("missing_text", [True, False], ids=["recovery", "revision"])
def test_later_legacy_text_is_not_searchable_before_mi_recovery_or_revision(
    pg: Engine, tmp_path: Path, missing_text: bool
) -> None:
    original = lf.Doc(
        A,
        "availability",
        paragraphs=["Quartzbaseline evidence."],
        write_parsed=not missing_text,
        write_sections=False,
    )
    fx = lf.build(tmp_path, [original])
    assert run(pg, fx).documents_imported == 1
    initial = doc(pg, A, "availability")
    assert (initial["clean_text"] is None) == missing_text
    if not missing_text:
        assert search(pg, "quartzbaseline", {"as_of": NOW})

    changed = replace(original, paragraphs=["Quartzrevision evidence."])
    lf.write_parsed(fx, changed)
    with duckdb.connect(str(fx.duckdb)) as clone:
        clone.execute("UPDATE research_doc_chunks SET text = ?", [lf.clean_text(changed)])
        # An upstream edit time is provenance, not when MI learned the new text.
        clone.execute(
            "UPDATE research_documents SET raw_metadata_json = ?",
            [json.dumps({"edited_at": "2026-06-01T09:00:00Z"})],
        )
    revised_at = NOW + timedelta(days=1)
    assert run(pg, fx, now=revised_at).documents_imported == 1
    assert search(pg, "quartzrevision", {"as_of": revised_at - timedelta(microseconds=1)}) == []
    hits = search(pg, "quartzrevision", {"as_of": revised_at})
    assert [h.document_id for h in hits] == [initial["id"]]
    current = doc(pg, A, "availability")
    assert hits[0].document.available_at == current["ingested_at"] == revised_at
    assert current["first_seen_at"] == initial["first_seen_at"]
    assert current["edited_at"] < revised_at
    assert current["content_version"] == (1 if missing_text else 2)
    # Only the current text is stored; it must not leak into the old text's window.
    assert search(pg, "quartzrevision", {"as_of": NOW}) == []


def test_legacy_metadata_reimport_preserves_text_availability(pg: Engine, tmp_path: Path) -> None:
    fx = lf.build(tmp_path, [lf.Doc(A, "availability", paragraphs=["Quartzbaseline evidence."])])
    run(pg, fx)
    later = NOW + timedelta(days=1)
    assert run(pg, fx, now=later).documents_unchanged == 1
    with duckdb.connect(str(fx.duckdb)) as clone:
        clone.execute("UPDATE research_doc_documents SET publication_date_confidence = 0.6")
    assert run(pg, fx, now=later).documents_imported == 1
    row = doc(pg, A, "availability")
    assert row["available_at"] == NOW
    assert row["content_version"] == 1
    assert search(pg, "quartzbaseline", {"as_of": NOW})


def test_rerun_changes_nothing(pg: Engine, fx: lf.Fixture) -> None:
    run(pg, fx)
    first = counts(pg)
    snapshot = rows(pg, "SELECT id, updated_at, created_at FROM documents ORDER BY id")
    ids = {r["id"] for r in rows(pg, "SELECT id FROM chunks")}
    again = run(pg, fx)
    assert counts(pg) == first
    assert again.documents_imported == 0 and again.documents_unchanged == len(lf.DEFAULT_DOCS)
    assert rows(pg, "SELECT id, updated_at, created_at FROM documents ORDER BY id") == snapshot
    assert {r["id"] for r in rows(pg, "SELECT id FROM chunks")} == ids


def test_forced_rewrite_is_still_idempotent(
    pg: Engine, fx: lf.Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even when nothing is skipped, rewriting the same records duplicates nothing."""
    run(pg, fx)
    first = counts(pg)
    monkeypatch.setattr(load_module, "_previous", lambda conn, ids: {})
    stats = run(pg, fx)
    assert stats.documents_imported == len(lf.DEFAULT_DOCS)
    assert counts(pg) == first


def test_changed_legacy_record_is_updated_in_place(pg: Engine, fx: lf.Fixture) -> None:
    run(pg, fx)
    before = counts(pg)
    con = duckdb.connect(str(fx.duckdb))
    con.execute(
        "UPDATE research_doc_documents SET title = 'Inflation report v2', publication_date_confidence = 0.6"
        " WHERE document_id = 'doc-cbr_analytics-a'"
    )
    con.close()
    stats = run(pg, fx)
    assert stats.documents_imported >= 1
    assert counts(pg) == before
    a = doc(pg, A, "a")
    assert a["title"] == "Inflation report v2" and a["published_at_confidence"] == "medium"


def test_same_length_correction_of_parsed_text_is_reimported(pg: Engine, fx: lf.Fixture) -> None:
    run(pg, fx)
    a = doc(pg, A, "a")
    path = fx.parsed_dir(lf.DEFAULT_DOCS[0]) / "article.json"
    original = path.read_text(encoding="utf-8")
    corrected = original.replace("The key rate stays at 16", "The key rate stays at 17")
    assert corrected != original and len(corrected) == len(original)
    article = json.loads(corrected)
    article["clean_text_hash"] = sha256_text(
        lf.clean_text(lf.DEFAULT_DOCS[0]).replace("at 16", "at 17")
    )
    path.write_text(json.dumps(article), encoding="utf-8")
    stats = run(pg, fx)
    assert stats.documents_imported >= 1
    fresh = doc(pg, A, "a")
    assert "stays at 17" in fresh["clean_text"] and "stays at 16" not in fresh["clean_text"]
    assert fresh["text_sha256"] == sha256_text(fresh["clean_text"]) != a["text_sha256"]
    assert fresh["meta"]["legacy"]["clean_text_hash_match"] is True
    # the clone's chunk still says "16": it can no longer be located and is dropped
    chunk_texts = [
        r["text"]
        for r in rows(pg, "SELECT text FROM chunks WHERE document_id = :d ORDER BY ord", d=a["id"])
    ]
    assert all("stays at 16" not in t for t in chunk_texts)
    for r in rows(pg, "SELECT * FROM chunks WHERE document_id = :d", d=a["id"]):
        assert fresh["clean_text"][r["char_start"] : r["char_end"]] == r["text"]
    assert run(pg, fx).documents_imported == 0  # and now it is settled


def test_changed_chunk_text_resets_its_embedding_unchanged_keeps_it(
    pg: Engine, fx: lf.Fixture
) -> None:
    run(pg, fx)
    a = doc(pg, A, "a")
    with pg.begin() as conn:
        conn.execute(
            text(
                "UPDATE chunks SET embedding = '[1,2,3]'::halfvec, embedding_model_id = 'm1'"
                " WHERE document_id = :d"
            ),
            {"d": a["id"]},
        )
    con = duckdb.connect(str(fx.duckdb))
    con.execute(
        "UPDATE research_doc_chunks SET text = 'The key rate stays at 16 percent'"  # no final dot
        " WHERE chunk_id = 'doc-cbr_analytics-a-c2'"
    )
    con.close()
    run(pg, fx)
    got = {
        r["ord"]: r
        for r in rows(
            pg,
            "SELECT ord, text, embedding IS NOT NULL AS has, embedding_model_id FROM chunks"
            " WHERE document_id = :d",
            d=a["id"],
        )
    }
    assert got[0]["has"] and got[0]["embedding_model_id"] == "m1"
    assert got[1]["text"] == "The key rate stays at 16 percent" and not got[1]["has"]


def test_chunks_that_disappear_from_the_legacy_record_are_removed(
    pg: Engine, fx: lf.Fixture
) -> None:
    run(pg, fx)
    con = duckdb.connect(str(fx.duckdb))
    con.execute("DELETE FROM research_doc_chunks WHERE chunk_id = 'doc-cbr_analytics-a-c2'")
    con.close()
    run(pg, fx)
    a = doc(pg, A, "a")
    assert [
        r["ord"] for r in rows(pg, "SELECT ord FROM chunks WHERE document_id = :d", d=a["id"])
    ] == [0]


def test_a_stale_middle_chunk_is_removed_when_a_later_one_still_maps(
    pg: Engine, fx: lf.Fixture
) -> None:
    run(pg, fx)
    a = doc(pg, A, "a")
    assert [
        r["ord"] for r in rows(pg, "SELECT ord FROM chunks WHERE document_id = :d", d=a["id"])
    ] == [0, 1]
    con = duckdb.connect(str(fx.duckdb))
    # chunk 2 no longer occurs in the text; chunk 3 now does
    con.execute("UPDATE research_doc_chunks SET text = 'Gone' WHERE chunk_id = ?", [f"{A_ID}-c2"])
    con.execute(
        "UPDATE research_doc_chunks SET text = 'The key rate stays at 16 percent.'"
        " WHERE chunk_id = ?",
        [f"{A_ID}-c3"],
    )
    con.close()
    run(pg, fx)
    chunks = rows(pg, "SELECT * FROM chunks WHERE document_id = :d ORDER BY ord", d=a["id"])
    assert [c["ord"] for c in chunks] == [0, 2]
    for c in chunks:
        assert a["clean_text"][c["char_start"] : c["char_end"]] == c["text"]


def test_all_chunks_unlocated_removes_every_stored_chunk(pg: Engine, fx: lf.Fixture) -> None:
    run(pg, fx)
    con = duckdb.connect(str(fx.duckdb))
    con.execute("UPDATE research_doc_chunks SET text = 'Nowhere' WHERE document_id = ?", [A_ID])
    con.close()
    run(pg, fx)
    a = doc(pg, A, "a")
    assert (
        rows(pg, "SELECT count(*) AS n FROM chunks WHERE document_id = :d", d=a["id"])[0]["n"] == 0
    )


def test_parsed_uri_outside_the_archive_root_is_not_imported(
    pg: Engine, fx: lf.Fixture, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "article.json").write_text(
        json.dumps({"sections": [{"blocks": [{"text": "LEAKED"}]}]}), encoding="utf-8"
    )
    con = duckdb.connect(str(fx.duckdb))
    con.execute(
        "UPDATE research_doc_documents SET parsed_uri = ? WHERE document_id = ?",
        [str(outside), A_ID],
    )
    con.close()
    run(pg, fx)
    a = doc(pg, A, "a")
    assert "LEAKED" not in a["clean_text"]
    assert a["meta"]["legacy"]["text_source"] == "sections"


def test_parsed_files_symlinked_out_of_the_archive_root_are_not_imported(
    pg: Engine, fx: lf.Fixture, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.json").write_text(
        json.dumps({"title": "LEAKED", "sections": [{"blocks": [{"text": "LEAKED"}]}]}),
        encoding="utf-8",
    )
    (outside / "secret.md").write_text("LEAKED\n", encoding="utf-8")
    directory = fx.parsed_dir(lf.DEFAULT_DOCS[0])
    for name, target in (("article.json", "secret.json"), ("article.md", "secret.md")):
        (directory / name).unlink()
        (directory / name).symlink_to(outside / target)
    run(pg, fx)
    assert doc(pg, A, "a")["meta"]["legacy"]["text_source"] == "sections"
    assert doc(pg, A, "b")["meta"]["legacy"]["text_source"] == "article.json"  # plain files
    (leaked,) = rows(pg, "SELECT count(*) AS n FROM documents d WHERE d::text LIKE '%LEAKED%'")
    assert leaked["n"] == 0


def test_raw_blobs_symlinked_out_of_the_archive_root_are_not_linked(
    pg: Engine, fx: lf.Fixture, tmp_path: Path
) -> None:
    secret = tmp_path / "outside" / "secret.bin"
    secret.parent.mkdir()
    secret.write_bytes(b"x" * 4321)
    for label in ("a", "c"):  # a: size in the clone; c: size only from the file
        fx.blob_path(label).parent.mkdir(parents=True)
        fx.blob_path(label).symlink_to(secret)
    stats = run(pg, fx)
    assert stats.errors == []
    assert doc(pg, A, "a")["blob_sha"] is None and doc(pg, "aton", "c")["blob_sha"] is None
    blobs = rows(pg, "SELECT sha256, size_bytes FROM blobs")
    assert {b["sha256"] for b in blobs}.isdisjoint({lf.sha("a"), lf.sha("c")})
    assert all(b["size_bytes"] != 4321 for b in blobs)
    assert doc(pg, A, "b")["blob_sha"] == lf.sha("b")  # a blob inside the root is still linked


def test_a_raw_blob_that_appears_later_is_linked_on_reimport(pg: Engine, fx: lf.Fixture) -> None:
    run(pg, fx)
    assert doc(pg, "aton", "c")["blob_sha"] is None  # no size in the clone and no file yet
    path = fx.blob_path("c")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"y" * 77)
    stats = run(pg, fx)
    assert stats.documents_imported == 1 and stats.blobs == 1  # not skipped as "unchanged"
    c = doc(pg, "aton", "c")
    assert c["blob_sha"] == lf.sha("c") and c["meta"]["legacy"]["blob_linked"] is True
    (blob,) = rows(pg, "SELECT * FROM blobs WHERE sha256 = :h", h=lf.sha("c"))
    assert blob["uri"] == path.as_uri() and blob["size_bytes"] == 77
    assert run(pg, fx).documents_imported == 0  # and now it is settled


def test_a_parsed_directory_symlink_loop_falls_back_to_sections(pg: Engine, fx: lf.Fixture) -> None:
    a_doc = lf.DEFAULT_DOCS[0]
    directory = fx.parsed_dir(a_doc)
    shutil.rmtree(directory)
    directory.symlink_to(directory)
    stats = run(pg, fx)
    assert stats.documents_failed == 0 and stats.errors == []
    a = doc(pg, A, "a")
    assert a["meta"]["legacy"]["text_source"] == "sections"
    assert a["clean_text"] == lf.clean_text(a_doc)
    chunks = rows(pg, "SELECT count(*) AS n FROM chunks WHERE document_id = :d", d=a["id"])
    assert chunks[0]["n"] == 2
    directory.unlink()  # the loop is repaired: the parsed files are read again
    lf.write_parsed(fx, a_doc)
    assert run(pg, fx).documents_imported >= 1
    assert doc(pg, A, "a")["meta"]["legacy"]["text_source"] == "article.json"


def test_changed_source_language_updates_documents_without_their_own(
    pg: Engine, tmp_path: Path
) -> None:
    fx = lf.build(tmp_path, [lf.Doc(A, "n", paragraphs=["Body."], language=None)])
    run(pg, fx)
    assert doc(pg, A, "n")["lang"] == "en"
    yaml = fx.config_dir / "research_document_sources.yaml"
    yaml.write_text(
        yaml.read_text().replace(
            "    language: en\n    tags: [macro", "    language: ru\n    tags: [macro"
        )
    )
    stats = run(pg, fx)
    assert stats.documents_imported == 1 and stats.documents_unchanged == 0
    assert doc(pg, A, "n")["lang"] == "ru"


def test_unusable_article_json_does_not_hide_fallback_text(pg: Engine, fx: lf.Fixture) -> None:
    path = fx.parsed_dir(lf.DEFAULT_DOCS[0]) / "article.json"
    path.write_text(json.dumps({"sections": [None]}), encoding="utf-8")
    run(pg, fx)
    a = doc(pg, A, "a")
    assert a["meta"]["legacy"]["text_state"] == "loaded"
    assert a["meta"]["legacy"]["text_source"] == "article.md"
    assert "Inflation slowed to 8.1 percent." in a["clean_text"]


def test_unusable_article_json_with_no_fallback_is_missing_and_retried(
    pg: Engine, tmp_path: Path
) -> None:
    only_a = lf.Doc(**{**lf.DEFAULT_DOCS[0].__dict__, "write_sections": False})
    fx = lf.build(tmp_path, [only_a])
    json_path = fx.parsed_dir(only_a) / "article.json"
    good = json_path.read_text(encoding="utf-8")
    json_path.write_text(json.dumps({"sections": []}), encoding="utf-8")
    (fx.parsed_dir(only_a) / "article.md").unlink()
    run(pg, fx)
    first = doc(pg, A, "a")
    assert first["clean_text"] is None and first["meta"]["legacy"]["text_state"] == "missing"
    json_path.write_text(good, encoding="utf-8")
    assert run(pg, fx).documents_imported == 1
    assert doc(pg, A, "a")["clean_text"] == lf.clean_text(only_a)


def test_unreachable_parsed_files_do_not_erase_text_and_are_retried(
    pg: Engine, tmp_path: Path
) -> None:
    only_a = [d for d in lf.DEFAULT_DOCS if d.source_id == A and d.label == "a"]
    nosections = [lf.Doc(**{**only_a[0].__dict__, "write_parsed": False, "write_sections": False})]
    fx = lf.build(tmp_path, nosections)
    run(pg, fx)
    first = doc(pg, A, "a")
    assert first["clean_text"] is None and first["meta"]["legacy"]["text_state"] == "missing"
    lf.write_parsed(fx, nosections[0])  # ARCHIVE comes back
    stats = run(pg, fx)
    assert stats.documents_imported == 1  # not skipped as "unchanged"
    second = doc(pg, A, "a")
    assert second["clean_text"] == lf.clean_text(nosections[0])
    assert rows(pg, "SELECT count(*) AS n FROM chunks")[0]["n"] == 2
    for p in fx.archive_root.rglob("article.*"):  # and gone again: text stays
        p.unlink()
    run(pg, fx)
    assert doc(pg, A, "a")["clean_text"] == second["clean_text"]
    assert rows(pg, "SELECT count(*) AS n FROM chunks")[0]["n"] == 2


def test_owner_fields_on_sources_survive_a_reimport(pg: Engine, fx: lf.Fixture) -> None:
    run(pg, fx)
    with pg.begin() as conn:
        conn.execute(text("UPDATE sources SET my_pick = true, notes = 'mine' WHERE slug = 'aton'"))
    run(pg, fx)
    (aton,) = rows(pg, "SELECT my_pick, notes FROM sources WHERE slug = 'aton'")
    assert aton["my_pick"] is True and aton["notes"] == "mine"


# --- resumable, batches, progress, since -------------------------------------------------


def test_batches_commit_separately_and_a_crash_resumes(
    pg: Engine, fx: lf.Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = load_module._import_batch
    calls = {"n": 0}

    def crash_on_third(*args: Any, **kwargs: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt("simulated crash")
        real(*args, **kwargs)

    monkeypatch.setattr(load_module, "_import_batch", crash_on_third)
    with pytest.raises(KeyboardInterrupt):
        run(pg, fx, batch_size=3)
    # the two completed batches are committed, the crashed one left nothing
    assert counts(pg)["documents"] == 6
    monkeypatch.setattr(load_module, "_import_batch", real)
    stats = run(pg, fx, batch_size=3)
    assert stats.documents_unchanged == 6 and stats.documents_imported == 3
    assert counts(pg)["documents"] == len(lf.DEFAULT_DOCS)

    assert counts(pg)["chunks"] == 4  # A: 2 located, B: 1, H: 1; secondary and unparsed: none


def test_a_failing_document_does_not_sink_its_batch(
    pg: Engine, fx: lf.Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = load_module.map_document

    def poison(doc_, **kwargs: Any):
        mapped = real(doc_, **kwargs)
        if doc_.content_hash == lf.sha("e"):
            mapped.row["published_at"] = datetime(1800, 1, 1, tzinfo=UTC)  # violates the CHECK
            mapped.row["published_at_confidence"] = "high"
        return mapped

    monkeypatch.setattr(load_module, "map_document", poison)
    stats = run(pg, fx, batch_size=100)
    assert stats.documents_failed == 1 and len(stats.errors) == 1
    assert lf.sha("e") in stats.errors[0]
    assert counts(pg)["documents"] == len(lf.DEFAULT_DOCS) - 1
    # the rest of the batch is intact, including its chunks
    assert doc(pg, A, "a")["clean_text"]


def test_malformed_article_json_does_not_stop_the_batch(pg: Engine, fx: lf.Fixture) -> None:
    (fx.parsed_dir(lf.DEFAULT_DOCS[0]) / "article.json").write_text(
        json.dumps({"sections": [None, {"heading": "Kept", "blocks": [None, 4]}]}),
        encoding="utf-8",
    )
    stats = run(pg, fx, batch_size=100)
    assert stats.documents_failed == 0 and stats.errors == []
    assert counts(pg)["documents"] == len(lf.DEFAULT_DOCS)
    assert doc(pg, A, "a")["clean_text"] == "Kept"


def test_a_document_that_cannot_be_mapped_is_reported_and_the_rest_imported(
    pg: Engine, fx: lf.Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = load_module.map_document

    def explode(doc_, **kwargs: Any):
        if doc_.content_hash == lf.sha("e"):
            raise AttributeError("'NoneType' object has no attribute 'get'")
        return real(doc_, **kwargs)

    monkeypatch.setattr(load_module, "map_document", explode)
    stats = run(pg, fx, batch_size=100)
    assert stats.documents_failed == 1 and len(stats.errors) == 1
    assert lf.sha("e") in stats.errors[0] and "AttributeError" in stats.errors[0]
    assert stats.documents_seen == len(lf.DEFAULT_DOCS)
    assert stats.documents_imported == len(lf.DEFAULT_DOCS) - 1
    assert counts(pg)["documents"] == len(lf.DEFAULT_DOCS) - 1
    assert doc(pg, A, "a")["clean_text"]


def test_progress_is_reported_per_batch(pg: Engine, fx: lf.Fixture) -> None:
    lines: list[str] = []
    run(pg, fx, batch_size=4, progress=lines.append)
    batch_lines = [ln for ln in lines if ln.startswith(("4/9", "8/9", "9/9"))]
    assert len(batch_lines) == 3
    assert lines[-1].startswith("done:") and "9 imported" in lines[-1]
    assert any("sources" in ln and "documents to consider" in ln for ln in lines)


def test_since_limits_the_import(pg: Engine, fx: lf.Fixture) -> None:
    stats = run(pg, fx, since=datetime(2026, 1, 1))
    assert stats.documents_seen == len(lf.DEFAULT_DOCS) - 1
    assert rows(pg, "SELECT count(*) AS n FROM documents WHERE title = 'Ancient'")[0]["n"] == 0


def test_a_source_with_nothing_in_range_is_not_created(pg: Engine, tmp_path: Path) -> None:
    old = lf.build(
        tmp_path,
        [lf.Doc("old_src", "z", collected_at=datetime(2020, 1, 1), first_collected_at=None)],
    )
    stats = import_legacy(pg, old.duckdb, old.archive_root, since=datetime(2026, 1, 1))
    assert stats.documents_seen == 0
    assert counts(pg)["sources"] == 0


def test_import_is_read_only_for_the_archive(pg: Engine, fx: lf.Fixture) -> None:
    db_before = file_state(fx.duckdb)
    tree_before = tree(fx.archive_root)
    contents = {p: p.read_bytes() for p in fx.archive_root.rglob("*") if p.is_file()}
    run(pg, fx)
    run(pg, fx)
    assert file_state(fx.duckdb) == db_before
    assert tree(fx.archive_root) == tree_before
    assert {p: p.read_bytes() for p in fx.archive_root.rglob("*") if p.is_file()} == contents
    assert not list(fx.duckdb.parent.glob("*.wal"))
