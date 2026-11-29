"""Q7 uses the real migrated stores; all acquisition/LLM I/O stays offline."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import Engine, event, select, text
from sqlalchemy.orm import Session

from mi.annotation.store import SeatConfig, store_annotation
from mi.core.ids import sha256_text
from mi.core.settings import Settings
from mi.db import migrate
from mi.db.models import Annotation, Blob, DisclosureScore, Document, Source
from mi.edisclosure.scorer import score_and_persist_filing
from mi.tb_feed.snapshot import export_snapshot, read_changes, read_snapshot, verify_snapshot

pytestmark = pytest.mark.db


@pytest.fixture
def feed_data(engine: Engine) -> dict:
    tag = uuid.uuid4().hex
    old = datetime.now(UTC) - timedelta(days=3)
    body = "Сбер объявил дивиденды"
    sha = sha256_text(body + tag)
    with Session(engine) as session, session.begin():
        source = Source(
            slug=f"feed-{tag}",
            name="Russian RSS",
            source_type="rss",
            region_tags=["RU"],
            config={"secret": "DO NOT EXPORT"},
            created_at=old,
            updated_at=old,
        )
        session.add(source)
        session.add(Blob(sha256=sha, uri="https://invalid.example/must-not-fetch", size_bytes=100))
        session.flush()

        def doc(**kwargs: object) -> Document:
            return Document(
                source_id=source.id,
                blob_sha=sha,
                lang="ru",
                doc_type="news",
                title=body,
                clean_text=body,
                text_sha256=sha256_text(body),
                published_at=old - timedelta(days=100),
                published_at_confidence="high",
                published_at_tz="Europe/Moscow",
                first_seen_at=old,
                ingested_at=old,
                available_at=old - timedelta(days=100),
                created_at=old,
                updated_at=old,
                **kwargs,
            )

        news = doc(
            story_cluster_id=f"story-{tag}", meta={"importer": "news_unified", "article_id": tag}
        )
        repost = doc(story_cluster_id=f"story-{tag}", url=f"https://example.invalid/{tag}")
        filing = doc(
            meta={
                "summary": "Дивиденды рекомендованы",
                "body": body,
                "filing_type": "dividend",
                "legacy_article_ids_by_ticker": {"SBER": tag},
            }
        )
        filing.doc_type = "disclosure"
        unrelated = doc()
        unrelated.lang = "en"
        unrelated_source = Source(
            slug=f"us-{tag}",
            name="US",
            source_type="rss",
            region_tags=["US"],
            created_at=old,
            updated_at=old,
        )
        session.add(unrelated_source)
        session.flush()
        unrelated.source_id = unrelated_source.id
        telegram = doc()
        tg_source = Source(
            slug=f"tg-{tag}",
            name="Telegram RU",
            source_type="telegram",
            region_tags=["RU"],
            created_at=old,
            updated_at=old,
        )
        session.add(tg_source)
        session.flush()
        telegram.source_id = tg_source.id
        telegram.doc_type = "post"
        session.add_all([news, repost, filing, unrelated, telegram])
        session.flush()
        ann = store_annotation(
            session,
            doc=news,
            seat_config=SeatConfig(
                seat="feed-seat",
                provider="codex",
                mode="cli",
                requested_model="gpt-6.1-sol",
                effort="high",
                cli_version="test-cli",
            ),
            payload={
                "event_type": "dividend",
                "is_new_information": True,
                "surprise": 1,
                "summary_en": "Sber announced a dividend.",
                "entities": [
                    {
                        "kind": "ticker",
                        "unresolved_text": "Сбер",
                        "direction": 1,
                        "magnitude": 1,
                        "sentiment": 0.5,
                        "expected_horizon": "days",
                        "confidence": 0.8,
                        "evidence_quote": "Сбер",
                    }
                ],
            },
            raw_output={"test": "raw"},
        )
        score, _ = score_and_persist_filing(
            session,
            document_id=filing.id,
            filing_key=tag,
            ticker="SBER",
            title=body,
            summary=filing.meta["summary"],
            body=body,
            filing_type="dividend",
        )
        return {
            "news": news.id,
            "repost": repost.id,
            "filing": filing.id,
            "telegram": telegram.id,
            "unrelated": unrelated.id,
            "annotation": ann.id,
            "score": score.id,
            "source": source.id,
            "story": f"story-{tag}",
            "old": old,
            "tag": tag,
        }


def _settings(tmp_path: Path) -> Settings:
    return Settings(data_root=tmp_path, allow_any_data_root=True)


def _by_id(rows: dict, table: str, key: object) -> dict:
    return next(row for row in rows[table] if row["id"] == str(key))


def test_raw_documents_registry_provenance_stories_and_scoped_sources(
    engine: Engine, feed_data: dict, tmp_path: Path
) -> None:
    directory = export_snapshot(engine, settings=_settings(tmp_path))
    rows = read_snapshot(directory)
    news = _by_id(rows, "documents", feed_data["news"])
    payload = json.loads(news["payload"])
    assert payload["clean_text"] == "Сбер объявил дивиденды"
    assert payload["source"]["id"] == str(feed_data["source"])
    assert payload["meta"]["article_id"] == feed_data["tag"]
    assert payload["published_at_tz"] == "Europe/Moscow"
    assert payload["published_at_confidence"] == "high"
    assert "config" not in payload["source"]
    assert "DO NOT EXPORT" not in news["payload"]
    assert (
        news["available_at"] >= feed_data["old"] > datetime.fromisoformat(payload["available_at"])
    )
    ids = {row["id"] for row in rows["documents"]}
    assert str(feed_data["unrelated"]) not in ids
    assert str(feed_data["telegram"]) in ids
    assert str(feed_data["filing"]) in ids
    story = json.loads(_by_id(rows, "stories", feed_data["story"])["payload"])
    assert {row["document_id"] for row in story["sightings"]} == {
        str(feed_data["news"]),
        str(feed_data["repost"]),
    }


def test_reuses_annotations_entities_runs_and_disclosure_scores(
    engine: Engine, feed_data: dict, tmp_path: Path
) -> None:
    rows = read_snapshot(export_snapshot(engine, settings=_settings(tmp_path)))
    ann = _by_id(rows, "annotations", feed_data["annotation"])
    payload = json.loads(ann["payload"])
    assert payload["event_type"] == "dividend" and payload["surprise"] == 1
    assert payload["run"]["task"] == "annotation"
    assert payload["run"]["provider"] == "codex"
    assert payload["run"]["prompt_sha"] and payload["template_sha"]
    assert payload["requested_model"] == "gpt-6.1-sol" and payload["cli_version"]
    assert payload["input_signature"] and payload["seat_revision"]
    assert "raw_json" not in payload["run"]
    entities = [
        row for row in rows["annotation_entities"] if row["document_id"] == str(feed_data["news"])
    ]
    assert len(entities) == 1
    entity = json.loads(entities[0]["payload"])
    assert entity["annotation_id"] == str(feed_data["annotation"])
    assert entity["evidence_quote"] == "Сбер" and entity["sentiment"] == 0.5
    score = json.loads(_by_id(rows, "disclosure_scores", feed_data["score"])["payload"])
    with Session(engine) as session:
        stored = session.get(DisclosureScore, feed_data["score"])
        assert score["sentiment"] == stored.sentiment
        assert score["input_signature"] == stored.input_signature
        assert score["scorer_version"] == stored.scorer_version


def test_pit_cutoff_excludes_recovered_text_late_annotations_and_scores(
    engine: Engine, feed_data: dict, tmp_path: Path
) -> None:
    cutoff = feed_data["old"] + timedelta(hours=1)
    rows = read_snapshot(export_snapshot(engine, settings=_settings(tmp_path), as_of=cutoff))
    assert _by_id(rows, "documents", feed_data["news"])
    assert str(feed_data["annotation"]) not in {row["id"] for row in rows["annotations"]}
    assert str(feed_data["score"]) not in {row["id"] for row in rows["disclosure_scores"]}
    with Session(engine) as session, session.begin():
        doc = session.get(Document, feed_data["news"])
        doc.clean_text = "recovered today"
        doc.content_version = 2
        doc.edited_at = datetime.now(UTC)
    rows = read_snapshot(export_snapshot(engine, settings=_settings(tmp_path), as_of=cutoff))
    assert str(feed_data["news"]) not in {row["id"] for row in rows["documents"]}
    assert "recovered today" not in str(rows)


def test_revision_delta_retracts_stale_annotations_entities_and_scores(
    engine: Engine, feed_data: dict, tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    first = export_snapshot(engine, settings=settings)
    token = verify_snapshot(first)["watermark"]
    with Session(engine) as session, session.begin():
        for key in ("news", "filing"):
            doc = session.get(Document, feed_data[key])
            doc.clean_text = "new revision"
            doc.content_version += 1
            doc.edited_at = datetime.now(UTC)
            doc.meta = {
                **doc.meta,
                "body": "new revision",
                "revisions": [
                    {
                        "version": 1,
                        "text_sha256": doc.text_sha256,
                        "superseded_at": doc.edited_at.isoformat(),
                    }
                ],
            }
    second = export_snapshot(engine, settings=settings, since=token)
    changes = read_changes(second, since=token)
    assert any(
        row["table"] == "documents"
        and row["id"] == str(feed_data["news"])
        and row["operation"] == "upsert"
        and row["content_version"] == 2
        for row in changes
    )
    assert any(
        row["table"] == "annotations"
        and row["id"] == str(feed_data["annotation"])
        and row["operation"] == "delete"
        for row in changes
    )
    assert any(
        row["table"] == "annotation_entities"
        and row["document_id"] == str(feed_data["news"])
        and row["operation"] == "delete"
        for row in changes
    )
    assert any(
        row["table"] == "disclosure_scores"
        and row["id"] == str(feed_data["score"])
        and row["operation"] == "delete"
        for row in changes
    )
    revised = json.loads(_by_id(read_snapshot(second), "documents", feed_data["news"])["payload"])
    assert revised["meta"]["revisions"][0]["version"] == 1
    assert verify_snapshot(first)["watermark"] == token  # immutable base
    state = {
        name: {row["id"]: row for row in records} for name, records in read_snapshot(first).items()
    }
    for change in changes:
        if change["operation"] == "delete":
            state[change["table"]].pop(change["id"], None)
        else:
            state[change["table"]][change["id"]] = {
                key: value for key, value in change.items() if key not in {"table", "operation"}
            }
    assert state == {
        name: {row["id"]: row for row in records} for name, records in read_snapshot(second).items()
    }


def test_late_commit_with_old_tied_timestamps_has_no_gap_or_duplicate(
    engine: Engine, feed_data: dict, tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    with Session(engine) as pending, pending.begin():
        old = feed_data["old"]
        late = Document(
            source_id=feed_data["source"],
            lang="ru",
            doc_type="news",
            clean_text="late commit",
            first_seen_at=old,
            ingested_at=old,
            available_at=old,
            created_at=old,
            updated_at=old,
        )
        pending.add(late)
        pending.flush()
        late_id = str(late.id)
        first = export_snapshot(engine, settings=settings)
        assert late_id not in {row["id"] for row in read_snapshot(first)["documents"]}
    token = verify_snapshot(first)["watermark"]
    second = export_snapshot(engine, settings=settings, since=token)
    changes = read_changes(second, since=token)
    assert (
        len([row for row in changes if row["table"] == "documents" and row["id"] == late_id]) == 1
    )
    third = export_snapshot(engine, settings=settings, since=verify_snapshot(second)["watermark"])
    assert read_changes(third, since=verify_snapshot(second)["watermark"]) == []


def test_read_only_repeatable_read_single_head_and_no_store_changes(
    engine: Engine, feed_data: dict, tmp_path: Path
) -> None:
    seen = []

    def inspect_read(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith("SELECT documents."):
            seen.append(
                (
                    conn.exec_driver_sql("SHOW transaction_read_only").scalar_one(),
                    conn.exec_driver_sql("SHOW transaction_isolation").scalar_one(),
                )
            )

    with engine.connect() as conn:
        before = conn.execute(text("SELECT count(*) FROM events")).scalar_one()
    event.listen(engine, "after_cursor_execute", inspect_read)
    try:
        out = export_snapshot(engine, settings=_settings(tmp_path))
    finally:
        event.remove(engine, "after_cursor_execute", inspect_read)
    assert seen == [("on", "repeatable read")]
    heads = migrate.heads()
    assert len(heads) == 1
    assert verify_snapshot(out)["alembic_revision"] == heads[0]
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM events")).scalar_one() == before
    with Session(engine) as session:
        assert (
            session.scalar(select(Annotation.id).where(Annotation.id == feed_data["annotation"]))
            == feed_data["annotation"]
        )


@pytest.mark.parametrize(
    "bound",
    [
        "available_at",
        "first_seen_at",
        "ingested_at",
        "edited_at",
        "created_at",
        "updated_at",
        "revision",
        "source",
    ],
)
def test_every_effective_knowledge_bound_is_used_in_pit_filter(
    engine: Engine, feed_data: dict, tmp_path: Path, bound: str
) -> None:
    cutoff = datetime.now(UTC)
    future = cutoff + timedelta(days=1)
    with Session(engine) as session, session.begin():
        doc = session.get(Document, feed_data["news"])
        if bound == "revision":
            doc.meta = {
                **doc.meta,
                "revisions": [{"version": 1, "superseded_at": future.isoformat()}],
            }
        elif bound == "source":
            session.get(Source, feed_data["source"]).updated_at = future
        else:
            setattr(doc, bound, future)
    cutoff = datetime.now(UTC)
    rows = read_snapshot(export_snapshot(engine, settings=_settings(tmp_path), as_of=cutoff))
    assert str(feed_data["news"]) not in {row["id"] for row in rows["documents"]}
    assert str(feed_data["annotation"]) not in {row["id"] for row in rows["annotations"]}


def test_metadata_only_change_and_low_confidence_timezone_are_preserved(
    engine: Engine, feed_data: dict, tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    first = export_snapshot(engine, settings=settings)
    token = verify_snapshot(first)["watermark"]
    with Session(engine) as session, session.begin():
        doc = session.get(Document, feed_data["news"])
        doc.published_at_confidence = "low"
        doc.published_at_tz = "date_only:Europe/Moscow"
        doc.meta = {**doc.meta, "published_at_date_only": True}
    out = export_snapshot(engine, settings=settings, since=token)
    changes = read_changes(out, since=token)
    changed = next(
        row
        for row in changes
        if row["table"] == "documents" and row["id"] == str(feed_data["news"])
    )
    payload = json.loads(changed["payload"])
    assert changed["content_version"] == 1
    assert payload["anchors_next_session_open"] is True
    assert payload["published_at_confidence"] == "low"
    assert payload["published_at_tz"] == "date_only:Europe/Moscow"
