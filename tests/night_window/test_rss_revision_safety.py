"""Cancellation and concurrent feed revisions must preserve durable RSS obligations."""

from datetime import timedelta

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from mi.collectors.blobs import BlobStore
from mi.collectors.http import HttpResponse
from mi.collectors.rss import RssCollector
from mi.collectors.scheduler import work
from mi.collectors.sources import SourceRef
from mi.db import queue
from mi.db.models import Document, FetchState, Job, JobState
from mi.ops.window import WindowExpired
from tests.night_window.test_lifecycle import NIGHT, ready, source
from tests.night_window.test_light_polling import ARTICLE, FEED, RecordedClient

pytestmark = pytest.mark.db
REVISED_FEED = FEED.replace(b"Policy news", b"Revised policy").replace(
    b"Short feed summary.", b"Revised feed summary."
)
REVISED_ARTICLE = ARTICLE.replace(b"Policy news", b"Revised policy").replace(
    b"A central bank announced", b"Revised guidance confirmed"
)


class RevisedClient(RecordedClient):
    def get(self, url, validators=None, **kwargs):
        self.calls.append(url)
        return HttpResponse(
            url,
            url,
            200,
            {"content-type": "application/rss+xml" if url.endswith("feed") else "text/html"},
            REVISED_FEED if url.endswith("feed") else REVISED_ARTICLE,
        )


@pytest.mark.parametrize("revised_has_body", [False, True])
def test_inflight_fulltext_fences_new_revision_at_write(engine, clock, settings, revised_has_body):
    row = source(engine, "rss", fetch_full_text=True, request_delay_seconds=0)
    ref = SourceRef.from_row(row)
    RssCollector(engine, ref, BlobStore(settings), client=RecordedClient()).run()
    with Session(engine) as session:
        item = session.scalar(select(Job)).payload["item"]
    clock[0] = NIGHT + timedelta(days=1)
    newer = []

    class OldClient(RecordedClient):
        def get(self, url, validators=None, **kwargs):
            # Commit a newer revision *after* the old job's admission/freshness read.
            newer_ref = ref if revised_has_body else SourceRef.from_row(row)
            if not revised_has_body:
                from dataclasses import replace

                newer_ref = replace(newer_ref, config={**row.config, "fetch_full_text": False})
            result = RssCollector(
                engine, newer_ref, BlobStore(settings), client=RevisedClient()
            ).run()
            assert result.status == "ok"
            with Session(engine) as session:
                doc = session.scalar(select(Document))
                newer.append(
                    (
                        doc.id,
                        doc.title,
                        doc.clean_text,
                        doc.blob_sha,
                        doc.content_version,
                        doc.meta,
                        doc.text_sha256,
                    )
                )
            return HttpResponse(url, url, 200, {"content-type": "text/html"}, ARTICLE)

    result = RssCollector(engine, ref, BlobStore(settings), client=OldClient()).run_full_text(item)
    assert result.status == "ok"  # Superseded work is harmless, including an unfilled newer body.
    with Session(engine) as session:
        doc = session.scalar(select(Document))
        assert (
            doc.id,
            doc.title,
            doc.clean_text,
            doc.blob_sha,
            doc.content_version,
            doc.meta,
            doc.text_sha256,
        ) == newer[0]


@pytest.mark.parametrize("existing_body", [False, True])
def test_cancel_after_enqueue_rolls_back_capture_and_job_together(
    engine, clock, settings, monkeypatch, existing_body
):
    row = source(engine, "rss", fetch_full_text=True, request_delay_seconds=0)
    ref = SourceRef.from_row(row)
    original = None
    if existing_body:
        clock[0] = NIGHT
        RssCollector(engine, ref, BlobStore(settings), client=RecordedClient()).run()
        with Session(engine) as session:
            doc = session.scalar(select(Document))
            original = (doc.id, doc.meta["feed_entry_sha"], doc.content_version)
        clock[0] = NIGHT + timedelta(hours=10)
    enqueue = queue.enqueue

    def cancel_after_enqueue(*args, **kwargs):
        result = enqueue(*args, **kwargs)
        assert result.created
        raise WindowExpired()

    with monkeypatch.context() as patch:
        patch.setattr(queue, "enqueue", cancel_after_enqueue)
        with pytest.raises(WindowExpired):
            RssCollector(engine, ref, BlobStore(settings), client=RevisedClient()).run()
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Job)) == 0
        doc = session.scalar(select(Document))
        if original:
            assert (doc.id, doc.meta["feed_entry_sha"], doc.content_version) == original
        else:
            assert doc is None
        # An interrupted capture must not acknowledge feed validators either.
        assert session.scalar(select(func.count()).select_from(FetchState)) == bool(original)
    clock[0] += timedelta(hours=1)
    RssCollector(engine, ref, BlobStore(settings), client=RevisedClient()).run()
    with Session(engine) as session:
        job_id = session.scalar(select(Job.id))
        captured_sha = session.scalar(select(Document)).meta["feed_entry_sha"]
    clock[0] = NIGHT + timedelta(days=1)
    ready(engine)
    client = RevisedClient()
    report = work(engine, settings=settings, enabled_kinds=["rss"], client_factory=lambda _: client)
    assert report.results[0].status == "ok"
    assert client.calls == ["https://example.org/article"]
    with Session(engine) as session:
        assert session.get(Job, job_id).state == JobState.DONE
        assert session.scalar(select(func.count()).select_from(Document)) == 1
        doc = session.scalar(select(Document))
        assert doc.meta["feed_entry_sha"] == captured_sha
        assert doc.meta["full_text_fetched"]
        assert "Revised guidance confirmed" in doc.clean_text
    assert not work(
        engine, settings=settings, enabled_kinds=["rss"], client_factory=lambda _: client
    ).results
