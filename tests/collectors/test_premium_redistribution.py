"""Premium bodies never cross the distribution boundary (Q10b round 1; offline).

A WSJ article is collected through the real ingestion entry point (``RssCollector`` with
``premium_full_text`` and a synthetic stored session); every consumer that would carry its text
to a reader, a model provider, prod or a training set is then checked against it. A public
document with overlapping words is the control: it must still flow everywhere.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from mi.annotation.prompts import to_llm_document
from mi.annotation.runner import _missing_documents
from mi.annotation.selection import SelectionPolicy
from mi.annotation.store import SeatConfig
from mi.annotation.triage import triage_candidates, triage_document
from mi.annotation.trial import suggest_trial_set
from mi.api import models as m
from mi.api.service import READ_OPERATIONS, Service
from mi.collectors.blobs import BlobStore
from mi.collectors.rss import RssCollector
from mi.core.ids import sha256_text
from mi.core.redistribution import WITHHELD, is_premium_body
from mi.core.settings import Settings
from mi.db.export import export_training_jsonl
from mi.db.models import Document, LicenseClass, Source
from mi.eval.schema import EvalSet
from mi.mcp.server import create_server
from mi.retrieval.filters import SearchFilters
from mi.retrieval.search import search
from mi.tb_feed import snapshot

from .conftest import Site, add_source
from .test_rss_premium import (
    _feed,
    _premium_hosts_are_public,  # noqa: F401 (autouse: www.wsj.com without DNS)
    _session,
    _world,
)

pytestmark = pytest.mark.db

CONTROL = "Balance sheet normalization outlook from a public desk."
OPS = {op.name: op for op in READ_OPERATIONS}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def corpus(engine: Engine, site: Site, settings: Settings, data_root: Path) -> dict:
    """Three premium bodies collected through the session, and one public control document."""
    _session(data_root)
    world = _world()
    source = add_source(
        engine,
        "wsj_markets",
        _feed(site),
        source_type="rss",
        license_class=LicenseClass.PREMIUM,
        # a Russian-feed flag on the source: eligibility alone must not export a premium body
        config={"premium_full_text": {"enabled": True}, "russian_feed": True},
    )
    result = RssCollector(
        engine, source, BlobStore(settings), playwright_factory=world.factory
    ).run()
    assert result.status == "ok", result.error
    now = datetime.now(UTC)
    with Session(engine) as s, s.begin():
        premium = {d.id: d.clean_text for d in s.scalars(select(Document))}
        public = Source(
            slug="public_desk",
            name="Public desk",
            source_type="rss",
            license_class=LicenseClass.PUBLIC,
            config={"russian_feed": True},
        )
        s.add(public)
        s.flush()
        control = Document(
            source_id=public.id,
            title="Public outlook",
            lang="en",
            doc_type="news",
            clean_text=CONTROL,
            text_sha256=sha256_text(CONTROL),
            available_at=now - timedelta(minutes=1),
            meta={"collector": "rss"},
        )
        s.add(control)
        s.flush()
        from mi.core.chunking import sync_document_chunks

        sync_document_chunks(s, control.id, CONTROL)
        control_id = control.id
    assert len(premium) == 3 and all(premium.values())
    with Session(engine) as s:
        for doc in s.scalars(select(Document).where(Document.id.in_(premium))):
            assert is_premium_body(doc.meta) and doc.meta["license_class"] == "premium"
    return {"premium": premium, "control": control_id}


def _bodies_absent(payload: str, corpus: dict) -> None:
    for body in corpus["premium"].values():
        # any 80-character window of a stored premium body is absent from the payload
        assert body[:80] not in payload and body[-80:] not in payload


def test_api_documents_follow_premium_policy(engine, settings, corpus, allow_premium):
    service = Service(engine, settings)
    response = service.execute(OPS["documents"], m.DocumentsRequest(limit=100))
    items = {item.id: item for item in response.items}
    assert set(items) == {*corpus["premium"], corpus["control"]}
    for doc_id, body in corpus["premium"].items():
        item = items[doc_id]
        assert item.title is not None and item.url
        if allow_premium:
            assert item.content.text == body and item.content_withheld is None
        else:
            assert item.content is None and item.content_withheld == WITHHELD
    control = items[corpus["control"]]
    assert control.content.text == CONTROL and control.content_withheld is None


@pytest.mark.anyio
async def test_mcp_documents_and_search_follow_premium_policy(
    engine, settings, corpus, allow_premium
):
    server = create_server(Service(engine, settings))
    async with create_connected_server_and_client_session(server) as session:
        documents = await session.call_tool("documents", {"limit": 100})
        found = await session.call_tool("search", {"query": "balance sheet normalization"})
    assert not documents.isError and not found.isError
    premium = {str(doc_id) for doc_id in corpus["premium"]}
    withheld = {
        item["id"] for item in documents.structuredContent["items"] if item["content"] is None
    }
    assert withheld == (set() if allow_premium else premium)
    hits = {hit["document_id"] for hit in found.structuredContent["items"]}
    assert hits == {str(corpus["control"])} | (premium if allow_premium else set())
    if not allow_premium:
        for result in (documents, found):
            _bodies_absent(json.dumps(result.structuredContent), corpus)
            _bodies_absent(result.content[0].text, corpus)


def test_search_and_brief_retrieval_follow_premium_policy(engine, corpus, allow_premium):
    with engine.connect() as conn:
        hits = search(conn, "balance sheet normalization", filters=SearchFilters(), k=50)
    expected = {corpus["control"]}
    if allow_premium:
        expected.update(corpus["premium"])
    assert {hit.document_id for hit in hits} == expected


def test_russian_feed_for_prod_follows_premium_policy(engine, corpus, allow_premium):
    rows, _revision = snapshot._collect(engine, datetime.now(UTC) + timedelta(minutes=5))
    exported = {row["document_id"]: row["payload"] for row in rows["documents"]}
    assert str(corpus["control"]) in exported
    for doc_id in corpus["premium"]:
        if allow_premium:
            assert is_premium_body(json.loads(exported[str(doc_id)])["meta"])
        else:
            assert str(doc_id) not in exported
    if not allow_premium:
        _bodies_absent(json.dumps(rows, default=str), corpus)


def test_annotation_runner_and_prompts_follow_premium_policy(engine, corpus, allow_premium):
    seat = SeatConfig(
        seat="seat-a",
        provider="test",
        mode="cli",
        requested_model="model",
        effort="high",
        cli_version="v1",
    )
    with Session(engine) as s:
        missing = _missing_documents(s, seat, frozenset(), 100, set())
        expected = {corpus["control"]}
        if allow_premium:
            expected.update(corpus["premium"])
        assert {doc.id for doc in missing} == expected
        doc_id, body = next(iter(corpus["premium"].items()))
        premium = s.get(Document, doc_id)
        if allow_premium:
            assert to_llm_document(premium).text == body
        else:
            with pytest.raises(ValueError, match=WITHHELD):
                to_llm_document(premium)


def test_triage_and_trial_follow_premium_policy(engine, corpus, allow_premium):
    policy = SelectionPolicy(min_chars=1)
    with Session(engine) as s, s.begin():
        docs = triage_candidates(
            s,
            seat_revision="fake",
            policy=policy,
            limit=100,
            attempted=set(),
            source_condition=True,
        )
        expected = {corpus["control"]}
        if allow_premium:
            expected.update(corpus["premium"])
        assert {doc.id for doc in docs} == expected
        for doc_id in corpus["premium"]:
            premium = s.get(Document, doc_id)
            premium.doc_type = "filing"
            if allow_premium:
                assert triage_document(premium, source_slug="wsj", policy=policy).text
            else:
                with pytest.raises(ValueError, match="premium body withheld"):
                    triage_document(premium, source_slug="wsj", policy=policy)
        assert set(suggest_trial_set(s, seed=1, limit=100, policy=policy)) == (
            set(corpus["premium"]) if allow_premium else set()
        )


def test_training_export_follows_premium_policy(engine, corpus, allow_premium):
    with Session(engine) as s:
        rows = [
            {"id": str(d.id), "story_cluster_id": None, "meta": d.meta, "text": d.clean_text}
            for d in s.scalars(select(Document))
        ]
    premium = next(row for row in rows if is_premium_body(row["meta"]))
    nested = [{"id": "nested", "document": {"meta": premium["meta"], "text": premium["text"]}}]
    written = export_training_jsonl(
        rows + nested, "training.jsonl", frozen_gold_sets=[EvalSet(frozen=True, documents=[])]
    )
    assert written == (5 if allow_premium else 1)
    from mi.core.guard import check_data_root

    text = (check_data_root() / "eval" / "training.jsonl").read_text()
    assert CONTROL in text
    if allow_premium:
        output = {row["id"]: row for row in map(json.loads, text.splitlines())}
        assert output[premium["id"]]["license_class"] == "premium"
        assert output["nested"]["full_text_access"] == "premium_session"
    else:
        _bodies_absent(text, corpus)


def test_batch_request_builder_and_drift_follow_premium_policy(engine, corpus, allow_premium):
    from mi.llm.batch_api import _drift, document_ref

    with Session(engine) as s:
        premium = s.get(Document, next(iter(corpus["premium"])))
        if allow_premium:
            ref = document_ref(premium)
            assert _drift(ref, premium) is None
        else:
            assert _drift({}, premium) == WITHHELD
            with pytest.raises(ValueError, match=WITHHELD):
                document_ref(premium)
