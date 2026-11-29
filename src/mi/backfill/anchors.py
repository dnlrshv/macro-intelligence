"""Curated anchor outlook manifest and importer."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime

from sqlalchemy import Engine, select

from mi.backfill.manifest import load_manifest
from mi.collectors.blobs import BlobStore
from mi.collectors.http import Fetcher, PoliteClient
from mi.collectors.sources import SourceRef
from mi.collectors.web import CollectResult, VisitStats, WebCollector
from mi.core.chunking import sync_document_chunks
from mi.core.clusters import assign_story_cluster
from mi.core.ids import sha256_text
from mi.core.settings import Settings
from mi.db.engine import session_factory
from mi.db.models import Document, LicenseClass, PublishedAtConfidence, Source
from mi.ops.window import heavy


@dataclass(frozen=True)
class Anchor:
    id: str
    publisher: str
    authors: tuple[str, ...]
    published_at: date
    doc_type: str
    horizon: str
    url: str
    tier: int
    my_pick: bool
    source: str = ""
    license_class: LicenseClass = LicenseClass.PUBLIC
    regions: tuple[str, ...] = ()


def load_anchors(path: str | None = None) -> tuple[Anchor, ...]:
    """Return only verified public documents; catalogs and exports never trigger HTTP."""
    return tuple(
        Anchor(
            id=entry.id,
            publisher=entry.publisher,
            authors=entry.authors,
            published_at=entry.published_at,
            doc_type=entry.doc_type,
            horizon=entry.horizon,
            url=entry.url,
            tier=entry.tier,
            my_pick=entry.my_pick,
            source=entry.source,
            license_class=entry.license_class,
            regions=entry.regions,
        )
        for entry in load_manifest(path)
        if entry.kind == "document" and entry.status == "verified"
    )


def _slug(anchor: Anchor) -> str:
    if anchor.source:
        return anchor.source
    match = re.fullmatch(r"(.+)-(\d{4})-(year-ahead|q[1-4])", anchor.id, re.IGNORECASE)
    if match is None or match.group(3).lower() != anchor.horizon.lower():
        raise ValueError(f"anchor id must end with its outlook year and horizon: {anchor.id}")
    return match.group(1)


@heavy
def import_anchors(
    engine: Engine,
    *,
    settings: Settings | None = None,
    anchors: tuple[Anchor, ...] | None = None,
    client_factory: Callable[[SourceRef], Fetcher] | None = None,
    client: Fetcher | None = None,
    host_delays: dict[str, float] | None = None,
) -> list[CollectResult]:
    """Fetch anchor entries via the normal parser/blob store and mark resulting documents as backfill."""
    # One client retains host clocks across entries and publishers. Injected clients
    # remain owned by their caller; normal runs close their client even on interruption.
    with ExitStack() as stack:
        if client is None and client_factory is None:
            client = stack.enter_context(PoliteClient(delay_seconds=2.0, host_delays=host_delays))
        return _import_anchors(engine, settings, anchors, client_factory, client)


def _import_anchors(
    engine: Engine,
    settings: Settings | None,
    anchors: tuple[Anchor, ...] | None,
    client_factory: Callable[[SourceRef], Fetcher] | None,
    client: Fetcher | None,
) -> list[CollectResult]:
    entries = load_anchors() if anchors is None else anchors
    blobs = BlobStore(settings)
    results: list[CollectResult] = []
    grouped: dict[str, list[Anchor]] = {}
    for anchor in entries:
        grouped.setdefault(_slug(anchor), []).append(anchor)
    for slug, group in grouped.items():
        first = group[0]
        source_id = uuid.uuid5(uuid.NAMESPACE_URL, f"mi-anchor:{slug}")
        with session_factory(engine)() as session, session.begin():
            source = session.scalar(select(Source).where(Source.slug == slug))
            if source is None:
                source = Source(
                    id=source_id,
                    slug=slug,
                    name=first.publisher,
                    url=first.url,
                    source_type="web",
                    license_class=first.license_class,
                    region_tags=list(first.regions),
                    asset_tags=[],
                    type_tags=[first.doc_type],
                    tier=first.tier,
                    my_pick=first.my_pick,
                    enabled=False,
                    config={"access_mode": "public_http", "language": "en"},
                    notes="Curated P5 anchor backfill source.",
                )
                session.add(source)
                session.flush()
            source_ref = SourceRef.from_row(source)
        for anchor in group:
            if (
                anchor.license_class != LicenseClass.PUBLIC
                or source_ref.license_class != LicenseClass.PUBLIC
            ):
                raise ValueError(f"anchor HTTP import requires public access: {anchor.id}")
            signature = sha256_text(json.dumps(asdict(anchor), default=str, sort_keys=True))
            with session_factory(engine)() as session:
                completed = session.scalars(
                    select(Document).where(
                        Document.source_id == source_ref.id,
                        Document.meta["anchor_imports"][anchor.id].astext == signature,
                        Document.backfill.is_(True),
                    )
                ).first()
                if (
                    completed is not None
                    and not completed.meta.get("parse_error")
                    and completed.blob_sha
                    and blobs.path_for(completed.blob_sha).is_file()
                ):
                    now = datetime.now(UTC)
                    results.append(
                        CollectResult(slug, "ok", now, now, VisitStats(documents_unchanged=1))
                    )
                    continue
            ref = SourceRef(
                source_ref.id,
                source_ref.slug,
                source_ref.name,
                anchor.url,
                source_ref.license_class,
                source_ref.config,
            )
            injected = client_factory(ref) if client_factory else client
            try:
                result = WebCollector(
                    engine,
                    ref,
                    blobs,
                    client=injected,
                    backfill=True,
                    document_only=bool(anchor.source),
                    require_parse_success=True,
                    document_metadata={
                        "anchor_id": anchor.id,
                        "publisher": anchor.publisher,
                        "authors": list(anchor.authors),
                        "published_at": anchor.published_at.isoformat(),
                        "doc_type": anchor.doc_type,
                        "horizon": anchor.horizon,
                        "my_pick": anchor.my_pick,
                    },
                ).run()
            finally:
                if client_factory:
                    injected.close()
            results.append(result)
            if result.status != "ok":
                continue
            with session_factory(engine)() as session, session.begin():
                docs = list(
                    session.scalars(
                        select(Document).where(
                            Document.source_id == source_ref.id,
                            Document.meta["anchor_id"].astext == anchor.id,
                        )
                    )
                )
                for doc in docs:
                    doc.backfill = True
                    doc.published_at = datetime.combine(
                        anchor.published_at, datetime.min.time(), UTC
                    )
                    doc.published_at_confidence = PublishedAtConfidence.MEDIUM
                    doc.published_at_tz = "date_only"
                    doc.doc_type = anchor.doc_type
                    doc.authors = list(anchor.authors)
                    doc.title = doc.title or f"{anchor.publisher} {anchor.horizon} outlook"
                    doc.story_cluster_id = assign_story_cluster(
                        session,
                        title=doc.title,
                        clean_text=doc.clean_text,
                        published_at=doc.published_at,
                        first_seen_at=doc.first_seen_at,
                        ingested_at=doc.ingested_at,
                        blob_sha=doc.blob_sha,
                        exclude_doc_id=doc.id,
                    )
                    doc.meta = {
                        **doc.meta,
                        "backfill": True,
                        "published_at_date_only": True,
                        "anchor_id": anchor.id,
                        "publisher": anchor.publisher,
                        "horizon": anchor.horizon,
                        "my_pick": anchor.my_pick,
                        "regions": list(anchor.regions),
                        "anchor_imports": {
                            **doc.meta.get("anchor_imports", {}),
                            anchor.id: signature,
                        },
                    }
                    sync_document_chunks(session, doc.id, doc.clean_text)
    return results
