"""Per-batch URL identity index shared by RSS collection and archive import."""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from mi.collectors.urls import canonical_url
from mi.db.models import Document


class DocumentUrlIndex:
    """Load only identity columns once, then fetch matching documents by primary key.

    Older documents may lack canonical metadata or retain tracking parameters in their
    URL. Canonicalizing this narrow projection preserves those identities without
    repeatedly loading historical article text and metadata for each new feed item.
    """

    def __init__(self, session: Session, source_id: uuid.UUID) -> None:
        self._ids: dict[str, uuid.UUID] = {}
        for doc_id, url, canonical, feed_link in session.execute(
            select(
                Document.id,
                Document.url,
                Document.meta["canonical_url"].astext,
                Document.meta["feed_link"].astext,
            ).where(Document.source_id == source_id)
        ):
            self.add(doc_id, url, canonical, feed_link)

    def add(self, doc_id: uuid.UUID, *urls: str | None) -> None:
        for url in urls:
            if url:
                self._ids.setdefault(canonical_url(url), doc_id)

    def find(self, session: Session, url: str) -> Document | None:
        doc_id = self._ids.get(canonical_url(url))
        return session.get(Document, doc_id) if doc_id is not None else None
