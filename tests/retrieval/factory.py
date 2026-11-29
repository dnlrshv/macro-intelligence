"""Fixture documents for retrieval tests."""

from __future__ import annotations

import random
import string
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from typing import Any

from sqlalchemy import Connection
from sqlalchemy.orm import Session

from mi.core.ids import sha256_text
from mi.db.models import (
    Chunk,
    Document,
    Forecast,
    ForecastSighting,
    ForecastType,
    Institution,
    MyPick,
    Person,
    PublishedAtConfidence,
    SightingTier,
    Source,
    Target,
    View,
)


def uid() -> str:
    return uuid.uuid4().hex[:10]


def make_source(s: Session, *, tier: int = 3, **kw: Any) -> Source:
    src = Source(slug=f"src-{uid()}", name=f"Source {uid()}", source_type="web", tier=tier, **kw)
    s.add(src)
    s.flush()
    return src


def make_doc(
    s: Session,
    source: Source,
    paragraphs: Sequence[str],
    *,
    title: str | None = None,
    lang: str | None = "en",
    published_at: datetime | None = None,
    embeddings: dict[str, Sequence[Sequence[float] | None]] | None = None,
    **kw: Any,
) -> tuple[Document, list[Chunk]]:
    """A document whose clean_text is the paragraphs joined by a blank line, one chunk each."""
    clean = "\n\n".join(paragraphs)
    conf = PublishedAtConfidence.HIGH if published_at else PublishedAtConfidence.UNKNOWN
    doc = Document(
        source_id=source.id,
        title=title,
        lang=lang,
        clean_text=clean,
        text_sha256=sha256_text(clean),
        published_at=published_at,
        published_at_confidence=conf,
        **kw,
    )
    s.add(doc)
    s.flush()
    chunks, pos = [], 0
    for i, para in enumerate(paragraphs):
        chunk = Chunk(
            document_id=doc.id, ord=i, text=para, char_start=pos, char_end=pos + len(para)
        )
        pos += len(para) + 2
        chunks.append(chunk)
    for model_id, vectors in (embeddings or {}).items():
        for chunk, vec in zip(chunks, vectors, strict=True):
            if vec is not None:
                chunk.embedding, chunk.embedding_model_id = list(vec), model_id
    s.add_all(chunks)
    s.flush()
    return doc, chunks


def make_target(s: Session) -> Target:
    t = Target(id=f"T.{uid()}", kind="macro", name="Test target")
    s.add(t)
    s.flush()
    return t


def add_view(
    s: Session,
    doc: Document,
    stance: str,
    *,
    target: Target | None = None,
    person: Person | None = None,
    **kw: Any,
) -> View:
    location = {"quote": doc.clean_text, "char_start": 0, "char_end": len(doc.clean_text)}
    location.update(kw)
    v = View(
        document_id=doc.id,
        subject="subject",
        stance=stance,
        target_id=target.id if target else None,
        person_id=person.id if person else None,
        **location,
    )
    s.add(v)
    s.flush()
    return v


def add_forecast(
    s: Session,
    doc: Document,
    direction: int,
    *,
    target: Target,
    made_at: datetime,
    forecaster_text: str | None = None,
    person: Person | None = None,
    institution: Institution | None = None,
    retrospective: bool = False,
    forecast_retrospective: bool = False,
    superseded_at: datetime | None = None,
    sighting_start: int = 0,
    sighting_end: int | None = None,
    **kw: Any,
) -> Forecast:
    """``retrospective`` flags the sighting; ``forecast_retrospective`` the forecast itself."""
    f = Forecast(
        forecast_key=f"fk1:{sha256_text(uid())}",
        forecaster_text=forecaster_text or (None if person or institution else "Someone"),
        person_id=person.id if person else None,
        institution_id=institution.id if institution else None,
        target_id=target.id,
        forecast_type=ForecastType.DIRECTION,
        direction=direction,
        made_at=made_at,
        retrospective=forecast_retrospective,
        superseded_at=superseded_at,
        **kw,
    )
    s.add(f)
    s.flush()
    add_sighting(
        s, f, doc, char_start=sighting_start, char_end=sighting_end, retrospective=retrospective
    )
    return f


def add_sighting(
    s: Session,
    forecast: Forecast,
    doc: Document,
    *,
    char_start: int = 0,
    char_end: int | None = None,
    retrospective: bool = False,
) -> ForecastSighting:
    end = len(doc.clean_text) if char_end is None else char_end
    sighting = ForecastSighting(
        forecast_id=forecast.id,
        document_id=doc.id,
        sighting_tier=SightingTier.PRIMARY_AUTHOR_DOC,
        quote=doc.clean_text[char_start:end],
        char_start=char_start,
        char_end=end,
        text_sha256=doc.text_sha256,
        retrospective=retrospective,
    )
    s.add(sighting)
    s.flush()
    return sighting


def make_person(s: Session, name: str) -> Person:
    p = Person(name=name, slug=f"p-{uid()}")
    s.add(p)
    s.flush()
    return p


def make_institution(s: Session, name: str) -> Institution:
    i = Institution(name=name, slug=f"i-{uid()}")
    s.add(i)
    s.flush()
    return i


def add_pick(s: Session, *, owner_id: str = "owner", **kw: Any) -> MyPick:
    pick = MyPick(owner_id=owner_id, **kw)
    s.add(pick)
    s.flush()
    return pick


@contextmanager
def session(conn: Connection) -> Iterator[Session]:
    """A session on the test transaction; commits (a savepoint) when the block exits."""
    with Session(bind=conn, expire_on_commit=False, join_transaction_mode="create_savepoint") as s:
        yield s
        s.commit()


def word(letters: str = string.ascii_lowercase) -> str:
    """A unique letters-only token (no stemming surprises, no cross-test hits).

    The fixed ending keeps stemmers from reading a random suffix (-ing, -ed, -s, -ly...) off it.
    Match it as is, never inflected: English Snowball strips a plural "s" only after a vowel, so
    "{tok}s" does not stem to "{tok}" when the random letters hold none.
    """
    return "".join(random.choices(letters, k=10)) + "xq"


def vowelless_word() -> str:
    """A unique token without vowels (nor "y"), the case that defeats inflecting a token."""
    return word("bcdfghjklmnpqrstvwxz")
