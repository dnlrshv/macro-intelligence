"""Regression tests for caching fingerprints of DB story candidates."""

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from mi.core import clusters
from mi.core.ids import sha256_text
from mi.db.models import Document, Source
from tests.db.conftest import engine, pg_dsn  # noqa: F401

_EVENT_TIME = datetime(2003, 5, 19, 12, tzinfo=UTC)
_RATES_TEXT = "The central bank held its benchmark rate steady at the May policy meeting."
_UNRELATED = ("Airport traffic rises", "Passenger numbers rose ahead of the summer holidays.")


@pytest.fixture(autouse=True)
def clear_fingerprint_cache() -> Iterator[None]:
    clusters.clear_story_fingerprint_cache()
    yield
    clusters.clear_story_fingerprint_cache()


@pytest.fixture
def session(engine: Engine) -> Iterator[Session]:  # noqa: F811
    with Session(engine) as session:
        yield session


@pytest.fixture
def candidates(session: Session) -> list[Document]:
    source = Source(slug="cluster_cache_test", name="Cache Test Wire", source_type="web")
    session.add(source)
    session.flush()

    stories = (
        ("Central bank leaves rates unchanged", _RATES_TEXT),
        ("Reuters: Central bank leaves rates unchanged", _RATES_TEXT),
        ("Railway opens new station", "The railway opened a station on its northern route."),
    )
    rows = [
        Document(
            source_id=source.id,
            title=title,
            clean_text=clean_text,
            text_sha256=sha256_text(clean_text),
            first_seen_at=_EVENT_TIME - timedelta(minutes=index),
            story_cluster_id=f"sc1:{index:016x}",
            meta={},
        )
        for index, (title, clean_text) in enumerate(stories, start=1)
    ]
    session.add_all(rows)
    session.flush()
    return rows


@pytest.fixture
def fingerprint_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str | None, str | None]]:
    original = clusters.story_fingerprint
    calls = []

    def count_fingerprint(
        title: str | None, clean_text: str | None, *, blob_sha: str | None = None
    ) -> clusters.StoryFingerprint:
        calls.append((title, clean_text))
        return original(title, clean_text, blob_sha=blob_sha)

    monkeypatch.setattr(clusters, "story_fingerprint", count_fingerprint)
    return calls


def _assign_unrelated(session: Session | None) -> str:
    title, clean_text = _UNRELATED
    return clusters.assign_story_cluster(
        session, title=title, clean_text=clean_text, event_time=_EVENT_TIME
    )


@pytest.mark.db
def test_reuses_computed_db_candidate_fingerprints(
    session: Session,
    candidates: list[Document],
    fingerprint_calls: list[tuple[str | None, str | None]],
) -> None:
    _assign_unrelated(session)
    assert fingerprint_calls == [_UNRELATED, *((doc.title, doc.clean_text) for doc in candidates)]

    fingerprint_calls.clear()
    _assign_unrelated(session)
    assert fingerprint_calls == [_UNRELATED]


@pytest.mark.db
def test_recomputes_candidate_when_text_hash_changes(
    session: Session,
    candidates: list[Document],
    fingerprint_calls: list[tuple[str | None, str | None]],
) -> None:
    _assign_unrelated(session)
    revised = candidates[0]
    revised.clean_text = "Officials left their policy rate unchanged in a unanimous vote."
    revised.text_sha256 = sha256_text(revised.clean_text)
    session.flush()

    fingerprint_calls.clear()
    _assign_unrelated(session)
    assert fingerprint_calls == [_UNRELATED, (revised.title, revised.clean_text)]


@pytest.mark.db
def test_recomputes_candidate_without_text_hash_on_every_call(
    session: Session,
    candidates: list[Document],
    fingerprint_calls: list[tuple[str | None, str | None]],
) -> None:
    unhashed = candidates[0]
    unhashed.text_sha256 = None
    session.flush()

    _assign_unrelated(session)
    assert (unhashed.title, unhashed.clean_text) in fingerprint_calls

    fingerprint_calls.clear()
    _assign_unrelated(session)
    assert fingerprint_calls == [_UNRELATED, (unhashed.title, unhashed.clean_text)]


def test_evicts_least_recently_used_candidate(
    monkeypatch: pytest.MonkeyPatch,
    fingerprint_calls: list[tuple[str | None, str | None]],
) -> None:
    monkeypatch.setattr(clusters, "_FINGERPRINT_CACHE_MAX", 2)
    text_sha256 = sha256_text(_RATES_TEXT)

    # Touch 1 before adding 3, so 2 is evicted even though 1 was inserted first.
    for index in (1, 2, 1, 3, 1, 2):
        clusters._db_candidate_fingerprint(
            UUID(int=index), f"Story {index}", _RATES_TEXT, text_sha256, None
        )

    assert fingerprint_calls == [(f"Story {index}", _RATES_TEXT) for index in (1, 2, 3, 2)]


@pytest.mark.db
def test_cache_preserves_cluster_ids(session: Session, candidates: list[Document]) -> None:
    first, second, third = candidates
    repost_title = "Breaking: Central bank leaves rates unchanged"
    sightings = (
        (repost_title, _RATES_TEXT, first.first_seen_at),
        (repost_title, _RATES_TEXT, second.first_seen_at),
        (third.title, third.clean_text, third.first_seen_at),
        (*_UNRELATED, _EVENT_TIME),
    )

    _assign_unrelated(session)
    cached_ids = [
        clusters.assign_story_cluster(session, title=title, clean_text=text, event_time=event_time)
        for title, text, event_time in sightings
    ]
    cold_ids = []
    for title, text, event_time in sightings:
        clusters.clear_story_fingerprint_cache()
        cold_ids.append(
            clusters.assign_story_cluster(
                session, title=title, clean_text=text, event_time=event_time
            )
        )

    expected_ids = [*(doc.story_cluster_id for doc in candidates), _assign_unrelated(None)]
    assert cached_ids == cold_ids == expected_ids
