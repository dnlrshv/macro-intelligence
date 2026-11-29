"""Behaviour of the migrated schema: keys, constraints, append-only tables, FTS, vectors."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy import Engine, select, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import Session

from mi.core.forecast_key import forecast_key
from mi.core.ids import sha256_text
from mi.db.models import (
    APPEND_ONLY_TABLES,
    Annotation,
    AnnotationEntity,
    Blob,
    Chunk,
    Document,
    Event,
    ExtractionRun,
    Forecast,
    ForecastSighting,
    ForecastType,
    Institution,
    Person,
    Price,
    PublishedAtConfidence,
    SightingTier,
    Source,
    Target,
)

pytestmark = pytest.mark.db

NOW = datetime(2026, 10, 28, 12, tzinfo=UTC)


def _uid() -> str:
    return uuid.uuid4().hex[:12]


def make_source(s: Session) -> Source:
    src = Source(slug=f"src-{_uid()}", name="Test source", source_type="web")
    s.add(src)
    s.flush()
    return src


def make_document(s: Session, **kw: object) -> Document:
    src = make_source(s)
    doc = Document(source_id=src.id, **kw)
    s.add(doc)
    s.flush()
    return doc


def make_target(s: Session) -> Target:
    t = Target(id=f"T.{_uid()}", kind="macro", name="Test target")
    s.add(t)
    s.flush()
    return t


def make_run(s: Session, doc: Document | None = None) -> ExtractionRun:
    run = ExtractionRun(
        task="extraction",
        provider="claude",
        mode="cli",
        model="test-model",
        prompt_sha=sha256_text("prompt"),
        schema_version="1",
        document_id=doc.id if doc else None,
        raw_json={"forecasts": []},
    )
    s.add(run)
    s.flush()
    return run


def test_python_ids_are_uuid7(engine: Engine) -> None:
    with Session(engine) as s, s.begin():
        doc = make_document(s)
        assert doc.id.version == 7


def test_sql_default_ids_are_uuid7_and_time_ordered(engine: Engine) -> None:
    with engine.begin() as conn:
        ids = [
            conn.execute(
                text("INSERT INTO people (name) VALUES (:n) RETURNING id"), {"n": f"p{i}"}
            ).scalar_one()
            for i in range(5)
        ]
    assert all(u.version == 7 for u in ids)
    assert ids == sorted(ids)
    ms = (ids[0].int >> 80) / 1000
    assert abs(ms - datetime.now(UTC).timestamp()) < 300


def test_blob_sha256_primary_key_checked(engine: Engine) -> None:
    sha = sha256_text(_uid())
    with Session(engine) as s, s.begin():
        s.add(Blob(sha256=sha, uri=f"file:///blobs/{sha}", size_bytes=3, mime="text/plain"))
    with pytest.raises(IntegrityError), Session(engine) as s, s.begin():
        s.add(Blob(sha256=sha, uri="file:///other", size_bytes=3))
    with pytest.raises(IntegrityError), Session(engine) as s, s.begin():
        s.add(Blob(sha256="NOT-A-SHA", uri="file:///x", size_bytes=1))


def make_annotation_run(s: Session, doc: Document | None = None) -> ExtractionRun:
    run = ExtractionRun(
        task="annotation",
        provider="claude",
        mode="cli",
        model="claude-sonnet-4-6",
        prompt_sha=sha256_text("annotation-prompt"),
        schema_version="v1",
        document_id=doc.id if doc else None,
        raw_json={"event_type": "earnings"},
    )
    s.add(run)
    s.flush()
    return run


@pytest.mark.parametrize(
    "table",
    ["extraction_runs", "annotations", "annotation_entities", "events"],
)
def test_append_only_tables_refuse_update_delete_truncate(engine: Engine, table: str) -> None:
    assert {"annotations", "annotation_entities"} <= set(APPEND_ONLY_TABLES)
    with Session(engine) as s, s.begin():
        if table == "events":
            row = Event(kind="test", entity_type="x", entity_id="1", payload={"a": 1})
            s.add(row)
            s.flush()
        elif table == "extraction_runs":
            row = make_run(s, make_document(s))
        else:
            doc = make_document(s, clean_text="Revenue rose 15% YoY.")
            run = make_annotation_run(s, doc)
            ann = Annotation(
                extraction_run_id=run.id,
                document_id=doc.id,
                content_version=1,
                input_signature=sha256_text(f"in-{_uid()}"),
                seat_revision="seat-a:r1",
                template_sha=sha256_text("tmpl"),
                schema_version="v1",
                effort="high",
                requested_model="claude-sonnet-4-6",
                resolved_model="claude-sonnet-4-6-20260401",
                cli_version="2.1.0",
                ok=True,
                status="ok",
                event_type="earnings",
                is_new_information=True,
                surprise=1.0,
                summary_en="Revenue rose 15% YoY.",
                data={},
            )
            s.add(ann)
            s.flush()
            if table == "annotations":
                row = ann
            else:
                ent = AnnotationEntity(
                    annotation_id=ann.id,
                    document_id=doc.id,
                    extraction_run_id=run.id,
                    ordinal=0,
                    kind="ticker",
                    unresolved_text="SBER",
                    direction=1,
                    magnitude=1.5,
                    sentiment=0.8,
                    expected_horizon="days",
                    confidence=0.9,
                    evidence_quote="Revenue rose 15% YoY.",
                    char_start=0,
                    char_end=21,
                    text_sha256=sha256_text("Revenue rose 15% YoY."),
                )
                s.add(ent)
                s.flush()
                row = ent
        row_id = row.id
    update_sql = {
        "extraction_runs": f"UPDATE {table} SET created_at = now() WHERE id = :id",
        "annotations": f"UPDATE {table} SET summary_en = 'mutated' WHERE id = :id",
        "annotation_entities": f"UPDATE {table} SET confidence = 0.1 WHERE id = :id",
        "events": f"UPDATE {table} SET kind = 'changed' WHERE id = :id",
    }[table]
    for sql in (
        update_sql,
        f"DELETE FROM {table} WHERE id = :id",
        f"TRUNCATE {table} CASCADE",
    ):
        with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
            conn.execute(text(sql), {"id": row_id})
    with engine.connect() as conn:
        assert (
            conn.execute(
                text(f"SELECT count(*) FROM {table} WHERE id = :id"), {"id": row_id}
            ).scalar_one()
            == 1
        )


def test_document_tsvector_is_generated_and_language_aware(engine: Engine) -> None:
    with Session(engine) as s, s.begin():
        en = make_document(s, lang="en", title="Inflation outlook", clean_text="Rates are rising")
        ru = make_document(s, lang="ru-RU", title="Прогноз", clean_text="Ставки растут быстро")
        xx = make_document(s, title="Swiss franc", clean_text="EURCHF parity")
        ids = (en.id, ru.id, xx.id)
    with engine.connect() as conn:

        def hit(doc_id: uuid.UUID, cfg: str, q: str) -> bool:
            return conn.execute(
                text(f"SELECT tsv @@ plainto_tsquery('{cfg}', :q) FROM documents WHERE id = :id"),
                {"q": q, "id": doc_id},
            ).scalar_one()

        assert hit(ids[0], "english", "rise")  # stemmed: rising -> rise
        assert hit(ids[0], "english", "inflation")
        assert hit(ids[1], "russian", "ставка")  # stemmed Russian
        assert hit(ids[2], "simple", "eurchf")
        weights = conn.execute(
            text("SELECT tsv::text FROM documents WHERE id = :id"), {"id": ids[0]}
        ).scalar_one()
        assert "'inflat':1A" in weights
    with pytest.raises(DBAPIError), engine.begin() as conn:
        conn.execute(text("UPDATE documents SET tsv = NULL WHERE id = :id"), {"id": ids[0]})


def test_published_at_confidence_enum(engine: Engine) -> None:
    with Session(engine) as s, s.begin():
        doc = make_document(s, published_at=NOW, published_at_confidence=PublishedAtConfidence.LOW)
        assert s.get(Document, doc.id).published_at_confidence is PublishedAtConfidence.LOW
    with pytest.raises(DBAPIError), engine.begin() as conn:
        conn.execute(text("UPDATE documents SET published_at_confidence = 'bogus'"))
    # a confidence other than 'unknown' needs a date
    with pytest.raises(IntegrityError), Session(engine) as s, s.begin():
        make_document(s, published_at_confidence=PublishedAtConfidence.HIGH)


@pytest.mark.parametrize(
    "published_at",
    [
        datetime(1, 1, 1, tzinfo=UTC),
        datetime(1899, 12, 31, 23, 59, tzinfo=UTC),
        NOW + timedelta(days=2, seconds=1),
        datetime(2028, 1, 1, tzinfo=UTC),
    ],
    ids=["year-0001", "before-1900", "beyond-slack", "years-ahead"],
)
def test_published_at_outside_sanity_bounds_rejected(
    engine: Engine, published_at: datetime
) -> None:
    with pytest.raises(IntegrityError), Session(engine) as s, s.begin():
        make_document(
            s,
            published_at=published_at,
            published_at_confidence=PublishedAtConfidence.HIGH,
            first_seen_at=NOW,
        )


@pytest.mark.parametrize(
    "published_at",
    [datetime(1900, 1, 1, tzinfo=UTC), datetime(1987, 10, 19, tzinfo=UTC), NOW + timedelta(days=2)],
    ids=["lower-bound", "historic", "timezone-slack"],
)
def test_published_at_within_sanity_bounds_accepted(engine: Engine, published_at: datetime) -> None:
    with Session(engine) as s, s.begin():
        doc = make_document(
            s,
            published_at=published_at,
            published_at_confidence=PublishedAtConfidence.MEDIUM,
            first_seen_at=NOW,
        )
        assert doc.published_at == published_at


def test_chunk_halfvec_embedding(engine: Engine) -> None:
    with Session(engine) as s, s.begin():
        doc = make_document(s, clean_text="abcdef")
        s.add(Chunk(document_id=doc.id, ord=0, text="abc", char_start=0, char_end=3))
        s.add(
            Chunk(
                document_id=doc.id, ord=1, text="def", char_start=3, char_end=6,
                embedding=[0.5, 0.25, -1.0], embedding_model_id="test-emb-3",
            )
        )  # fmt: skip
        doc_id = doc.id
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT ord, embedding IS NULL, pg_typeof(embedding)::text,"
                " embedding <=> '[0.5,0.25,-1]'::halfvec FROM chunks"
                " WHERE document_id = :d ORDER BY ord"
            ),
            {"d": doc_id},
        ).all()
    assert rows[0][1] is True
    assert rows[1][2] == "halfvec"
    assert rows[1][3] == pytest.approx(0.0, abs=1e-3)
    with pytest.raises(IntegrityError), Session(engine) as s, s.begin():
        s.add(Chunk(document_id=doc_id, ord=2, text="x", char_start=0, char_end=1,
                    embedding=[1.0, 2.0, 3.0]))  # fmt: skip
    with pytest.raises(IntegrityError), Session(engine) as s, s.begin():
        s.add(Chunk(document_id=doc_id, ord=3, text="x", char_start=5, char_end=2))
    with pytest.raises(IntegrityError), Session(engine) as s, s.begin():
        s.add(Chunk(document_id=doc_id, ord=0, text="dup ord", char_start=0, char_end=1))


def _forecast(s: Session, **kw: object) -> Forecast:
    person = Person(name=f"Analyst {_uid()}")
    s.add(person)
    s.flush()
    fields: dict[str, object] = {
        "person_id": person.id,
        "forecast_type": ForecastType.LEVEL,
        "value_level": 3.0,
        "made_at": NOW,
    }
    fields.update(kw)
    if "target_id" not in fields and "unresolved_target_text" not in fields:
        fields["target_id"] = make_target(s).id
    if "forecast_key" not in fields:
        fields["forecast_key"] = forecast_key(
            made_at=fields["made_at"],  # type: ignore[arg-type]
            forecast_type=str(ForecastType(fields["forecast_type"]).value),
            person_id=fields.get("person_id"),  # type: ignore[arg-type]
            institution_id=fields.get("institution_id"),  # type: ignore[arg-type]
            forecaster_text=fields.get("forecaster_text"),  # type: ignore[arg-type]
            target_id=fields.get("target_id"),  # type: ignore[arg-type]
            unresolved_target_text=fields.get("unresolved_target_text"),  # type: ignore[arg-type]
        )
    f = Forecast(**fields)
    s.add(f)
    s.flush()
    return f


def test_forecast_key_is_unique(engine: Engine) -> None:
    with Session(engine) as s, s.begin():
        f = _forecast(s)
        key, person_id, target_id = f.forecast_key, f.person_id, f.target_id
    with pytest.raises(IntegrityError), Session(engine) as s, s.begin():
        _forecast(s, forecast_key=key, person_id=person_id, target_id=target_id)
    # re-extraction path: ON CONFLICT on the key is a no-op
    with engine.begin() as conn:
        inserted = conn.execute(
            text(
                "INSERT INTO forecasts (forecast_key, person_id, target_id, forecast_type,"
                " value_level, made_at) VALUES (:k, :p, :t, 'level', 3.0, :m)"
                " ON CONFLICT (forecast_key) DO NOTHING RETURNING id"
            ),
            {"k": key, "p": person_id, "t": target_id, "m": NOW},
        ).first()
    assert inserted is None


def test_same_day_revision_is_a_distinct_forecast(engine: Engine) -> None:
    """Two calls by one forecaster on one target on the same day, hours apart, both store."""
    with Session(engine) as s, s.begin():
        first = _forecast(s, made_at=datetime(2026, 10, 28, 9, tzinfo=UTC))
        second = _forecast(
            s,
            person_id=first.person_id,
            target_id=first.target_id,
            made_at=datetime(2026, 10, 28, 16, tzinfo=UTC),
            value_level=3.5,
        )
        assert first.forecast_key != second.forecast_key


def test_forecast_key_format_checked(engine: Engine) -> None:
    with pytest.raises(IntegrityError), Session(engine) as s, s.begin():
        _forecast(s, forecast_key="not-a-key")


@pytest.mark.parametrize(
    "kw",
    [
        {"target_id": None, "unresolved_target_text": None},
        {"forecast_type": ForecastType.RANGE, "value_low": 5.0, "value_high": 4.0},
        {"forecast_type": ForecastType.RANGE, "value_low": 5.0},
        {"forecast_type": ForecastType.PROBABILITY, "probability": 1.5},
        {"forecast_type": ForecastType.PROBABILITY},
        {"forecast_type": ForecastType.DIRECTION},
        {"forecast_type": ForecastType.DIRECTION, "direction": 2},
        {"forecast_type": ForecastType.LEVEL, "value_level": None},
        {"forecast_type": ForecastType.RELATIVE, "direction": 1},
        {"horizon_end": NOW - timedelta(days=1)},
        {"horizon_explicit": True},
        {"conviction": -0.1},
    ],
    ids=[
        "no-target", "range-inverted", "range-open", "prob-bounds", "prob-missing",
        "direction-missing", "direction-sign", "level-missing", "relative-no-leg",
        "horizon-before-made", "explicit-without-horizon", "conviction-bounds",
    ],
)  # fmt: skip
def test_forecast_check_constraints(engine: Engine, kw: dict) -> None:
    with pytest.raises((IntegrityError, ValueError)), Session(engine) as s, s.begin():
        _forecast(s, forecast_key="fk1:" + "0" * 63 + str(len(kw)), **kw)


def test_forecast_unresolved_target_and_types(engine: Engine) -> None:
    with Session(engine) as s, s.begin():
        f1 = _forecast(s, target_id=None, unresolved_target_text="Swiss franc")
        f2 = _forecast(
            s,
            forecast_type=ForecastType.RELATIVE,
            direction=1,
            value_level=None,
            relative_unresolved_text="Euro Stoxx",
            horizon_end=NOW + timedelta(days=180),
            horizon_explicit=True,
            condition_text="if the SNB cuts",
            condition_deadline=NOW + timedelta(days=90),
            conviction=0.7,
            retrospective=True,
        )
        f3 = _forecast(s, revision_of_id=f1.id, forecast_type=ForecastType.DIRECTION,
                       direction=-1, value_level=None)  # fmt: skip
        f1.superseded_by_id = f3.id
        f1.superseded_at = NOW
        s.flush()
        assert f2.retrospective is True and f2.horizon_explicit is True
        assert f3.revision_of_id == f1.id


def test_forecast_sighting_tier_offsets_and_dedupe(engine: Engine) -> None:
    text_body = "Goldman says Brent will reach $100 by June."
    with Session(engine) as s, s.begin():
        doc = make_document(s, clean_text=text_body, text_sha256=sha256_text(text_body))
        run = make_run(s, doc)
        inst = Institution(name="Goldman Sachs")
        s.add(inst)
        s.flush()
        f = _forecast(s, person_id=None, institution_id=inst.id, extraction_run_id=run.id)
        start = text_body.index("Brent")
        sighting = {
            "forecast_id": f.id, "document_id": doc.id, "extraction_run_id": run.id,
            "sighting_tier": SightingTier.THIRD_PARTY_QUOTE, "quote": text_body[start:],
            "char_start": start, "char_end": len(text_body), "text_sha256": doc.text_sha256,
        }  # fmt: skip
        s.add(ForecastSighting(**sighting))
        s.flush()
        row = s.scalars(select(ForecastSighting).where(ForecastSighting.forecast_id == f.id)).one()
        assert text_body[row.char_start : row.char_end] == row.quote
        assert row.sighting_tier is SightingTier.THIRD_PARTY_QUOTE
    with pytest.raises(IntegrityError), Session(engine) as s, s.begin():
        s.add(ForecastSighting(**sighting))
    with pytest.raises(DBAPIError), engine.begin() as conn:
        conn.execute(
            text("UPDATE forecast_sightings SET sighting_tier = 'rumour' WHERE forecast_id = :f"),
            {"f": sighting["forecast_id"]},
        )


def test_prices_are_bitemporal(engine: Engine) -> None:
    sym = f"SYM{_uid()}"
    as_of = datetime(2026, 1, 2, tzinfo=UTC)
    with Session(engine) as s, s.begin():
        s.add(Price(vendor="test", symbol=sym, field="close", as_of=as_of,
                    known_at=as_of + timedelta(hours=18), value=100.0))  # fmt: skip
        s.add(Price(vendor="test", symbol=sym, field="close", as_of=as_of,
                    known_at=as_of + timedelta(days=3), value=101.5))  # revision  # fmt: skip
    with pytest.raises(IntegrityError), Session(engine) as s, s.begin():
        s.add(Price(vendor="test", symbol=sym, field="close", as_of=as_of,
                    known_at=as_of + timedelta(hours=18), value=99.0))  # fmt: skip
    with engine.connect() as conn:

        def as_known(at: datetime) -> float:
            return conn.execute(
                text(
                    "SELECT value FROM prices WHERE vendor = 'test' AND symbol = :s"
                    " AND field = 'close' AND as_of = :a AND known_at <= :k"
                    " ORDER BY known_at DESC LIMIT 1"
                ),
                {"s": sym, "a": as_of, "k": at},
            ).scalar_one()

        assert as_known(as_of + timedelta(days=1)) == 100.0
        assert as_known(as_of + timedelta(days=5)) == 101.5


def test_macro_vintages_keep_every_vintage(engine: Engine) -> None:
    series = f"GDP{_uid()}"
    with engine.begin() as conn:
        for vintage, value in ((date(2026, 4, 30), 1.6), (date(2026, 5, 29), 1.3)):
            conn.execute(
                text(
                    "INSERT INTO macro_vintages (vendor, series, period, vintage_date, value)"
                    " VALUES ('alfred', :s, '2026-01-01', :v, :x)"
                ),
                {"s": series, "v": vintage, "x": value},
            )
        first = conn.execute(
            text(
                "SELECT value FROM macro_vintages WHERE series = :s AND period = '2026-01-01'"
                " ORDER BY vintage_date LIMIT 1"
            ),
            {"s": series},
        ).scalar_one()
    assert first == 1.6


@pytest.mark.parametrize("table", ["watchlist", "theses", "my_picks", "brief_log"])
def test_owner_tables_require_owner_id(engine: Engine, table: str) -> None:
    cols = {
        "watchlist": "(kind, value) VALUES ('region', 'CH')",
        "theses": "(title) VALUES ('Long CHF')",
        "my_picks": "(source_id) VALUES (NULL)",
        "brief_log": "(topic) VALUES ('Switzerland')",
    }[table]
    with pytest.raises(IntegrityError, match="owner_id"), engine.begin() as conn:
        conn.execute(text(f"INSERT INTO {table} {cols}"))


def test_owner_tables_roundtrip(engine: Engine) -> None:
    owner = f"owner-{_uid()}"
    with Session(engine) as s, s.begin():
        src = make_source(s)
        s.execute(
            text("INSERT INTO watchlist (owner_id, kind, value) VALUES (:o, 'region', 'CH');"),
            {"o": owner},
        )
        s.execute(
            text("INSERT INTO my_picks (owner_id, source_id) VALUES (:o, :s)"),
            {"o": owner, "s": src.id},
        )
        s.execute(
            text(
                "INSERT INTO brief_log (owner_id, topic, cited_ids) VALUES"
                " (:o, 'Switzerland', '[\"doc:1\"]'::jsonb)"
            ),
            {"o": owner},
        )
        s.execute(text("INSERT INTO theses (owner_id, title) VALUES (:o, 'CHF up')"), {"o": owner})
        src_id = src.id
    with pytest.raises(IntegrityError), engine.begin() as conn:
        conn.execute(
            text("INSERT INTO my_picks (owner_id, source_id) VALUES (:o, :s)"),
            {"o": owner, "s": src_id},
        )
    with pytest.raises(IntegrityError), engine.begin() as conn:  # exactly one pick target
        conn.execute(text("INSERT INTO my_picks (owner_id) VALUES (:o)"), {"o": owner})


def test_document_time_revision_and_cluster_columns_and_constraints(engine: Engine) -> None:
    with Session(engine) as s, s.begin():
        doc = make_document(
            s,
            published_at=NOW - timedelta(hours=4),
            published_at_confidence=PublishedAtConfidence.HIGH,
            published_at_tz="Europe/Moscow",
            first_seen_at=NOW - timedelta(hours=3),
            ingested_at=NOW,
            available_at=NOW,
            edited_at=NOW - timedelta(hours=1),
            forward_origin_at=NOW - timedelta(hours=6),
            content_version=2,
            story_cluster_id="sc1:deadbeefcafebabe",
        )
        assert doc.published_at_tz == "Europe/Moscow"
        assert doc.first_seen_at == NOW - timedelta(hours=3)
        assert doc.ingested_at == NOW
        assert doc.edited_at == NOW - timedelta(hours=1)
        assert doc.forward_origin_at == NOW - timedelta(hours=6)
        assert doc.content_version == 2
        assert doc.story_cluster_id == "sc1:deadbeefcafebabe"

    with pytest.raises(IntegrityError), Session(engine) as s, s.begin():
        make_document(s, content_version=0)


def test_annotations_and_entities_constraints_and_cell_uniqueness(engine: Engine) -> None:
    sig = sha256_text(f"sig-{_uid()}")
    tmpl = sha256_text("tmpl-v1")
    with Session(engine) as s, s.begin():
        doc = make_document(s, clean_text="Gazprom cuts dividend payout.")
        doc_id = doc.id
        wrong_task_run = make_run(s, doc)
        wrong_task_run_id = wrong_task_run.id

    # Must reference extraction_runs(task='annotation')
    with (
        pytest.raises(DBAPIError, match="task='annotation'"),
        Session(engine) as s,
        s.begin(),
    ):
        s.add(
            Annotation(
                extraction_run_id=wrong_task_run_id,
                document_id=doc_id,
                content_version=1,
                input_signature=sig,
                seat_revision="seat-1:r1",
                template_sha=tmpl,
                schema_version="v1",
                effort="high",
                requested_model="claude-sonnet-4-6",
                resolved_model="claude-sonnet-4-6-20260401",
                cli_version="2.1.0",
                ok=True,
                status="ok",
                event_type="dividend",
                is_new_information=True,
                surprise=-1.5,
                summary_en="Gazprom cuts dividend payout.",
                data={},
            )
        )

    # Multiple failed attempts for the same cell are allowed, plus one successful cell
    with Session(engine) as s, s.begin():
        doc_ref = s.get_one(Document, doc_id)
        for i in range(2):
            fail_run = make_annotation_run(s, doc_ref)
            s.add(
                Annotation(
                    extraction_run_id=fail_run.id,
                    document_id=doc_id,
                    content_version=1,
                    input_signature=sig,
                    seat_revision="seat-1:r1",
                    template_sha=tmpl,
                    schema_version="v1",
                    effort="high",
                    requested_model="claude-sonnet-4-6",
                    resolved_model="claude-sonnet-4-6-20260401",
                    cli_version="2.1.0",
                    ok=False,
                    status="failed",
                    error=f"CLI timeout {i}",
                    data={"attempt": i},
                )
            )
        ok_run = make_annotation_run(s, doc_ref)
        ok_ann = Annotation(
            extraction_run_id=ok_run.id,
            document_id=doc_id,
            content_version=1,
            input_signature=sig,
            seat_revision="seat-1:r1",
            template_sha=tmpl,
            schema_version="v1",
            effort="high",
            requested_model="claude-sonnet-4-6",
            resolved_model="claude-sonnet-4-6-20260401",
            cli_version="2.1.0",
            ok=True,
            status="ok",
            event_type="dividend",
            is_new_information=True,
            surprise=-1.5,
            summary_en="Gazprom cuts dividend payout.",
            data={},
        )
        s.add(ok_ann)
        s.flush()
        ok_ann_id = ok_ann.id

    # Duplicate successful cell for identical (doc_id, content_version, input_signature,
    # seat_revision, template_sha, schema_version) is rejected by unique index
    with pytest.raises(IntegrityError), Session(engine) as s, s.begin():
        doc_ref = s.get_one(Document, doc_id)
        dup_run = make_annotation_run(s, doc_ref)
        s.add(
            Annotation(
                extraction_run_id=dup_run.id,
                document_id=doc_id,
                content_version=1,
                input_signature=sig,
                seat_revision="seat-1:r1",
                template_sha=tmpl,
                schema_version="v1",
                effort="high",
                requested_model="claude-sonnet-4-6",
                resolved_model="claude-sonnet-4-6-20260401",
                cli_version="2.1.0",
                ok=True,
                status="ok",
                event_type="dividend",
                is_new_information=True,
                surprise=-1.5,
                summary_en="Gazprom cuts dividend payout.",
                data={},
            )
        )

    # Different seat_revision or content_version or template_sha or schema_version succeeds
    with Session(engine) as s, s.begin():
        doc_ref = s.get_one(Document, doc_id)
        run2 = make_annotation_run(s, doc_ref)
        s.add(
            Annotation(
                extraction_run_id=run2.id,
                document_id=doc_id,
                content_version=1,
                input_signature=sig,
                seat_revision="seat-2:r1",
                template_sha=tmpl,
                schema_version="v1",
                effort="medium",
                requested_model="gpt-5.4",
                resolved_model="gpt-5.4-2026-03",
                cli_version="0.114.0",
                ok=True,
                status="ok",
                event_type="dividend",
                is_new_information=True,
                surprise=-1.0,
                summary_en="Gazprom cuts dividend payout.",
                data={},
            )
        )
        assert ok_ann_id is not None
