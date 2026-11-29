"""Alembic chain and schema: one head, up/down round trip, models == migrated schema."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import Engine, inspect, select, text
from sqlalchemy.exc import DBAPIError

from mi.db import migrate
from mi.db.base import Base
from mi.db.models import (
    APPEND_ONLY_TABLES,
    Annotation,
    AnnotationEntity,
    BackfillRange,
    Chunk,
    DisclosureScore,
    Document,
    ExtractionResult,
    ExtractionRun,
    LeaderboardCell,
    Source,
    TelegramChannelState,
)
from mi.retrieval import search

# Every table named in the P0-core spec (docs/02 Phase 0 + docs/03 "cheap now").
SPEC_TABLES = {
    "sources", "blobs", "documents", "chunks", "people", "institutions", "affiliations",
    "targets", "series_bindings", "extraction_runs", "views", "forecasts",
    "forecast_sightings", "prices", "macro_vintages", "resolutions", "scores", "events",
    "jobs", "job_attempts", "watchlist", "theses", "my_picks", "brief_log",
}  # fmt: skip

# Tables added after the initial schema.
COLLECTOR_TABLES = {
    "source_coverage",
    "collector_poll_slots",
    "telegram_channel_state",
    "fetch_state",
    "unmapped_entities",
    "openfigi_cache",
    "backfill_ranges",
    "web_frontier",
}
EXTRACTION_TABLES = {
    "extraction_results",
    "annotations",
    "annotation_entities",
    "annotation_triage",  # Q11a
}
RESOLUTION_TABLES = {"leaderboard_cells"}
DISCLOSURE_TABLES = {"disclosure_scores"}
# Q9b paid API seats: call log metadata and the USD ledger; Q9d provider Batch API jobs.
LLM_TABLES = {"llm_calls", "llm_cost_ledger", "llm_batch_jobs", "llm_batch_requests"}
ALL_TABLES = (
    SPEC_TABLES
    | COLLECTOR_TABLES
    | EXTRACTION_TABLES
    | RESOLUTION_TABLES
    | DISCLOSURE_TABLES
    | LLM_TABLES
    | {
        "price_vintages",
        "reaction_contracts",
        "reaction_returns",
        "reaction_evaluations",
        "reaction_labels",
    }
)

# Columns the spec names explicitly, per table.
SPEC_COLUMNS = {
    "sources": {"license_class", "region_tags", "asset_tags", "type_tags", "tier", "my_pick"},
    "blobs": {"sha256", "uri", "size_bytes", "mime"},
    "documents": {
        "id", "source_id", "blob_sha", "url", "title", "lang", "authors", "doc_type",
        "published_at", "published_at_confidence", "published_at_tz", "first_seen_at",
        "ingested_at", "available_at", "edited_at", "forward_origin_at", "content_version",
        "story_cluster_id", "text_sha256", "clean_text", "tsv",
    },
    "chunks": {"document_id", "ord", "text", "char_start", "char_end", "embedding",
               "embedding_model_id"},
    "affiliations": {"person_id", "institution_id", "valid_from", "valid_to"},
    "targets": {
        "id", "kind", "name", "region", "asset_class", "unit", "sign_convention",
        "reference_period",
    },
    "series_bindings": {"target_id", "vendor", "symbol", "calc", "valid_from", "valid_to",
                        "quote_direction"},
    "extraction_runs": {"provider", "mode", "model", "prompt_sha", "schema_version",
                        "raw_json", "created_at"},
    "disclosure_scores": {
        "document_id", "filing_key", "ticker", "emitent_id", "issuer_text", "target_id",
        "unresolved_target_text", "institution_id", "filing_type", "event_type",
        "sentiment", "direction", "is_neutral", "dividend_recommendation",
        "rule_source", "matched_rule", "scorer", "scorer_version", "input_signature", "data",
    },
    "forecasts": {
        "forecast_key", "person_id", "institution_id", "target_id", "unresolved_target_text",
        "forecast_type", "direction", "value_level", "value_low", "value_high", "probability",
        "made_at", "horizon_end", "horizon_explicit", "condition_text", "condition_deadline",
        "conviction", "retrospective", "superseded_by_id", "revision_of_id",
        "extraction_run_id",
    },
    "forecast_sightings": {"forecast_id", "document_id", "sighting_tier", "quote",
                           "char_start", "char_end"},
    "prices": {"as_of", "known_at", "value"},
    "macro_vintages": {"series", "period", "value", "vintage_date"},
    "resolutions": {"forecast_id", "horizon_mult", "input_snapshot", "outcome"},
    "scores": {"forecast_id", "metric", "value", "policy_version"},
    "jobs": {"kind", "payload", "idempotency_key", "state", "lease_until", "attempts"},
    "job_attempts": {"job_id", "attempt_no"},
    "watchlist": {"owner_id"},
    "theses": {"owner_id"},
    "my_picks": {"owner_id"},
    "brief_log": {"owner_id"},
}  # fmt: skip

ENUMS = {
    "published_at_confidence": ["high", "medium", "low", "unknown"],
    "forecast_type": ["direction", "level", "range", "probability", "relative"],
    "sighting_tier": ["primary_author_doc", "third_party_quote"],
    "job_state": ["queued", "leased", "done", "failed", "blocked"],
    "job_attempt_outcome": ["running", "done", "failed", "blocked", "expired", "deferred"],
    "license_class": ["public", "free_registration", "premium", "private", "unknown"],
}


def test_exactly_one_alembic_head_and_linear_migration_chain() -> None:
    assert migrate.heads() == ("0023",)
    revisions = list(migrate.script_directory().walk_revisions())  # head first
    assert [r.revision for r in revisions] == [
        "0023",
        "0022",
        "0021",
        "0020",
        "0019",
        "0018",
        "0017",
        "0016",
        "0015",
        "0014",
        "0013",
        "0012",
        "0011",
        "0010",
        "0009",
        "0008",
        "0007",
        "0006",
        "0005",
        "0004",
        "0003",
        "0002",
        "0001",
    ]
    assert [r.down_revision for r in revisions] == [
        "0022",
        "0021",
        "0020",
        "0019",
        "0018",
        "0017",
        "0016",
        "0015",
        "0014",
        "0013",
        "0012",
        "0011",
        "0010",
        "0009",
        "0008",
        "0007",
        "0006",
        "0005",
        "0004",
        "0003",
        "0002",
        "0001",
        None,
    ]


@pytest.mark.db
def test_resolution_migration_preserves_populated_extraction_snapshots(scratch_dsn: str) -> None:
    from mi.db.engine import make_engine

    migrate.upgrade(scratch_dsn, "0005")
    engine = make_engine(scratch_dsn)
    try:
        with engine.begin() as conn:
            source_id = conn.execute(
                Source.__table__.insert()
                .values(slug="migration-control", name="Migration control", source_type="web")
                .returning(Source.id)
            ).scalar_one()
            document_id = conn.execute(
                Document.__table__.insert()
                .values(source_id=source_id, clean_text="Preserved extraction evidence")
                .returning(Document.id)
            ).scalar_one()
            run_id = conn.execute(
                ExtractionRun.__table__.insert()
                .values(
                    task="triage",
                    provider="fixture",
                    mode="api",
                    model="fixture",
                    prompt_sha="a" * 64,
                    schema_version="v1",
                    document_id=document_id,
                    raw_json={"accepted": True},
                )
                .returning(ExtractionRun.id)
            ).scalar_one()
            result_id = conn.execute(
                ExtractionResult.__table__.insert()
                .values(
                    extraction_run_id=run_id,
                    document_id=document_id,
                    stage="triage",
                    input_signature="b" * 64,
                    data={"accepted": True, "reason": "fixture"},
                )
                .returning(ExtractionResult.id)
            ).scalar_one()
            snapshot = conn.execute(select(ExtractionResult.__table__)).one()

        assert "leaderboard_cells" not in inspect(engine).get_table_names()
        for revision in ("0006", "0005", "0006"):
            if revision == "0005":
                migrate.downgrade(scratch_dsn, revision)
            else:
                migrate.upgrade(scratch_dsn, revision)
            assert migrate.current(engine) == (revision,)
            tables = inspect(engine).get_table_names()
            assert "extraction_results" in tables
            assert ("leaderboard_cells" in tables) == (revision == "0006")
            with engine.begin() as conn:
                assert conn.execute(select(ExtractionResult.__table__)).one() == snapshot
                if revision == "0006":
                    cell_id = conn.execute(
                        LeaderboardCell.__table__.insert()
                        .values(
                            policy_version="migration-control",
                            metric="direction",
                            dimension="person",
                            cell_key="fixture",
                            stratum="all",
                            as_of=text("now()"),
                            data={"n": 1},
                        )
                        .returning(LeaderboardCell.id)
                    ).scalar_one()
                    assert cell_id is not None
            with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
                conn.execute(
                    ExtractionResult.__table__.update()
                    .where(ExtractionResult.id == result_id)
                    .values(data={"tampered": True})
                )
    finally:
        engine.dispose()


@pytest.mark.db
def test_backfill_migration_preserves_populated_resolution_cells(scratch_dsn: str) -> None:
    from mi.db.engine import make_engine

    migrate.upgrade(scratch_dsn, "0006")
    engine = make_engine(scratch_dsn)
    try:
        with engine.begin() as conn:
            conn.execute(
                LeaderboardCell.__table__.insert().values(
                    policy_version="backfill-migration-control",
                    metric="direction",
                    dimension="person",
                    cell_key="fixture",
                    stratum="all",
                    as_of=text("now()"),
                    data={"n": 1},
                )
            )
            snapshot = conn.execute(select(LeaderboardCell.__table__)).one()

        assert "backfill_ranges" not in inspect(engine).get_table_names()
        for revision in ("0007", "0006", "0007"):
            if revision == "0006":
                migrate.downgrade(scratch_dsn, revision)
            else:
                migrate.upgrade(scratch_dsn, revision)
            assert migrate.current(engine) == (revision,)
            tables = inspect(engine).get_table_names()
            assert "extraction_results" in tables
            assert "leaderboard_cells" in tables
            assert ("backfill_ranges" in tables) == (revision == "0007")
            with engine.connect() as conn:
                assert conn.execute(select(LeaderboardCell.__table__)).one() == snapshot
    finally:
        engine.dispose()


@pytest.mark.db
def test_source_coverage_blocked_migration_roundtrip(scratch_dsn: str) -> None:
    from mi.db.engine import make_engine
    from mi.db.models import SourceCoverage

    migrate.upgrade(scratch_dsn, "0014")
    engine = make_engine(scratch_dsn)
    try:
        with engine.begin() as conn:
            source_id = conn.execute(
                Source.__table__.insert()
                .values(slug="blocked-src", name="Blocked source", source_type="web")
                .returning(Source.id)
            ).scalar_one()
            conn.execute(
                SourceCoverage.__table__.insert().values(
                    source_id=source_id,
                    last_attempt_at=text("now()"),
                    last_status="blocked",
                    last_error="bot challenge (datadome)",
                    runs=1,
                    consecutive_failures=1,
                )
            )

        migrate.downgrade(scratch_dsn, "0013")
        assert migrate.current(engine) == ("0013",)
        with engine.connect() as conn:
            status = conn.execute(
                select(SourceCoverage.last_status).where(SourceCoverage.source_id == source_id)
            ).scalar_one()
            assert status == "error"
        with pytest.raises(DBAPIError), engine.begin() as conn:
            conn.execute(
                SourceCoverage.__table__.update()
                .where(SourceCoverage.source_id == source_id)
                .values(last_status="blocked")
            )

        migrate.upgrade(scratch_dsn, "0014")
        assert migrate.current(engine) == ("0014",)
        with engine.begin() as conn:
            conn.execute(
                SourceCoverage.__table__.update()
                .where(SourceCoverage.source_id == source_id)
                .values(last_status="blocked")
            )
    finally:
        engine.dispose()


@pytest.mark.db
@pytest.mark.parametrize("metadata", [None, "populated"])
def test_0004_downgrade_preserves_nullable_0003_target_metadata(
    scratch_dsn: str, metadata: str | None
) -> None:
    from mi.db.engine import make_engine

    migrate.upgrade(scratch_dsn, "0004")
    engine = make_engine(scratch_dsn)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO targets (id, kind, name, unit, sign_convention, reference_period)"
                    " VALUES ('LEGACY.ROLLBACK', 'macro', 'Legacy target', :value, :value, :value)"
                ),
                {"value": metadata},
            )

        migrate.downgrade(scratch_dsn, "0003")

        assert migrate.current(engine) == ("0003",)
        columns = {column["name"]: column for column in inspect(engine).get_columns("targets")}
        for name in ("unit", "sign_convention", "reference_period"):
            assert columns[name]["nullable"] is True, name
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT id, kind, name, unit, sign_convention, reference_period"
                    " FROM targets WHERE id = 'LEGACY.ROLLBACK'"
                )
            ).one()
            assert tuple(row) == (
                "LEGACY.ROLLBACK",
                "macro",
                "Legacy target",
                metadata,
                metadata,
                metadata,
            )
    finally:
        engine.dispose()


@pytest.mark.db
def test_populated_legacy_targets_survive_upgrade_and_legacy_writes(
    engine: Engine, pg_dsn: str
) -> None:
    try:
        migrate.downgrade(pg_dsn, "0002")
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO targets (id, kind, name) VALUES ('LEGACY.BEFORE', 'macro', 'Before')"
                )
            )
        migrate.upgrade(pg_dsn, "head")
        with engine.begin() as conn:
            existing = conn.execute(
                text(
                    "SELECT unit, sign_convention, reference_period FROM targets WHERE id = 'LEGACY.BEFORE'"
                )
            ).one()
            assert tuple(existing) == (None, None, None)
            conn.execute(
                text(
                    "INSERT INTO targets (id, kind, name) VALUES ('LEGACY.AFTER', 'macro', 'After')"
                )
            )
    finally:
        migrate.upgrade(pg_dsn, "head")
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM targets WHERE id IN ('LEGACY.BEFORE', 'LEGACY.AFTER')"))
        engine.dispose()


@pytest.mark.db
def test_upgrade_from_original_0003_relaxes_target_metadata_constraints(
    engine: Engine, pg_dsn: str
) -> None:
    try:
        migrate.downgrade(pg_dsn, "0003")
        with engine.begin() as conn:
            for column in ("unit", "sign_convention", "reference_period"):
                conn.execute(text(f'ALTER TABLE targets ALTER COLUMN "{column}" SET NOT NULL'))
        migrate.upgrade(pg_dsn, "head")
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO targets (id, kind, name) VALUES ('LEGACY.AFTER', 'macro', 'After')"
                )
            )
    finally:
        migrate.upgrade(pg_dsn, "head")
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM targets WHERE id = 'LEGACY.AFTER'"))
        engine.dispose()


def test_models_cover_spec_tables() -> None:
    assert set(Base.metadata.tables) == ALL_TABLES
    for table, cols in SPEC_COLUMNS.items():
        assert cols <= set(Base.metadata.tables[table].columns.keys()), table


def _public_state(engine: Engine) -> dict[str, set[str]]:
    with engine.connect() as conn:
        q = {
            "tables": "SELECT tablename FROM pg_tables WHERE schemaname = 'public'",
            "types": "SELECT t.typname FROM pg_type t JOIN pg_namespace n ON n.oid = t.typnamespace"
            " WHERE n.nspname = 'public' AND t.typtype = 'e'",
            "functions": "SELECT p.proname FROM pg_proc p JOIN pg_namespace n"
            " ON n.oid = p.pronamespace WHERE n.nspname = 'public' AND p.proname LIKE 'mi\\_%'",
            "extensions": "SELECT extname FROM pg_extension",
        }
        return {k: {r[0] for r in conn.execute(text(sql))} for k, sql in q.items()}


@pytest.mark.db
def test_doc_time_migration_0008_preserves_populated_documents(scratch_dsn: str) -> None:
    from mi.db.engine import make_engine

    migrate.upgrade(scratch_dsn, "0007")
    engine = make_engine(scratch_dsn)
    try:
        with engine.begin() as conn:
            source_id = conn.execute(
                Source.__table__.insert()
                .values(slug="doc-time-migration", name="Doc time migration", source_type="web")
                .returning(Source.id)
            ).scalar_one()
            doc_id = conn.execute(
                Document.__table__.insert()
                .values(source_id=source_id, clean_text="Pre-0008 document")
                .returning(Document.id)
            ).scalar_one()

        cols_0007 = {c["name"] for c in inspect(engine).get_columns("documents")}
        assert "ingested_at" not in cols_0007
        assert "story_cluster_id" not in cols_0007

        for revision in ("0008", "0007", "0008"):
            if revision == "0007":
                migrate.downgrade(scratch_dsn, revision)
            else:
                migrate.upgrade(scratch_dsn, revision)
            assert migrate.current(engine) == (revision,)
            cols = {c["name"] for c in inspect(engine).get_columns("documents")}
            for added in (
                "published_at_tz",
                "ingested_at",
                "edited_at",
                "forward_origin_at",
                "content_version",
                "story_cluster_id",
            ):
                assert (added in cols) == (revision == "0008"), (revision, added)
            with engine.connect() as conn:
                text_val = conn.execute(
                    text("SELECT clean_text FROM documents WHERE id = :id"), {"id": doc_id}
                ).scalar_one()
                assert text_val == "Pre-0008 document"
                if revision == "0008":
                    ver = conn.execute(
                        text("SELECT content_version FROM documents WHERE id = :id"),
                        {"id": doc_id},
                    ).scalar_one()
                    assert ver == 1
    finally:
        engine.dispose()


@pytest.mark.db
def test_legacy_availability_migration_repairs_historical_retrieval(scratch_dsn: str) -> None:
    from mi.db.engine import make_engine

    migrate.upgrade(scratch_dsn, "0008")
    engine = make_engine(scratch_dsn)
    upstream = datetime(2026, 5, 20, tzinfo=UTC)
    ingested = datetime(2026, 10, 28, tzinfo=UTC)
    revised = ingested + timedelta(days=1)
    future = revised + timedelta(days=1)
    # name, old availability, ingestion, legacy provenance, version, text
    cases = [
        ("imported", upstream, ingested, True, 1, "quartzimported"),
        ("revised", upstream, revised, True, 2, "quartzrevised"),
        ("safe", future, ingested, True, 1, "quartzsafe"),
        ("missing", upstream, ingested, True, 1, None),
        ("control", upstream, ingested, False, 1, "quartzcontrol"),
    ]
    try:
        with engine.begin() as conn:
            source_id = conn.execute(
                Source.__table__.insert()
                .values(slug="legacy-migration", name="Legacy migration", source_type="web")
                .returning(Source.id)
            ).scalar_one()
            for name, available, imported, legacy, version, body in cases:
                document_id = conn.execute(
                    Document.__table__.insert()
                    .values(
                        source_id=source_id,
                        title=name,
                        first_seen_at=upstream,
                        ingested_at=imported,
                        available_at=available,
                        edited_at=upstream if version > 1 else None,
                        content_version=version,
                        backfill=True,
                        meta={"legacy": {"fingerprint": name}} if legacy else {},
                        clean_text=body,
                    )
                    .returning(Document.id)
                ).scalar_one()
                if body:
                    conn.execute(
                        Chunk.__table__.insert().values(
                            document_id=document_id,
                            ord=0,
                            text=body,
                            char_start=0,
                            char_end=len(body),
                        )
                    )
            before = {
                row.title: dict(row._mapping) for row in conn.execute(select(Document.__table__))
            }
        assert search(engine, "quartzimported", {"as_of": upstream})
        assert search(engine, "quartzrevised", {"as_of": ingested})

        expected = {
            name: {**row, "available_at": max(row["available_at"], row["ingested_at"])}
            if "legacy" in row["meta"]
            else row
            for name, row in before.items()
        }
        # Data corrections survive downgrade and repeated upgrades; no schema fork.
        for revision in ("0009", "0008", "0009"):
            if revision == "0008":
                migrate.downgrade(scratch_dsn, revision)
            else:
                migrate.upgrade(scratch_dsn, revision)
            assert migrate.current(engine) == (revision,)
            with engine.connect() as conn:
                assert {
                    row.title: dict(row._mapping)
                    for row in conn.execute(select(Document.__table__))
                } == expected
            for name, _, _, _, _, body in cases:
                if body:
                    cutoff = expected[name]["available_at"]
                    assert search(engine, body, {"as_of": cutoff - timedelta(microseconds=1)}) == []
                    assert [h.document_id for h in search(engine, body, {"as_of": cutoff})] == [
                        expected[name]["id"]
                    ]
    finally:
        engine.dispose()


@pytest.mark.db
def test_disclosure_scores_migration_0010_and_append_only_triggers(scratch_dsn: str) -> None:
    from mi.db.engine import make_engine

    migrate.upgrade(scratch_dsn, "0009")
    engine = make_engine(scratch_dsn)
    try:
        with engine.begin() as conn:
            source_id = conn.execute(
                Source.__table__.insert()
                .values(slug="edisclosure-mig", name="e-disclosure", source_type="edisclosure")
                .returning(Source.id)
            ).scalar_one()
            document_id = conn.execute(
                Document.__table__.insert()
                .values(source_id=source_id, clean_text="Pre-0010 disclosure filing")
                .returning(Document.id)
            ).scalar_one()

        assert "disclosure_scores" not in inspect(engine).get_table_names()
        for revision in ("0010", "0009", "0010"):
            if revision == "0009":
                migrate.downgrade(scratch_dsn, revision)
            else:
                migrate.upgrade(scratch_dsn, revision)
            assert migrate.current(engine) == (revision,)
            tables = inspect(engine).get_table_names()
            assert ("disclosure_scores" in tables) == (revision == "0010")
            with engine.connect() as conn:
                preserved = conn.execute(
                    text("SELECT clean_text FROM documents WHERE id = :id"), {"id": document_id}
                ).scalar_one()
                assert preserved == "Pre-0010 disclosure filing"

        with engine.begin() as conn:
            score_id = conn.execute(
                DisclosureScore.__table__.insert()
                .values(
                    document_id=document_id,
                    filing_key="SBER_evt-001",
                    ticker="SBER",
                    emitent_id=3043,
                    issuer_text="ПАО Сбербанк",
                    target_id=None,
                    unresolved_target_text="SBER",
                    filing_type="board_decision",
                    event_type="board_decision",
                    sentiment=0.4,
                    direction=1,
                    is_neutral=False,
                    dividend_recommendation=True,
                    rule_source="keyword_rule",
                    matched_rule="рекоменд.*дивиденд",
                    scorer="rules",
                    scorer_version="rules_v1",
                    input_signature="c" * 64,
                    data={"prompt_version": "rule_based_v1", "title": "Решения совета директоров"},
                )
                .returning(DisclosureScore.id)
            ).scalar_one()
            assert score_id is not None

        with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
            conn.execute(
                DisclosureScore.__table__.update()
                .where(DisclosureScore.id == score_id)
                .values(sentiment=-0.5)
            )
        with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
            conn.execute(DisclosureScore.__table__.delete().where(DisclosureScore.id == score_id))
        with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
            conn.execute(text("TRUNCATE TABLE disclosure_scores"))
    finally:
        engine.dispose()


@pytest.mark.db
def test_annotation_store_migration_preserves_prior_tables(scratch_dsn: str) -> None:
    from mi.db.engine import make_engine

    migrate.upgrade(scratch_dsn, "0012")
    engine = make_engine(scratch_dsn)
    try:
        with engine.begin() as conn:
            source_id = conn.execute(
                Source.__table__.insert()
                .values(slug="ann-migration-control", name="Annotation control", source_type="web")
                .returning(Source.id)
            ).scalar_one()
            document_id = conn.execute(
                Document.__table__.insert()
                .values(source_id=source_id, clean_text="CBR raises key rate to 21%")
                .returning(Document.id)
            ).scalar_one()
            run_id = conn.execute(
                ExtractionRun.__table__.insert()
                .values(
                    task="annotation",
                    provider="claude",
                    mode="cli",
                    model="claude-sonnet-4-6",
                    prompt_sha="a" * 64,
                    schema_version="v1",
                    document_id=document_id,
                    raw_json={"event_type": "central_bank"},
                )
                .returning(ExtractionRun.id)
            ).scalar_one()
            score_id = conn.execute(
                DisclosureScore.__table__.insert()
                .values(
                    document_id=document_id,
                    filing_key="annotation-migration-control",
                    ticker="UNRESOLVED",
                    unresolved_target_text="Unresolved issuer",
                    filing_type="board_decision",
                    event_type="board_decision",
                    sentiment=0.0,
                    direction=0,
                    rule_source="neutral_type",
                    scorer="rules",
                    scorer_version="rules_v1",
                    input_signature="d" * 64,
                    data={"title": "Pre-Q2a disclosure score"},
                )
                .returning(DisclosureScore.id)
            ).scalar_one()
            telegram_source_id = conn.execute(
                Source.__table__.insert()
                .values(
                    slug="ann-migration-telegram",
                    name="Annotation Telegram control",
                    source_type="telegram",
                )
                .returning(Source.id)
            ).scalar_one()
            conn.execute(
                TelegramChannelState.__table__.insert().values(
                    source_id=telegram_source_id,
                    channel="annotation_migration_control",
                    last_message_id=123,
                    backfill_floor_id=42,
                    status="flood_wait",
                    flood_wait_until=datetime(2026, 11, 14, 15, tzinfo=UTC),
                )
            )
            conn.execute(
                BackfillRange.__table__.insert().values(
                    source_id=source_id,
                    date_from=date(2026, 11, 13),
                    date_to=date(2026, 11, 13),
                    state="done",
                    documents_seen=7,
                    documents_new=5,
                    input_manifest={"slice.parquet": {"sha256": "e" * 64}},
                )
            )
            prior_rows = {
                table: conn.execute(select(table)).all()
                for table in (
                    Source.__table__,
                    Document.__table__,
                    ExtractionRun.__table__,
                    DisclosureScore.__table__,
                    TelegramChannelState.__table__,
                    BackfillRange.__table__,
                )
            }

        def assert_prior_rows_preserved() -> None:
            with engine.connect() as conn:
                for table, expected in prior_rows.items():
                    assert conn.execute(select(table)).all() == expected, table.name

        assert "annotations" not in inspect(engine).get_table_names()
        assert "annotation_entities" not in inspect(engine).get_table_names()

        migrate.upgrade(scratch_dsn, "0013")
        assert migrate.current(engine) == ("0013",)
        assert_prior_rows_preserved()
        with engine.begin() as conn:
            ann_id = conn.execute(
                Annotation.__table__.insert()
                .values(
                    extraction_run_id=run_id,
                    document_id=document_id,
                    content_version=1,
                    input_signature="b" * 64,
                    seat_revision="seat1:r1",
                    template_sha="a" * 64,
                    schema_version="v1",
                    effort="high",
                    requested_model="claude-sonnet-4-6",
                    resolved_model="claude-sonnet-4-6-20260401",
                    cli_version="2.1.0",
                    ok=True,
                    status="ok",
                    event_type="central_bank",
                    is_new_information=True,
                    surprise=1.0,
                    summary_en="CBR raises key rate to 21%.",
                    data={},
                )
                .returning(Annotation.id)
            ).scalar_one()
            conn.execute(
                AnnotationEntity.__table__.insert().values(
                    annotation_id=ann_id,
                    document_id=document_id,
                    extraction_run_id=run_id,
                    ordinal=0,
                    kind="rate",
                    unresolved_text="CBR key rate",
                    direction=1,
                    magnitude=2.0,
                    sentiment=-0.5,
                    expected_horizon="months",
                    confidence=0.9,
                    evidence_quote="CBR raises key rate to 21%",
                    char_start=0,
                    char_end=26,
                    text_sha256="c" * 64,
                )
            )

        migrate.downgrade(scratch_dsn, "0012")
        assert migrate.current(engine) == ("0012",)
        assert "annotations" not in inspect(engine).get_table_names()
        assert "annotation_entities" not in inspect(engine).get_table_names()
        assert_prior_rows_preserved()
        for statement in (
            DisclosureScore.__table__.update()
            .where(DisclosureScore.id == score_id)
            .values(sentiment=1.0),
            DisclosureScore.__table__.delete().where(DisclosureScore.id == score_id),
            text("TRUNCATE TABLE disclosure_scores"),
        ):
            with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
                conn.execute(statement)

        migrate.upgrade(scratch_dsn, "0013")
        assert migrate.current(engine) == ("0013",)
        assert {"annotations", "annotation_entities"} <= set(inspect(engine).get_table_names())
        assert_prior_rows_preserved()
    finally:
        engine.dispose()


@pytest.mark.db
def test_telegram_collector_migration_0011_roundtrip_preserves_q1d_data(scratch_dsn: str) -> None:
    from mi.db.engine import make_engine
    from mi.db.models import TelegramChannelState

    migrate.upgrade(scratch_dsn, "0010")
    engine = make_engine(scratch_dsn)
    try:
        with engine.begin() as conn:
            source_id = conn.execute(
                Source.__table__.insert()
                .values(
                    slug="tg-channel-1",
                    name="TG Channel 1",
                    source_type="telegram",
                    url="https://t.me/s/test_channel_1",
                )
                .returning(Source.id)
            ).scalar_one()
            snapshot = conn.execute(select(Source.__table__)).one()
            document_id = conn.execute(
                Document.__table__.insert()
                .values(source_id=source_id, clean_text="Existing Q1d disclosure")
                .returning(Document.id)
            ).scalar_one()
            score_id = conn.execute(
                DisclosureScore.__table__.insert()
                .values(
                    document_id=document_id,
                    filing_key="SBER-existing-q1d",
                    ticker="SBER",
                    unresolved_target_text="SBER",
                    filing_type="board_decision",
                    event_type="board_decision",
                    sentiment=0.4,
                    direction=1,
                    rule_source="keyword_rule",
                    scorer_version="rules_v1",
                    input_signature="d" * 64,
                )
                .returning(DisclosureScore.id)
            ).scalar_one()
            document_snapshot = conn.execute(select(Document.__table__)).one()
            score_snapshot = conn.execute(select(DisclosureScore.__table__)).one()

        assert "telegram_channel_state" not in inspect(engine).get_table_names()
        for revision in ("0011", "0010", "0011"):
            if revision == "0010":
                migrate.downgrade(scratch_dsn, revision)
            else:
                migrate.upgrade(scratch_dsn, revision)
            assert migrate.current(engine) == (revision,)
            tables = inspect(engine).get_table_names()
            assert "disclosure_scores" in tables
            assert ("telegram_channel_state" in tables) == (revision == "0011")
            with engine.begin() as conn:
                assert conn.execute(select(Source.__table__)).one() == snapshot
                assert conn.execute(select(Document.__table__)).one() == document_snapshot
                assert conn.execute(select(DisclosureScore.__table__)).one() == score_snapshot
                if revision == "0011":
                    conn.execute(
                        TelegramChannelState.__table__.insert().values(
                            source_id=source_id,
                            channel="test_channel_1",
                            last_message_id=42,
                        )
                    )
                    row = conn.execute(select(TelegramChannelState.__table__)).one()
                    assert row.last_message_id == 42
                    assert row.status == "ok"
            with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
                conn.execute(
                    DisclosureScore.__table__.update()
                    .where(DisclosureScore.id == score_id)
                    .values(sentiment=-0.5)
                )
    finally:
        engine.dispose()


@pytest.mark.db
def test_upgrade_downgrade_roundtrip(engine: Engine, pg_dsn: str) -> None:
    try:
        assert migrate.current(engine) == ("0023",)
        state = _public_state(engine)
        assert state["tables"] >= ALL_TABLES
        assert set(ENUMS) <= state["types"]
        assert {"mi_uuid7", "mi_forbid_mutation", "mi_check_annotation_run"} <= state["functions"]
        assert "vector" in state["extensions"]

        migrate.downgrade(pg_dsn, "base")
        assert migrate.current(engine) == ()
        state = _public_state(engine)
        assert state["tables"] <= {"alembic_version"}
        assert state["types"] == set()
        assert state["functions"] == set()
        assert "vector" not in state["extensions"]

        migrate.upgrade(pg_dsn, "head")
        assert migrate.current(engine) == ("0023",)
        state = _public_state(engine)
        assert state["tables"] >= ALL_TABLES
        assert "vector" in state["extensions"]
    finally:
        migrate.upgrade(pg_dsn, "head")
        engine.dispose()  # pooled connections may cache plans for the dropped tables


def _vector_probe(engine: Engine) -> None:
    """An object outside this schema's migration that uses pgvector."""
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE ext_probe (v vector(3))"))
        conn.execute(text("INSERT INTO ext_probe VALUES ('[1,2,3]')"))


def _probe_intact(engine: Engine) -> bool:
    with engine.connect() as conn:
        return conn.execute(text("SELECT v::text FROM ext_probe")).scalar_one() == "[1,2,3]"


def _restore_migrated(engine: Engine, pg_dsn: str) -> None:
    """Back to the session state: migrated to head with an extension it created itself."""
    migrate.downgrade(pg_dsn, "base")
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS ext_probe"))
        conn.execute(text("DROP EXTENSION IF EXISTS vector"))
    migrate.upgrade(pg_dsn, "head")
    engine.dispose()


@pytest.mark.db
@pytest.mark.parametrize("with_dependent", [False, True], ids=["bare", "with-dependent-column"])
def test_downgrade_keeps_preinstalled_vector_extension(
    engine: Engine, pg_dsn: str, with_dependent: bool
) -> None:
    try:
        migrate.downgrade(pg_dsn, "base")
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION vector"))  # provisioned outside the migration
        if with_dependent:
            _vector_probe(engine)
        migrate.upgrade(pg_dsn, "head")
        assert migrate.current(engine) == ("0023",)

        migrate.downgrade(pg_dsn, "base")
        assert migrate.current(engine) == ()
        state = _public_state(engine)
        assert "vector" in state["extensions"]
        assert not (ALL_TABLES & state["tables"])
        if with_dependent:
            assert _probe_intact(engine)
    finally:
        _restore_migrated(engine, pg_dsn)


@pytest.mark.db
def test_downgrade_keeps_owned_vector_extension_that_others_use(
    engine: Engine, pg_dsn: str
) -> None:
    try:
        assert migrate.current(engine) == ("0023",)
        _vector_probe(engine)  # appeared after the migration created the extension
        migrate.downgrade(pg_dsn, "base")  # must not fail and roll back the whole downgrade
        assert migrate.current(engine) == ()
        state = _public_state(engine)
        assert not (ALL_TABLES & state["tables"])
        assert "vector" in state["extensions"]
        assert _probe_intact(engine)
    finally:
        _restore_migrated(engine, pg_dsn)


@pytest.mark.db
def test_offline_sql_renders(pg_dsn: str, capsys: pytest.CaptureFixture[str]) -> None:
    from alembic import command

    command.upgrade(migrate.alembic_config(pg_dsn), "head", sql=True)
    out = capsys.readouterr().out
    assert "CREATE EXTENSION IF NOT EXISTS vector" in out
    assert "CREATE TABLE forecasts" in out


@pytest.mark.db
def test_models_match_migrated_schema(engine: Engine) -> None:
    with engine.connect() as conn:
        ctx = MigrationContext.configure(
            conn, opts={"compare_type": True, "compare_server_default": True}
        )
        assert compare_metadata(ctx, Base.metadata) == []

    insp = inspect(engine)
    for name, table in Base.metadata.tables.items():
        db_cols = {c["name"]: c for c in insp.get_columns(name)}
        assert set(db_cols) == set(table.columns.keys()), name
        for col in table.columns:
            assert db_cols[col.name]["nullable"] == col.nullable, (name, col.name)
        model_checks = {
            c.name for c in table.constraints if c.__class__.__name__ == "CheckConstraint"
        }
        assert {c["name"] for c in insp.get_check_constraints(name)} == model_checks, name
        model_uniques = {
            c.name for c in table.constraints if c.__class__.__name__ == "UniqueConstraint"
        }
        assert {c["name"] for c in insp.get_unique_constraints(name)} == model_uniques, name
        model_fks = {fk.name for fk in table.foreign_key_constraints}
        assert {fk["name"] for fk in insp.get_foreign_keys(name)} == model_fks, name
        db_indexes = {
            i["name"] for i in insp.get_indexes(name) if not i.get("duplicates_constraint")
        }
        assert db_indexes == {i.name for i in table.indexes}, name


@pytest.mark.db
def test_q9d_batch_tables_and_ledger_delivery(engine: Engine) -> None:
    """Q9d adds the batch job tables, links batch reservations and billing stops to their
    request and provider batch, and lets the one USD ledger hold batch rows (sync or batch
    only: any other delivery is refused)."""
    with engine.connect() as conn:
        tables = set(
            conn.scalars(
                text(
                    "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
                    " AND tablename LIKE 'llm\\_%'"
                )
            )
        )
        columns = set(
            conn.execute(
                text(
                    "SELECT table_name, column_name FROM information_schema.columns"
                    " WHERE table_schema = 'public' AND table_name LIKE 'llm\\_%'"
                )
            ).tuples()
        )
    assert tables == {"llm_calls", "llm_cost_ledger", "llm_batch_jobs", "llm_batch_requests"}
    assert {
        ("llm_calls", "provider_batch_id"),
        ("llm_cost_ledger", "batch_request_id"),
        ("llm_cost_ledger", "provider_batch_id"),
        ("llm_cost_ledger", "possible_month_from"),
        ("llm_cost_ledger", "possible_week_from"),
        ("llm_batch_jobs", "request_lines_sha256"),
        ("llm_batch_requests", "reservation_id"),
    } <= columns
    with engine.connect() as conn:  # accepted; rolled back (the ledger is append-only)
        conn.execute(
            text(
                "INSERT INTO llm_cost_ledger"
                " (entry, account, provider, model, delivery, period_month, period_week)"
                " VALUES ('block', 'q9d', 'q9d', '*', 'batch', '2026-11', '2026-W47')"
            )
        )
        conn.rollback()
    with pytest.raises(DBAPIError, match="ck_llm_cost_ledger_delivery"), engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO llm_cost_ledger"
                " (entry, account, provider, model, delivery, period_month, period_week)"
                " VALUES ('block', 'q9d', 'q9d', '*', 'flex', '2026-11', '2026-W47')"
            )
        )


@pytest.mark.db
def test_triage_migration_0021_roundtrips_alone_over_the_batch_migration(scratch_dsn: str) -> None:
    """Q11a's annotation_triage migration was 0020 over 0019 until the rebase onto Q9d, whose
    deployed 0020_llm_batches it now follows as 0021: it downgrades and upgrades on its own and
    never touches Q9d's batch tables or their rows."""
    from mi.db.engine import make_engine

    migrate.upgrade(scratch_dsn, "0021")
    engine = make_engine(scratch_dsn)
    try:
        assert migrate.current(engine) == ("0021",)
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO llm_batch_jobs (provider, account, model, task, schema_version,"
                    " request_lines_path, request_lines_sha256, request_count)"
                    " VALUES ('openai', 'openai', 'gpt-6.1-terra', 'annotation', 'v2',"
                    " 'llm_batches/probe.jsonl', :sha, 1)"
                ),
                {"sha": "a" * 64},
            )
        migrate.downgrade(scratch_dsn, "0020")
        assert migrate.current(engine) == ("0020",)
        tables = set(inspect(engine).get_table_names())
        assert "annotation_triage" not in tables
        assert {"llm_batch_jobs", "llm_batch_requests"} <= tables
        with engine.connect() as conn:
            assert conn.execute(text("SELECT count(*) FROM llm_batch_jobs")).scalar() == 1

        migrate.upgrade(scratch_dsn, "0021")
        assert migrate.current(engine) == ("0021",)
        assert "annotation_triage" in set(inspect(engine).get_table_names())
        with engine.connect() as conn:
            triggers = set(
                conn.execute(
                    text(
                        "SELECT tgname FROM pg_trigger"
                        " WHERE tgrelid = 'annotation_triage'::regclass AND NOT tgisinternal"
                    )
                ).scalars()
            )
            assert triggers == {"annotation_triage_append_only", "annotation_triage_no_truncate"}
            assert conn.execute(text("SELECT count(*) FROM llm_batch_jobs")).scalar() == 1
    finally:
        engine.dispose()


@pytest.mark.db
def test_enum_values(engine: Engine) -> None:
    with engine.connect() as conn:
        for name, values in ENUMS.items():
            got = (
                conn.execute(text("SELECT unnest(enum_range(NULL::" + name + "))::text"))
                .scalars()
                .all()
            )
            assert got == values, name


@pytest.mark.db
def test_append_only_triggers_installed(engine: Engine) -> None:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT event_object_table, event_manipulation FROM information_schema.triggers"
                " WHERE trigger_schema = 'public'"
            )
        ).all()
    got = {(t, op) for t, op in rows}
    for table in APPEND_ONLY_TABLES:
        assert {(table, "UPDATE"), (table, "DELETE")} <= got


@pytest.mark.db
def test_news_unified_manifest_migration_preserves_existing_ranges(scratch_dsn: str) -> None:
    from mi.db.engine import make_engine
    from mi.db.models import TelegramChannelState

    migrate.upgrade(scratch_dsn, "0011")
    engine = make_engine(scratch_dsn)
    try:
        with engine.begin() as conn:
            source_id = conn.scalar(
                Source.__table__.insert()
                .values(slug="checkpoint-migration", name="Checkpoint Migration", source_type="rss")
                .returning(Source.id)
            )
            checkpoint_id = conn.scalar(
                text(
                    "INSERT INTO backfill_ranges (source_id, date_from, date_to, state, "
                    "documents_seen, documents_new) VALUES (:source, '2026-11-13', '2026-11-13', "
                    "'done', 7, 5) RETURNING id"
                ),
                {"source": source_id},
            )
            telegram_id = conn.scalar(
                Source.__table__.insert()
                .values(
                    slug="telegram-migration", name="Telegram Migration", source_type="telegram"
                )
                .returning(Source.id)
            )
            conn.execute(
                TelegramChannelState.__table__.insert().values(
                    source_id=telegram_id,
                    channel="migration_channel",
                    status="flood_wait",
                    last_message_id=123,
                    backfill_floor_id=42,
                    flood_wait_until=datetime(2026, 11, 14, 15, tzinfo=UTC),
                )
            )
            telegram_snapshot = conn.execute(select(TelegramChannelState.__table__)).one()
        migrate.upgrade(scratch_dsn, "0012")
        with engine.connect() as conn:
            assert conn.execute(select(TelegramChannelState.__table__)).one() == telegram_snapshot
            row = conn.execute(
                text(
                    "SELECT input_manifest, documents_seen, documents_new, state "
                    "FROM backfill_ranges WHERE id = :id"
                ),
                {"id": checkpoint_id},
            ).one()
            assert tuple(row) == ({}, 7, 5, "done")
        migrate.downgrade(scratch_dsn, "0011")
        with engine.connect() as conn:
            assert conn.execute(select(TelegramChannelState.__table__)).one() == telegram_snapshot
            assert (
                conn.scalar(
                    text("SELECT documents_seen FROM backfill_ranges WHERE id = :id"),
                    {"id": checkpoint_id},
                )
                == 7
            )
        migrate.upgrade(scratch_dsn, "0012")
        with engine.connect() as conn:
            assert conn.execute(select(TelegramChannelState.__table__)).one() == telegram_snapshot
            assert (
                conn.scalar(
                    text("SELECT input_manifest FROM backfill_ranges WHERE id = :id"),
                    {"id": checkpoint_id},
                )
                == {}
            )
    finally:
        engine.dispose()


@pytest.mark.db
def test_web_frontier_migration_0018_clears_legacy_sitemap_validators(scratch_dsn: str) -> None:
    """Before Q10a a clean visit stored validators for a sitemap index (the source root, or a
    nested index reached as a page); its 304 would hide what the child sitemaps gained. 0018
    clears the page validators of sitemap-like URLs; documents and HTML pages keep theirs."""
    from mi.db.engine import make_engine
    from mi.db.models import FetchState

    migrate.upgrade(scratch_dsn, "0017")
    engine = make_engine(scratch_dsn)
    base = "https://bank.example"
    cleared = [
        f"{base}/sitemap.xml",  # an index root
        f"{base}/research/posts-2.xml?lang=en",  # a nested index reached as a page
        f"{base}/sitemap_index",  # a sitemap without the .xml suffix
    ]
    pages = [f"{base}/research/", f"{base}/research/feed?format=xml"]  # HTML catalog pages
    documents = [f"{base}/files/sitemap-guide.pdf", f"{base}/data/series.xml"]
    try:
        with engine.begin() as conn:
            source_id = conn.execute(
                Source.__table__.insert()
                .values(slug="legacy-index", name="Legacy index", source_type="web")
                .returning(Source.id)
            ).scalar_one()
            for url in [*cleared, *pages, *documents]:
                document_id = None
                if url in documents:
                    document_id = conn.execute(
                        Document.__table__.insert()
                        .values(source_id=source_id, url=url, clean_text=url)
                        .returning(Document.id)
                    ).scalar_one()
                conn.execute(
                    FetchState.__table__.insert().values(
                        source_id=source_id,
                        url_key=url,
                        etag=f'"{url}"',
                        config_sha="a" * 64,
                        document_id=document_id,
                        last_status_code=200,
                        last_fetched_at=datetime(2026, 11, 1, tzinfo=UTC),
                    )
                )

        def kept() -> dict[str, str]:
            with engine.connect() as conn:
                return dict(conn.execute(select(FetchState.url_key, FetchState.etag)).all())

        migrate.upgrade(scratch_dsn, "0018")
        expected = {url: f'"{url}"' for url in [*pages, *documents]}
        assert kept() == expected
        migrate.downgrade(scratch_dsn, "0017")  # a cache: nothing to restore
        migrate.upgrade(scratch_dsn, "0018")
        assert kept() == expected
    finally:
        engine.dispose()
