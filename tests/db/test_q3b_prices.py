from __future__ import annotations

import uuid
from datetime import UTC, date, datetime

import pytest
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from mi.db import migrate
from mi.db.engine import make_engine
from mi.db.models import BackfillRange, Price, PriceVintage, SeriesBinding, Target
from mi.marketdata.q3b import (
    PricePoint,
    latest_known_points,
    new_vintage,
    persist_prices,
    prices_for_binding,
    record_backfill_range,
)


@pytest.mark.db
def test_price_vintages_persist_manifests_and_bitemporal_revisions(engine):
    inspected = inspect(engine)
    columns = {column["name"] for column in inspected.get_columns("prices")}
    assert {
        "vintage_id",
        "basis",
        "session",
        "published_at",
        "valid_until",
        "unit",
        "adjustment_factor",
    } <= columns
    assert "price_vintages" in inspected.get_table_names()

    as_of = datetime(2026, 11, 13, 7, tzinfo=UTC)
    first_known = datetime(2026, 11, 14, 8, tzinfo=UTC)
    second_known = datetime(2026, 11, 15, 8, tzinfo=UTC)
    first_vintage = new_vintage("prices_all", first_known, {"actions": "split-adjusted-v1"})
    second_vintage = new_vintage("prices_all", second_known, {"actions": "split-adjusted-v2"})
    with Session(engine) as session, session.begin():
        assert (
            persist_prices(
                session,
                [
                    PricePoint(
                        "SBER",
                        "adjusted_open",
                        as_of,
                        251.0,
                        first_known,
                        basis="main_open",
                        session="main",
                        adjustment_factor=1.004,
                        adjustment_vendor="official-actions-vendor",
                        adjustment_method="split-dividend-v1",
                        cash_dividends_adjusted=True,
                        corporate_action_coverage="splits_and_cash_dividends",
                    )
                ],
                first_vintage,
            )
            == 1
        )
    with Session(engine) as session, session.begin():
        assert (
            persist_prices(
                session,
                [
                    PricePoint(
                        "SBER",
                        "adjusted_open",
                        as_of,
                        252.0,
                        first_known,
                        basis="main_open",
                        session="main",
                        adjustment_factor=1.008,
                        adjustment_vendor="official-actions-vendor",
                        adjustment_method="split-dividend-v1",
                        cash_dividends_adjusted=True,
                        corporate_action_coverage="splits_and_cash_dividends",
                    ),
                    PricePoint(
                        "SBER",
                        "adjusted_open",
                        as_of,
                        253.0,
                        second_known,
                        basis="main_open",
                        session="main",
                        adjustment_factor=1.012,
                        adjustment_vendor="official-actions-vendor",
                        adjustment_method="split-dividend-v1",
                        cash_dividends_adjusted=True,
                        corporate_action_coverage="splits_and_cash_dividends",
                    ),
                ],
                second_vintage,
            )
            == 2
        )
    with Session(engine) as session:
        known = latest_known_points(
            session,
            vendor="prices_all",
            symbol="SBER",
            field="adjusted_open",
            vintage_id=second_vintage.id,
            cutoff=second_known,
        )
        assert len(known) == 1 and known[0].value == 253.0
        assert known[0].vintage_id == second_vintage.id
        manifests = list(
            session.scalars(
                select(PriceVintage).where(
                    PriceVintage.id.in_([first_vintage.id, second_vintage.id])
                )
            )
        )
        assert {row.manifest["actions"] for row in manifests} == {
            "split-adjusted-v1",
            "split-adjusted-v2",
        }
        assert all(len(row.manifest["price_points_sha256"]) == 64 for row in manifests)
        assert all(row.manifest["price_point_count"] in {1, 2} for row in manifests)
        assert all(
            row.manifest["adjustment_provenance"][0]["vendor"] == "official-actions-vendor"
            for row in manifests
        )
        assert all(row.manifest["adjusted_open_factor_count"] in {1, 2} for row in manifests)
        rows = list(
            session.scalars(
                select(Price).where(Price.vintage_id.in_([first_vintage.id, second_vintage.id]))
            )
        )
        assert len(rows) == 3


@pytest.mark.db
def test_vintage_id_cannot_be_reused_for_different_manifest(engine):
    vintage_id = uuid.uuid4()
    cutoff = datetime(2026, 11, 14, tzinfo=UTC)
    first = new_vintage("cbr", cutoff, {"source": "daily-xml"})
    first = type(first)(vintage_id, first.source, first.cutoff, first.manifest)
    changed = type(first)(vintage_id, first.source, first.cutoff, {"source": "other"})
    point = PricePoint(
        "USD/RUB",
        "close",
        datetime(2026, 11, 13, 21, tzinfo=UTC),
        80.1,
        cutoff,
        basis="reference_fixing",
        session="reference_fx",
        valid_until=datetime(2026, 11, 16, tzinfo=UTC),
    )
    with Session(engine) as session, session.begin():
        persist_prices(session, [point], first)
    with (
        Session(engine) as session,
        session.begin(),
        pytest.raises(ValueError, match="immutable inputs"),
    ):
        persist_prices(session, [point], changed)


@pytest.mark.db
def test_dated_series_binding_reads_only_its_valid_range_and_vintage(scratch_dsn):
    migrate.upgrade(scratch_dsn)
    engine = make_engine(scratch_dsn)
    try:
        cutoff = datetime(2026, 11, 14, tzinfo=UTC)
        vintage = new_vintage("prices_all", cutoff, {"source": "owner-export"})
        point = PricePoint("SBER", "close", datetime(2026, 11, 13, 7, tzinfo=UTC), 253, cutoff)
        with Session(engine) as session, session.begin():
            session.add(Target(id="EQ.MOEX.SBER.Q3B", kind="stock", name="Sberbank", meta={}))
            session.flush()
            binding = SeriesBinding(
                target_id="EQ.MOEX.SBER.Q3B",
                vendor="prices_all",
                symbol="SBER",
                calc="close",
                valid_from=date(2026, 1, 1),
                valid_to=date(2026, 12, 31),
            )
            session.add(binding)
            persist_prices(session, [point], vintage)
            session.flush()
            assert (
                len(
                    prices_for_binding(
                        session,
                        binding,
                        as_of=date(2026, 11, 13),
                        vintage_id=vintage.id,
                        cutoff=cutoff,
                    )
                )
                == 1
            )
            assert (
                prices_for_binding(
                    session, binding, as_of=date(2025, 12, 31), vintage_id=vintage.id, cutoff=cutoff
                )
                == []
            )
    finally:
        engine.dispose()


@pytest.mark.db
def test_price_rows_and_vintage_manifests_are_append_only(engine):
    cutoff = datetime(2026, 11, 14, tzinfo=UTC)
    vintage = new_vintage("prices_all", cutoff, {"source": "immutable-fixture"})
    point = PricePoint("IMOEX", "close", datetime(2026, 11, 13, tzinfo=UTC), 2800, cutoff)
    with Session(engine) as session, session.begin():
        persist_prices(session, [point], vintage)
    params = {
        "vendor": "prices_all",
        "symbol": "IMOEX",
        "field": "close",
        "as_of": point.as_of,
        "known_at": point.known_at,
        "vintage_id": vintage.id,
    }
    for statement in (
        "UPDATE prices SET value = 1 WHERE vendor=:vendor AND symbol=:symbol AND field=:field AND as_of=:as_of AND known_at=:known_at AND vintage_id=:vintage_id",
        "DELETE FROM prices WHERE vendor=:vendor AND symbol=:symbol AND field=:field AND as_of=:as_of AND known_at=:known_at AND vintage_id=:vintage_id",
        "UPDATE price_vintages SET source = 'changed' WHERE id=:vintage_id",
        "DELETE FROM price_vintages WHERE id=:vintage_id",
        "TRUNCATE prices",
        "TRUNCATE price_vintages CASCADE",
    ):
        with pytest.raises(DBAPIError, match="append-only"), engine.begin() as connection:
            connection.execute(text(statement), params)
    with engine.connect() as connection:
        assert (
            connection.execute(
                text("SELECT count(*) FROM prices WHERE vintage_id=:id"), {"id": vintage.id}
            ).scalar_one()
            == 1
        )
        assert (
            connection.execute(
                text("SELECT count(*) FROM price_vintages WHERE id=:id"), {"id": vintage.id}
            ).scalar_one()
            == 1
        )


@pytest.mark.db
def test_migration_preserves_existing_prices_with_explicit_legacy_provenance(scratch_dsn):
    migrate.upgrade(scratch_dsn, "0014")
    engine = make_engine(scratch_dsn)
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO prices (vendor, symbol, field, as_of, known_at, value, currency) "
                    "VALUES ('legacy-vendor', 'IMOEX', 'close', '2026-11-13T00:00:00Z', "
                    "'2026-11-14T00:00:00Z', 2800, 'RUB')"
                )
            )
        migrate.upgrade(scratch_dsn)
        with engine.connect() as connection:
            row = connection.execute(
                text(
                    "SELECT p.value, p.vintage_id, v.source, v.manifest->>'note' AS note "
                    "FROM prices p JOIN price_vintages v ON v.id=p.vintage_id "
                    "WHERE p.vendor='legacy-vendor' AND p.symbol='IMOEX'"
                )
            ).one()
        assert row.value == 2800
        assert str(row.vintage_id) == "00000000-0000-0000-0000-000000000001"
        assert row.source == "legacy" and "unavailable" in row.note
    finally:
        engine.dispose()


@pytest.mark.db
def test_0015_downgrade_retains_latest_vintage_and_roundtrip_restores_append_only(scratch_dsn):
    migrate.upgrade(scratch_dsn, "0015")
    engine = make_engine(scratch_dsn)
    try:
        # Higher cutoff wins over created_at; then created_at; then vintage_id.
        vintages = [
            (1, "2026-11-13", "2026-11-20", 101),
            (4, "2026-11-14", "2026-11-14", 102),
            (2, "2026-11-14", "2026-11-15", 103),
            (3, "2026-11-14", "2026-11-15", 104),
        ]
        with engine.begin() as connection:
            for vintage, cutoff, created, value in vintages:
                params = {
                    "id": uuid.UUID(int=100 + vintage),
                    "cutoff": cutoff,
                    "created": created,
                    "value": value,
                }
                connection.execute(
                    text(
                        "INSERT INTO price_vintages (id, source, cutoff, created_at) "
                        "VALUES (:id, 'roundtrip', CAST(:cutoff AS timestamptz), CAST(:created AS timestamptz))"
                    ),
                    params,
                )
                connection.execute(
                    text(
                        "INSERT INTO prices (vendor, symbol, field, as_of, known_at, value, vintage_id) "
                        "VALUES ('roundtrip', 'IMOEX', 'close', '2026-11-13T00:00:00Z', "
                        "'2026-11-14T00:00:00Z', :value, :id)"
                    ),
                    params,
                )
            connection.execute(
                text(
                    "INSERT INTO prices (vendor, symbol, field, as_of, known_at, value, vintage_id) "
                    "VALUES ('roundtrip', 'IMOEX', 'close', '2026-11-13T00:00:00Z', "
                    "'2026-11-15T00:00:00Z', 105, :id)"
                ),
                {"id": uuid.UUID(int=101)},
            )
        migrate.downgrade(scratch_dsn, "0014")
        assert migrate.current(engine) == ("0014",)
        assert inspect(engine).get_pk_constraint("prices")["constrained_columns"] == [
            "vendor",
            "symbol",
            "field",
            "as_of",
            "known_at",
        ]
        with engine.connect() as connection:
            assert connection.execute(
                text("SELECT value FROM prices ORDER BY known_at")
            ).scalars().all() == [104, 105]
        migrate.upgrade(scratch_dsn, "0015")
        with engine.connect() as connection:
            assert connection.execute(
                text("SELECT value FROM prices ORDER BY known_at")
            ).scalars().all() == [104, 105]
        for statement in (
            "UPDATE prices SET value = 0",
            "DELETE FROM prices",
            "TRUNCATE prices",
            "UPDATE price_vintages SET source = 'changed'",
            "DELETE FROM price_vintages",
            "TRUNCATE price_vintages CASCADE",
        ):
            with pytest.raises(DBAPIError, match="append-only"), engine.begin() as connection:
                connection.execute(text(statement))
    finally:
        engine.dispose()


@pytest.mark.db
def test_q3b_load_records_progress_through_shared_backfill_range(engine):
    key = f"q3b-test:{uuid.uuid4().hex}"
    completed = datetime(2026, 11, 14, 12, tzinfo=UTC)
    point = PricePoint("IMOEX", "close", datetime(2026, 11, 13, tzinfo=UTC), 2800, completed)
    with Session(engine) as session, session.begin():
        checkpoint = record_backfill_range(
            session,
            source_key=key,
            points=[point],
            manifest={"provider": "fixture"},
            completed_at=completed,
        )
        assert checkpoint is not None
        assert checkpoint.state == "done"
        assert checkpoint.input_manifest["point_count"] == 1
        assert len(checkpoint.input_manifest["price_points_sha256"]) == 64
        checkpoint_id = checkpoint.id
    with Session(engine) as session:
        stored = session.scalar(select(BackfillRange).where(BackfillRange.id == checkpoint_id))
        assert stored is not None and stored.date_from == date(2026, 11, 13)
        assert stored.date_to == date(2026, 11, 13)
