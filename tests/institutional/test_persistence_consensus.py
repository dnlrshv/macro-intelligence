from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from mi.db.models import Forecast, Target
from mi.institutional.consensus import get_consensus
from mi.institutional.loaders import load_forecasts
from mi.institutional.persistence import _key, persist_forecasts

FIXTURES = Path(__file__).parents[1] / "fixtures" / "institutional"


@pytest.mark.db
@pytest.mark.parametrize("target", ["unemployment rate", "US.UNEMPLOYMENT"])
def test_unemployment_basis_points_remain_unresolved_outside_percent_consensus(
    institutional_engine,
    target: str,
) -> None:
    valid = load_forecasts(
        "imf_weo",
        "publication_date,country,target,period,value,unit\n"
        "2024-10-22,US,unemployment rate,2025,5,percent\n",
    )
    invalid = load_forecasts(
        "philly_spf",
        "publication_date,country,target,period,value,unit\n"
        f"2024-11-15,US,{target},2025,500,basis points\n",
    )
    with Session(institutional_engine) as session, session.begin():
        _clear_test_forecasts(session)
        if session.get(Target, "US.UNEMPLOYMENT") is None:
            session.add(Target(id="US.UNEMPLOYMENT", kind="macro", name="Unemployment", meta={}))
        assert persist_forecasts(session, [*valid, *invalid]) == 2
    with Session(institutional_engine) as session:
        result = get_consensus(
            session, target_id="US.UNEMPLOYMENT", period_end="2025", as_of=date(2024, 12, 31)
        )
        assert result.value == pytest.approx(5)
        assert result.n_forecasts == 1
        unresolved = session.scalar(select(Forecast).where(Forecast.target_id.is_(None)))
        assert unresolved is not None
        assert unresolved.unresolved_target_text == target
        assert unresolved.value_level == 500
        assert unresolved.value_unit == "basis points"


@pytest.mark.db
def test_spf_historical_cells_do_not_roll_back_current_and_future_forecasts(
    institutional_engine,
) -> None:
    rows = load_forecasts(
        "philly_spf",
        "YEAR,QUARTER,UNEMP1,UNEMP2,UNEMP3\n2024,4,4.1,4.2,4.3\n",
        publication_date="2024-11-15",
    )
    with Session(institutional_engine) as session, session.begin():
        _clear_test_forecasts(session)
        if session.get(Target, "US.UNEMPLOYMENT") is None:
            session.add(Target(id="US.UNEMPLOYMENT", kind="macro", name="Unemployment", meta={}))
        assert persist_forecasts(session, rows) == 2
    with Session(institutional_engine) as session:
        stored = list(session.scalars(select(Forecast)))
        assert {(row.meta["period"], row.value_level) for row in stored} == {
            ("2024Q4", 4.2),
            ("2025Q1", 4.3),
        }
        assert all(row.horizon_end >= row.made_at for row in stored)


@pytest.mark.db
def test_persistence_still_rejects_forecasts_ending_before_release(institutional_engine) -> None:
    rows = load_forecasts(
        "philly_spf",
        "publication_date,country,target,period,value,unit\n"
        "2024-11-15,US,unemployment rate,2024Q3,4.1,percent\n",
    )
    with (
        Session(institutional_engine) as session,
        pytest.raises(IntegrityError, match="ck_forecasts_horizon_after_made"),
        session.begin(),
    ):
        persist_forecasts(session, rows)


def test_forecast_key_retains_country_and_series_before_target_seed() -> None:
    rows = load_forecasts(
        "imf_weo",
        "publication_date,country,target,period,value,unit\n"
        "2024-10-01,US,CPI,2025,2.0,percent\n"
        "2024-10-01,CA,CPI,2025,2.1,percent\n"
        "2024-10-01,US,PCE,2025,2.2,percent\n",
    )
    keys = [_key(row, "imf") for row in rows]
    assert len(set(keys)) == 3
    assert keys == [_key(row, "imf") for row in rows]


@pytest.mark.db
def test_historical_spf_gnp_workbook_remains_unresolved_outside_gdp_consensus(
    institutional_engine,
) -> None:
    workbook = (FIXTURES / "philly_spf_median_growth.xlsx").read_bytes()
    earlier = load_forecasts("philly_spf", workbook, publication_date="1968-11-15")
    later = load_forecasts("philly_spf", workbook, publication_date="1969-02-14")
    with Session(institutional_engine) as session, session.begin():
        _clear_test_forecasts(session)
        if session.get(Target, "US.GDP.QOQ") is None:
            session.add(Target(id="US.GDP.QOQ", kind="macro", name="GDP growth", meta={}))
        assert persist_forecasts(session, earlier) == len(earlier)
        result = get_consensus(
            session, target_id="US.GDP.QOQ", period_end="1969Q1", as_of=date(1968, 12, 31)
        )
        assert result.value is None
        assert result.n_forecasts == 0
        assert persist_forecasts(session, later) == len(later)
    with Session(institutional_engine) as session:
        gnp = list(
            session.scalars(
                select(Forecast)
                .where(Forecast.meta["source_series"].astext == "drgdp3")
                .order_by(Forecast.made_at)
            )
        )
        assert [row.value_level for row in gnp] == [1.7096, 2.3522]
        assert [row.meta["period"] for row in gnp] == ["1969Q1", "1969Q2"]
        assert [row.made_at.astimezone(UTC).date() for row in gnp] == [
            date(1968, 11, 15),
            date(1969, 2, 14),
        ]
        assert all(
            row.target_id is None and row.unresolved_target_text == "GNP growth" for row in gnp
        )
        for cutoff in (date(1968, 12, 31), date(1969, 2, 15)):
            result = get_consensus(
                session, target_id="US.GDP.QOQ", period_end="1969Q1", as_of=cutoff
            )
            assert result.value is None
            assert result.n_forecasts == 0


@pytest.mark.db
def test_spf_gnp_horizons_crossing_1992_do_not_contaminate_modern_gdp_consensus(
    institutional_engine,
) -> None:
    rows = load_forecasts(
        "philly_spf",
        "YEAR,QUARTER,publication_date,DRGDP2,DRGDP3\n"
        "1991,4,1991-11-15,1,2\n"
        "1992,1,1992-02-14,3,4\n",
    )
    with Session(institutional_engine) as session, session.begin():
        _clear_test_forecasts(session)
        if session.get(Target, "US.GDP.QOQ") is None:
            session.add(Target(id="US.GDP.QOQ", kind="macro", name="GDP growth", meta={}))
        assert persist_forecasts(session, rows) == 4
    with Session(institutional_engine) as session:
        before = get_consensus(
            session, target_id="US.GDP.QOQ", period_end="1992Q1", as_of=date(1991, 12, 31)
        )
        assert before.value is None
        assert before.n_forecasts == 0
        after = get_consensus(
            session, target_id="US.GDP.QOQ", period_end="1992Q1", as_of=date(1992, 2, 15)
        )
        assert after.value == pytest.approx(3)
        assert after.n_forecasts == 1
        assert [row.value_level for row in after.forecasts] == [3]
        unresolved = list(session.scalars(select(Forecast).where(Forecast.target_id.is_(None))))
        assert {
            (row.meta["period"], row.unresolved_target_text, row.value_level) for row in unresolved
        } == {
            ("1991Q4", "GNP growth", 1),
            ("1992Q1", "GNP growth", 2),
        }


def _clear_test_forecasts(session: Session) -> None:
    # institutional_engine starts with a fresh schema, so these are test-owned rows.
    session.execute(delete(Forecast).where(Forecast.meta["institutional"].as_boolean().is_(True)))


def _ensure_cpi_target(session: Session) -> None:
    _clear_test_forecasts(session)
    if session.get(Target, "US.CPI.YOY") is None:
        session.add(Target(id="US.CPI.YOY", kind="macro", name="US CPI", meta={}))


@pytest.mark.db
def test_persistence_is_idempotent_and_keeps_vintage_period_and_unresolved_target(
    institutional_engine,
) -> None:
    with Session(institutional_engine) as session, session.begin():
        _ensure_cpi_target(session)
    vintages = load_forecasts(
        "imf_weo",
        "publication_date,country,target,period,value\n"
        "2024-10-01,US,CPI,2025,2.0\n"
        "2024-10-01,US,CPI,2026,2.1\n"
        "2025-04-01,US,CPI,2025,2.8\n"
        "2025-04-01,US,UNREGISTERED_SERIES,2025,7.0\n",
    )
    with Session(institutional_engine) as session, session.begin():
        assert persist_forecasts(session, vintages) == 4
    with Session(institutional_engine) as session, session.begin():
        assert persist_forecasts(session, vintages) == 0
        stored = list(session.scalars(select(Forecast).order_by(Forecast.made_at, Forecast.id)))
        assert len(stored) == 4
        known = [row for row in stored if row.target_id == "US.CPI.YOY"]
        assert sorted(row.made_at.astimezone(UTC).date() for row in known) == [
            date(2024, 10, 1),
            date(2024, 10, 1),
            date(2025, 4, 1),
        ]
        assert sorted(row.made_at for row in known) == [
            datetime(2024, 10, 1, 23, 59, 59, 999999, tzinfo=UTC),
            datetime(2024, 10, 1, 23, 59, 59, 999999, tzinfo=UTC),
            datetime(2025, 4, 1, 23, 59, 59, 999999, tzinfo=UTC),
        ]
        assert {row.horizon_end for row in known} == {
            datetime(2025, 12, 31, 23, 59, 59, tzinfo=UTC),
            datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC),
        }
        assert {row.meta["period"] for row in known} == {"2025", "2026"}
        unresolved = next(row for row in stored if row.target_id is None)
        assert unresolved.unresolved_target_text == "UNREGISTERED_SERIES"
        assert session.scalar(select(func.count(Forecast.id))) == 4
        before_release = get_consensus(
            session,
            target_id="US.CPI.YOY",
            period_end="2025",
            as_of=datetime(2024, 10, 1, 23, 59, 59, 999998, tzinfo=UTC),
        )
        assert before_release.value is None
        assert before_release.n_forecasts == 0
        at_release = get_consensus(
            session,
            target_id="US.CPI.YOY",
            period_end="2025",
            as_of=datetime(2024, 10, 1, 23, 59, 59, 999999, tzinfo=UTC),
        )
        assert at_release.value == pytest.approx(2.0)
        assert at_release.n_forecasts == 1


@pytest.mark.db
def test_unseeded_targets_keep_country_identity_and_keys_survive_later_seeding(
    institutional_engine,
) -> None:
    rows = load_forecasts(
        "imf_weo",
        "publication_date,country,target,period,value,unit\n"
        "2024-10-01,US,CPI,2025,2.0,percent\n"
        "2024-10-01,CA,CPI,2025,2.1,percent\n",
    )
    with Session(institutional_engine) as session, session.begin():
        # Clear prior tests' dependent rows before deleting their shared targets.
        _clear_test_forecasts(session)
        for target_id in ("US.CPI.YOY", "CA.CPI.YOY"):
            target = session.get(Target, target_id)
            if target is not None:
                session.delete(target)
        assert persist_forecasts(session, rows) == 2
    with Session(institutional_engine) as session, session.begin():
        unresolved = list(session.scalars(select(Forecast).where(Forecast.target_id.is_(None))))
        assert {(row.meta["country"], row.unresolved_target_text) for row in unresolved} >= {
            ("US", "CPI"),
            ("CA", "CPI"),
        }
        original_ids_by_key = {row.forecast_key: row.id for row in unresolved}
        assert set(original_ids_by_key) == {_key(row, "imf") for row in rows}
        session.add_all(
            [
                Target(id="US.CPI.YOY", kind="macro", name="US CPI", meta={}),
                Target(id="CA.CPI.YOY", kind="macro", name="CA CPI", meta={}),
            ]
        )
    with Session(institutional_engine) as session, session.begin():
        assert persist_forecasts(session, rows) == 0
        rows_stored = list(
            session.scalars(select(Forecast).where(Forecast.meta["provider"].astext == "imf_weo"))
        )
        assert len(rows_stored) == 2
        assert {row.forecast_key: row.id for row in rows_stored} == original_ids_by_key


@pytest.mark.db
def test_consensus_selects_exact_period_identity_and_accepts_midnight_datetime(
    institutional_engine,
) -> None:
    with Session(institutional_engine) as session, session.begin():
        _ensure_cpi_target(session)
    rows = load_forecasts(
        "imf_weo",
        "publication_date,country,target,period,value\n"
        "2024-10-01,US,CPI,2025,2.0\n"
        "2024-10-01,US,CPI,2025Q4,4.0\n"
        "2024-10-01,US,CPI,2025-12,9.0\n",
    )
    with Session(institutional_engine) as session, session.begin():
        assert persist_forecasts(session, rows) == 3
        annual = get_consensus(
            session,
            target_id="US.CPI.YOY",
            period_end=datetime(2025, 12, 31, tzinfo=UTC),
            as_of=date(2024, 12, 31),
        )
        quarter = get_consensus(
            session, target_id="US.CPI.YOY", period_end="2025Q4", as_of=date(2024, 12, 31)
        )
        month = get_consensus(
            session, target_id="US.CPI.YOY", period_end="2025M12", as_of=date(2024, 12, 31)
        )
        assert annual.value == pytest.approx(2.0)
        assert annual.n_forecasts == 1
        assert quarter.value == pytest.approx(4.0)
        assert month.value == pytest.approx(9.0)


@pytest.mark.db
def test_consensus_uses_latest_forecasts_known_at_as_of_and_excludes_future_vintages(
    institutional_engine,
) -> None:
    with Session(institutional_engine) as session, session.begin():
        _ensure_cpi_target(session)
    imf = load_forecasts(
        "imf_weo",
        "publication_date,country,target,period,value\n"
        "2024-10-01,US,CPI,2025,2.0\n"
        "2025-04-01,US,CPI,2025,3.0\n",
    )
    spf = load_forecasts(
        "philly_spf",
        "publication_date,country,target,period,value\n"
        "2024-11-01,US,CPI,2025,2.5\n"
        "2025-05-01,US,CPI,2025,3.5\n",
    )
    with Session(institutional_engine) as session, session.begin():
        assert persist_forecasts(session, [*imf, *spf]) == 4
        before_revision = get_consensus(
            session,
            target_id="US.CPI.YOY",
            period_end=date(2025, 12, 31),
            as_of=date(2024, 12, 31),
        )
        after_revision = get_consensus(
            session,
            target_id="US.CPI.YOY",
            period_end=date(2025, 12, 31),
            as_of=datetime(2025, 6, 1, tzinfo=UTC),
        )
        assert before_revision.value == pytest.approx(2.25)
        assert before_revision.n_forecasts == 2
        assert {row.value_level for row in before_revision.forecasts} == {2.0, 2.5}
        assert after_revision.value == pytest.approx(3.25)
        assert after_revision.n_forecasts == 2
        assert {row.value_level for row in after_revision.forecasts} == {3.0, 3.5}


@pytest.mark.db
def test_consensus_rejects_naive_as_of(institutional_engine) -> None:
    with (
        Session(institutional_engine) as session,
        pytest.raises(ValueError, match="timezone-aware"),
    ):
        get_consensus(
            session,
            target_id="US.CPI.YOY",
            period_end=date(2025, 12, 31),
            as_of=datetime(2025, 1, 1),
        )


@pytest.mark.db
def test_snb_conditional_forecast_condition_is_persisted(institutional_engine) -> None:
    with Session(institutional_engine) as session, session.begin():
        _clear_test_forecasts(session)
        if session.get(Target, "CH.CPI.YOY") is None:
            session.add(Target(id="CH.CPI.YOY", kind="macro", name="Swiss CPI", meta={}))
    rows = load_forecasts(
        "snb_conditional_inflation",
        "publication_date,country,target,period,value\n2024-12-12,CH,CPI,2025Q1,0.3\n",
    )
    with Session(institutional_engine) as session, session.begin():
        assert persist_forecasts(session, rows) == 1
        stored = session.scalar(
            select(Forecast).where(Forecast.meta["provider"].astext == "snb_conditional_inflation")
        )
        assert stored is not None
        assert stored.condition_text == rows[0].condition_text
        assert stored.condition_text is not None


@pytest.mark.db
def test_incompatible_measurements_are_persisted_unresolved_and_excluded_from_consensus(
    institutional_engine,
) -> None:
    valid = load_forecasts(
        "imf_weo",
        "publication_date,country,target,period,value,unit\n"
        "2024-10-22,US,CPI,2025Q1,2,percent year over year\n",
    )
    invalid = load_forecasts(
        "philly_spf",
        "publication_date,country,target,period,value,unit\n"
        "2024-11-15,US,CPI,2025Q1,310,index 1982-84=100\n"
        "2024-11-15,US,US.CPI.YOY,2025Q1,7,percent quarter over quarter annualized\n"
        "2024-11-15,US,US.PCE.YOY,2025Q1,6,percent quarter over quarter annualized\n"
        "2024-11-15,US,GDP growth,2025Q1,5,percent year over year\n"
        "2024-11-15,US,US.GDP.QOQ,2025Q1,4,percent year over year\n",
    )
    with Session(institutional_engine) as session, session.begin():
        _ensure_cpi_target(session)
        for target_id in ("US.PCE.YOY", "US.GDP.QOQ"):
            if session.get(Target, target_id) is None:
                session.add(Target(id=target_id, kind="macro", name=target_id, meta={}))
        assert persist_forecasts(session, [*valid, *invalid]) == 6
    with Session(institutional_engine) as session, session.begin():
        consensus = get_consensus(
            session, target_id="US.CPI.YOY", period_end="2025Q1", as_of=date(2024, 12, 31)
        )
        assert consensus.value == pytest.approx(2)
        assert consensus.n_forecasts == 1
        assert [row.value_level for row in consensus.forecasts] == [2]
        unresolved = list(session.scalars(select(Forecast).where(Forecast.target_id.is_(None))))
        assert {(row.unresolved_target_text, row.value_level) for row in unresolved} == {
            ("CPI", 310),
            ("US.CPI.YOY", 7),
            ("US.PCE.YOY", 6),
            ("GDP growth", 5),
            ("US.GDP.QOQ", 4),
        }
        for target_id in ("US.GDP.QOQ", "US.PCE.YOY"):
            result = get_consensus(
                session, target_id=target_id, period_end="2025Q1", as_of=date(2024, 12, 31)
            )
            assert result.n_forecasts == 0
            assert result.value is None


@pytest.mark.db
def test_official_source_horizons_and_current_year_survive_persistence(
    institutional_engine,
) -> None:
    rows = [
        *load_forecasts(
            "philly_spf",
            "YEAR,QUARTER,DRGDP2,DRGDP3\n2024.0000,4.0000,2,2.1\n",
            publication_date="2024-11-15",
        ),
        *load_forecasts(
            "imf_weo",
            "WEO Subject Code\tCountry\tSubject Descriptor\tUnits\t2024\t2025\n"
            "PCPIPCH\tUnited States\tInflation, average consumer prices\tPercent change\t2.8\t2.1\n",
            publication_date="2024-10-22",
        ),
        *load_forecasts(
            "oecd_eo",
            "REF_AREA,MEASURE,TIME_PERIOD,OBS_VALUE\nUSA,CPI_YTYPCT,2025,2.3\n",
            publication_date="2024-12-04",
        ),
    ]
    with Session(institutional_engine) as session, session.begin():
        _ensure_cpi_target(session)
        if session.get(Target, "US.GDP.QOQ") is None:
            session.add(Target(id="US.GDP.QOQ", kind="macro", name="Real GDP growth", meta={}))
        assert persist_forecasts(session, rows) == 5
    with Session(institutional_engine) as session, session.begin():
        assert persist_forecasts(session, rows) == 0
        for target, period, value, n_forecasts in [
            ("US.GDP.QOQ", "2024Q4", 2, 1),
            ("US.GDP.QOQ", "2025Q1", 2.1, 1),
            ("US.CPI.YOY", "2024", 2.8, 1),
            ("US.CPI.YOY", "2025", 2.2, 2),
        ]:
            result = get_consensus(
                session, target_id=target, period_end=period, as_of=date(2024, 12, 31)
            )
            assert result.value == pytest.approx(value)
            assert result.n_forecasts == n_forecasts
        assert {
            (r.meta["provider"], r.meta["period"]) for r in session.scalars(select(Forecast))
        } == {
            ("philly_spf", "2024Q4"),
            ("philly_spf", "2025Q1"),
            ("imf_weo", "2024"),
            ("imf_weo", "2025"),
            ("oecd_eo", "2025"),
        }
