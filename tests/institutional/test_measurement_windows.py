from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from mi.db.models import Forecast, Target
from mi.institutional.consensus import get_consensus
from mi.institutional.loaders import load_forecasts
from mi.institutional.persistence import persist_forecasts
from mi.institutional.targets import map_target

FIXTURES = Path(__file__).parents[1] / "fixtures" / "institutional"


def _clear_test_forecasts(session: Session) -> None:
    session.execute(delete(Forecast).where(Forecast.meta["institutional"].as_boolean().is_(True)))


def test_fomc_unemployment_preserves_fourth_quarter_average() -> None:
    rows = load_forecasts(
        "fomc_sep",
        (FIXTURES / "fomc_sep_original.html").read_bytes(),
        publication_date="2024-09-18",
    )
    unemployment = [row for row in rows if row.source_series == "Unemployment rate"]
    assert [(row.target_id, row.period, row.value) for row in unemployment] == [
        ("US.UNEMPLOYMENT", "2024Q4", 4.4),
        ("US.UNEMPLOYMENT", "2025Q4", 4.4),
        ("US.UNEMPLOYMENT", "2026Q4", 4.3),
        ("US.UNEMPLOYMENT", "2027Q4", 4.2),
    ]


def test_spf_annual_inflation_preserves_q4_over_q4_measurement_unresolved() -> None:
    rows = load_forecasts(
        "philly_spf",
        "YEAR,QUARTER,CPIA,PCEB,UNEMPA\n2024,4,4,3,3\n",
        publication_date="2024-11-15",
    )
    assert [(row.target_id, row.period, row.unit) for row in rows] == [
        (None, "2024Q4", "percent fourth quarter over fourth quarter"),
        (None, "2025Q4", "percent fourth quarter over fourth quarter"),
        ("US.UNEMPLOYMENT", "2024", "percent"),
    ]
    assert [row.unresolved_target_text for row in rows] == [
        "CPI inflation Q4/Q4",
        "PCE inflation Q4/Q4",
        None,
    ]


def test_spf_supplied_units_cannot_erase_known_annual_inflation_window() -> None:
    row = load_forecasts(
        "philly_spf",
        "YEAR,QUARTER,CPIA,unit\n2024,4,4,percent year over year\n",
        publication_date="2024-11-15",
    )[0]
    assert row.target_id is None
    assert row.unresolved_target_text == "CPI inflation Q4/Q4"
    assert row.period == "2024Q4"
    assert row.unit == "percent year over year"


@pytest.mark.parametrize("target", ["CPI inflation", "US.CPI.YOY", "PCE", "US.PCE.YOY"])
@pytest.mark.parametrize(
    "unit", ["percent fourth quarter over fourth quarter", "percent Q4/Q4", "percent Q4-over-Q4"]
)
def test_q4_over_q4_has_no_generic_yoy_registry_target(target: str, unit: str) -> None:
    assert map_target(target=target, country="US", period="2025Q4", unit=unit) is None


@pytest.mark.db
def test_fomc_q4_unemployment_does_not_enter_spf_annual_average_consensus(
    institutional_engine,
) -> None:
    fomc = load_forecasts(
        "fomc_sep",
        (FIXTURES / "fomc_sep_original.html").read_bytes(),
        publication_date="2024-09-18",
    )
    spf = load_forecasts(
        "philly_spf", "YEAR,QUARTER,UNEMPA\n2024,4,3\n", publication_date="2024-11-15"
    )
    with Session(institutional_engine) as session, session.begin():
        _clear_test_forecasts(session)
        if session.get(Target, "US.UNEMPLOYMENT") is None:
            session.add(Target(id="US.UNEMPLOYMENT", kind="macro", name="Unemployment", meta={}))
        assert persist_forecasts(session, [*fomc, *spf]) == len(fomc) + 1
    with Session(institutional_engine) as session:
        for period, value in [("2024", 3), ("2024Q4", 4.4)]:
            result = get_consensus(
                session, target_id="US.UNEMPLOYMENT", period_end=period, as_of=date(2024, 12, 1)
            )
            assert result.value == pytest.approx(value)
            assert result.n_forecasts == 1


@pytest.mark.db
def test_spf_q4_over_q4_does_not_enter_imf_annual_average_inflation_consensus(
    institutional_engine,
) -> None:
    imf = load_forecasts(
        "imf_weo",
        "ISO\tWEO Subject Code\tSubject Descriptor\tUnits\t2024\n"
        "USA\tPCPIPCH\tInflation, average consumer prices\tPercent change\t2\n",
        publication_date="2024-10-22",
    )
    spf = load_forecasts(
        "philly_spf", "YEAR,QUARTER,CPIA\n2024,4,4\n", publication_date="2024-11-15"
    )
    with Session(institutional_engine) as session, session.begin():
        _clear_test_forecasts(session)
        if session.get(Target, "US.CPI.YOY") is None:
            session.add(Target(id="US.CPI.YOY", kind="macro", name="CPI", meta={}))
        assert persist_forecasts(session, [*imf, *spf]) == 2
    with Session(institutional_engine) as session:
        result = get_consensus(
            session, target_id="US.CPI.YOY", period_end="2024", as_of=date(2024, 12, 1)
        )
        assert result.value == pytest.approx(2)
        assert result.n_forecasts == 1
        unresolved = session.scalar(select(Forecast).where(Forecast.target_id.is_(None)))
        assert unresolved is not None
        assert unresolved.value_level == 4
        assert unresolved.value_unit == "percent fourth quarter over fourth quarter"
        assert unresolved.meta["period"] == "2024Q4"
