from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from mi.institutional.loaders import PROVIDERS, load_forecasts, period_end
from mi.institutional.targets import map_target
from mi.registry import loader

FIXTURES = Path(__file__).parents[1] / "fixtures" / "institutional"


@pytest.mark.parametrize(
    ("provider", "fixture", "target", "period", "expected_made_at", "expected_horizon"),
    [
        (
            "imf_weo",
            "imf_weo.csv",
            None,
            "2025",
            "2024-10-22T23:59:59.999999+00:00",
            "2025-12-31T23:59:59+00:00",
        ),
        (
            "oecd_eo",
            "oecd_eo.csv",
            "US.CPI.YOY",
            "2025",
            "2024-12-04T23:59:59.999999+00:00",
            "2025-12-31T23:59:59+00:00",
        ),
        (
            "fomc_sep",
            "fomc_sep.json",
            "US.PCE.YOY",
            "2025",
            "2024-09-18T18:00:00+00:00",
            "2025-12-31T23:59:59+00:00",
        ),
        (
            "ecb_staff",
            "ecb_staff.json",
            None,
            "2025",
            "2024-12-12T12:45:00+00:00",
            "2025-12-31T23:59:59+00:00",
        ),
        (
            "snb_conditional_inflation",
            "snb_conditional_inflation.csv",
            "CH.CPI.YOY",
            "2025Q1",
            "2024-12-12T23:59:59.999999+00:00",
            "2025-03-31T23:59:59+00:00",
        ),
        (
            "philly_spf",
            "philly_spf.csv",
            "US.GDP.QOQ",
            "2025Q1",
            "2024-11-15T23:59:59.999999+00:00",
            "2025-03-31T23:59:59+00:00",
        ),
        (
            "ecb_spf",
            "ecb_spf.csv",
            "EA.CPI.YOY",
            "2025-12",
            "2024-10-25T23:59:59.999999+00:00",
            "2025-12-31T23:59:59+00:00",
        ),
    ],
)
def test_offline_provider_fixtures_preserve_vintage_and_forecast_period(
    provider: str,
    fixture: str,
    target: str | None,
    period: str,
    expected_made_at: str,
    expected_horizon: str,
) -> None:
    rows = load_forecasts(provider, (FIXTURES / fixture).read_bytes())
    assert len(rows) == 1
    row = rows[0]
    assert row.provider == provider
    assert row.institution_slug == PROVIDERS[provider].institution_slug
    assert row.target_id == target
    assert (row.unresolved_target_text is None) is (target is not None)
    assert row.period == period
    assert row.publication_date == datetime.fromisoformat(expected_made_at)
    assert row.horizon_end == datetime.fromisoformat(expected_horizon)
    assert row.value > 0
    if provider == "snb_conditional_inflation":
        assert row.condition_text is not None


def test_unknown_targets_remain_unresolved_and_unknown_canonical_ids_are_rejected() -> None:
    row = load_forecasts(
        "imf_weo",
        "publication_date,country,target,period,value\n2024-10-22,Atlantis,MY_SERIES,2025,4.2\n",
    )[0]
    assert row.target_id is None
    assert row.unresolved_target_text == "MY_SERIES"
    assert map_target(target="XX.CPI.YOY") is None
    assert map_target(target="GDP growth", country="US", period="2025") is None
    assert (
        map_target(target="Real GDP", country="US", period="2025Q1", unit="percent annualized")
        == "US.GDP.QOQ"
    )
    assert (
        map_target(
            target="Real GDP", country="US", period="2025Q1", unit="billions of chained dollars"
        )
        is None
    )
    assert map_target(target="US.GDP.QOQ", unit="billions of chained dollars") is None


def test_period_end_handles_month_quarter_and_year() -> None:
    assert period_end("2024-02") == datetime(2024, 2, 29, 23, 59, 59, tzinfo=UTC)
    assert period_end("2024Q2") == datetime(2024, 6, 30, 23, 59, 59, tzinfo=UTC)
    assert period_end("2024") == datetime(2024, 12, 31, 23, 59, 59, tzinfo=UTC)
    assert period_end("2024M10") == datetime(2024, 10, 31, 23, 59, 59, tzinfo=UTC)
    assert period_end("2024-M10") == datetime(2024, 10, 31, 23, 59, 59, tzinfo=UTC)


def test_original_imf_weo_tabular_format_is_reshaped() -> None:
    rows = load_forecasts(
        "imf_weo",
        (FIXTURES / "imf_weo_original.tsv").read_bytes(),
        publication_date="2024-10-22",
    )
    assert len(rows) == 3
    assert [(row.period, row.value, row.source_series) for row in rows] == [
        ("2024", 2.8, "NGDP_RPCH"),
        ("2025", 2.1, "NGDP_RPCH"),
        ("2026", 2.2, "NGDP_RPCH"),
    ]
    assert all(
        row.publication_date == datetime(2024, 10, 22, 23, 59, 59, 999999, tzinfo=UTC)
        for row in rows
    )


def test_original_philly_spf_excel_format_is_reshaped() -> None:
    rows = load_forecasts(
        "philly_spf",
        (FIXTURES / "philly_spf_original.xlsx").read_bytes(),
        publication_date="2024-11-15",
    )
    assert len(rows) == 1
    assert rows[0].target_id == "US.GDP.QOQ"
    assert rows[0].period == "2025Q1"
    assert rows[0].value == pytest.approx(2.0)


def test_date_only_release_is_conservatively_available_at_day_end() -> None:
    row = load_forecasts(
        "imf_weo",
        "publication_date,country,target,period,value\n2024-10-22,US,CPI,2025,2.0\n",
    )[0]
    assert row.publication_date == datetime(2024, 10, 22, 23, 59, 59, 999999, tzinfo=UTC)


def test_gdp_level_units_do_not_map_to_growth_target() -> None:
    row = load_forecasts(
        "imf_weo",
        "publication_date,country,target,period,value,unit\n"
        "2024-10-22,US,Real GDP,2025Q1,24000,billions of chained dollars\n",
    )[0]
    assert row.target_id is None
    assert row.unresolved_target_text == "Real GDP"


def test_registry_target_ids_fall_back_to_packaged_registry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class PackagedRegistry:
        def read_text(self, *, encoding: str) -> str:
            assert encoding == "utf-8"
            return "- id: US.CPI.YOY\n"

    loader.tracked_target_ids.cache_clear()
    monkeypatch.setattr(loader, "DEFAULT_REGISTRY_DIR", tmp_path)

    class Package:
        def joinpath(self, *_: str) -> PackagedRegistry:
            return PackagedRegistry()

    monkeypatch.setattr(loader, "files", lambda _: Package())
    try:
        assert map_target(target="US.CPI.YOY") == "US.CPI.YOY"
    finally:
        loader.tracked_target_ids.cache_clear()


def test_provider_parsers_reject_malformed_and_non_finite_rows() -> None:
    with pytest.raises(ValueError, match="missing publication_date"):
        load_forecasts("imf_weo", "country,target,period,value\nUS,CPI,2025,2\n")
    with pytest.raises(ValueError, match="finite"):
        load_forecasts(
            "imf_weo", "publication_date,country,target,period,value\n2024-01-01,US,CPI,2025,nan\n"
        )


@pytest.mark.parametrize(
    ("target", "unit", "period"),
    [
        (target, unit, "2025Q1")
        for target in ("CPI", "CPI inflation", "US.CPI.YOY", "PCE", "US.PCE.YOY")
        for unit in (
            "index 1982-84=100",
            "percent quarter over quarter annualized",
            "percent q/q",
            "percent month-on-month",
            "basis points",
        )
    ]
    + [
        (target, unit, "2025")
        for target in ("unemployment", "unemployment rate", "LUR", "US.UNEMPLOYMENT")
        for unit in (
            "basis points",
            "percent basis points",
            "index",
            "persons",
            "ratio",
            "percent year over year",
            "percent change",
            "percentage points",
        )
    ]
    + [
        (target, unit, period)
        for target in ("Real GDP", "GDP growth", "US.GDP.QOQ")
        for unit, period in (
            ("percent year over year", "2025Q1"),
            ("percent y/y", "2025Q1"),
            ("percent annual change", "2025Q1"),
            ("percent quarter over quarter", "2025Q1"),
            ("percent quarter over quarter annualized", "2025"),
            ("billions of chained dollars", "2025Q1"),
        )
    ],
)
def test_incompatible_measurements_remain_unresolved(target: str, unit: str, period: str) -> None:
    row = load_forecasts(
        "imf_weo",
        "publication_date,country,target,period,value,unit\n"
        f"2024-10-22,US,{target},{period},310,{unit}\n",
    )[0]
    assert row.target_id is None
    assert row.unresolved_target_text == target
    assert row.value == 310
    assert row.unit == unit


@pytest.mark.parametrize(
    ("target", "unit", "period", "expected"),
    [
        ("CPI", "percent year-on-year", "2025Q1", "US.CPI.YOY"),
        ("US.CPI.YOY", "percent y/y", "2025-01", "US.CPI.YOY"),
        ("PCE inflation", "percent year over year", "2025", "US.PCE.YOY"),
        ("US.PCE.YOY", "%", "2025", "US.PCE.YOY"),
        ("Real GDP", "percent quarter over quarter annualized", "2025Q1", "US.GDP.QOQ"),
        ("US.GDP.QOQ", "percent annualized", "2025-Q1", "US.GDP.QOQ"),
        ("unemployment rate", "percent", "2025", "US.UNEMPLOYMENT"),
        ("US.UNEMPLOYMENT", "%", "2025Q1", "US.UNEMPLOYMENT"),
        ("LUR", "percent of labor force", "2025", "US.UNEMPLOYMENT"),
        ("LUR", "Percent of total labor force", "2025", "US.UNEMPLOYMENT"),
        ("US.UNEMPLOYMENT", "Percentage of the labour force", "2025", "US.UNEMPLOYMENT"),
    ],
)
def test_compatible_measurements_still_resolve(
    target: str, unit: str, period: str, expected: str
) -> None:
    assert map_target(target=target, country="US", period=period, unit=unit) == expected


@pytest.mark.parametrize("release", ["2024-04-16", "2024-10-22"])
def test_imf_current_year_projection_has_independent_horizon(release: str) -> None:
    rows = load_forecasts(
        "imf_weo",
        "WEO Subject Code\tCountry\tSubject Descriptor\tUnits\t2023\t2024\t2025\n"
        "PCPIPCH\tUnited States\tCPI\tPercent change\t4.1\t2.8\t2.1\n",
        publication_date=release,
    )
    assert [(row.period, row.value) for row in rows] == [("2024", 2.8), ("2025", 2.1)]
    assert rows[0].horizon_end == datetime(2024, 12, 31, 23, 59, 59, tzinfo=UTC)
    assert rows[0].publication_date < rows[0].horizon_end


def test_real_spf_growth_workbook_selects_release_survey_across_all_sheets() -> None:
    rows = load_forecasts(
        "philly_spf",
        (FIXTURES / "philly_spf_median_growth.xlsx").read_bytes(),
        publication_date="1968-11-15",
    )
    gnp = [row for row in rows if row.source_series.lower().startswith("drgdp")]
    assert [(row.period, row.value) for row in gnp] == [
        ("1968Q4", 2.6103),
        ("1969Q1", 1.7096),
        ("1969Q2", 2.2358),
        ("1969Q3", 4.3318),
        ("1969Q4", 4.0370),
    ]
    assert all(row.target_id is None and row.unresolved_target_text == "GNP growth" for row in gnp)
    assert gnp[1].horizon_end == datetime(1969, 3, 31, 23, 59, 59, tzinfo=UTC)
    assert any(row.source_series == "dngdp2" and row.target_id is None for row in rows)
    assert len(rows) == 30
    assert any(row.source_series == "dhousing6" for row in rows)
    assert all(
        row.publication_date == datetime(1968, 11, 15, 23, 59, 59, 999999, tzinfo=UTC)
        for row in rows
    )


def test_spf_row_specific_dates_preserve_independent_survey_vintages() -> None:
    rows = load_forecasts(
        "philly_spf",
        "YEAR,QUARTER,publication_date,DRGDP2,DRGDP3\n"
        "1968,4,1968-11-15,2.6103,1.7096\n"
        "1969,1,1969-02-14,3.0911,2.3522\n",
        publication_date="1968-11-15",
    )
    assert [row.publication_date.date().isoformat() for row in rows] == [
        "1968-11-15",
        "1968-11-15",
        "1969-02-14",
        "1969-02-14",
    ]


def test_spf_release_without_matching_survey_raises() -> None:
    with pytest.raises(ValueError, match="no survey matches publication_date"):
        load_forecasts(
            "philly_spf",
            "YEAR,QUARTER,DRGDP2\n1969,1,3\n",
            publication_date="1968-11-15",
        )


def test_spf_row_release_cannot_predate_survey_quarter() -> None:
    with pytest.raises(ValueError, match="publication_date precedes survey quarter"):
        load_forecasts(
            "philly_spf",
            "YEAR,QUARTER,publication_date,DRGDP2\n1969,1,1968-11-15,3\n",
        )


@pytest.mark.parametrize("year", ["1968", "1968.0", "1968.0000"])
def test_spf_numeric_survey_year_and_horizon_offsets(year: str) -> None:
    rows = load_forecasts(
        "philly_spf",
        f"YEAR,QUARTER,DRGDP2,DRGDP3,DRGDP6\n{year},4.0000,2,3,6\n",
        publication_date="1968-11-15",
    )
    assert [(row.target_id, row.period, row.value) for row in rows] == [
        (None, "1968Q4", 2),
        (None, "1969Q1", 3),
        (None, "1969Q4", 6),
    ]
    assert all(row.unresolved_target_text == "GNP growth" for row in rows)


@pytest.mark.parametrize(
    ("year", "release", "measure", "growth_target"),
    [
        (1991, "1991-11-15", "GNP", None),
        (1991, "1992-01-15", "GNP", None),
        (1992, "1992-11-15", "GDP", "US.GDP.QOQ"),
        (2024, "2024-11-15", "GDP", "US.GDP.QOQ"),
    ],
)
def test_spf_output_measure_uses_survey_year_not_release_or_horizon(
    year: int, release: str, measure: str, growth_target: str | None
) -> None:
    rows = load_forecasts(
        "philly_spf",
        f"YEAR,QUARTER,publication_date,DRGDP3,RGDP3\n{year},4,{release},2,6000\n",
    )
    growth, level = rows
    assert growth.period == level.period == f"{year + 1}Q1"
    assert growth.source_series == "DRGDP3"
    assert growth.target_id == growth_target
    assert growth.unresolved_target_text == (f"{measure} growth" if growth_target is None else None)
    assert growth.unit == "percent quarter over quarter annualized"
    assert level.source_series == "RGDP3"
    assert level.target_id is None
    assert level.unresolved_target_text == f"Real {measure}"


@pytest.mark.parametrize(
    ("source", "release", "expected"),
    [
        (
            "YEAR,QUARTER,UNEMP1,UNEMP2,UNEMP3\n2024,4,4.1,4.2,4.3\n",
            "2024-11-15",
            [("2024Q4", 4.2), ("2025Q1", 4.3)],
        ),
        (
            "YEAR,QUARTER,publication_date,UNEMP1,UNEMP2,UNEMP3,UNEMPA,UNEMPB\n"
            "2024,4,2025-01-15,4.1,4.2,4.3,4.4,4.5\n",
            None,
            [("2025Q1", 4.3), ("2025", 4.5)],
        ),
    ],
)
def test_spf_past_observations_are_excluded_from_forecast_rows(
    source: str, release: str | None, expected: list[tuple[str, float]]
) -> None:
    rows = load_forecasts("philly_spf", source, publication_date=release)
    assert [(row.period, row.value) for row in rows] == expected
    assert all(row.horizon_end >= row.publication_date for row in rows)


def test_spf_levels_inflation_transforms_and_annual_horizons_are_not_conflated() -> None:
    rows = load_forecasts(
        "philly_spf",
        "YEAR,QUARTER,RGDP2,CPI2,PCE3,UNEMP3,CPIA,UNEMPB\n2024,4,24000,3,2,4,2.5,4.1\n",
        publication_date="2024-11-15",
    )
    assert [(row.target_id, row.period) for row in rows] == [
        (None, "2024Q4"),
        (None, "2024Q4"),
        (None, "2025Q1"),
        ("US.UNEMPLOYMENT", "2025Q1"),
        (None, "2024Q4"),
        ("US.UNEMPLOYMENT", "2025"),
    ]
    assert [row.source_series for row in rows] == [
        "RGDP2",
        "CPI2",
        "PCE3",
        "UNEMP3",
        "CPIA",
        "UNEMPB",
    ]


@pytest.mark.parametrize("record", ["2024.5,4,2", "2024,4.1,2", "2024,5,2"])
def test_spf_rejects_invalid_survey_dates(record: str) -> None:
    with pytest.raises(ValueError, match="SPF"):
        load_forecasts(
            "philly_spf", f"YEAR,QUARTER,DRGDP2\n{record}\n", publication_date="2024-11-15"
        )


def test_spf_rejects_unknown_horizon_instead_of_assigning_survey_quarter() -> None:
    with pytest.raises(ValueError, match="unsupported horizon column"):
        load_forecasts(
            "philly_spf", "YEAR,QUARTER,DRGDP9\n2024,4,2\n", publication_date="2024-11-15"
        )


def test_oecd_sdmx_layout_and_measurements() -> None:
    rows = load_forecasts(
        "oecd_eo", (FIXTURES / "oecd_eo_original.csv").read_bytes(), publication_date="2024-12-04"
    )
    assert [(row.target_id, row.period, row.value) for row in rows] == [
        ("US.CPI.YOY", "2025", 2.4),
        ("US.GDP.QOQ", "2025-Q1", 2.1),
        (None, "2025", 310),
        ("CH.UNEMPLOYMENT", "2025", 2.5),
        (None, "2025", 7),
    ]
    assert [row.source_series for row in rows] == [
        "CPI_YTYPCT",
        "GDPV_ANNPCT",
        "CPI",
        "UNR",
        "UNKNOWN_SERIES",
    ]
    assert rows[2].unit == "index"
    assert rows[4].unresolved_target_text == "UNKNOWN_SERIES"
    assert all(
        row.publication_date == datetime(2024, 12, 4, 23, 59, 59, 999999, tzinfo=UTC)
        for row in rows
    )


def test_oecd_minimal_layout_uses_explicit_publication_date() -> None:
    row = load_forecasts(
        "oecd_eo",
        "REF_AREA,MEASURE,TIME_PERIOD,OBS_VALUE\nUSA,CPI,2025,2.4\n",
        publication_date="2024-12-04",
    )[0]
    assert (row.country, row.period, row.value, row.source_series) == ("US", "2025", 2.4, "CPI")
    assert row.target_id is None
    assert row.unit == "index"


def test_official_imf_codes_missing_values_and_numeric_format() -> None:
    rows = load_forecasts(
        "imf_weo",
        "ISO\tWEO Subject Code\tSubject Descriptor\tUnits\t2024\t2025\t2026\n"
        "USA\tPCPIPCH\tInflation, average consumer prices\tPercent change\t2.8\t2.1\t--\n"
        "USA\tNGDP_R\tGross domestic product, constant prices\tBillions of national currency\t24,000.2\t25,000.3\tn/a\n",
        publication_date="2024-10-22",
    )
    assert [(r.target_id, r.period, r.value) for r in rows] == [
        ("US.CPI.YOY", "2024", 2.8),
        ("US.CPI.YOY", "2025", 2.1),
        (None, "2024", 24000.2),
        (None, "2025", 25000.3),
    ]


@pytest.mark.parametrize(
    ("provider", "release", "expected_count", "series", "period", "value", "target"),
    [
        ("fomc_sep", "2024-09-18", 20, "PCE inflation", "2025Q4", 2.1, None),
        ("ecb_staff", "2024-12-12", 12, "HICP", "2025", 2.1, "EA.CPI.YOY"),
        ("ecb_spf", "2026-10-30", 15, "HICP inflation", "2027", 2.6, "EA.CPI.YOY"),
    ],
)
def test_original_release_tables_select_dated_current_projections(
    provider: str,
    release: str,
    expected_count: int,
    series: str,
    period: str,
    value: float,
    target: str | None,
) -> None:
    rows = load_forecasts(
        provider,
        (FIXTURES / f"{provider}_original.html").read_bytes(),
        publication_date=release,
    )
    assert len(rows) == expected_count
    row = next(row for row in rows if row.source_series == series and row.period == period)
    assert row.value == pytest.approx(value)
    assert row.target_id == target
    assert all(
        row.publication_date
        == datetime.fromisoformat(release).replace(
            hour=23, minute=59, second=59, microsecond=999999, tzinfo=UTC
        )
        for row in rows
    )
    if provider == "fomc_sep":
        assert all(
            row.period == f"{row.period[:4]}Q4"
            for row in rows
            if row.source_series != "Federal funds rate"
        )
        assert all(
            row.target_id is None and row.unit == "percent fourth quarter over fourth quarter"
            for row in rows
            if "inflation" in row.source_series.casefold()
        )
    else:
        assert all(row.period.isdigit() and len(row.period) == 4 for row in rows)
    assert all(int(row.period[:4]) >= int(release[:4]) for row in rows)
    assert all("projection" not in row.source_series.casefold() for row in rows)
    assert all(row.target_id is None for row in rows if "GDP" in row.source_series)
    assert any(row.target_id is None for row in rows)  # Preserve unregistered metrics too.


def test_snb_official_policy_release_pdf_annual_projections() -> None:
    rows = load_forecasts(
        "snb_conditional_inflation",
        (FIXTURES / "snb_original.pdf").read_bytes(),
        publication_date="2024-12-12",
    )
    assert [(row.target_id, row.period, row.value) for row in rows] == [
        ("CH.CPI.YOY", "2024", 1.1),
        ("CH.CPI.YOY", "2025", 0.3),
        ("CH.CPI.YOY", "2026", 0.8),
    ]
    assert all(row.condition_text is not None for row in rows)
    assert all(
        row.publication_date == datetime(2024, 12, 12, 23, 59, 59, 999999, tzinfo=UTC)
        for row in rows
    )


@pytest.mark.parametrize("provider", ["fomc_sep", "ecb_staff", "ecb_spf"])
def test_unsupported_release_tables_raise_instead_of_returning_empty_forecasts(
    provider: str,
) -> None:
    with pytest.raises(ValueError, match="unsupported official forecast table"):
        load_forecasts(
            provider, "<html><p>Layout changed</p></html>", publication_date="2024-12-12"
        )


@pytest.mark.parametrize(
    "provider,fixture",
    [
        ("fomc_sep", "fomc_sep_original.html"),
        ("ecb_staff", "ecb_staff_original.html"),
        ("ecb_spf", "ecb_spf_original.html"),
        ("snb_conditional_inflation", "snb_original.pdf"),
        ("philly_spf", "philly_spf_median_growth.xlsx"),
        ("imf_weo", "imf_weo_original.tsv"),
        ("oecd_eo", "oecd_eo_original.csv"),
    ],
)
def test_official_sources_require_explicit_publication_date(provider: str, fixture: str) -> None:
    with pytest.raises(ValueError, match="missing publication_date"):
        load_forecasts(provider, (FIXTURES / fixture).read_bytes())


@pytest.mark.parametrize(
    "unit",
    [
        "percent q/q not annualised",
        "percent q/q non-annualized",
        "percent q/q unannualized",
    ],
)
def test_gdp_nonannualized_measurements_remain_unresolved(unit: str) -> None:
    assert map_target(target="US.GDP.QOQ", period="2025Q1", unit=unit) is None


def test_oecd_conflicting_units_and_frequency_are_not_reinterpreted() -> None:
    row = load_forecasts(
        "oecd_eo",
        "REF_AREA,MEASURE,FREQ,TIME_PERIOD,OBS_VALUE,UNIT_MEASURE\n"
        "USA,CPI_YTYPCT,Q,2025-Q1,3,percent quarter over quarter annualized\n",
        publication_date="2024-12-04",
    )[0]
    assert row.target_id is None
    assert row.unit == "percent quarter over quarter annualized"
    with pytest.raises(ValueError, match=r"FREQ.*incompatible"):
        load_forecasts(
            "oecd_eo",
            "REF_AREA,MEASURE,FREQ,TIME_PERIOD,OBS_VALUE\nUSA,GDPV_ANNPCT,A,2025-Q1,3\n",
            publication_date="2024-12-04",
        )
