# Institutional parser fixtures and supported layouts

All tests parse supplied bytes offline. The release date must come from the caller
(or a publication-date field); a survey year/quarter is not a release timestamp.
Existing normalized CSV or JSON inputs remain supported in each provider’s
configured format.

- `imf_weo_original.tsv`: small constructed extract of the official WEO country
  download layout (`WEO Subject Code`, `Country`, `Subject Descriptor`, `Units`,
  annual year columns). Retains current-year and subsequent projections; prior
  years are historical. Known source codes supply metric semantics. Other metrics
  remain unresolved. `--`, `n/a` and blanks denote unavailable observations;
  thousands separators are accepted. The original WEO “xls” download is TSV,
  not an Excel binary file. This does not claim support for the newer IMF portal
  SDMX format. [WEO archive](https://www.imf.org/en/Publications/WEO/weo-database/2024/October).
- `oecd_eo_original.csv`: constructed subset of the EO SDMX CSV layout, using
  `REF_AREA,MEASURE,FREQ,TIME_PERIOD,OBS_VALUE,UNIT_MEASURE` and EO measure codes.
  The adapter also accepts the four-column layout without optional metadata.
  Explicit unit metadata takes precedence over defaults embedded in known codes.
  `CPI` is an index; `CPI_YTYPCT` is YoY inflation; `GDPV_ANNPCT` is annualized
  growth (only quarterly forecast periods can map to the GDP.QOQ registry target).
  Unregistered measures and incompatible measurements are retained unresolved.
  [EO database documentation](https://stats.oecd.org/wbos/fileview2.aspx?IDFile=3040f1bd-c27e-4d36-9051-b51622fba19b).
- `philly_spf_median_growth.xlsx`: recorded from the official
  [MedianGrowth.xlsx](https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/survey-of-professional-forecasters/data-files/files/MedianGrowth.xlsx),
  reduced to the header and first two survey rows **in every worksheet**. The
  XML numeric encodings (`1968.0000`, `4.0000`), horizon columns, original values,
  workbook relationships, shared strings and `#N/A` cells are retained. Growth
  suffix 2 means the survey quarter; 3–6 mean +1 through +4 quarters. Level suffix
  1 means the previous quarter; A–D mean survey year through year +3. GDP levels
  and quarterly annualized CPI/PCE inflation remain unresolved; they are not the
  registry's GDP growth and YoY inflation measurements. Unknown horizon layouts
  raise. The all-worksheet reader avoids silently dropping RGDP, which is not the
  first worksheet. `philly_spf_original.xlsx` is the older **synthetic** single-row
  fixture, corrected to use DRGDP3 in survey 2024Q4 for its 2025Q1 projection.
  A caller-supplied release date selects only the survey in that calendar quarter;
  it must not stamp every survey in a historical workbook. For bulk history, each
  survey row must carry its own publication date. A release without a matching
  survey, or a row-specific date before the survey quarter, raises.
  Annual CPI/PCE horizons retain a Q4 period and Q4/Q4 measurement label and stay
  unresolved: no canonical Q4/Q4 inflation target exists. Annual unemployment
  remains an annual average, distinct from quarterly unemployment averages.
  Cells whose reference period ended before publication (including suffix 1)
  are historical observations and are excluded from scorable forecast rows.
  [Official definitions, sections 2–3](https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/survey-of-professional-forecasters/spf-documentation.pdf).
- `fomc_sep_original.html`: recorded first summary table from the
  [September 18, 2024 accessible SEP](https://www.federalreserve.gov/monetarypolicy/fomcprojtabl20240918.htm).
  Parses the current meeting's dated median columns, not prior-meeting rows,
  central tendencies or ranges. Undated “Longer run” columns are excluded.
  Unemployment projections are Q4 averages and use Q4 periods. GDP growth and
  inflation are Q4/Q4 measurements, preserved under Q4 periods with explicit
  units and left unresolved rather than mapped to unlike registry measurements.
- `ecb_staff_original.html`: recorded overview table from the
  [December 2024 Eurosystem projections](https://www.ecb.europa.eu/press/projections/html/ecb.projections202412_eurosystemstaff~71a06224a5.en.html).
  Parses dated annual projections from the first column group, excluding the
  revision group and past annual observations. Annual GDP growth remains
  unresolved; headline HICP inflation maps to EA.CPI.YOY.
- `ecb_spf_original.html`: recorded overview table from the
  [2026Q4 ECB SPF report](https://www.ecb.europa.eu/stats/ecb_surveys/survey_of_professional_forecasters/html/ecb.spf2026q4.en.html).
  Parses dated current-survey rows under each metric heading, excluding revisions
  and staff comparisons. Undated longer-term entries are excluded; no date is
  guessed from the survey quarter. Unknown metrics (including wage growth and
  core HICP) are retained unresolved. This is the aggregate report layout, not
  the individual-respondent microdata CSV.
- `snb_original.pdf`: recorded English
  [December 12, 2024 monetary policy release](https://www.snb.ch/public/asset/en/www-snb-ch/publications/communication/press-releases-restricted/pre_20241212/publications0_en/pre_20241212.en.pdf).
  Parses the explicitly dated annual CPI projections in the “puts average annual
  inflation at …” paragraph. The quarterly forecast chart is an image and is not
  extracted or inferred. A different paragraph layout raises. The provider's
  existing conditional description remains in use; retaining the precise
  vintage-specific policy assumption is a separate P2 follow-up.

HTML adapters require the documented two-row overview header structure and fail
on unsupported structures. These fixtures establish support for the layouts
above, not every historical HTML/PDF/Excel variant. Values lacking a registry
measurement match remain available as unresolved rows for inspection.
