# NYC Taxi & Weather Pipeline: Design

## Intent
Take-home data engineering assessment (see the PDF in the repo root). An urban mobility team wants to know how weather affects taxi demand, duration and revenue. Reviewers judge schema design, handling of messy data, idempotency, data quality and trade-off reasoning.

**Goals:** one-command local pipeline for Jan-Mar 2024, tested analytics tables, EDA notebooks, a README covering section 4 of the brief, and a project skill file for Claude Code.

**Non-goals (list in README as skipped):** orchestrator, Docker, dashboard, forecasting model.

**Anti-goal:** over-engineering. The brief explicitly warns against it.

## Approaches
| Approach | Trade-off |
|---|---|
| **DuckDB + dbt (chosen)** | Fits the volume; tests and lineage built in; models mostly carry over to a warehouse or Spark. More config. |
| DuckDB + plain SQL/Python | Fewest dependencies, but we write the test runner and model ordering. |
| Polars / PySpark | Polars leaves no database for BI; Spark is too heavy for 9.5M rows. |

Pin dbt-core 1.12.0, dbt-duckdb 1.12.0, duckdb 2.0.1 (verified on Python 3.13). dbt 2.0 failed to install because it downloads a component from GitHub at install time.

## Data facts (profiled 2026-12-30)
- 9,554,778 trips; identical columns and types in all three months; 265 zones; no nulls in weather.
- TLC has no trip ID. Timestamps are New York local: no pickups between 02:00 and 03:00 on 2024-03-10.
- Weather is fetched in UTC, with one extra day per month to cover the last local evening, then converted.

## Cleaning rules
Remove exact duplicates (1 row), then reject on the first matching rule:

| Reason | Rows |
|---|---|
| `negative_total` | 115,895 |
| `end_before_start` | 180 |
| `zero_duration` | 2,612 |
| `wrong_month` | 54 |

`wrong_month` mostly removes real trips: of 56 raw rows, 47 are within an hour of a month boundary and 9 have impossible years. Accepted so that each month depends on one file only.

Kept: 9,436,036. Total removed: 118,742.

**Refunds:** 101,619 kept trips have a matching negative row (same vendor, pickup and dropoff time, pickup and dropoff zone). Net revenue = original total + refund total. The trip still counts for demand and duration. 14,276 negative rows have no match and are only rejected.

**Flagged and kept:**
| Flag | Condition | Effect |
|---|---|---|
| `is_refunded` | matching negative row | excluded from average fare |
| `is_negative_fare` | fare < 0, total >= 0 (21,011 kept trips) | excluded from average fare |
| `is_duration_outlier` | over 6 hours, or over 100 mph | excluded from average duration |
| `is_distance_outlier` | over 100 miles, or over 100 mph | excluded from average distance |
| `is_zero_distance` | distance = 0 | excluded from average distance |
| `is_missing_passenger_info` | passenger count is NULL | left NULL, never imputed |

**Imputed:** a NULL pickup or dropoff zone becomes 264 (Unknown). None occur in Jan-Mar 2024, but the brief names this case.

Missing passenger info rises from 4.7% (Jan) to 11.9% (Mar); dropping it would fake a fall in demand. In March it is also more common on wet days (15.9% against 11.0%), so dropping it would bias the weather results. Revenue uses `total_amount`, because the individual charges often do not add up to it.

## Data model
- **Bronze:** source files in `data/raw/`, one per month, written atomically; existing files are skipped.
- **Silver:** `stg_trips` (deduplicated, reject reason), `stg_weather`, `rejected_trips`.
- **Gold:** `fct_trips` (one row per kept trip), `dim_zone`, `dim_hour` (local hour, calendar, weather), `mart_hourly_demand` (borough x hour, including zero-trip hours), and `trips_enriched`, a view joining each trip to its pickup zone, dropoff zone and weather for BI use.
- **Trip key:** md5 of vendor, pickup time, dropoff time, both zones, distance and total. Unique across all kept trips.
- **Weather condition:** snow if snowfall > 0; heavy rain if precipitation >= 2.5 mm; rain if > 0; otherwise dry.
- Zone 264 is labelled "Unknown" and 265 "Outside NYC".

## Quality and observability
- dbt tests: unique and non-null keys, zone and hour relationships, business rules, and raw rows = kept + rejected + duplicates.
- A failing test makes the run exit non-zero.
- One JSON line per run: rows ingested, rejected by reason, flagged, elapsed time, status.

## Idempotency
Tables are fully rebuilt from the monthly raw files on each run, so re-runs cannot duplicate rows. Each run builds a separate database file and replaces the live one only after every check passes, so a failed run leaves the last good data untouched. This is the first thing to change at 10 billion rows (incremental by partition).

## EDA
EDA comes first: `notebooks/01_raw_data_eda.ipynb` reads the raw files and gives the evidence for each cleaning rule, plus demand patterns. After the pipeline is built, `notebooks/02_weather_impact.ipynb` uses the clean tables to compare weather within the same weekday and hour. Raw averages mislead: heavy rain covers only 47 hours.
