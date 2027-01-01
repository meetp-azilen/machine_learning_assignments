---
name: taxi-pipeline
description: Use when working in this repo on the NYC taxi and weather pipeline - building or running a stage, changing a cleaning rule, model or data check, adding a month, investigating row counts or a failed run, or updating the README.
---

# Taxi & weather pipeline

## Start here
1. Read the README for the architecture, commands and data model. All stages are built.
2. Settings (months, limits, peak hours, holidays) are in `config/config.yaml`. Cleaning is in `src/transformations/`, the star schema in `sql/gold_models.sql`, checks in `src/quality/validations.py`, and analysis in `src/eda/`.
3. The design and plan in `docs/superpowers/` explain the cleaning decisions, but predate the move from dbt to Polars.

## Rules that are easy to break
- **Taxi times are New York local; weather is UTC.** Convert with the `America/New_York` zone, never a fixed offset: clocks change on 2024-03-10. Convert both trip times before calculating duration too.
- **Rain and snow readings cover the preceding hour.** Take them from the next reading; do not shift temperature.
- **TLC has no trip ID.** Use the key defined in the design.
- **Refunds:** a negative row matching a trip is netted against its revenue. The trip still counts for demand and duration. A refund can arrive in a later file than its trip, so match across all months.
- **Never drop or impute missing passenger counts.** Their share rises each month and, in March, is higher on wet days even within the same weekday, so dropping them biases the weather results.
- **Average fare leaves out refunded, negative and zero fares.** Revenue includes them. High fares, even over $500, stay in the average.
- **Leave public holidays out of weather comparisons,** but keep them in the data.
- **Use `total_amount` for revenue.** The individual charges often do not add up to it.
- **Row accounting must balance:** raw = kept + rejected. For Jan-Mar 2024: 9,554,778 = 9,436,036 + 118,742, with 101,619 refunded trips. If a count differs, find out why; do not edit the expected number to match.
- `hours` is a reserved word in the pinned DuckDB version. Alias columns with `as`.
- **Re-runs must give identical tables.** Average decimals, not floating-point columns, and never sample at random: parallel sums differ in the last digits.
- **EDA findings are computed, never typed in.** Put a weather result in the executive summary only if it holds in every robustness check.
- **Tip analysis uses cards only, without rate code 99.** Vendor 1 records every tip under that code as $0, which makes the Bronx and Brooklyn look untipped.
- **Judge weather and duration on the same journey** (`journey_time` in `src/eda/advanced/base.py`): the average mixes longer journeys with shorter trips. Split demand by Flex Fare, which reacts to rain very differently.
- Keep the pinned versions.
- `data/` and `logs/` are git-ignored. Do not commit them or the assignment PDF.
- Do not add an orchestrator or Docker. The brief warns against over-engineering.

## Changing a cleaning rule
Update all of these together: `taxi_cleaning.py`, the catalogue in `src/quality/anomalies.py`, a fixture row in `tests/conftest.py` and its test, and the README's counts.

## Adding a month
Months use `YYYY-MM`. Weather needs one extra day after month end, because the last local evening falls on the next UTC day. Recheck key uniqueness and row accounting: both are verified only for Jan-Mar 2024.

## After any change
Run `make test` and `make run`. Update the README if a command, count or result changed, and this skill if a rule changed. Do not overwrite `notebooks/01_raw_data_eda.ipynb`; `make eda` runs only `notebooks/EDA.ipynb`; `make advanced-eda` rebuilds `src/eda/advanced/` output.
