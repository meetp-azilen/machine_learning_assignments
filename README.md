# NYC Taxi & Weather Analytics Pipeline

A local pipeline that combines NYC yellow taxi trips with hourly weather for January-March 2024, to show how weather relates to trip demand, duration and revenue.

## Status

**In progress.** The raw data analysis and design are complete. The pipeline code is not built yet.

| Stage | Status |
|---|---|
| Source profiling and design | Done |
| 1. [Raw data EDA notebook](notebooks/01_raw_data_eda.ipynb) | Done |
| 2. Ingest with retries | Next |
| 3. Silver: cleaned trips and weather | Planned |
| 4. Gold: star schema, hourly summary, data checks | Planned |
| 5. Single-command run and run log | Planned |
| 6. Weather impact notebook | Planned |
| 7. Final write-up and fresh-machine test | Planned |

Details: [design](docs/superpowers/specs/2026-12-30-taxi-weather-pipeline-design.md) and [implementation plan](docs/superpowers/plans/2026-12-30-taxi-weather-pipeline.md).

## Architecture

```mermaid
flowchart LR
    TLC[TLC trips<br/>Parquet] --> RAW
    ZONE[Zone lookup<br/>CSV] --> RAW
    WX[Open-Meteo<br/>JSON, UTC] --> RAW
    RAW[(Bronze<br/>data/raw)] --> SILVER[Silver<br/>stg_trips, stg_weather]
    SILVER --> REJ[rejected_trips<br/>with reasons]
    SILVER --> GOLD[Gold<br/>fct_trips, dim_zone, dim_hour]
    GOLD --> MART[mart_hourly_demand]
    GOLD --> VIEW[trips_enriched]
    MART --> CHECK{All checks pass?}
    VIEW --> CHECK
    CHECK -->|yes| LIVE[(Live database)]
    CHECK -->|no| KEEP[Keep previous database]
```

## Setup and execution

Requires Python 3.13 and `make`.

| Command | Purpose | Status |
|---|---|---|
| `make setup` | Create the environment and install pinned dependencies | Works |
| `make eda` | Run the analysis notebooks | Works once the source files are in `data/raw/` |
| `make run` | Download the data, build the tables and run every check | Planned |
| `make test` | Run the automated tests | Planned |

## Data findings and cleaning rules

The three monthly files hold 9,554,778 trips. The rules below keep 9,436,036 and remove 118,742 (1.2%).

**Removed.** Each trip is counted under the first rule it meets.

| Issue | Rows | Reason |
|---|---|---|
| Negative total | 115,895 | Refunds and voids, not separate trips |
| Drop-off before pickup | 180 | Impossible |
| Zero duration | 2,612 | No measurable trip |
| Pickup outside the file's month | 54 | Keeps each month tied to one file. Most are real trips within an hour of midnight at month end; 9 of the 56 raw rows have impossible years |
| Exact duplicate | 1 | Repeated record |

**Kept, with special handling**

| Issue | Rows | Handling |
|---|---|---|
| Trip with a matching refund | 101,619 | Subtract the refund from revenue; still count the trip |
| Negative fare, non-negative total | 21,011 | Flag; leave out of average fare |
| Missing passenger count | 751,513 | Leave empty; never impute |
| Over 6 hours | 5,415 | Flag; leave out of average duration |
| Over 100 miles | 244 | Flag; leave out of average distance |
| Over 100 mph | 3,051 | Flag; leave out of both averages |
| Zero distance | 202,863 | Flag; leave out of average distance |
| Missing zone | None found | Set to the "Unknown" zone |

- **Missing passenger counts** rise from 4.7% of trips in January to 11.9% in March. They all belong to one payment type (Flex Fare) and, in March, are more common on wet days: 15.9% of trips against 11.0% on dry days. Dropping them would create a false fall in demand and hide about half of the apparent effect of rain.
- **Time zones:** taxi times are New York local, and no pickups occur between 2 and 3 am on March 10, when the clocks changed. Weather is downloaded in UTC and converted before joining.
- **Revenue** uses the recorded total, because the individual charges often do not add up to it.
- **No trip ID:** TLC does not supply one, so a key is built from the vendor, times, zones, distance and total. It is unique across all kept trips.

## Tooling rationale

| Choice | Why | Alternatives considered |
|---|---|---|
| **DuckDB** | Reads Parquet directly, needs no server and handles this volume on a laptop | Postgres needs a server and a load step; PySpark is heavy for 9.5M rows; Pandas uses much more memory; Polars leaves no database for BI tools |
| **dbt** | Built-in tests, model ordering and lineage; models can largely move to a larger engine | Plain SQL files need a custom runner and test framework |

dbt is pinned to 1.12 because the 2.0 install downloads a component from GitHub, which failed during setup.

## Scaling and productionization

**From 10 million to 10 billion rows.** Rebuilding every table on each run breaks first, followed by single-machine memory and disk. The next design would store files in cloud storage partitioned by date, process only new or changed partitions, and run the dbt models on Snowflake, BigQuery or Spark. Some DuckDB-specific SQL would need changing.

**From monthly batch to near-real-time.** Monthly files and batch dbt runs no longer fit. Trips would arrive through Kafka and be cleaned and joined in Flink or Spark Structured Streaming. dbt would still build the reporting tables. Refunds arrive after the original trip, so revenue would need to be corrected later.

**Schema evolution.** Check each file's columns on arrival. Accept new optional columns, and stop when a required column is missing or changes type. Raw files stay unchanged so tables can be rebuilt.

**Late-arriving data.** Reprocess a recent window of dates and merge on the trip key, so late trips and refunds update existing rows without duplicating them.

## Out of scope

To match the data volume and suggested timebox, this project leaves out an orchestrator (Prefect, Dagster or Airflow), Docker, a dashboard and a forecasting model.
