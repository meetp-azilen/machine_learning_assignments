# NYC Taxi & Weather Analytics Pipeline

A local pipeline that combines NYC yellow taxi trips with hourly weather for January-March 2024, to show how weather relates to trip demand, duration and revenue.

## Results

- **Heavy rain:** 15% more trips than clear hours in the same month, weekday and hour (95% interval 1% to 24%). Those trips were 11% shorter, and no difference in revenue was established.
- **Light rain and snow:** not firm enough to plan on. Snowy hours had 7% fewer trips, but the interval includes zero.
- **Duration:** no difference in average duration was established in any weather. The average hides a change: the same journey takes about 4% longer in rain, while trips get shorter.
- **Who travels in rain:** Flex Fare trips rise by about 69% in rain. No clear rise was found in all other trips.
- **Temperature:** the raw link with demand (correlation 0.39) almost disappears (0.05) once month, weekday and hour are held constant.
- **Time and place matter far more.** Demand at 18:00 is 12 times that at 04:00. JFK and LaGuardia bring in 20% of revenue from 7% of trips.

These are associations from one winter, not proof of cause. Heavy rain fell on only 12 days.

| Output | Where |
|---|---|
| EDA report (open in a browser) | `reports/eda_report.html` |
| Advanced EDA report: ranked insights, tests, filters | `reports/Advanced_EDA_Report.html`, [notebooks/Advanced_EDA.ipynb](notebooks/Advanced_EDA.ipynb) |
| Advanced EDA findings and tables | [reports/business_insights.md](reports/business_insights.md), `reports/*.csv` |
| EDA notebook | [notebooks/EDA.ipynb](notebooks/EDA.ipynb) |
| Data quality report, rewritten by each run | `reports/data_quality_report.html` |
| Analytics database | `data/gold/warehouse.duckdb` |
| Run history and log | `logs/pipeline_runs.jsonl`, `logs/pipeline.log` |
| Original evidence for the cleaning rules | [notebooks/01_raw_data_eda.ipynb](notebooks/01_raw_data_eda.ipynb) |

## Setup and execution

Requires Python 3.13, `make`, about 3 GB of free disk space and an internet connection for the first run.

```bash
make setup   # create .venv and install the pinned dependencies
make run     # download, clean, model, check, and build the reports and notebook
make test    # 52 offline tests
```

`make run` takes about a minute on an 8 GB laptop. Stages can also run one at a time, in this order:

| Command | Purpose |
|---|---|
| `make ingest` | Download any source file that is missing or damaged |
| `make transform` | Clean bronze into silver |
| `make gold` | Check silver, build the star schema, check it, and publish it if every check passes |
| `make quality` | Repeat every check on the current data and rewrite the quality report |
| `make eda` | Rebuild the EDA report and run the notebook |
| `make advanced-eda` | Rebuild the advanced EDA report, its CSV files and notebook. Not part of `make run` |

To add a month, add it to `months` in [config/config.yaml](config/config.yaml) and run `make run`. To reprocess one month, run `.venv/bin/python -m src.pipeline transform --month 2024-02`, then `make gold`.

`01_raw_data_eda.ipynb` is kept as a record with its saved output. It reads an older folder, `data/raw/`, which this pipeline does not create.

## Architecture

```mermaid
flowchart LR
    TLC[TLC trips<br/>Parquet] --> BRONZE
    ZONE[Zone lookup CSV<br/>and boundaries] --> BRONZE
    WX[Open-Meteo<br/>JSON, UTC] --> BRONZE
    BRONZE[(Bronze<br/>source files<br/>and manifest)] --> SILVER[(Silver<br/>trips, weather, zones)]
    SILVER --> REJ[Rejected and<br/>flagged records]
    SILVER --> BUILD[Build star schema<br/>in a new database]
    BUILD --> CHECK{All checks pass?}
    CHECK -->|yes| GOLD[(Gold<br/>warehouse.duckdb)]
    CHECK -->|no| KEEP[Keep previous<br/>database]
    GOLD --> EDA[EDA report<br/>and notebook]
    GOLD --> BI[BI tools]
    GOLD --> FC[Forecasting<br/>features]
```

| Folder | Contents |
|---|---|
| `src/ingestion/` | Downloads with retries, timeouts, validation and checksums |
| `src/transformations/` | Taxi, weather and zone cleaning (Polars) |
| `src/modeling/`, `sql/` | Star schema (DuckDB SQL) and safe publishing |
| `src/quality/` | Checks, anomaly catalogue and quality report |
| `src/eda/` | One module per analysis area; the report and notebook share them |

**Running it twice is safe.**
- A source file is downloaded again only if it is missing or its checksum no longer matches. Downloads are validated under a temporary name before they replace anything.
- Each silver month is one file and is replaced whole.
- Gold is built in a separate file and replaces the live database only after every check passes. A failed run leaves the previous database untouched.
- Verified on the full data: a second run downloaded nothing, and all seven tables had identical contents.

## Data model

| Table | Grain | Key | Rows |
|---|---|---|---|
| `fact_trips` | One completed trip | `trip_key` | 9,436,036 |
| `dim_zone` | Taxi zone, used for pickup and drop-off | `zone_id` | 265 |
| `dim_date` | New York calendar date | `date_key` | 91 |
| `dim_hour` | Hour of the day | `hour_key` | 24 |
| `dim_weather` | One real hour (UTC), with its New York hour | `weather_key` | 2,183 |
| `dim_payment_type` | TLC payment type | `payment_type_id` | 7 |
| `agg_hourly_demand` | Pickup borough and hour, including hours with no trips | `borough`, `weather_key` | 17,464 |

```mermaid
erDiagram
    dim_zone ||--o{ fact_trips : "pickup_zone_id, dropoff_zone_id"
    dim_date ||--o{ fact_trips : date_key
    dim_hour ||--o{ fact_trips : hour_key
    dim_weather ||--o{ fact_trips : weather_key
    dim_payment_type ||--o{ fact_trips : payment_type_id
    dim_weather ||--o{ agg_hourly_demand : weather_key
```

Two views sit on top:
- **`trips_enriched`** joins the whole star for BI. Use `avg(valid_fare)`, `avg(valid_duration)` and `avg(valid_distance)`: these columns are empty where a trip must be left out of that average.
- **`forecast_features_hourly`** adds previous-hour, previous-day and previous-week demand and rolling averages. Each uses earlier hours only.

**Revenue** is `net_revenue`: the total charged, including tips, tolls and fees, less any matched refund. **Fare** is the metered fare alone.

**Two cautions for `agg_hourly_demand`:** do not add precipitation across boroughs, because every borough repeats the citywide value; and do not average its averages. Go back to `trips_enriched` instead.

**Weather categories, per hour:** Snowy if any snow fell; Heavy rain at 2.5 mm or more; Rainy above 0; otherwise Clear. An hour with no reading is Unknown, never Clear.

**Weather join:** pickup times are read as `America/New_York`, converted to UTC, cut to the hour, and joined on the UTC hour. An automated check confirms that the joined weather hour is the pickup's own local hour.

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
| Missing timestamp, distance, fare or total | None found | Cannot be measured |
| Negative distance | None found | Impossible |

**Kept, with special handling**

| Issue | Rows | Handling |
|---|---|---|
| Trip with a matching refund | 101,619 | Subtract the refund from revenue; still count the trip |
| Negative fare, non-negative total | 21,011 | Flag; leave out of average fare |
| Zero fare | 2,438 | Flag; leave out of average fare |
| Fare over $500 | 111 | Flag; keep and include in average fare, because many may be genuine. One can dominate the average for an hour with few trips |
| Missing passenger count | 751,513 | Leave empty; never impute |
| Over 6 hours | 5,415 | Flag; leave out of average duration |
| Over 100 miles | 244 | Flag; leave out of average distance |
| Over 100 mph | 3,051 | Flag; leave out of both averages |
| Passenger count of 0 or over 6 | 105,779 | Flag; keep the trip |
| Zero distance | 202,863 | Flag; leave out of average distance |
| Missing zone | None found | Set to the "Unknown" zone |

- **Missing passenger counts** rise from 4.7% of trips in January to 11.9% in March. They all belong to one payment type (Flex Fare) and, in March, are more common on wet days: 15.9% of trips, against 12.7% on dry days of the same weekdays. Dropping them would create a false fall in demand and bias the weather comparison.
- **Rain and demand:** wet March days had 14% more trips than dry ones, but only 4% more than dry days on the same weekdays. With six wet days, that is too few to call an effect, so the weather analysis compares within the same month, weekday and hour.
- **Holidays:** New Year's Day, Martin Luther King Jr. Day and Presidents' Day had 3% to 15% fewer trips than a usual Monday that month. They stay in the data but are left out of the weather analysis.
- **Time zones:** taxi times are New York local, and no pickups occur between 2 and 3 am on March 10, when the clocks changed. Weather is downloaded in UTC and converted before joining. Durations also allow for the clock change; otherwise 1,137 trips would appear an hour too long.
- **Rain and snow hours:** Open-Meteo reports each total for the preceding hour, so each hour uses the next reading. Without this, 150 of 2,183 hours would have the wrong weather condition.
- **Revenue** uses the recorded total, because the individual charges often do not add up to it. One refund arrived in the February file for a January trip, so refunds are matched across all months. About $346,000 of refunds match no trip and are not subtracted, which overstates revenue by at most 0.13%.
- **No trip ID:** TLC does not supply one, so a key is built from the vendor, times, zones, distance and total. It is unique across all kept trips.

## Data quality

Each run makes 33 checks: Pandera schemas on silver, then SQL checks on gold for uniqueness, missing values, references between tables, business rules and matching totals. Any failure stops publishing and makes the command exit with an error. Each run also records its ID, times, source files, row counts by outcome, check results and errors.

Rejected rows are in `data/silver/taxi_rejected/`, each with a reason. Flagged trips and their reasons are in `data/silver/taxi_flagged/`. Both give the row's position in the source file.

## Tooling rationale

| Choice | Why | Alternatives considered |
|---|---|---|
| **Polars** for cleaning | Fast on 9.5M rows in little memory; each rule is a small, testable function | Pandas uses much more memory; PySpark is heavy for this volume |
| **DuckDB** for gold | A full SQL database in one file with no server, so publishing is a single file swap | Postgres needs a server and a load step |
| **Pandera and SQL checks** | Pandera suits column rules on data frames; SQL suits checks across tables | Great Expectations needs more setup; dbt tests would need dbt for cleaning too |
| **Matplotlib and Plotly** | Static charts show everywhere, including GitHub; the zone map needs hover to name 263 zones | |
| **Make and a Python command line** | One command, nothing to run in the background | Airflow, Dagster and Prefect add services this does not need |

## Scaling and productionization

**From 10 million to 10 billion rows.** Rebuilding every table on each run breaks first, followed by single-machine memory and disk. The next design would store files in cloud storage partitioned by date, process only new or changed partitions, and build the tables in Snowflake, BigQuery or Spark. The gold SQL would largely carry over; the Polars cleaning step would be rewritten for Spark or as warehouse SQL. Partition `fact_trips` by pickup date and cluster it by pickup zone, because almost every query filters on them.

**From monthly batch to near-real-time.** Monthly files and batch runs no longer fit. Trips would arrive through Kafka and be cleaned and joined in Flink or Spark Structured Streaming. Scheduled warehouse jobs would still build the reporting tables. Refunds arrive after the original trip, so revenue would need to be corrected later.

**Schema evolution.** Check each file's columns on arrival. Accept new optional columns, and stop when a required column is missing or changes type. Raw files stay unchanged so tables can be rebuilt.

**Late-arriving data.** Reprocess a recent window of dates and merge on the trip key, so late trips and refunds update existing rows without duplicating them.

**Monitoring.** Send the run records to a monitoring service. Alert on failed checks, late files, and unusual changes in row counts, reject rates or missing values. An orchestrator such as Airflow or Dagster becomes worthwhile once there are many sources, retries across days, or backfills.

## Assumptions and limitations

- **One weather point** (Lower Manhattan, modelled) stands for the whole city.
- **Three winter months** cannot show hot weather, separate growth from season, or teach a model yearly patterns.
- **Completed yellow taxi trips only.** Fewer trips may mean less demand, fewer taxis, or a move to app-based services.
- **Flag limits** (6 hours, 100 miles, 100 mph, $500) and the peak hours are judgement calls, set in `config/config.yaml`.
- **A zone missing from the lookup** stops publishing, because it means the lookup is out of date.
- **November clock change:** times in the repeated 1 am hour are ambiguous. The first is assumed unless the trip would then end before it starts.
- **Forecast features** hold the weather that occurred. A live forecast must use forecast weather.

## Skipped

Left out to match the data volume and suggested timebox: an orchestrator, Docker, a dashboard, a forecasting model, and Parquet copies of the gold tables (they would duplicate the database and could fall out of step with it).
