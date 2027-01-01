# NYC taxi and weather pipeline: approach and scaling

Dec 31, 2026 · Hakka

## Summary

The pipeline combines New York taxi trips with hourly weather to show how weather relates to demand, trip duration and revenue. It processes 9.55 million trips in about 30 seconds on one laptop once the files are downloaded, with no servers to pay for.

I kept it simple on purpose: the assignment asked for lightweight local tools, and this volume does not need a cluster. The design works from 1 million to tens of millions of trips as it stands. At 10 billion, the steps and business rules stay the same, but storage and processing move to the cloud.

## Architecture and how it works

Data moves through three layers: original, cleaned and ready to use. One command runs every step.

```mermaid
flowchart TD
    SRC["<b>Public sources</b><br/>Taxi trips and zones, hourly weather"]
    BRONZE["<b>1. Bronze: originals</b><br/>Files kept exactly as received<br/>Downloaded once, then reused"]
    SILVER["<b>2. Silver: cleaned</b><br/>Errors rejected with a reason<br/>Unusual trips kept and flagged"]
    CHECK{"<b>3. Build and check</b><br/>33 automatic data checks"}
    GOLD["<b>4. Gold: ready to use</b><br/>Trips joined to zone, date and weather,<br/>plus hourly totals"]
    KEEP["Previous version<br/>stays in use"]
    REPORTS["<b>Reports</b><br/>Weather and demand analysis<br/>Data quality report"]
    NEXT["<b>Dashboards and forecasts</b><br/>Data is prepared for both<br/>Neither is built yet"]
    SRC --> BRONZE --> SILVER --> CHECK
    CHECK -->|pass| GOLD
    CHECK -->|fail| KEEP
    GOLD --> REPORTS
    GOLD --> NEXT
```

Running it again is safe: files already downloaded are reused, and trips are never counted twice.

## Why this approach

The design was chosen to fit the data size and to be easy to run, check and change.

| Design choice | Why | What I decided against |
| --- | --- | --- |
| Three data layers | A mistake can be traced back and fixed without downloading again | One script that goes straight to the result: hard to check |
| Checks before publishing | Bad data never replaces good data | Checking afterwards: users would see errors first |
| One command to run | Nothing to host or schedule for a monthly load | Airflow: worthwhile once there are many jobs |

## Tools and why each was chosen

Every tool is free, open source and runs on a laptop. Two do most of the work: Polars cleans the data and DuckDB stores and queries the result.

| Tool | What it does here | Why this one | Alternative considered |
| --- | --- | --- | --- |
| Python | Runs every step | Works with all the tools below and is widely known | None needed |
| Parquet files | Hold the source and cleaned trips | Compressed, and a query reads only the columns it needs; Spark and cloud warehouses read them too | CSV: larger, slower, and loses data types |
| Polars | Cleans the trips and flags unusual ones | Uses every processor core; cleaned 9.55 million trips in about 9 seconds | Pandas: slower and needs more memory. Spark: built for clusters |
| DuckDB | Builds, stores and queries the final tables | A fast analytical database in one file, with no server | Postgres: needs a server, and is designed mainly for many small transactions |
| Pandera and SQL checks | Run the 33 data checks | Pandera checks columns; SQL checks that tables agree with each other | Great Expectations: more setup than this needs |
| Pytest | Runs the 45 code tests | The usual choice for Python; needs no internet here | None needed |
| Matplotlib and Plotly | Draw the charts and the interactive zone map | Charts display anywhere; the map shows each zone's name on hover | A dashboard tool: outside the scope |

**Why DuckDB in particular**

- **It suits the questions.** Most are totals and averages over millions of rows. DuckDB stores data by column, so it reads only what each question needs.
- **It makes publishing safe.** The database is one file. A new version is built beside the old one and swapped in only after every check passes.
- **It keeps the next step open.** The tables are built with SQL, most of which would carry over to Snowflake or BigQuery.
- **It has a limit.** It runs on one machine and suits one writer at a time. That is why it is replaced in the 10 billion plan below.

**Why both Polars and DuckDB?** Cleaning has many small rules that are easier to write and test one by one in Python. Joining and summarising tables is clearer in SQL.

## Scaling from 1 million to 10 billion trips

Growth changes the tools, not the design. The row counts below are my estimates of when to move; only the 9.55 million level has been run.

| Trips | What we would run | What changes |
| --- | --- | --- |
| 1 million to about 50 million | Today's pipeline on one machine | Nothing |
| About 50 million to 1 billion | The same tools on one larger server, with files in cloud storage | Process only new or changed months instead of rebuilding everything |
| 1 billion to 10 billion | Spark for cleaning; Snowflake or BigQuery for the final tables | Work is split across many machines; a scheduler and alerts are added |

At 10 billion trips, today's file sizes imply roughly 170 GB of source files and 800 GB of final tables. Three things would break first:

1. **Full rebuilds.** Every run rebuilds every table. We would load only new data and update affected dates.
2. **One machine's memory and disk.** We would divide the data by date and process the parts in parallel.
3. **One database file.** It suits a single writer and a few users. A cloud warehouse serves many teams at once.

**What carries over:** the three layers, cleaning rules, table design, data checks and most of the final-table SQL. **What is rewritten:** the cleaning code, from Polars to Spark.

**If data must arrive in near real time,** trips would come through a streaming service such as Kafka. Late trips and refunds would then update existing records without creating duplicates.

## What is proven and what is not

**Proven on the full data:** all 33 data checks pass. Every source row is accounted for: 98.8% kept and 1.2% rejected, each with a reason. A second run produced identical tables. The code also passes 45 automated tests on small sample data.

**Not proven:** the 10 billion design is a plan and has not been built or load-tested. Before committing to it, I would test on about 1 billion rows and estimate the cloud cost.

**Business result so far:** hours with heavy rain had about 15% more trips than comparable clear hours, with a likely range of 1% to 24%. This comes from 12 rainy days in one winter, so it shows a link and does not prove a cause.
