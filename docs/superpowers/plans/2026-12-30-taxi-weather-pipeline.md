# NYC Taxi & Weather Pipeline Implementation Plan

> **Changed on 2026-12-30.** The pipeline was built with Polars, Pandera and DuckDB SQL instead of dbt, to follow the later project brief. The cleaning rules, refund logic, weather rules and safe publishing below still apply. For folders, table names and commands, use the README. Other differences: `dim_weather` is keyed on the UTC hour, so no hours are averaged; weather is matched on month as well as weekday and hour; refunds are matched across months.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One command that downloads Jan-Mar 2024 taxi and weather data and builds tested analytics tables, plus EDA notebooks and a README.

**Architecture:** `pipeline.py` downloads monthly files to `data/raw/`, runs dbt against a fresh DuckDB file, swaps it in as the live database if all checks pass, and appends a run record. dbt owns all cleaning, modelling and data checks.

**Tech Stack:** Python 3.13, DuckDB, dbt, pytest, Jupyter, matplotlib.

**Spec:** `docs/superpowers/specs/2026-12-30-taxi-weather-pipeline-design.md`

## Global Constraints

- Pin `dbt-core==1.12.0`, `dbt-duckdb==1.12.0`, `duckdb==2.0.1`. Install with `--only-binary=:all:`.
- No dbt packages. HTTP uses the standard library (`urllib`).
- No orchestrator, Docker, dashboard or forecasting model.
- Everything under `data/` and `logs/` is git-ignored.
- Alias SQL columns with `as`; `hours` is a reserved word in this DuckDB version.
- Work on branch `feature/taxi-weather-pipeline`. Never commit the assignment PDF.
- `README.md` and `.claude/skills/taxi-pipeline/SKILL.md` already exist. Before each task's commit, update the README status table and commands, and the skill if a rule or workflow changed.

## Review Focus

1. A month TLC has not published (HTTP 403 or 404): stop at once with a message naming the month. (Task 2)
2. HTTP 200 with an error page or truncated file: reject it and leave nothing at the final path. (Task 2)
3. NULL zone IDs: the trip is kept as zone 264. (Task 3)
4. The repeated 1 am hour in November: `dim_hour` stays unique and trips do not double. (Task 4)
5. A failed check: the previous database is unchanged. (Task 5)

## Files

| File | Responsibility |
|---|---|
| `requirements.txt`, `Makefile`, `.gitignore` | Pinned install; `setup`, `run`, `test`, `eda` targets |
| `pipeline.py` | Ingest, dbt launch, database swap, run log |
| `dbt/dbt_project.yml`, `dbt/profiles.yml` | dbt config |
| `dbt/models/silver/`, `dbt/models/gold/` | Models, each folder with a `schema.yml` |
| `dbt/tests/` | Business-rule and reconciliation SQL tests |
| `tests/conftest.py`, `tests/test_ingest.py`, `tests/test_models.py`, `tests/test_run.py` | Fixtures and tests |
| `notebooks/01_raw_data_eda.ipynb` | Raw data evidence behind the cleaning rules |
| `notebooks/02_weather_impact.ipynb` | Weather effect on demand, duration and revenue |
| `README.md` | Write-up |
| `.claude/skills/taxi-pipeline/SKILL.md` | How Claude Code should run, check and extend this project |

---

### Task 1: Project setup and raw data EDA

**Files:** Create `requirements.txt`, `Makefile`, `notebooks/01_raw_data_eda.ipynb`. Modify `.gitignore`.

**Interfaces:** reads the files already in `data/raw/` directly with DuckDB. Weather glob is `weather_*.json` with duplicate hours removed, so it works before and after Task 2 changes the file names.

- [ ] **Step 1:** Create the branch. Write `requirements.txt` as a full `pip freeze` of the three pins plus pytest, jupyter, matplotlib and pandas; mark `appnope` with `; sys_platform == "darwin"`. `make setup` creates `.venv` and installs it. Add `logs/`, `.venv/`, `dbt/target/`, `dbt/logs/` to `.gitignore`. `make eda` executes the notebook in place.
- [ ] **Step 2:** Structure and completeness: rows, columns and types by month, nulls by column and month, weather gaps.
- [ ] **Step 3:** Anomalies: negative and zero fares, refund pairs, time order, zero and long durations, distance and speed extremes, wrong-month pickups, duplicates, unknown zones. Show percentiles and distributions, not only counts.
- [ ] **Step 4:** Time zone evidence: pickups by hour on 2024-03-10.
- [ ] **Step 5:** Demand patterns: trips by hour of day, by weekday, and by pickup borough.
- [ ] **Step 6:** End with a table of finding, evidence and cleaning decision. Compare every count with the spec. If the evidence contradicts a rule, stop and raise it before Task 2.
- [ ] **Step 7:** Run `make eda`. Expected: exit 0, no error cells. Inspect every chart. Commit `feat: add raw data EDA`.

### Task 2: Ingest

**Files:** Create `pipeline.py`, `tests/test_ingest.py`.

**Interfaces (produces):**
- `download(url: str, dest: Path, validate: Callable[[Path], None], attempts: int = 5) -> bool`: True if downloaded, False if `dest` already existed. Raises `IngestError`.
- `ingest(months: list[str], raw_dir: Path) -> None`
- Files: `yellow_tripdata_YYYY-MM.parquet`, `weather_YYYY-MM.json`, `taxi_zone_lookup.csv`

**Decisions:**
- Taxi base URL `https://d37ci6vzurychx.cloudfront.net`: `/trip-data/<file>` and `/misc/taxi_zone_lookup.csv`.
- Weather URL `https://archive-api.open-meteo.com/v1/archive`, with latitude 40.7128, longitude -74.0060, hourly `temperature_2m,precipitation,snowfall`, `timezone=UTC`, from the 1st of the month to the 1st of the next month inclusive.
- 60-second timeout. Retry timeouts, connection errors, 429 and 5xx, waiting 1, 2, 4, 8 seconds, or `Retry-After` seconds when given. Other 4xx fail at once.
- Write to `<dest>.part`, run `validate`, then `os.replace`. Delete the `.part` file on failure. A validation failure is retried.
- Validators: DuckDB can read the parquet and it has the pickup, dropoff, zone, distance, fare and total columns; the CSV header contains `LocationID`; the JSON has equal-length, non-empty `hourly` arrays.

- [ ] **Step 1:** Write failing tests against a local `http.server`, with `time.sleep` patched out:
  - `test_retries_then_succeeds`: 503, 429, then 200; returns True after 3 requests.
  - `test_existing_file_is_skipped`: returns False after 0 requests, bytes unchanged.
  - `test_missing_month_fails_fast`: 404 raises `IngestError` containing the file name, after 1 request.
  - `test_bad_body_leaves_no_file`: 200 with HTML raises `IngestError`; neither `dest` nor `.part` exists.
  - `test_weather_url_covers_next_month_first_day`: `2024-12` requests `end_date=2025-01-01`.
- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_ingest.py -v`. Expected: FAIL, `pipeline` not found.
- [ ] **Step 3:** Implement `download` and `ingest`. Run again. Expected: 5 passed.
- [ ] **Step 4:** Delete the profiling download `data/raw/weather_2024-01_2024-03.json` and run `ingest` for the three months. Expected: three new weather files; taxi files skipped.
- [ ] **Step 5:** Commit `feat: add resilient monthly ingest`.

### Task 3: Silver models

**Files:** Create the dbt config, `dbt/models/silver/{stg_trips,stg_weather,rejected_trips}.sql`, `dbt/models/silver/schema.yml`, `tests/conftest.py`, `tests/test_models.py`.

**Interfaces:**
- Consumes: Task 2 file names, read from dbt var `raw_dir`. Database path comes from env var `DUCKDB_PATH`.
- Produces `stg_trips`: `trip_id, source_month, vendor_id, pickup_at, dropoff_at, pickup_zone_id, dropoff_zone_id, passenger_count, payment_type, trip_distance, fare_amount, tip_amount, total_amount, duration_min, reject_reason`
- Produces `stg_weather`: `local_hour, temperature_c, precipitation_mm, snowfall_cm`, unique on `local_hour`
- Produces `rejected_trips`: `stg_trips` rows with a reject reason
- Produces the pytest fixture `built_db`: path to a database built from the fixture files

**Decisions:** all models are tables. Deduplicate on all source columns before renaming. `source_month` comes from the file name. Money is `decimal(10,2)`. Reject rules and their order are in the spec. `duration_min` is the difference after converting both times from `America/New_York`. Take each hour's precipitation and snowfall from the next UTC reading, because they cover the preceding hour; temperature is not shifted. Then average weather readings that share a local hour. Weather glob: `weather_????-??.json`.

**Fixture data:** three zones (1 Newark, 264, 265) plus zones 100 and 200 in different boroughs. Weather is dry except 3.0 mm in the 2024-03-10 08:00 UTC reading, which covers 03:00 to 04:00 local time. Trips use distinct pickup times unless stated:

| Row | Content |
|---|---|
| A, B | Normal trip at 2024-03-10 03:30, total 15; B is an exact copy |
| C, D | D total 20; C is its refund, -20 |
| E, E2 | E total 30; E2 is a partial refund, -25 |
| F | Negative total with no match |
| G, H, I | Dropoff before pickup; zero duration; pickup in 2002 |
| J | NULL zones and NULL passenger count |
| K | Fare -1, total 3 |
| L, M | 7 hours; 150 miles in 5 hours |
| N, O | Zero distance and zero fare, from 2024-03-10 01:50 to 03:05; 10 miles in 5 minutes |
| P | In the 2024-11 file, pickup 2024-11-03 01:30 |

- [ ] **Step 1:** Write the fixture and failing tests:
  - `test_row_accounting`: 17 raw, 1 duplicate, 6 rejected, 10 kept.
  - `test_reject_reasons`: `negative_total` 3, the other three reasons 1 each.
  - `test_null_zone_becomes_unknown`: J has both zones 264 and no reject reason.
  - `test_weather_is_local_time`: 2024-03-10 03:00 has 3.0 mm, 04:00 has none, and 02:00 does not exist.
  - `test_duration_across_clock_change`: N lasts 15 minutes.
- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_models.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement the models. Add `unique` and `not_null` on `stg_weather.local_hour`, and `accepted_values` on `rejected_trips.reject_reason`.
- [ ] **Step 4:** Run again. Expected: 5 passed.
- [ ] **Step 5:** Commit `feat: add silver cleaning models`.

### Task 4: Gold models and data checks

**Files:** Create `dbt/models/gold/{dim_zone,dim_hour,fct_trips,trips_enriched,mart_hourly_demand}.sql`, `dbt/models/gold/schema.yml`, `dbt/tests/{assert_rows_reconcile,assert_trip_rules}.sql`. Modify `tests/test_models.py`.

**Interfaces:**
- Consumes: Task 3 models.
- `dim_zone`: `zone_id, borough, zone_name, service_zone`
- `dim_hour`: `hour_start, date_day, hour_of_day, day_of_week, is_weekend, temperature_c, precipitation_mm, snowfall_cm, weather_condition`
- `fct_trips`: kept-trip columns plus `pickup_hour, refund_amount, net_revenue` and the seven flags named in the spec
- `trips_enriched` (view): `fct_trips` plus `pickup_borough, pickup_zone, dropoff_borough, dropoff_zone` and the weather columns
- `mart_hourly_demand`: `pickup_borough, pickup_hour, weather_condition, temperature_c, trip_count, avg_fare, avg_duration_min, avg_distance_mi, total_revenue`

**Decisions:**
- `dim_hour` holds only local hours in the loaded months. Conditions are `snow`, `heavy_rain`, `rain`, `dry`, or `unknown` when a reading is missing.
- Sum refunds per five-column match key. If several kept trips share a key, apply the refund only to the lowest `trip_id`. `net_revenue = total_amount + refund_amount`; refund defaults to 0.
- The mart is every borough x every hour. Empty hours have `trip_count` 0, `total_revenue` 0 and NULL averages. Averages follow the spec's exclusions; revenue includes every kept trip.

- [ ] **Step 1:** Add failing tests:
  - `test_refunds_net_against_original`: D nets 0, E nets 5; both have `is_refunded`.
  - `test_flags`: K negative fare; L duration only; M distance only; N zero distance and zero fare; O both outlier flags; J missing passenger info.
  - `test_trip_gets_correct_weather`: A is `heavy_rain`.
  - `test_repeated_november_hour`: `dim_hour` has 1,463 rows, all unique; P appears once in `trips_enriched`.
  - `test_mart_matches_fact`: the mart's trip count and revenue equal those of `fct_trips`; its row count is boroughs x hours.
- [ ] **Step 2:** Run the file. Expected: the 5 new tests FAIL.
- [ ] **Step 3:** Implement the models and dbt checks:
  - `unique` + `not_null`: `trip_id`, `zone_id`, `hour_start`.
  - `relationships`: both trip zones to `dim_zone`; `pickup_hour` to `dim_hour`.
  - `assert_trip_rules`: returns trips with distance < 0, dropoff <= pickup, total < 0, or pickup outside `source_month`.
  - `assert_rows_reconcile`: returns a row unless raw = kept + rejected + duplicates, with duplicates counted independently from the raw files.
- [ ] **Step 4:** Run the file. Expected: 10 passed.
- [ ] **Step 5:** Commit `feat: add star schema, hourly mart and data checks`.

### Task 5: One-command run, safe swap and run log

**Files:** Modify `pipeline.py`, `Makefile`. Create `tests/test_run.py`.

**Interfaces (produces):**
- `run(months: list[str], raw_dir: Path, db_path: Path, log_path: Path) -> int`: 0 on success, 1 on failure
- CLI: `python pipeline.py --months 2024-01 2024-02 2024-03` (these are the defaults); a malformed month is an argparse error
- Live database `data/warehouse.duckdb`; run log `logs/runs.jsonl`

**Decisions:**
- Build at `data/build/warehouse.duckdb`. The file name must match the live one because the view stores the database name. Delete any old build file first; swap with `os.replace` only when dbt exits 0. Keep a failed build for debugging.
- Run dbt as a subprocess with anonymous usage stats off.
- Every month in `data/raw/` is built, not only the months requested.
- Log fields: `run_id, started_at, months, status, error, ingest_seconds, dbt_seconds, total_seconds, rows_ingested, rows_duplicate, rows_kept, rejected` (by reason), `flagged` (by flag). Failed runs are logged too.

- [ ] **Step 1:** Write failing tests using the fixture files, so nothing is downloaded:
  - `test_rerun_is_identical`: two runs return 0, with the same row count and revenue sum in every gold table.
  - `test_failed_check_keeps_previous_database`: after a good run, add a trip with zone 999; the next run returns 1, the live file's bytes are unchanged, and the last log line has `status` `failed`.
  - `test_run_log_counts`: 17 ingested, 1 duplicate, 10 kept, 6 rejected in total.
- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_run.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `run`, the CLI and `make run` / `make test`. Run all tests. Expected: 18 passed.
- [ ] **Step 4:** Run `make run` on the real data. Expected: exit 0; 9,554,778 ingested; 1 duplicate; 118,741 rejected; 9,436,036 kept; 101,619 refunded; 21,011 negative fare; 2,438 zero fare; 2,183 rows in `dim_hour`; 17,464 in the mart. Investigate any difference; do not adjust the expected number to match.
- [ ] **Step 5:** Commit `feat: add single-command run with safe swap and run log`.

### Task 6: Weather impact analysis

**Files:** Create `notebooks/02_weather_impact.ipynb`. Modify `Makefile` (`make eda` executes both notebooks in place).

**Interfaces:** consumes the live database, opened read-only.

- [ ] **Step 1:** Leave out January 1, January 15 and February 19, 2024 (public holidays). For each weekday and hour that has both, divide the condition's average by the dry average, then weight by the condition's number of hours. Report demand, duration and revenue, each with its number of hours, beside the raw averages. Break demand down by borough, and check that results hold within each month, because demand rises from January to March.
- [ ] **Step 2:** Write a short summary using only numbers shown in the notebook. State that three winter months show association, not cause.
- [ ] **Step 3:** Run `make eda`. Expected: exit 0, no error cells. Inspect every chart. Commit `feat: add weather impact analysis`.

### Task 7: README, project skill and clean-machine check

**Files:** Modify `README.md`, `.claude/skills/taxi-pipeline/SKILL.md`.

- [ ] **Step 1:** Finalise the README, removing the in-progress wording. It must cover: Mermaid data-flow diagram; setup, run and test commands; table guide; cleaning rules with counts and reasons; key EDA findings; tooling rationale; what breaks at 10 billion rows and in near-real-time; schema evolution; late-arriving data; what was skipped and why.
- [ ] **Step 2:** Finalise the skill by adding the make commands, where data and logs live, how to add a month, how to add a cleaning rule (model, fixture row, test, README count), and how to investigate a failed run. Link to the README instead of repeating it. Run every command it names.
- [ ] **Step 3:** Commit `docs: finalise README and project skill`, so the clone below includes them.
- [ ] **Step 4:** Clone the branch into a scratch folder. Run `make setup`, `make test`, `make run` twice with real downloads, then `make eda`. Expected: all succeed, and both log lines have identical counts. Fix and commit anything this turns up.
