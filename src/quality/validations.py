"""Automated checks: Pandera schemas on silver, SQL assertions on gold."""
import logging

import duckdb
import pandera.polars as pa
import polars as pl

from src.utils.config import Config
from src.utils.db import query

log = logging.getLogger("quality")
CATEGORIES = ["Clear", "Rainy", "Heavy rain", "Snowy", "Unknown"]


def trip_schema(month: str) -> pa.DataFrameSchema:
    required = {name: pa.Column(nullable=False) for name in
                ["vendor_id", "pickup_at", "dropoff_at", "pickup_at_utc", "dropoff_at_utc", "fare_amount"]}
    return pa.DataFrameSchema(required | {
        "source_row": pa.Column(unique=True),
        "source_month": pa.Column(pl.String, pa.Check.eq(month)),
        "trip_distance_mi": pa.Column(pl.Float64, pa.Check.ge(0)),
        "duration_min": pa.Column(pl.Float64, pa.Check.gt(0)),
        "total_amount": pa.Column(pl.Float64, pa.Check.ge(0)),
        "refund_amount": pa.Column(pl.Float64, pa.Check.le(0)),
        "pickup_zone_id": pa.Column(pl.Int32, pa.Check.in_range(1, 265)),
        "dropoff_zone_id": pa.Column(pl.Int32, pa.Check.in_range(1, 265)),
        "passenger_count": pa.Column(pl.Int16, nullable=True)})


WEATHER_SCHEMA = pa.DataFrameSchema({
    "hour_utc": pa.Column(unique=True),
    "temperature_c": pa.Column(pl.Float64, pa.Check.in_range(-40, 50), nullable=True),
    "precipitation_mm": pa.Column(pl.Float64, pa.Check.ge(0), nullable=True),
    "snowfall_cm": pa.Column(pl.Float64, pa.Check.ge(0), nullable=True),
    "weather_category": pa.Column(pl.String, pa.Check.isin(CATEGORIES))})

ZONE_SCHEMA = pa.DataFrameSchema({
    "zone_id": pa.Column(pl.Int32, unique=True), "borough": pa.Column(pl.String), "zone_name": pa.Column(pl.String)})


def check_schema(frame: pl.DataFrame, schema: pa.DataFrameSchema, name: str) -> dict:
    try:
        schema.validate(frame, lazy=True)
        failing, detail = 0, ""
    except pa.errors.SchemaErrors as error:
        failing = error.failure_cases.height
        detail = str(error.failure_cases.select("column", "check").unique().rows())
    return {"layer": "silver", "category": "schema", "check": name, "failing_rows": failing, "passed": not failing,
            "detail": detail}


def validate_silver(cfg: Config) -> list[dict]:
    results = [check_schema(pl.read_parquet(cfg.silver_zones), ZONE_SCHEMA, "zones match schema")]
    for month in cfg.months:
        columns = list(trip_schema(month).columns)
        trips = pl.read_parquet(cfg.silver("taxi", month), columns=columns)
        results.append(check_schema(trips, trip_schema(month), f"trips {month} match schema"))
        results.append(check_schema(pl.read_parquet(cfg.silver("weather", month)), WEATHER_SCHEMA,
                                    f"weather {month} matches schema"))
        raw, rejected = (pl.scan_parquet(p).select(pl.len()).collect().item()
                         for p in (cfg.bronze_taxi(month), cfg.silver("taxi_rejected", month)))
        gap = abs(raw - trips.height - rejected)
        results.append({"layer": "silver", "category": "reconciliation", "passed": gap == 0, "failing_rows": gap,
                        "check": f"{month}: bronze rows = kept + rejected", "detail": ""})
    log_results(results)
    return results


# Each query returns the number of violations; 0 passes.
GOLD_CHECKS = [
    ("uniqueness", "fact_trips.trip_key is unique", "select count(*) - count(distinct trip_key) from fact_trips"),
    ("uniqueness", "dim_zone.zone_id is unique", "select count(*) - count(distinct zone_id) from dim_zone"),
    ("uniqueness", "dim_date.date_key is unique", "select count(*) - count(distinct date_key) from dim_date"),
    ("uniqueness", "dim_hour.hour_key is unique", "select count(*) - count(distinct hour_key) from dim_hour"),
    ("uniqueness", "dim_weather.weather_key is unique", "select count(*) - count(distinct weather_key) from dim_weather"),
    ("uniqueness", "agg_hourly_demand has one row per borough and hour",
     "select count(*) - count(distinct (borough, weather_key)) from agg_hourly_demand"),
    ("completeness", "required fact columns are not null",
     """select count(*) from fact_trips where trip_key is null or pickup_at is null or dropoff_at is null
        or pickup_zone_id is null or dropoff_zone_id is null or date_key is null or hour_key is null
        or weather_key is null or fare_amount is null or total_amount is null or net_revenue is null"""),
    ("completeness", "agg_hourly_demand covers every borough and hour",
     """select abs(count(*) - (select count(*) from dim_weather) * (select count(distinct borough) from dim_zone))
        from agg_hourly_demand"""),
    ("referential integrity", "pickup zone exists in dim_zone",
     "select count(*) from fact_trips anti join dim_zone on zone_id = pickup_zone_id"),
    ("referential integrity", "drop-off zone exists in dim_zone",
     "select count(*) from fact_trips anti join dim_zone on zone_id = dropoff_zone_id"),
    ("referential integrity", "date exists in dim_date", "select count(*) from fact_trips anti join dim_date using (date_key)"),
    ("referential integrity", "hour exists in dim_hour", "select count(*) from fact_trips anti join dim_hour using (hour_key)"),
    ("referential integrity", "weather hour exists in dim_weather",
     "select count(*) from fact_trips anti join dim_weather using (weather_key)"),
    ("referential integrity", "payment type exists in dim_payment_type",
     "select count(*) from fact_trips anti join dim_payment_type using (payment_type_id)"),
    ("business rule", "trip distance is not negative", "select count(*) from fact_trips where trip_distance_mi < 0"),
    ("business rule", "total amount is not negative", "select count(*) from fact_trips where total_amount < 0"),
    ("business rule", "duration is positive", "select count(*) from fact_trips where duration_min <= 0"),
    ("business rule", "pickup falls in the source month",
     "select count(*) from fact_trips where strftime(pickup_at, '%Y-%m') <> source_month"),
    ("business rule", "weather is joined on the pickup's own New York hour",
     """select count(*) from fact_trips join dim_weather using (weather_key)
        where date_trunc('hour', pickup_at) <> hour_local"""),
    ("reconciliation", "aggregate trip count equals fact trip count",
     "select abs((select sum(trip_count) from agg_hourly_demand) - (select count(*) from fact_trips))"),
    ("reconciliation", "aggregate revenue equals fact revenue",
     "select ceil(abs((select sum(total_revenue) from agg_hourly_demand) - (select sum(net_revenue) from fact_trips)))"),
    ("reconciliation", "enriched view has one row per trip",
     "select abs((select count(*) from trips_enriched) - (select count(*) from fact_trips))")]


def validate_gold(con: duckdb.DuckDBPyConnection, cfg: Config) -> list[dict]:
    results = []
    eligible = sum(pl.scan_parquet(cfg.silver("taxi", m)).select(pl.len()).collect().item() for m in cfg.months)
    checks = GOLD_CHECKS + [("reconciliation", "fact rows equal eligible silver rows",
                             f"select abs(count(*) - {eligible}) from fact_trips")]
    for category, name, sql in checks:
        failing = int(query(con, sql).item() or 0)
        results.append({"layer": "gold", "category": category, "check": name, "failing_rows": failing,
                        "passed": failing == 0, "detail": ""})
    log_results(results)
    return results


def failures(results: list[dict]) -> list[dict]:
    return [r for r in results if not r["passed"]]


def log_results(results: list[dict]) -> None:
    for r in failures(results):
        log.error("FAILED %s: %s rows %s", r["check"], r["failing_rows"], r["detail"])
    log.info("%d of %d checks passed", len(results) - len(failures(results)), len(results))
