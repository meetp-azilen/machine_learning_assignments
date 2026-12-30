"""Silver: hourly weather keyed on UTC, with the matching New York hour, and the zone lookup."""
import json
import logging
from datetime import datetime, timedelta

import polars as pl

from src.utils.config import NY, Config, month_bounds
from src.utils.db import write_parquet

log = logging.getLogger("silver.weather")


def parse_weather(payload: dict) -> pl.DataFrame:
    hourly = payload["hourly"]
    return pl.DataFrame({
        "hour_utc": pl.Series(hourly["time"], dtype=pl.String).str.to_datetime("%Y-%m-%dT%H:%M", time_unit="us", time_zone="UTC"),
        "temperature_c": pl.Series(hourly["temperature_2m"], dtype=pl.Float64),
        "precipitation_mm": pl.Series(hourly["precipitation"], dtype=pl.Float64),
        "snowfall_cm": pl.Series(hourly["snowfall"], dtype=pl.Float64)})


def categorise(limits: dict) -> pl.Expr:
    """Snow first, then rain by intensity. A missing reading is Unknown, never assumed to be clear."""
    rain, snow = pl.col("precipitation_mm"), pl.col("snowfall_cm")
    return (pl.when(rain.is_null() | snow.is_null()).then(pl.lit("Unknown"))
            .when(snow > 0).then(pl.lit("Snowy"))
            .when(rain >= limits["heavy_precip_mm"]).then(pl.lit("Heavy rain"))
            .when(rain > 0).then(pl.lit("Rainy"))
            .otherwise(pl.lit("Clear")))


def process_weather(readings: pl.DataFrame, month: str, limits: dict) -> pl.DataFrame:
    """One row for every hour of the New York month.

    Open-Meteo totals rain and snow over the hour BEFORE each timestamp, so the 14:00-15:00 total is in the
    15:00 reading. Temperature is an instant reading and is not shifted.
    """
    readings = readings.unique("hour_utc", keep="last")
    totals = readings.select(pl.col("hour_utc").dt.offset_by("-1h"), "precipitation_mm", "snowfall_cm")
    start, end = (datetime(d.year, d.month, d.day) for d in month_bounds(month))
    local = pl.Series([start, end]).dt.replace_time_zone(NY).dt.convert_time_zone("UTC")
    spine = pl.DataFrame({"hour_utc": pl.datetime_range(local[0], local[1] - timedelta(hours=1), "1h", time_unit="us",
                                                        time_zone="UTC", eager=True)})
    return (spine.join(readings.select("hour_utc", "temperature_c"), on="hour_utc", how="left")
            .join(totals, on="hour_utc", how="left").sort("hour_utc")
            .with_columns(hour_local=pl.col("hour_utc").dt.convert_time_zone(NY).dt.replace_time_zone(None),
                          weather_category=categorise(limits), source_month=pl.lit(month)))


def transform_weather(cfg: Config, month: str) -> int:
    source = cfg.bronze_weather(month)
    if not source.exists():
        raise FileNotFoundError(f"No bronze weather file for {month}: run `make ingest` first")
    weather = process_weather(parse_weather(json.loads(source.read_text())), month, cfg["weather"])
    missing = weather.filter(pl.col("weather_category") == "Unknown").height
    if missing:
        log.warning("%s: %d hours have no weather reading and are marked Unknown", month, missing)
    write_parquet(weather, cfg.silver("weather", month))
    return weather.height


def clean_zones(raw: pl.DataFrame) -> pl.DataFrame:
    """TLC uses 264 for an unknown zone and 265 for outside the city; give both a readable label."""
    zone_id = pl.col("LocationID")
    return raw.select(
        zone_id.cast(pl.Int32).alias("zone_id"),
        pl.when(zone_id == 264).then(pl.lit("Unknown")).when(zone_id == 265).then(pl.lit("Outside NYC"))
        .otherwise(pl.col("Borough")).alias("borough"),
        pl.when(zone_id == 264).then(pl.lit("Unknown")).when(zone_id == 265).then(pl.lit("Outside NYC"))
        .otherwise(pl.col("Zone")).alias("zone_name"),
        pl.col("service_zone")).unique("zone_id", keep="first").sort("zone_id")


def transform_zones(cfg: Config) -> int:
    if not cfg.bronze_zones.exists():
        raise FileNotFoundError("No bronze zone lookup: run `make ingest` first")
    zones = clean_zones(pl.read_csv(cfg.bronze_zones, null_values=[""]))
    write_parquet(zones, cfg.silver_zones)
    return zones.height
