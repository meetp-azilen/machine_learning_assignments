"""Bronze: monthly TLC Yellow Taxi Parquet files."""
from pathlib import Path

import polars as pl

from src.ingestion.download import Manifest, fetch
from src.utils.config import Config

REQUIRED = {"VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count", "trip_distance",
            "PULocationID", "DOLocationID", "payment_type", "fare_amount", "tip_amount", "total_amount"}


def validate_taxi(path: Path) -> int:
    scan = pl.scan_parquet(path)
    missing = REQUIRED - set(scan.collect_schema())
    if missing:
        raise ValueError(f"missing columns {sorted(missing)}")
    rows = scan.select(pl.len()).collect().item()
    if not rows:
        raise ValueError("file has no rows")
    return rows


def ingest_taxi(cfg: Config, manifest: Manifest, month: str) -> bool:
    return fetch(manifest, "taxi", cfg["sources"]["taxi_url"].format(month=month), cfg.bronze_taxi(month),
                 validate_taxi, cfg["http"])
