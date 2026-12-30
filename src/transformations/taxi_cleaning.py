"""Silver: clean one month of trips.

Every raw row ends up in exactly one of two datasets:
  taxi            kept trips, with flags on the suspicious ones
  taxi_rejected   removed rows, each with the first rule it met
A third dataset, taxi_flagged, lists the flags raised for each kept trip.
All three carry source_row, the row's position in the bronze file.
"""
import logging

import polars as pl

from src.utils.config import NY, Config
from src.utils.db import write_parquet

log = logging.getLogger("silver.taxi")

COLUMNS = {
    "vendorid": ("vendor_id", pl.Int16), "tpep_pickup_datetime": ("pickup_at", pl.Datetime("us")),
    "tpep_dropoff_datetime": ("dropoff_at", pl.Datetime("us")), "passenger_count": ("passenger_count", pl.Int16),
    "trip_distance": ("trip_distance_mi", pl.Float64), "ratecodeid": ("rate_code_id", pl.Int16),
    "store_and_fwd_flag": ("store_and_fwd_flag", pl.String), "pulocationid": ("pickup_zone_id", pl.Int32),
    "dolocationid": ("dropoff_zone_id", pl.Int32), "payment_type": ("payment_type_id", pl.Int16),
    "fare_amount": ("fare_amount", pl.Float64), "extra": ("extra", pl.Float64), "mta_tax": ("mta_tax", pl.Float64),
    "tip_amount": ("tip_amount", pl.Float64), "tolls_amount": ("tolls_amount", pl.Float64),
    "improvement_surcharge": ("improvement_surcharge", pl.Float64), "total_amount": ("total_amount", pl.Float64),
    "congestion_surcharge": ("congestion_surcharge", pl.Float64), "airport_fee": ("airport_fee", pl.Float64)}
OPTIONAL = {"congestion_surcharge", "airport_fee"}
UNKNOWN_ZONE = 264
TRIP_IDENTITY = ["vendor_id", "pickup_at", "dropoff_at", "pickup_zone_id", "dropoff_zone_id"]
FLAGS = ["is_refunded", "is_negative_fare", "is_zero_fare", "is_extreme_fare", "is_duration_outlier",
         "is_distance_outlier", "is_zero_distance", "is_missing_passenger_info", "is_invalid_passenger_count"]


def standardise(raw: pl.DataFrame) -> pl.DataFrame:
    """Snake-case names and fixed types. New source columns are ignored with a warning; missing ones stop the run."""
    raw = raw.rename({name: name.lower() for name in raw.columns})
    unknown = set(raw.columns) - set(COLUMNS)
    if unknown:
        log.warning("ignoring new source columns: %s", sorted(unknown))
    missing = {c for c in COLUMNS if c not in raw.columns} - OPTIONAL
    if missing:
        raise ValueError(f"source is missing required columns: {sorted(missing)}")
    return raw.select(
        (pl.col(source) if source in raw.columns else pl.lit(None)).cast(dtype).alias(name)
        for source, (name, dtype) in COLUMNS.items()).with_row_index("source_row")


def local_to_utc(column: str, ambiguous: str = "earliest") -> pl.Expr:
    """New York wall-clock time to UTC. A time skipped by the spring clock change is moved an hour on."""
    def convert(expr):
        return expr.dt.replace_time_zone(NY, ambiguous=ambiguous, non_existent="null").dt.convert_time_zone("UTC")
    return pl.coalesce(convert(pl.col(column)), convert(pl.col(column).dt.offset_by("1h")))


def add_time_columns(trips: pl.DataFrame) -> pl.DataFrame:
    """UTC timestamps, true elapsed duration, and speed."""
    return trips.with_columns(
        pickup_at_utc=local_to_utc("pickup_at"), dropoff_at_utc=local_to_utc("dropoff_at")
    ).with_columns(
        # 1 am happens twice in November: if the first reading puts drop-off before pickup, use the second.
        dropoff_at_utc=pl.when(pl.col("dropoff_at_utc") < pl.col("pickup_at_utc"))
        .then(local_to_utc("dropoff_at", "latest")).otherwise(pl.col("dropoff_at_utc"))
    ).with_columns(
        duration_min=(pl.col("dropoff_at_utc") - pl.col("pickup_at_utc")).dt.total_seconds() / 60,
        pickup_hour_utc=pl.col("pickup_at_utc").dt.truncate("1h"),
    ).with_columns(
        avg_speed_mph=pl.when(pl.col("duration_min") > 0)
        .then(pl.col("trip_distance_mi") / (pl.col("duration_min") / 60)))


def add_reject_reason(trips: pl.DataFrame, month: str) -> pl.DataFrame:
    """The first matching rule wins, so each removed row has exactly one reason."""
    source_columns = [name for name, _ in COLUMNS.values()]
    required = ["pickup_at", "dropoff_at", "total_amount", "trip_distance_mi", "fare_amount"]
    return trips.with_columns(reject_reason=(
        pl.when(~pl.struct(source_columns).is_first_distinct()).then(pl.lit("exact_duplicate"))
        .when(pl.any_horizontal(pl.col(required).is_null())).then(pl.lit("missing_required_value"))
        .when(pl.col("total_amount") < 0).then(pl.lit("negative_total"))
        .when(pl.col("duration_min") < 0).then(pl.lit("end_before_start"))
        .when(pl.col("duration_min") == 0).then(pl.lit("zero_duration"))
        .when(pl.col("pickup_at").dt.strftime("%Y-%m") != month).then(pl.lit("wrong_month"))
        .when(pl.col("trip_distance_mi") < 0).then(pl.lit("negative_distance"))))


def refund_totals(negative_rows: pl.DataFrame) -> pl.DataFrame:
    """One row per refunded trip, from raw rows with a negative total. Exact duplicates count once."""
    return (standardise(negative_rows).drop("source_row").unique()
            .with_columns(pl.col("pickup_zone_id", "dropoff_zone_id").fill_null(UNKNOWN_ZONE))
            .group_by(TRIP_IDENTITY).agg(refund_amount=pl.col("total_amount").sum()))


def load_refunds(cfg: Config) -> pl.DataFrame:
    """Refunds from every configured month: one can arrive in a later file than its trip."""
    files = [cfg.bronze_taxi(m) for m in cfg.months if cfg.bronze_taxi(m).exists()]
    return pl.concat(refund_totals(pl.scan_parquet(f).filter(pl.col("total_amount") < 0).collect()) for f in files
                     ).group_by(TRIP_IDENTITY).agg(pl.col("refund_amount").sum())


def net_refunds(kept: pl.DataFrame, refunds: pl.DataFrame) -> pl.DataFrame:
    """Subtract each refund (a negative row with the same vendor, times and zones) from its original trip."""
    first_match = pl.int_range(pl.len()).over(TRIP_IDENTITY) == 0  # net a refund once, even if two trips share a key
    return (kept.join(refunds, on=TRIP_IDENTITY, how="left", maintain_order="left")
            .with_columns(refund_amount=pl.when(first_match).then(pl.col("refund_amount")).fill_null(0.0))
            .with_columns(net_revenue=pl.col("total_amount") + pl.col("refund_amount")))


def add_flags(kept: pl.DataFrame, limits: dict) -> pl.DataFrame:
    too_fast = (pl.col("avg_speed_mph") > limits["max_speed_mph"]).fill_null(False)
    return kept.with_columns(
        is_refunded=pl.col("refund_amount") < 0,
        is_negative_fare=pl.col("fare_amount") < 0,
        is_zero_fare=pl.col("fare_amount") == 0,
        is_extreme_fare=pl.col("fare_amount") > limits["extreme_fare"],
        is_duration_outlier=(pl.col("duration_min") > limits["max_duration_min"]) | too_fast,
        is_distance_outlier=(pl.col("trip_distance_mi") > limits["max_distance_mi"]) | too_fast,
        is_zero_distance=pl.col("trip_distance_mi") == 0,
        is_missing_passenger_info=pl.col("passenger_count").is_null(),
        is_invalid_passenger_count=((pl.col("passenger_count") <= 0)
                                    | (pl.col("passenger_count") > limits["max_passengers"])).fill_null(False))


def clean_trips(raw: pl.DataFrame, month: str, limits: dict, refunds: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (kept, rejected). Their row counts always add up to the raw row count."""
    trips = add_reject_reason(add_time_columns(standardise(raw)), month)
    trips = trips.with_columns(
        pl.lit(month).alias("source_month"), pl.col("pickup_zone_id", "dropoff_zone_id").fill_null(UNKNOWN_ZONE))
    rejected = trips.filter(pl.col("reject_reason").is_not_null())
    kept = trips.filter(pl.col("reject_reason").is_null()).drop("reject_reason")
    return add_flags(net_refunds(kept, refunds), limits), rejected


def flag_list(kept: pl.DataFrame) -> pl.DataFrame:
    """One row per flagged trip with its reasons, pointing back to the bronze row."""
    return kept.filter(pl.any_horizontal(FLAGS)).select(
        "source_month", "source_row",
        flag_reasons=pl.concat_str(
            [pl.when(pl.col(f)).then(pl.lit(f.removeprefix("is_"))) for f in FLAGS], separator=", ", ignore_nulls=True))


def transform_taxi(cfg: Config, month: str, refunds: pl.DataFrame) -> dict:
    source = cfg.bronze_taxi(month)
    if not source.exists():
        raise FileNotFoundError(f"No bronze taxi file for {month}: run `make ingest` first")
    raw = pl.read_parquet(source)
    kept, rejected = clean_trips(raw, month, cfg["thresholds"], refunds)
    flagged = flag_list(kept)
    for dataset, frame in [("taxi", kept), ("taxi_rejected", rejected), ("taxi_flagged", flagged)]:
        write_parquet(frame, cfg.silver(dataset, month))
    counts = {"rows_ingested": raw.height, "rows_transformed": kept.height, "rows_rejected": rejected.height,
              "rows_flagged": flagged.height,
              "rejected_by_reason": dict(rejected["reject_reason"].value_counts().sort("reject_reason").iter_rows())}
    log.info("%s: %s", month, counts)
    return counts
