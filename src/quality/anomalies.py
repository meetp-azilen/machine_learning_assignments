"""What was wrong with the source trips, and what happened to each affected row."""
from dataclasses import dataclass

import duckdb
import polars as pl

from src.utils.config import Config
from src.utils.db import connect, query


@dataclass
class Anomaly:
    name: str
    treatment: str  # Rejected or Flagged
    condition: str  # SQL over all_rows, the kept and rejected rows together
    reason: str
    recommendation: str


def _rejected(name, rule, reason, recommendation):
    return Anomaly(name, "Rejected", f"reject_reason = '{rule}'", reason, recommendation)


def _flagged(name, condition, reason, recommendation):
    return Anomaly(name, "Flagged", f"reject_reason is null and ({condition})", reason, recommendation)


def catalogue(cfg: Config) -> list[Anomaly]:
    t = cfg["thresholds"]
    return [
        _rejected("Negative total", "negative_total", "Refunds and voids, not separate trips",
                  "Remove the row and subtract it from the matching trip's revenue"),
        _rejected("Drop-off before pickup", "end_before_start", "Impossible order of events", "Remove"),
        _rejected("Zero duration", "zero_duration", "No measurable trip took place", "Remove"),
        _rejected("Pickup outside the file's month", "wrong_month", "Late records and broken clocks",
                  "Remove, so that each month depends on one file only"),
        _rejected("Exact duplicate", "exact_duplicate", "Every source column repeats an earlier row", "Keep the first copy"),
        _rejected("Missing timestamp, distance, fare or total", "missing_required_value", "The trip cannot be measured", "Remove"),
        _rejected("Negative distance", "negative_distance", "Impossible measurement", "Remove"),
        _flagged("Refunded trip", "is_refunded", "A matching negative row exists",
                 "Count the trip, net the refund, leave out of average fare"),
        _flagged("Negative fare, non-negative total", "is_negative_fare", "Recording problem in one payment type",
                 "Leave out of average fare"),
        _flagged("Zero fare", "is_zero_fare", "No charge recorded for the ride", "Leave out of average fare"),
        _flagged(f"Fare over ${t['extreme_fare']}", "is_extreme_fare", "Unusual, but long trips can cost this much",
                 "Keep in averages; read small-group averages with the trip count"),
        _flagged(f"Longer than {t['max_duration_min'] / 60:g} hours", f"duration_min > {t['max_duration_min']}",
                 "Usually a meter left running", "Leave out of average duration"),
        _flagged(f"Longer than {t['max_distance_mi']} miles", f"trip_distance_mi > {t['max_distance_mi']}",
                 "Beyond a normal taxi trip", "Leave out of average distance"),
        _flagged(f"Faster than {t['max_speed_mph']} mph", f"avg_speed_mph > {t['max_speed_mph']}",
                 "Distance or time must be wrong", "Leave out of average distance and duration"),
        _flagged("Zero distance", "is_zero_distance", "Distance missing, or a false start", "Leave out of average distance"),
        _flagged("Missing passenger count", "is_missing_passenger_info", "Not supplied for Flex Fare trips",
                 "Keep empty; imputing or dropping would bias demand"),
        _flagged(f"Passenger count of 0 or over {t['max_passengers']}", "is_invalid_passenger_count",
                 "Typed in by the driver and not plausible", "Keep the trip; do not use its passenger count"),
        _flagged("Unknown pickup or drop-off zone", "pickup_zone_id = 264 or dropoff_zone_id = 264",
                 "TLC's code for an unknown location", "Keep as the Unknown zone"),
    ]


def open_silver(cfg: Config) -> duckdb.DuckDBPyConnection:
    """In-memory connection with all_rows: every bronze row once, kept or rejected."""
    con = connect()
    kept, rejected = ("[" + ",".join(f"'{cfg.silver(d, m)}'" for m in cfg.months) + "]" for d in ("taxi", "taxi_rejected"))
    con.execute(f"""create view all_rows as select * from read_parquet({kept})
                    union all by name select * from read_parquet({rejected})""")
    con.execute("set timezone = 'UTC'")
    return con


def anomaly_summary(con: duckdb.DuckDBPyConnection, cfg: Config) -> pl.DataFrame:
    anomalies = catalogue(cfg)
    counts = query(con, "select count(*), " + ", ".join(
        f"count(*) filter ({a.condition}) as a{i}" for i, a in enumerate(anomalies)) + " from all_rows").row(0)
    return pl.DataFrame([{
        "anomaly": a.name, "treatment": a.treatment, "rows": n, "percent_of_rows": 100 * n / counts[0],
        "rows_rejected": n if a.treatment == "Rejected" else 0, "rows_kept_and_flagged": n if a.treatment == "Flagged" else 0,
        "why_it_is_anomalous": a.reason, "recommended_treatment": a.recommendation}
        for a, n in zip(anomalies, counts[1:])])


def anomaly_examples(con: duckdb.DuckDBPyConnection, cfg: Config, each: int = 2) -> pl.DataFrame:
    """The first rows of each anomaly in file order, so the choice is repeatable."""
    selects = [f"""(select {i} as n, '{a.name.replace("'", "''")}' as anomaly, source_month, source_row, vendor_id,
                   pickup_at::varchar as pickup_at, dropoff_at::varchar as dropoff_at, duration_min, trip_distance_mi,
                   passenger_count, fare_amount, total_amount from all_rows where {a.condition}
                   order by source_month, source_row limit {each})""" for i, a in enumerate(catalogue(cfg))]
    return query(con, " union all ".join(selects) + " order by n, source_month, source_row").drop("n")


def before_and_after(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """The same statistics on raw rows, kept rows, and kept rows that count towards each average."""
    def stats(label, where, fare="true", duration="true", distance="true"):
        return f"""select '{label}' as rows_used, count(*) as rows, sum(total_amount) as sum_of_total_amount,
            avg(fare_amount) filter ({fare}) as mean_fare, median(fare_amount) filter ({fare}) as median_fare,
            avg(duration_min) filter ({duration}) as mean_duration_min, max(duration_min) filter ({duration}) as max_duration_min,
            avg(trip_distance_mi) filter ({distance}) as mean_distance_mi,
            max(trip_distance_mi) filter ({distance}) as max_distance_mi from all_rows where {where}"""
    kept = "reject_reason is null"
    return query(con, " union all ".join([
        stats("1. Raw", "true"), stats("2. Kept", kept),
        stats("3. Kept, averages without flagged rows", kept, "fare_amount > 0 and not is_refunded",
              "not is_duration_outlier", "not is_distance_outlier and not is_zero_distance")]) + " order by 1")


def refund_summary(con: duckdb.DuckDBPyConnection) -> dict:
    return query(con, """select -sum(refund_amount) as netted,
        -sum(total_amount) filter (reject_reason = 'negative_total') as all_refunds,
        sum(net_revenue) as net_revenue from all_rows""").row(0, named=True)
