import json
from datetime import date, datetime, timedelta

import polars as pl
import pytest

from src.eda.statistical_analysis import matched_comparison
from src.pipeline import execute
from src.quality.validations import WEATHER_SCHEMA, check_schema, trip_schema
from src.utils.db import connect, query
from tests.conftest import MARCH, trip


@pytest.fixture
def warehouse(cfg, sources):
    for stage in ("ingest", "transform", "gold"):
        assert execute(stage, cfg) == 0
    with connect(cfg.path("warehouse"), read_only=True) as con:
        yield con


def test_star_schema(warehouse):
    rain = query(warehouse, "select weather_category, precipitation_mm, pickup_borough, dropoff_borough from trips_enriched where pickup_at = '2024-03-10 03:30'")
    assert rain.row(0) == ("Heavy rain", 3.0, "Manhattan", "Bronx")
    unknown = query(warehouse, "select pickup_borough, payment_type from trips_enriched where pickup_zone_id = 264")
    assert unknown.row(0) == ("Unknown", "Flex Fare")
    assert query(warehouse, "select is_peak_hour, time_of_day from dim_hour where hour_key = 18").row(0) == (True, "Evening")
    assert query(warehouse, "select is_weekend, day_name from dim_date where date_key = 20240310").row(0) == (True, "Sunday")


def test_late_refund_is_netted_against_the_earlier_month(warehouse):
    row = query(warehouse, "select net_revenue, is_refunded from fact_trips where pickup_at = '2024-02-29 23:50'").row(0)
    assert row == (0.0, True)


def test_trip_key_is_repeatable_and_unique(warehouse):
    keys = query(warehouse, """select count(*) as n, count(distinct trip_key) as keys, count(*) filter (length(trip_key) = 32) as valid from fact_trips""").row(0)
    assert keys[0] == keys[1] == keys[2] > 0


def test_aggregate_matches_hand_calculation_and_fact(warehouse):
    row = query(warehouse, """select trip_count, avg_fare, total_revenue, avg_distance_mi, avg_duration_min from agg_hourly_demand
                              where borough = 'Manhattan' and hour_local = '2024-03-08 09:00'""").row(0)
    assert row == (1, 10.0, 13.5, None, None)  # the only trip is too fast, so it counts for demand but not for distance or duration
    empty = query(warehouse, "select trip_count, total_revenue, avg_fare from agg_hourly_demand where borough = 'Bronx' limit 1").row(0)
    assert empty == (0, 0.0, None)
    agg, fact = (query(warehouse, sql).row(0) for sql in ("select sum(trip_count), sum(total_revenue) from agg_hourly_demand", "select count(*), sum(net_revenue) from fact_trips"))
    assert agg == fact


def test_forecast_features_use_only_the_past(warehouse):
    row = query(warehouse, """select target_trip_count, trips_lag_1h, trips_mean_prev_24h from forecast_features_hourly
                              where borough = 'Manhattan' and hour_local = '2024-03-08 09:00'""").row(0)
    assert row == (1, 1, pytest.approx(4 / 24))  # Mar 7 at 10, 11 and 12, and Mar 8 at 8


def test_schemas_catch_bad_rows():
    row = {"vendor_id": 1, "pickup_at": datetime(2024, 3, 1), "dropoff_at": datetime(2024, 3, 1), "pickup_at_utc": datetime(2024, 3, 1), "dropoff_at_utc": datetime(2024, 3, 1),
           "fare_amount": 5.0, "source_row": 1, "source_month": "2024-03", "trip_distance_mi": 1.0, "duration_min": 5.0, "total_amount": 5.0, "refund_amount": 0.0,
           "pickup_zone_id": 1, "dropoff_zone_id": 1, "passenger_count": 1}
    types = {"pickup_zone_id": pl.Int32, "dropoff_zone_id": pl.Int32, "passenger_count": pl.Int16}
    good = pl.DataFrame([row]).cast(types)
    assert check_schema(good, trip_schema("2024-03"), "trips")["passed"]
    for change in ({"trip_distance_mi": -1.0}, {"pickup_zone_id": 999}, {"duration_min": 0.0}, {"source_month": "2024-02"}, {"fare_amount": None}):
        assert not check_schema(pl.DataFrame([row | change], schema=good.schema), trip_schema("2024-03"), "trips")["passed"], change
    assert not check_schema(pl.concat([good, good]), trip_schema("2024-03"), "trips")["passed"]
    assert not check_schema(pl.DataFrame({"hour_utc": [1], "temperature_c": [99.0], "precipitation_mm": [0.0], "snowfall_cm": [0.0], "weather_category": ["Clear"]}), WEATHER_SCHEMA, "w")["passed"]


def test_failed_check_keeps_the_previous_database(cfg, sources, warehouse):
    warehouse.close()
    before = cfg.path("warehouse").read_bytes()
    sources.taxi["2024-03"] = MARCH + [trip("2024-03-20 08:00:00", PULocationID=77)]  # in range, but not in the zone lookup
    cfg.bronze_taxi("2024-03").unlink()
    assert [execute(s, cfg) for s in ("ingest", "transform", "gold")] == [0, 0, 1]
    assert cfg.path("warehouse").read_bytes() == before
    assert [p.name for p in cfg.path("warehouse").parent.iterdir()] == ["warehouse.duckdb"]
    record = json.loads((cfg.path("logs") / "pipeline_runs.jsonl").read_text().splitlines()[-1])
    assert record["status"] == "failed" and "pickup zone exists in dim_zone" in record["error"]


def test_matched_comparison_removes_confounding():
    """Rain adds 20% here, but falls mostly in busy hours, so the raw difference is far larger."""
    rows = []
    for d in range(56):
        day = date(2024, 1, 1) + timedelta(days=d)
        for hour, base in [(3, 100), (18, 1000)]:
            wet = d % 4 == 0 if hour == 18 else d % 28 == 0
            rows.append({"hour_local": datetime(day.year, day.month, day.day, hour), "full_date": day, "month": day.month, "day_of_week": day.isoweekday(), "hour_key": hour,
                         "is_holiday": False, "weather_category": "Rainy" if wet else "Clear", "trips": base * (1.2 if wet else 1.0)})
    hours = pl.DataFrame(rows)
    means = dict(hours.group_by("weather_category").agg(pl.col("trips").mean()).iter_rows())
    assert means["Rainy"] / means["Clear"] > 1.5
    result = matched_comparison(hours, ["trips"], draws=50).row(0, named=True)
    assert result["effect"] == pytest.approx(0.2) and result["low"] == pytest.approx(0.2)
