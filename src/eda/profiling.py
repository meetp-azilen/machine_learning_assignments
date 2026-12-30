"""Source-level profiling of the bronze files, before any cleaning, and the data quality sections."""
import json

import polars as pl

from src.eda.common import BLUE, MUTED, Analysis, bars, plt, save_chart
from src.quality.anomalies import anomaly_examples, anomaly_summary, before_and_after, open_silver, refund_summary
from src.transformations.weather_processing import parse_weather
from src.utils.config import Config

TAXI_CATEGORIES = ["VendorID", "payment_type", "passenger_count", "RatecodeID", "store_and_fwd_flag"]


def profile(frame: pl.LazyFrame) -> pl.DataFrame:
    """One row per column. Works a column at a time to keep memory low."""
    rows = []
    for name, dtype in frame.collect_schema().items():
        column = pl.col(name)
        stats = [pl.len().alias("rows"), column.null_count().alias("nulls"), column.drop_nulls().n_unique().alias("unique_values"),
                 column.min().cast(pl.String).alias("min"), column.max().cast(pl.String).alias("max")]
        if dtype.is_numeric():
            stats += [column.mean().alias("mean"), column.std().alias("std")]
            stats += [column.quantile(q).cast(pl.Float64).alias(label) for q, label in
                      [(0.25, "q1"), (0.5, "median"), (0.75, "q3")]]
        rows.append({"column": name, "type": str(dtype)} | frame.select(stats).collect().row(0, named=True))
    return pl.DataFrame(rows, infer_schema_length=None).with_columns(
        null_percent=100 * pl.col("nulls") / pl.col("rows")).select(
        "column", "type", "nulls", "null_percent", "unique_values", "min", "q1", "median", "q3", "max", "mean", "std")


def frequencies(frame: pl.LazyFrame, columns: list[str]) -> pl.DataFrame:
    parts = [frame.group_by(pl.col(c).cast(pl.String).fill_null("(missing)").alias("value")).len("rows").collect()
             .with_columns(pl.lit(c).alias("column")).sort("rows", descending=True).head(10) for c in columns]
    total = frame.select(pl.len()).collect().item()
    return pl.concat(parts).select("column", "value", "rows", percent=100 * pl.col("rows") / total)


def _megabytes(paths) -> float:
    return sum(p.stat().st_size for p in paths) / 1e6


def profile_taxi(cfg: Config) -> Analysis:
    files = [cfg.bronze_taxi(m) for m in cfg.months]
    trips = pl.scan_parquet(files)
    table, counts = profile(trips), frequencies(trips, TAXI_CATEGORIES)
    per_file = pl.DataFrame([{"month": m, "rows": pl.scan_parquet(f).select(pl.len()).collect().item(),
                              "columns": len(pl.scan_parquet(f).collect_schema()), "megabytes": _megabytes([f])}
                             for m, f in zip(cfg.months, files)])
    zone_counts = pl.concat([
        trips.group_by(pl.col(c).alias("location_id")).len("rows").sort("rows", descending=True).head(10).collect()
        .select(pl.lit(c).alias("column"), "location_id", "rows") for c in ["PULocationID", "DOLocationID"]])
    rows = per_file["rows"].sum()
    row = {r["column"]: r for r in table.iter_rows(named=True)}
    missing = table.filter(pl.col("nulls") > 0)
    return Analysis(
        "Taxi trips (bronze)", "What did TLC deliver, and how complete is it?",
        "Every column of the monthly Parquet files profiled as delivered: type, missing values, distinct values, range, "
        "quartiles, mean and spread, plus value counts for the coded columns.",
        [f"{rows:,} rows, {per_file['columns'][0]} columns, {per_file['megabytes'].sum():,.0f} MB across {len(files)} files.",
         f"Pickup timestamps run from {row['tpep_pickup_datetime']['min'][:16]} to {row['tpep_pickup_datetime']['max'][:16]}, "
         "well outside the requested months, so some clocks are wrong.",
         f"{missing.height} columns have missing values ({', '.join(missing['column'])}), each in "
         f"{missing['null_percent'].max():.1f}% of rows at most. No pickup or drop-off location is missing."
         if not row["PULocationID"]["nulls"] + row["DOLocationID"]["nulls"] else "Some locations are missing.",
         f"Fares range from {money(row['fare_amount']['min'])} to {money(row['fare_amount']['max'])} with a median of "
         f"${row['fare_amount']['median']:.2f}; distances reach {float(row['trip_distance']['max']):,.0f} miles with a median of "
         f"{row['trip_distance']['median']:.2f}."],
        "The files are structurally consistent but not clean: medians are believable while extremes are not. Means and "
        "totals from the raw files should not be reported without cleaning.",
        "Exact duplicates are counted during cleaning (see Data quality), because it needs every column in memory at once.",
        tables=[("Files", per_file), ("Column profile", table), ("Value counts (top 10 per column)", counts),
                ("Most frequent location IDs", zone_counts)])


def profile_zones(cfg: Config) -> Analysis:
    zones = pl.read_csv(cfg.bronze_zones, null_values=[""])
    not_available = zones.filter(pl.any_horizontal(pl.col("Borough", "Zone", "service_zone") == "N/A"))
    duplicate_names = zones.group_by("Borough", "Zone").len("location_ids").filter(pl.col("location_ids") > 1)
    return Analysis(
        "Taxi zone lookup (bronze)", "Can every trip be placed on the map of New York?",
        "Column profile, uniqueness of location IDs, repeated zone names, and missing labels.",
        [f"{zones.height} rows and {zones.width} columns ({_megabytes([cfg.bronze_zones]) * 1000:.0f} KB), covering "
         f"{zones['Borough'].n_unique()} borough labels and {zones['Zone'].n_unique()} zone names.",
         f"{zones.height - zones['LocationID'].n_unique()} duplicate location IDs; "
         f"{duplicate_names.height} borough and zone names are shared by more than one ID.",
         f"{zones['Borough'].null_count() + zones['Zone'].null_count()} empty borough or zone labels, but "
         f"{not_available.height} rows use the text 'N/A' (IDs {', '.join(map(str, not_available['LocationID']))})."],
        "The lookup is safe to join on location ID. Join on ID, never on zone name, because some names repeat. "
        "IDs 264 and 265 are relabelled 'Unknown' and 'Outside NYC'.",
        tables=[("Column profile", profile(zones.lazy())), ("Zones per borough", zones["Borough"].value_counts(sort=True, name="zones")),
                ("Rows labelled N/A", not_available), ("Zone names shared by several IDs", duplicate_names)])


def profile_weather(cfg: Config) -> Analysis:
    files = [cfg.bronze_weather(m) for m in cfg.months]
    readings = pl.concat(parse_weather(json.loads(f.read_text())) for f in files)
    unique = readings.unique("hour_utc").sort("hour_utc")
    expected = pl.datetime_range(unique["hour_utc"][0], unique["hour_utc"][-1], "1h", eager=True)
    wet, snowy = unique.filter(pl.col("precipitation_mm") > 0), unique.filter(pl.col("snowfall_cm") > 0)
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    for ax, values, title, unit in [(axes[0], unique["temperature_c"], "Temperature, all hours", "°C"),
                                    (axes[1], wet["precipitation_mm"], "Precipitation, wet hours only", "mm in the hour"),
                                    (axes[2], snowy["snowfall_cm"], "Snowfall, snowy hours only", "cm in the hour")]:
        ax.hist(values, bins=25, color=BLUE, edgecolor="white", linewidth=1)
        ax.set(title=title, xlabel=unit, ylabel="Hours")
    return Analysis(
        "Weather (bronze)", "Is the weather record complete enough to match every trip?",
        "Hourly Open-Meteo readings in UTC. Each monthly file includes one extra day, so files overlap by design. "
        "Checked for gaps, conflicting duplicates and missing values.",
        [f"{readings.height:,} readings in {len(files)} files ({_megabytes(files) * 1000:.0f} KB); {unique.height:,} distinct hours from "
         f"{unique['hour_utc'][0]:%Y-%m-%d %H:%M} to {unique['hour_utc'][-1]:%Y-%m-%d %H:%M} UTC.",
         f"{len(expected) - unique.height} missing hours and {sum(readings.null_count().row(0))} missing values.",
         f"{readings.height - unique.height} timestamps repeat because of the overlap; "
         f"{readings.unique().height - unique.height} of them disagree.",
         f"Temperature runs from {unique['temperature_c'].min():.1f} to {unique['temperature_c'].max():.1f} °C, median "
         f"{unique['temperature_c'].median():.1f}.",
         f"Precipitation fell in {wet.height} hours ({wet.height / unique.height:.1%}) and snow in {snowy.height} "
         f"({snowy.height / unique.height:.1%})."],
        "Every trip can be matched to a reading. Wet hours are a minority and snowy hours are rare, so findings about "
        "snow rest on little evidence.",
        "The readings are modelled estimates for one grid point near Lower Manhattan, not measurements in each borough.",
        tables=[("Column profile", profile(readings.lazy()))],
        charts=[save_chart(cfg, figure, "weather_distributions", "Histograms of temperature, precipitation and snowfall")])


def analyse_sources(cfg: Config) -> list[Analysis]:
    return [profile_taxi(cfg), profile_zones(cfg), profile_weather(cfg)]


def analyse_quality(cfg: Config) -> list[Analysis]:
    with open_silver(cfg) as con:
        summary, examples, comparison = anomaly_summary(con, cfg), anomaly_examples(con, cfg), before_and_after(con)
        refunds = refund_summary(con)
        by_month = pl.DataFrame(con.execute("""select source_month, count(*), count(*) filter (reject_reason is null),
            100.0 * count(*) filter (is_missing_passenger_info) / count(*) filter (reject_reason is null),
            count(*) filter (reject_reason is null and month(pickup_at) = 3 and day(pickup_at) = 10 and hour(pickup_at) = 2)
            from all_rows group by 1 order by 1""").fetchall(), orient="row",
            schema=["month", "bronze_rows", "kept", "percent_missing_passenger_count", "pickups_in_skipped_hour"])
        unshifted = con.execute("""select count(*) from all_rows where reject_reason is null
            and abs(date_diff('second', pickup_at, dropoff_at) / 60.0 - duration_min) > 1""").fetchone()[0]
    raw, kept, _ = comparison["rows"]
    rows = dict(summary.select("anomaly", "rows").iter_rows())
    shown = summary.filter(pl.col("rows") > 0).sort("rows", descending=True)
    figure, ax = plt.subplots(figsize=(9, 5))
    bars(ax, shown["anomaly"], shown["rows"], "Rows affected by each anomaly (log scale)")
    ax.set_xscale("log")
    ax.set_xlim(right=5e6)
    ax.tick_params(axis="y", labelcolor=MUTED)
    first_mean, last_mean = comparison["mean_distance_mi"][0], comparison["mean_distance_mi"][2]
    passengers = by_month["percent_missing_passenger_count"]
    return [
        Analysis("Anomalies and their treatment", "Which records cannot be trusted, and what was done with them?",
                 "Each bronze row was tested against documented rules. A row that cannot be a trip is rejected with the first rule it "
                 "met. A suspicious trip is kept and flagged. A flag removes it only from the average it would distort.",
                 [f"{raw - kept:,} of {raw:,} rows were rejected ({(raw - kept) / raw:.2%}) and {kept:,} kept. None were dropped silently.",
                  f"{rows['Negative total']:,} of the rejected rows are negative totals. {rows['Refunded trip']:,} kept trips have a matching one, "
                  "which identifies them as refunds.",
                  f"${refunds['netted'] / 1e6:,.2f}M of refunds was subtracted from the original trips. "
                  f"${(refunds['all_refunds'] - refunds['netted']) / 1e3:,.0f}K matched no trip and was not subtracted, so revenue is overstated by at "
                  f"most {(refunds['all_refunds'] - refunds['netted']) / refunds['net_revenue']:.2%}.",
                  f"Missing passenger counts are the largest flag: {rows['Missing passenger count']:,} trips, rising from "
                  f"{passengers[0]:.1f}% of kept trips in {by_month['month'][0]} to {passengers[-1]:.1f}% in {by_month['month'][-1]}."],
                 "The data is mostly sound. The two decisions that matter most are netting refunds and keeping trips with no "
                 "passenger count: dropping those would create a false fall in demand that grows every month.",
                 "Flags overlap, so flagged counts must not be added together. Limits such as 6 hours and 100 mph are judgement calls set in config/config.yaml.",
                 headline=f"{(raw - kept) / raw:.2%} of rows were rejected, each with a recorded reason; {kept:,} trips were kept.",
                 tables=[("Anomalies by type", summary), ("Kept rows by month", by_month.drop("pickups_in_skipped_hour")), ("Example records", examples)],
                 charts=[save_chart(cfg, figure, "anomalies", "Rows affected by each anomaly type")]),
        Analysis("Before and after cleaning", "How much does cleaning change the numbers people would report?",
                 "The same statistics on raw rows, on kept rows, and on kept rows with flagged trips left out of the affected average.",
                 [f"Mean distance falls from {first_mean:.2f} to {last_mean:.2f} miles ({change_text(first_mean, last_mean)}); the longest "
                  f"trip falls from {comparison['max_distance_mi'][0]:,.0f} to {comparison['max_distance_mi'][2]:,.0f} miles.",
                  f"Mean fare moves from ${comparison['mean_fare'][0]:.2f} to ${comparison['mean_fare'][2]:.2f}.",
                  f"Mean duration moves from {comparison['mean_duration_min'][0]:.1f} to {comparison['mean_duration_min'][2]:.1f} minutes."],
                 "A handful of impossible distances distort the average far more than their number suggests.",
                 tables=[("Statistics at each step", comparison)]),
        Analysis("Time zone alignment", "Are trips matched to the weather of the hour they really happened in?",
                 "Taxi times are New York wall-clock times; weather is in UTC. Pickups were converted with the America/New_York zone and joined "
                 "on the UTC hour. An automated check confirms the joined weather hour equals the pickup's own local hour.",
                 [f"{by_month['pickups_in_skipped_hour'].sum()} pickups fall between 02:00 and 03:00 on March 10, the hour skipped when clocks "
                  "changed, which confirms that taxi times are local.",
                  f"{unshifted:,} trips span the clock change. Subtracting wall-clock times would make each one an hour too long."],
                 "A join on the raw timestamps would match each trip to weather four or five hours away from it.",
                 "Rain and snow totals cover the hour before each reading, so each trip hour takes the following reading.",
                 tables=[("Pickups in the skipped hour", by_month.select("month", "pickups_in_skipped_hour"))])]


def change_text(before: float, after: float) -> str:
    return f"{after / before - 1:+.0%}"


def money(value: str) -> str:
    return f"{'-' if float(value) < 0 else ''}${abs(float(value)):,.0f}"
