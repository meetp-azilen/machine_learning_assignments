"""Matched comparisons, correlations and forecasting readiness."""
import duckdb
import numpy as np
import polars as pl

from src.eda.common import BLUE, ORANGE, Analysis, plt, save_chart
from src.utils.config import Config
from src.utils.db import query

METRICS = {"trips": "Trips per hour", "revenue": "Revenue per hour", "avg_duration": "Average duration", "avg_fare": "Average fare",
           "avg_distance": "Average distance"}


def matched_comparison(hours: pl.DataFrame, metrics: list[str], group: str = "weather_category", reference: str = "Clear",
                       strata: tuple = ("month", "day_of_week", "hour_key"), draws: int = 1000, seed: int = 7) -> pl.DataFrame:
    """Compare each group's hours with reference hours in the same month, weekday and hour of day.

    The effect is sum(actual) / sum(expected) - 1, where expected is the reference mean in the same stratum.
    Hours within a day move together, so the 95% interval resamples whole dates, not hours. Resampling
    also redraws the reference hours, so the interval covers uncertainty in the baseline.
    """
    hours = hours.filter(~pl.col("is_holiday")).sort("hour_local")
    stratum = hours.select(pl.struct(strata).rank("dense")).to_series().to_numpy() - 1
    dates = hours.select(pl.col("full_date").rank("dense")).to_series().to_numpy() - 1
    labels = hours[group].to_numpy()
    months = hours.group_by("full_date").agg(pl.col("month").first()).sort("full_date")["month"].to_numpy()
    is_reference = labels == reference
    groups = [g for g in hours[group].unique(maintain_order=True) if g != reference]
    rng = np.random.default_rng(seed)
    weights = [np.ones(len(months))]
    for _ in range(draws):
        weight = np.zeros(len(months))
        for month in np.unique(months):  # keep each month's number of days fixed
            days = np.flatnonzero(months == month)
            np.add.at(weight, rng.choice(days, len(days)), 1)
        weights.append(weight)

    rows = []
    for metric in metrics:
        values = hours[metric].cast(pl.Float64).fill_null(np.nan).to_numpy()
        present = ~np.isnan(values)
        effects = {g: [] for g in groups}
        for draw, weight in enumerate(weights):
            w = weight[dates] * present
            reference_weight = np.bincount(stratum, w * is_reference)
            total = np.bincount(stratum, np.where(present, values, 0) * w * is_reference)
            with np.errstate(invalid="ignore", divide="ignore"):
                expected = (total / reference_weight)[stratum]
            for g in groups:
                use = (labels == g) & present & ~np.isnan(expected)
                effects[g].append(np.sum(w[use] * values[use]) / np.sum(w[use] * expected[use]) - 1 if np.sum(w[use]) else np.nan)
                if draw == 0:
                    rows.append({"group": g, "metric": metric, "hours": int((labels == g).sum()), "matched_hours": int(use.sum()),
                                 "days": len(np.unique(dates[use]))})
        for g in groups:
            row = next(r for r in rows if r["group"] == g and r["metric"] == metric)
            draws_g = np.array(effects[g][1:])
            draws_g = draws_g[~np.isnan(draws_g)]
            low, high = np.quantile(draws_g, [0.025, 0.975]) if len(draws_g) else (np.nan, np.nan)
            row |= {"effect": float(effects[g][0]), "low": float(low), "high": float(high), "clear_of_zero": bool(low > 0 or high < 0)}
    return pl.DataFrame(rows)


def add_index(hours: pl.DataFrame) -> pl.DataFrame:
    """Each hour divided by the average for the same month, weekday and hour, so 1.0 means typical. Holidays left out."""
    keys = ["month", "day_of_week", "hour_key"]
    return hours.filter(~pl.col("is_holiday")).with_columns(
        (pl.col(c).cast(pl.Float64) / pl.col(c).cast(pl.Float64).mean().over(keys)).alias(f"{c}_index") for c in ["trips", "revenue", "avg_duration"])


def correlations(cfg: Config, con: duckdb.DuckDBPyConnection) -> Analysis:
    hours = add_index(query(con, "select * from city_hours"))
    rng = np.random.default_rng(7)
    days = hours["full_date"].rank("dense").to_numpy() - 1
    positions = [np.flatnonzero(days == d) for d in range(int(days.max()) + 1)]
    resamples = [np.concatenate([positions[i] for i in rng.integers(0, len(positions), len(positions))]) for _ in range(500)]
    rows = []
    for weather in ["temperature_c", "precipitation_mm", "snowfall_cm"]:
        for metric in ["trips", "revenue", "avg_duration"]:
            pair = hours.select(weather, metric, f"{metric}_index").cast(pl.Float64)
            x, y = pair[weather].to_numpy(), pair[f"{metric}_index"].to_numpy()
            low, high = np.quantile([np.corrcoef(x[i], y[i])[0, 1] for i in resamples], [0.025, 0.975])
            rows.append({"weather": weather, "measure": METRICS[metric], "pearson_raw": pair.select(pl.corr(weather, metric)).item(),
                         "spearman_raw": pair.select(pl.corr(weather, metric, method="spearman")).item(),
                         "pearson_adjusted": pair.select(pl.corr(weather, f"{metric}_index")).item(),
                         "adjusted_low": float(low), "adjusted_high": float(high),
                         "spearman_adjusted": pair.select(pl.corr(weather, f"{metric}_index", method="spearman")).item()})
    table = pl.DataFrame(rows)
    con.execute("""create or replace temp table trip_sample as select valid_fare as fare, valid_distance as distance, valid_duration as duration
        from trips_enriched where valid_fare is not null and valid_distance is not null and valid_duration is not null
        and hash(trip_key) % 50 = 0 order by trip_key""")
    sample = query(con, "select * from trip_sample")
    trip_rows = []
    for a, b in [("distance", "fare"), ("duration", "fare"), ("distance", "duration")]:
        trip_rows.append({"pair": f"{a} and {b}", "pearson": sample.select(pl.corr(a, b)).item(), "spearman": sample.select(pl.corr(a, b, method="spearman")).item()})
    trips = pl.DataFrame(trip_rows)

    shown = sample.head(4000)
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for ax, (a, b) in zip(axes, [("distance", "fare"), ("duration", "fare"), ("distance", "duration")]):
        ax.scatter(shown[a], shown[b], s=8, alpha=0.25, color=BLUE, linewidths=0)
        ax.set(title=f"{b.capitalize()} against {a}", xlabel={"distance": "Miles", "duration": "Minutes"}[a],
               ylabel={"fare": "US dollars", "duration": "Minutes"}[b], xlim=(0, 30 if a == "distance" else 90), ylim=(0, 120))
    charts = [save_chart(cfg, figure, "trip_scatter", "Scatter plots of fare, distance and duration for 4,000 sampled trips")]
    temperature = table.filter((pl.col("weather") == "temperature_c") & (pl.col("measure") == METRICS["trips"])).row(0, named=True)
    significant = table.filter((pl.col("adjusted_low") > 0) | (pl.col("adjusted_high") < 0))
    return Analysis(
        "Correlations", "How strongly do weather, demand, duration and fares move together?",
        "Pearson and Spearman correlations over hours, first raw and then adjusted. Adjusted means each hour is divided by the average for the same "
        "month, weekday and hour. Intervals (95%) resample whole days. Trip-level correlations use the same 1 in 50 trips every time, chosen by a hash of the trip key.",
        [f"Raw correlation between temperature and trips is {temperature['pearson_raw']:.2f}. Adjusted, it is {temperature['pearson_adjusted']:.2f} "
         f"(95% interval {temperature['adjusted_low']:.2f} to {temperature['adjusted_high']:.2f}).",
         f"{significant.height} of {table.height} adjusted weather correlations have an interval clear of zero"
         + (": " + "; ".join(f"{r['weather'].rsplit('_', 1)[0]} and {r['measure'].lower()} ({r['pearson_adjusted']:.2f})" for r in significant.iter_rows(named=True)) if significant.height else "") + ".",
         f"Distance and fare correlate at {trips['pearson'][0]:.2f}, duration and fare at {trips['pearson'][1]:.2f}, distance and duration at {trips['pearson'][2]:.2f}."],
        "Raw weather correlations mostly reflect the time of day: afternoons are both warmer and busier. Fares follow the meter, "
        "so distance and duration explain most of them.",
        "Correlation is not causation. Rain and snow are zero in most hours, which limits any correlation with them; the matched comparison is the better measure. "
        "Intervals are not adjusted for testing several pairs.",
        tables=[("Weather and hourly measures", table), ("Trip-level correlations", trips)], charts=charts)


def distributions(cfg: Config, con: duckdb.DuckDBPyConnection) -> Analysis:
    hours = add_index(query(con, "select * from city_hours"))
    order = [c for c in ["Clear", "Rainy", "Heavy rain", "Snowy"] if c in hours["weather_category"].to_list()]
    table = pl.concat(hours.filter(pl.col("weather_category") == c).select(
        pl.lit(c).alias("weather"), pl.len().alias("hours"), pl.col("trips").mean().alias("mean_trips"), pl.col("trips").median().alias("median_trips"),
        pl.col("trips_index").mean().alias("mean_index"), pl.col("trips_index").median().alias("median_index"),
        pl.col("avg_duration").mean().alias("mean_duration_min"), pl.col("avg_duration").median().alias("median_duration_min")) for c in order)
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for ax, column, title in [(axes[0], "trips_index", "Trips"), (axes[1], "avg_duration_index", "Average duration")]:
        ax.boxplot([hours.filter(pl.col("weather_category") == c)[column] for c in order], tick_labels=order, widths=0.5, showfliers=False,
                   patch_artist=True, boxprops={"facecolor": "#cce3fd", "edgecolor": BLUE}, medianprops={"color": ORANGE, "linewidth": 2},
                   whiskerprops={"color": BLUE}, capprops={"color": BLUE})
        ax.axhline(1, color="#999999", lw=1)
        ax.set(title=f"{title} relative to a typical hour (1.0)", ylabel="Index")
        ax.grid(axis="x", visible=False)
    clear, snowy = table.row(0, named=True), table.row(-1, named=True)
    return Analysis(
        "Distributions by weather", "Do weather groups differ in spread as well as in average?",
        "Hourly trips and duration, each divided by the average for the same month, weekday and hour. Boxes show the middle half of hours; "
        "whiskers reach 1.5 times that range; points beyond are not drawn.",
        [f"The median {snowy['weather'].lower()} hour runs at {snowy['median_index']:.2f} of typical demand, against {clear['median_index']:.2f} for clear hours.",
         f"Median duration is {snowy['median_duration_min']:.1f} minutes in {snowy['weather'].lower()} hours and {clear['median_duration_min']:.1f} in clear ones."],
        "Groups overlap heavily: weather shifts demand a little, while ordinary variation between hours is larger.",
        "The typical hour includes the group itself, which pulls every index slightly towards 1.0.",
        tables=[("Group means and medians", table)], charts=[save_chart(cfg, figure, "weather_boxplots", "Box plots of trips and duration by weather category")])


def forecasting(cfg: Config, con: duckdb.DuckDBPyConnection) -> Analysis:
    coverage = query(con, """select borough, count(*) as hours, count(*) filter (target_trip_count = 0) as hours_without_trips, avg(target_trip_count) as mean_trips,
        count(*) filter (trips_mean_prev_168h is null) as warm_up_hours,
        count(*) filter (avg_temperature_c is null or total_precipitation_mm is null or total_snowfall_cm is null) as missing_weather
        from forecast_features_hourly group by 1 order by 4 desc""")
    total = query(con, "select weather_key, hour_utc, trip_count from (select weather_key, hour_utc, sum(trip_count)::bigint as trip_count from agg_hourly_demand group by all) order by 2")
    gaps = total.filter(pl.col("hour_utc").diff() != pl.duration(hours=1)).height
    trips = total["trip_count"].cast(pl.Float64).to_numpy()
    lags = pl.DataFrame([{"lag": name, "correlation_with_current_hour": float(np.corrcoef(trips[k:], trips[:-k])[0, 1]),
                          "error_if_used_as_forecast_percent": float(100 * np.abs(trips[k:] - trips[:-k]).sum() / trips[k:].sum())}
                         for name, k in [("Previous hour", 1), ("Same hour yesterday", 24), ("Same hour last week", 168)]])
    zones = query(con, """with z as (select pickup_zone_id, count(*) as trips, count(distinct weather_key) as active_hours from fact_trips where pickup_zone_id < 264 group by 1)
        select count(*) as zones_with_pickups, count(*) filter (active_hours >= 0.9 * h.n) as zones_active_90_percent_of_hours,
        1.0 * sum(trips) filter (active_hours >= 0.9 * h.n) / sum(trips) as share_of_trips from z, (select count(*) as n from dim_weather) h group by h.n""").row(0, named=True)
    figure, ax = plt.subplots(figsize=(9, 3.2))
    values = [float(np.corrcoef(trips[k:], trips[:-k])[0, 1]) for k in range(1, 193)]
    ax.plot(range(1, 193), values, color=BLUE, lw=1.8)
    ax.set(title="Demand repeats every day, and most closely every week", xlabel="Hours earlier", ylabel="Correlation with current hour", xticks=range(0, 193, 24))
    week = lags.row(-1, named=True)
    dense = coverage.filter(pl.col("hours_without_trips") < 0.01 * pl.col("hours"))["borough"].to_list()
    return Analysis(
        "Forecasting readiness", "Can the gold tables feed a demand forecast?",
        "Checked the hourly series for gaps, zero hours and missing features. Measured how well earlier hours predict the current one. "
        "The features are in the forecast_features_hourly view, one row per borough and hour.",
        [f"The series has {total.height:,} consecutive hours with {gaps} gaps, and {coverage['missing_weather'].sum()} borough-hours without weather.",
         f"Boroughs with trips in at least 99% of hours: {', '.join(dense)}. The others are mostly zeros or very low counts.",
         f"Repeating the same hour of last week would be wrong by {week['error_if_used_as_forecast_percent']:.1f}% of trips. A forecasting model has to beat that.",
         f"{zones['zones_active_90_percent_of_hours']} of {zones['zones_with_pickups']} zones have pickups in at least 90% of hours, and they hold {zones['share_of_trips']:.0%} of trips.",
         f"The first {coverage['warm_up_hours'][0]} hours of each borough have no weekly history and cannot be used for training."],
        "Hourly forecasts are practical for the busy boroughs and the busiest zones. Forecast the rest daily, or as one group.",
        "Three winter months contain no summer, one clock change and few snow days, so a model cannot learn yearly patterns. Weather columns hold what actually happened: "
        "a live forecast must use forecast weather, and will be less accurate. The previous-hour features only suit forecasts one hour ahead.",
        headline=f"The hourly series is complete ({total.height:,} hours, {gaps} gaps) and ready for forecasting; the baseline to beat is a {week['error_if_used_as_forecast_percent']:.0f}% error.",
        tables=[("Coverage by borough", coverage), ("Earlier hours as predictors, whole city", lags)],
        charts=[save_chart(cfg, figure, "autocorrelation", "Correlation of hourly demand with earlier hours")])


def analyse(cfg: Config, con: duckdb.DuckDBPyConnection) -> list[Analysis]:
    return [correlations(cfg, con), distributions(cfg, con)]
