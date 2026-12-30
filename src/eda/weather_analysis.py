"""How demand, duration and revenue differ with the weather."""
import duckdb
import polars as pl

from src.eda.common import AQUA, BLUE, ORANGE, Analysis, change, plt, save_chart
from src.eda.statistical_analysis import METRICS, add_index, matched_comparison
from src.utils.config import Config
from src.utils.db import query

ORDER = ["Clear", "Rainy", "Heavy rain", "Snowy"]
CAUTION = ("This is observational data from one winter. It shows association, not cause: a falling trip count could mean fewer people "
           "travelling or fewer taxis on the road.")


def interval(row: dict) -> str:
    verdict = "" if row["clear_of_zero"] else ", which could be no difference"
    return f"{change(row['effect'])} (95% interval {row['low']:+.1%} to {row['high']:+.1%}{verdict})"


def percent_table(comparison: pl.DataFrame) -> pl.DataFrame:
    return comparison.select(
        "group", pl.col("metric").replace(METRICS).alias("measure"), "matched_hours", "days", (100 * pl.col("effect")).alias("difference_percent"),
        (100 * pl.col("low")).alias("low_percent"), (100 * pl.col("high")).alias("high_percent"), "clear_of_zero")


def error_bars(ax, comparison: pl.DataFrame, labels: list[str], title: str, color=BLUE) -> None:
    effect, low, high = (100 * comparison[c].to_numpy() for c in ("effect", "low", "high"))
    y = range(len(labels))
    ax.errorbar(effect, y, xerr=[effect - low, high - effect], fmt="o", ms=8, color=color, elinewidth=2, capsize=0)
    ax.axvline(0, color="#999999", lw=1)
    ax.set(title=title, xlabel="% difference from matched clear hours", yticks=list(y), yticklabels=labels, ylim=(len(labels) - 0.5, -0.5))
    ax.grid(axis="y", visible=False)


def pick(comparison: pl.DataFrame, group: str, metric: str) -> dict:
    return comparison.filter((pl.col("group") == group) & (pl.col("metric") == metric)).row(0, named=True)


def categories(cfg: Config, con: duckdb.DuckDBPyConnection) -> Analysis:
    raw = query(con, """select weather_category as weather, count(distinct weather_key) as hours, count(*) as total_trips,
        count(*) / count(distinct weather_key) as trips_per_hour, avg(valid_fare) as avg_fare, avg(valid_duration) as avg_duration_min,
        avg(valid_distance) as avg_distance_mi, sum(net_revenue) as total_revenue, sum(net_revenue)::double / count(distinct weather_key) as revenue_per_hour
        from trips_enriched group by 1""").sort(pl.col("weather").replace_strict({c: i for i, c in enumerate(ORDER)}, default=9))
    hours = query(con, "select * from city_hours")
    matched = matched_comparison(hours, list(METRICS))
    groups = [g for g in ORDER[1:] if g in matched["group"].to_list()]
    # Drop the snowiest and the wettest day in turn, to see whether one storm drives the result.
    daily = hours.group_by("full_date").agg(pl.col("snowfall_cm", "precipitation_mm").sum())
    snowiest, wettest = (daily.sort(c)["full_date"][-1] for c in ("snowfall_cm", "precipitation_mm"))
    checks = {"Same month, weekday and hour (main)": matched.filter(pl.col("metric") == "trips"),
              "Same weekday and hour, any month": matched_comparison(hours, ["trips"], strata=("day_of_week", "hour_key"))}
    for name, day in [("snowiest", snowiest), ("wettest", wettest)]:
        checks[f"Main, without {day:%B %-d} ({name} day)"] = matched_comparison(hours.filter(pl.col("full_date") != day), ["trips"])
    robustness = pl.concat([percent_table(m).select(pl.lit(name).alias("comparison"), pl.exclude("measure")) for name, m in checks.items()])
    robust = [g for g in groups if robustness.filter(pl.col("group") == g)["clear_of_zero"].all()]
    figure, axes = plt.subplots(1, 3, figsize=(12, 3), layout="constrained", sharey=True)
    for ax, metric in zip(axes, ["trips", "avg_duration", "revenue"]):
        rows = pl.concat(matched.filter((pl.col("group") == g) & (pl.col("metric") == metric)) for g in groups)
        error_bars(ax, rows, groups, METRICS[metric])
    charts = [save_chart(cfg, figure, "weather_matched", "Difference from matched clear hours in trips, duration and revenue, with 95% intervals")]
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.2), layout="constrained")
    for ax, column, title in [(axes[0], "trips_per_hour", "Trips per hour"), (axes[1], "avg_duration_min", "Average duration (minutes)"), (axes[2], "revenue_per_hour", "Revenue per hour ($)")]:
        ax.bar_label(ax.bar(raw["weather"], raw[column], color=BLUE, width=0.6), fmt="{:,.0f}" if column != "avg_duration_min" else "{:.1f}", padding=3, fontsize=8)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    charts.append(save_chart(cfg, figure, "weather_raw", "Unadjusted averages by weather category"))
    by = {r["weather"]: r for r in raw.iter_rows(named=True)}
    findings = [f"Unadjusted, {g.lower()} hours have {by[g]['trips_per_hour']:,.0f} trips against {by['Clear']['trips_per_hour']:,.0f} in clear hours "
                f"({by[g]['trips_per_hour'] / by['Clear']['trips_per_hour'] - 1:+.0%}). Matched, trips are {interval(pick(matched, g, 'trips'))}." for g in groups]
    findings += ["Matched average duration: " + "; ".join(f"{g.lower()} {interval(pick(matched, g, 'avg_duration'))}" for g in groups) + ".",
                 "Matched revenue per hour: " + "; ".join(f"{g.lower()} {interval(pick(matched, g, 'revenue'))}" for g in groups) + "."]
    fragile = [g for g in groups if pick(matched, g, "trips")["clear_of_zero"] and g not in robust]
    findings.append("Matched average distance: " + "; ".join(f"{g.lower()} {interval(pick(matched, g, 'avg_distance'))}" for g in groups) + ".")
    findings.append(f"Trips results that hold in all {len(checks)} versions of the comparison: {', '.join(robust).lower() or 'none'}. "
                    + (f"Not in all of them: {', '.join(fragile).lower()}." if fragile else ""))
    headline = ("; ".join(f"{g} hours had {abs(pick(matched, g, 'trips')['effect']):.0%} {'more' if pick(matched, g, 'trips')['effect'] > 0 else 'fewer'} trips than clear hours "
                          f"in the same month, weekday and hour (95% interval {pick(matched, g, 'trips')['low']:+.0%} to {pick(matched, g, 'trips')['high']:+.0%})" for g in robust)
                or "No weather category shows a difference in trips that holds in every version of the comparison") + "."
    for g in robust:
        distance = pick(matched, g, "avg_distance")
        if distance["clear_of_zero"]:
            headline += f" Those trips were {abs(distance['effect']):.0%} {'shorter' if distance['effect'] < 0 else 'longer'} in distance."
        if not pick(matched, g, "revenue")["clear_of_zero"]:
            headline += " No difference in revenue per hour was established."
    others = [g.lower() for g in groups if g not in robust]
    if others:
        headline += f" Results for {' and '.join(others)} hours are not firm enough to plan on."
    if not matched.filter(pl.col("metric") == "avg_duration")["clear_of_zero"].any():
        headline += " No difference in average duration was established in any weather."
    return Analysis(
        "Clear, rainy and snowy hours", "Do demand, duration and revenue change when it rains or snows?",
        "Categories per hour: Snowy if any snow fell; Heavy rain at "
        f"{cfg['weather']['heavy_precip_mm']} mm or more; Rainy above 0; otherwise Clear. Totals depend on how many hours each category has, so compare per-hour figures. "
        "The matched comparison sets each wet hour against clear hours in the same month, weekday and hour, and leaves out public holidays. "
        "Intervals resample whole days.",
        findings,
        "The unadjusted figures mostly reflect when it happened to rain. The matched figures are the ones to act on. Where an interval includes zero, the data does not show a change either way. "
        "Shorter trips that take as long would be consistent with slower traffic, and more short trips add little revenue.",
        CAUTION + f" Heavy rain and snow cover few days ({pick(matched, 'Heavy rain', 'trips')['days']} and {pick(matched, 'Snowy', 'trips')['days']}), and a single storm can dominate the result. "
        "Intervals are not adjusted for testing several measures." if {"Heavy rain", "Snowy"} <= set(groups) else CAUTION,
        headline=headline,
        tables=[("Unadjusted totals and averages", raw), ("Matched comparison with clear hours", percent_table(matched)), ("Does the trips result hold under other choices?", robustness)],
        charts=charts)


def temperature(cfg: Config, con: duckdb.DuckDBPyConnection) -> Analysis:
    edges = cfg["weather"]["temperature_bands_c"]
    labels = [f"Below {edges[0]} °C"] + [f"{a} to {b} °C" for a, b in zip(edges, edges[1:])] + [f"{edges[-1]} °C and over"]
    hours = query(con, "select * from city_hours").filter(pl.col("temperature_c").is_not_null())
    band = pl.col("temperature_c").cut(edges, labels=labels, left_closed=True).cast(pl.String).alias("band")
    adjusted = add_index(hours).with_columns(band)
    raw = hours.with_columns(band).group_by("band").agg(
        pl.len().alias("hours"), pl.col("full_date").n_unique().alias("days"), pl.col("trips").mean().alias("trips_per_hour"),
        ((pl.col("avg_fare") * pl.col("trips")).sum() / pl.col("trips").sum()).alias("avg_fare"),
        ((pl.col("avg_duration") * pl.col("trips")).sum() / pl.col("trips").sum()).alias("avg_duration_min"))
    index = adjusted.group_by("band").agg(pl.col("trips_index").mean().alias("demand_index"), pl.col("avg_duration_index").mean().alias("duration_index"))
    table = pl.DataFrame({"band": labels}).join(raw, on="band", how="left", maintain_order="left").join(index, on="band", how="left", maintain_order="left").filter(pl.col("hours") > 0)
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    axes[0].scatter(hours["temperature_c"], hours["trips"], s=8, alpha=0.35, color=BLUE, linewidths=0)
    axes[0].set(title="Raw: warmer hours look busier", xlabel="Temperature, °C", ylabel="Trips per hour")
    axes[1].plot(table["band"], table["demand_index"], marker="o", ms=8, lw=2, color=ORANGE)
    axes[1].axhline(1, color="#999999", lw=1)
    axes[1].set(title="Adjusted for month, weekday and hour", ylabel="Trips relative to typical (1.0)", ylim=(0.8, 1.2))
    axes[1].tick_params(axis="x", rotation=30)
    cold, warm = table.row(0, named=True), table.row(-1, named=True)
    return Analysis(
        "Temperature", "Does demand change with temperature?",
        "Hours grouped into 5 °C bands. The demand index divides each hour by the average for the same month, weekday and hour, leaving out holidays.",
        [f"Unadjusted, hours in the band '{warm['band']}' average {warm['trips_per_hour']:,.0f} trips and hours in the band '{cold['band']}' {cold['trips_per_hour']:,.0f}.",
         f"Adjusted, the coldest band runs at {cold['demand_index']:.2f} of typical demand and the warmest at {warm['demand_index']:.2f}.",
         f"Average duration is {cold['avg_duration_min']:.1f} minutes in the coldest band and {warm['avg_duration_min']:.1f} in the warmest; average fares are ${cold['avg_fare']:.2f} and ${warm['avg_fare']:.2f}."],
        "Most of the raw link with temperature comes from the time of day and the season. What remains after adjusting is small compared with the daily cycle.",
        CAUTION + f" The highest temperature was {hours['temperature_c'].max():.1f} °C, so this data says nothing about hot weather. "
        f"The end bands cover only {cold['days']} and {warm['days']} days.",
        tables=[("By temperature band", table)], charts=[save_chart(cfg, figure, "temperature", "Trips against temperature, raw and adjusted")])


def rain_and_snow(cfg: Config, con: duckdb.DuckDBPyConnection) -> Analysis:
    moderate, heavy = cfg["weather"]["moderate_precip_mm"], cfg["weather"]["heavy_precip_mm"]
    names = {"light": f"Light rain (under {moderate} mm)", "moderate": f"Moderate rain ({moderate} to {heavy} mm)", "heavy": f"Heavy rain ({heavy} mm and over)",
             "light_snow": "Light snow (under 0.5 cm)", "snow": "Snow (0.5 cm and over)"}
    rain, snow = pl.col("precipitation_mm"), pl.col("snowfall_cm")
    hours = query(con, "select * from city_hours").with_columns(intensity=(
        pl.when(rain.is_null() | snow.is_null()).then(pl.lit("Unknown")).when(snow >= 0.5).then(pl.lit(names["snow"])).when(snow > 0).then(pl.lit(names["light_snow"]))
        .when(rain >= heavy).then(pl.lit(names["heavy"])).when(rain >= moderate).then(pl.lit(names["moderate"]))
        .when(rain > 0).then(pl.lit(names["light"])).otherwise(pl.lit("Clear"))))
    matched = matched_comparison(hours, ["trips", "avg_duration", "revenue"], group="intensity")
    present = [n for n in names.values() if n in matched["group"].to_list()]
    figure, axes = plt.subplots(1, 2, figsize=(12, 3.6), layout="constrained", sharey=True)
    for ax, metric in zip(axes, ["trips", "avg_duration"]):
        error_bars(ax, pl.concat(matched.filter((pl.col("group") == g) & (pl.col("metric") == metric)) for g in present), present, METRICS[metric])
    charts = [save_chart(cfg, figure, "precipitation_intensity", "Difference from matched clear hours by rain and snow intensity")]
    index = add_index(hours)
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
    for ax, column, color, unit in [(axes[0], "precipitation_mm", BLUE, "Precipitation, mm in the hour"), (axes[1], "snowfall_cm", AQUA, "Snowfall, cm in the hour")]:
        wet = index.filter(pl.col(column) > 0)
        ax.scatter(wet[column], wet["trips_index"], s=18, alpha=0.6, color=color, linewidths=0)
        ax.axhline(1, color="#999999", lw=1)
        ax.set(title=f"Trips against {unit.split(',')[0].lower()}", xlabel=unit, ylabel="Trips relative to typical (1.0)")
    charts.append(save_chart(cfg, figure, "precipitation_scatter", "Hourly demand index against precipitation and snowfall"))
    return Analysis(
        "Rain and snow intensity", "Does heavier rain or snow matter more?",
        f"Hours split by intensity and matched as above. Rain is moderate from {moderate} mm and heavy from {heavy} mm in the hour. These limits suit this data; meteorological definitions of heavy rain are higher.",
        [f"{g}: trips {interval(pick(matched, g, 'trips'))}; duration {interval(pick(matched, g, 'avg_duration'))}; {pick(matched, g, 'trips')['matched_hours']} matched hours on {pick(matched, g, 'trips')['days']} days." for g in present],
        "Read the pattern across bands, not any single band. The heavier bands contain few hours.", CAUTION,
        tables=[("Matched comparison by intensity", percent_table(matched))], charts=charts)


def by_borough(cfg: Config, con: duckdb.DuckDBPyConnection) -> Analysis:
    hours = query(con, """select b.borough as pickup_borough, b.hour_local, b.hour_local::date as full_date, d.month, d.day_of_week, b.hour_key, d.is_holiday, b.weather_category,
        b.trip_count as trips, b.avg_duration_min as avg_duration, b.total_revenue as revenue from agg_hourly_demand b join dim_date d using (date_key)""")
    busy = hours.group_by("pickup_borough").agg(pl.col("trips").sum()).filter(pl.col("trips") >= 10_000).sort("trips", descending=True)["pickup_borough"].to_list()
    busy = [b for b in busy if b != "Unknown"]
    results = pl.concat(matched_comparison(hours.filter(pl.col("pickup_borough") == b), ["trips", "avg_duration", "revenue"]).with_columns(pl.lit(b).alias("borough")) for b in busy)
    groups = [g for g in ORDER[1:] if g in results["group"].to_list()]
    figure, axes = plt.subplots(1, len(groups), figsize=(12, 3), layout="constrained", sharey=True)
    for ax, g in zip(axes, groups):
        error_bars(ax, pl.concat(results.filter((pl.col("group") == g) & (pl.col("metric") == "trips") & (pl.col("borough") == b)) for b in busy), busy, f"{g}: trips per hour")
    raw = query(con, """select weather_category as weather, borough, avg(trip_count) as trips_per_hour, avg(total_revenue)::double as revenue_per_hour from agg_hourly_demand group by all order by all""").filter(pl.col("borough").is_in(busy))
    trips = results.filter(pl.col("metric") == "trips")
    findings = [f"{g}: " + "; ".join(f"{r['borough']} {interval(r)}" for r in trips.filter(pl.col("group") == g).iter_rows(named=True)) + "." for g in groups]
    return Analysis(
        "Weather by borough", "Does weather affect boroughs differently?",
        "The matched comparison repeated for each borough with at least 10,000 pickups. Hours without trips count as zero.",
        findings,
        "Boroughs whose intervals overlap should not be ranked against each other. Queens is mostly airport trips, so flight disruption is a plausible route for weather to act there; this data cannot confirm it.",
        CAUTION + f" One weather point is used for the whole city. This table makes {trips.height} comparisons of trips, so one or two may look real by chance.",
        tables=[("Matched comparison by borough", percent_table(results).with_columns(results["borough"]).select("borough", pl.exclude("borough"))), ("Unadjusted averages", raw)],
        charts=[save_chart(cfg, figure, "weather_by_borough", "Difference in trips from matched clear hours, by borough and weather")])


def analyse(cfg: Config, con: duckdb.DuckDBPyConnection) -> list[Analysis]:
    return [categories(cfg, con), temperature(cfg, con), rain_and_snow(cfg, con), by_borough(cfg, con)]
