"""Weather and taxi use. Every comparison holds the month, weekday and hour fixed, and intervals resample whole days."""
import json

import numpy as np
import plotly.graph_objects as go
import polars as pl

from src.eda.advanced.base import BOROUGHS, WET, Study, city_hours, clustered_ols, dummies, group_codes, interactive
from src.eda.common import AQUA, BLUE, ORANGE, Analysis, plt, save_chart
from src.eda.statistical_analysis import matched_comparison
from src.eda.weather_analysis import ORDER, error_bars, interval, pick

LABELS = {"trips": "Trips per hour", "flex_trips": "Flex Fare trips", "street_trips": "All other trips", "avg_distance": "Average distance", "avg_duration": "Average duration", "journey_time": "Time for the same journey",
          "avg_speed": "Average speed", "avg_fare": "Average fare", "revenue": "Revenue per hour", "revenue_per_trip": "Revenue per trip"}
CAUTION = "Observational data from one winter: association, not cause. One weather point serves the whole city. Many comparisons are shown, so an isolated result close to zero may be chance."


def tidy(comparison: pl.DataFrame) -> pl.DataFrame:
    return comparison.select("group", pl.col("metric").replace(LABELS).alias("measure"), "matched_hours", "days", (100 * pl.col("effect")).alias("difference_percent"),
                             (100 * pl.col("low")).alias("low_percent"), (100 * pl.col("high")).alias("high_percent"), "clear_of_zero")


def overview(study: Study) -> Analysis:
    hours = city_hours(study)
    matched = matched_comparison(hours, list(LABELS))
    tips = study.q("select weather_category, avg(tip_amount) as avg_card_tip from tipped_trips group by 1")
    raw = study.q("""select weather_category, count(distinct weather_key) as hours, count(distinct full_date) as days, count(*) as trips, count(*) / count(distinct weather_key) as trips_per_hour, avg(valid_fare) as avg_fare, median(valid_fare)::double as median_fare,
        sum(net_revenue)::double as total_revenue, sum(net_revenue)::double / count(distinct weather_key) as revenue_per_hour, avg(valid_distance) as avg_distance_mi, avg(valid_duration) as avg_duration_min from trips_enriched group by 1""").join(tips, on="weather_category")
    if raw["trips"].sum() != study.facts["kept"]:
        raise ValueError("weather categories do not add up to all trips")
    clear = raw.filter(pl.col("weather_category") == "Clear")["trips_per_hour"][0]
    adjusted = matched.filter(pl.col("metric") == "trips").select(pl.col("group").alias("weather_category"), (100 * pl.col("effect")).alias("demand_change_matched_percent"), (100 * pl.col("low")).alias("matched_low"), (100 * pl.col("high")).alias("matched_high"))
    table = raw.with_columns(demand_change_raw_percent=100 * (pl.col("trips_per_hour") / clear - 1)).join(adjusted, on="weather_category", how="left").sort(pl.col("weather_category").replace_strict({c: i for i, c in enumerate(ORDER)}, default=9))
    study.exports["weather_impact_analysis"] = pl.concat([tidy(matched).with_columns(comparison=pl.lit("Weather category against matched clear hours"))])
    study.facts |= {"matched": matched, "weather_raw": table}
    heavy, snow = pick(matched, "Heavy rain", "trips"), pick(matched, "Snowy", "trips")
    raw_by = {r["weather_category"]: r for r in table.iter_rows(named=True)}
    figure = go.Figure()
    shown = ["trips", "street_trips", "avg_distance", "avg_duration", "journey_time", "avg_speed", "revenue"]
    for shift, group, color in [(-0.22, "Rainy", BLUE), (0, "Heavy rain", ORANGE), (0.22, "Snowy", AQUA)]:  # side by side, so no interval hides another
        rows = matched.filter((pl.col("group") == group) & pl.col("metric").is_in(shown))
        figure.add_scatter(x=100 * rows["effect"], y=[shown.index(m) + shift for m in rows["metric"]], customdata=rows["metric"].replace(LABELS), mode="markers", name=group, marker={"size": 10, "color": color}, error_x={"type": "data", "symmetric": False, "array": 100 * (rows["high"] - rows["effect"]), "arrayminus": 100 * (rows["effect"] - rows["low"]), "thickness": 1.8, "width": 0},
                           hovertemplate="%{customdata}: %{x:+.1f}%<extra>" + group + "</extra>")
    figure.add_vline(x=0, line_color="#999999", line_width=1)
    figure.update_xaxes(title="% difference from clear hours in the same month, weekday and hour (95% interval)")
    figure.update_yaxes(autorange="reversed", tickvals=list(range(len(shown))), ticktext=[LABELS[m] for m in shown])
    return Analysis("Weather categories compared", "How do wet and snowy hours differ from clear ones?",
                    f"Each wet hour is compared with clear hours of the same month, weekday and hour of day; holidays are left out. Snowy: any snow. Heavy rain: {study.cfg['weather']['heavy_precip_mm']} mm or more in the hour.",
                    [f"Heavy rain: trips {interval(heavy)}, on {heavy['days']} days. The unadjusted figure is {raw_by['Heavy rain']['demand_change_raw_percent']:+.0f}%.",
                     f"Snow: trips {interval(snow)}. The unadjusted figure is {raw_by['Snowy']['demand_change_raw_percent']:+.0f}%, mostly because snow fell at quiet hours.",
                     f"Heavy-rain trips are shorter in distance: {interval(pick(matched, 'Heavy rain', 'avg_distance'))}. Revenue per hour: {interval(pick(matched, 'Heavy rain', 'revenue'))}."],
                    "Totals and raw averages mislead here because weather is not spread evenly over the day. Act on the matched column only.", CAUTION,
                    tables=[("By weather category", table), ("Matched differences", tidy(matched))], embeds=[interactive(figure, "weather", "Difference from matched clear hours", 480)])


def rain_investigation(study: Study) -> list[Analysis]:
    hours = city_hours(study)
    rain = matched_comparison(hours, ["trips", "flex_trips", "street_trips", "avg_distance", "avg_duration", "journey_time", "avg_speed", "avg_fare", "revenue"], group="wet")
    get = lambda metric, group="Rain": pick(rain, group, metric)  # noqa: E731
    # The same comparison inside parts of the week. Each part keeps its own clear hours as the reference.
    slices = {"Weekdays": hours.filter(~pl.col("is_weekend")), "Weekends": hours.filter(pl.col("is_weekend")), "Peak hours": hours.filter(pl.col("is_peak")), "Off-peak hours": hours.filter(~pl.col("is_peak")),
              "Night (0-6)": hours.filter(pl.col("hour_key") < 6), "Morning (6-12)": hours.filter(pl.col("hour_key").is_between(6, 11)), "Afternoon (12-17)": hours.filter(pl.col("hour_key").is_between(12, 16)), "Evening (17-24)": hours.filter(pl.col("hour_key") >= 17)}
    rows = [matched_comparison(frame, ["trips", "street_trips"], group="wet", draws=500).filter(pl.col("group") == "Rain").with_columns(slice=pl.lit(name)) for name, frame in slices.items()]
    borough_hours = study.q("""with f as (select pickup_borough as borough, weather_key, count(*) filter (payment_type = 'Flex Fare') as flex from trips_enriched group by all)
        select a.borough, a.hour_local, d.full_date, d.month, d.day_of_week, a.hour_key, d.is_holiday, a.weather_category, a.trip_count as trips, a.trip_count - coalesce(f.flex, 0) as street_trips from agg_hourly_demand a join dim_date d using (date_key) left join f using (borough, weather_key)""").with_columns(wet=pl.col("weather_category").replace_strict(WET))
    boroughs = pl.concat([matched_comparison(borough_hours.filter(pl.col("borough") == b), ["trips", "street_trips"], group="wet", draws=500).with_columns(slice=pl.lit(b)) for b in BOROUGHS])
    sliced = pl.concat(rows)
    wettest = hours.group_by("full_date").agg(pl.col("precipitation_mm").sum()).sort("precipitation_mm", descending=True)["full_date"].head(8).to_list()
    without = pl.concat([matched_comparison(hours.filter(pl.col("full_date") != day), ["trips", "street_trips"], group="wet", draws=300).filter(pl.col("group") == "Rain").with_columns(slice=pl.lit(f"without {day:%-d %b}")) for day in wettest[:4]]
                        + [matched_comparison(hours.filter(~pl.col("full_date").is_in(wettest[:4])), ["trips", "street_trips"], group="wet", draws=300).filter(pl.col("group") == "Rain").with_columns(slice=pl.lit("without all four"))])
    study.facts |= {"rain": {m: get(m) for m in rain["metric"].unique()}, "snow": {m: get(m, "Snow") for m in rain["metric"].unique()}, "rain_boroughs": boroughs, "rain_slices": sliced, "rain_without": without}
    study.exports["weather_impact_analysis"] = pl.concat([study.exports["weather_impact_analysis"], tidy(rain).with_columns(comparison=pl.lit("Any rain, any snow"))] + [
        tidy(part).with_columns(comparison=pl.lit("Rain: ") + part["slice"]) for part in (sliced, boroughs, without)])

    figure, axes = plt.subplots(1, 3, figsize=(13, 3.4), layout="constrained")
    first = pl.concat([rain.filter((pl.col("group") == "Rain") & (pl.col("metric") == m)) for m in ("trips", "street_trips", "flex_trips")])
    error_bars(axes[0], first, ["All trips", "Without Flex Fare", "Flex Fare only"], "Rain: number of trips")
    second = pl.concat([rain.filter((pl.col("group") == "Rain") & (pl.col("metric") == m)) for m in ("avg_distance", "avg_duration", "journey_time")])
    error_bars(axes[1], second, ["Average distance", "Average duration", "Same journey"], "Rain: distance and time")
    third = pl.concat([boroughs.filter((pl.col("group") == "Rain") & (pl.col("metric") == "trips") & (pl.col("slice") == b)) for b in BOROUGHS])
    error_bars(axes[2], third, BOROUGHS, "Rain: trips by borough")
    robust = without.filter(pl.col("metric") == "trips")["clear_of_zero"]
    part = lambda name, metric="trips": sliced.filter((pl.col("slice") == name) & (pl.col("metric") == metric)).row(0, named=True)  # noqa: E731
    who = Analysis("Rain: who takes the extra trips?", "If demand rises in rain, where does the rise come from?",
                   "The matched comparison for any rain, split by kind of trip, borough and part of the week, then repeated without the wettest days.",
                   [f"All trips: {interval(get('trips'))}.", f"Flex Fare trips: {interval(get('flex_trips'))}.", f"Every other trip: {interval(get('street_trips'))}.",
                    f"Peak hours: {interval(part('Peak hours'))}. Off-peak: {interval(part('Off-peak hours'))}.",
                    f"Weekdays: {interval(part('Weekdays'))}. Weekends: {interval(part('Weekends'))}.",
                    f"The all-trips result is clear of zero in {robust.sum()} of {len(robust)} repeats that leave out the wettest days."],
                   "The increase in rain is mainly app-booked Flex Fare trips. Ordinary trips do not clearly increase. One reading is that ordinary taxis are already full or slower in rain, so extra demand arrives through the app; the data cannot separate that from a change in how drivers accept trips.",
                   CAUTION + " Flex Fare grew most in March, which was also the wettest month; matching within the month removes most but not all of that overlap.",
                   tables=[("Rain and snow, all measures", tidy(rain)), ("Rain by part of the week", tidy(sliced).with_columns(sliced["slice"]).select("slice", pl.exclude("slice", "group"))), ("Rain and snow by borough", tidy(boroughs).with_columns(boroughs["slice"].alias("borough")).select("borough", pl.exclude("borough"))),
                           ("Without the wettest days", tidy(without).with_columns(without["slice"]).select("slice", pl.exclude("slice", "group")))],
                   charts=[save_chart(study.cfg, figure, "adv_rain", "Rain: trips by kind, distance and time, and trips by borough")])
    slower = Analysis("Rain slows taxis, and the average hides it", "Do trips take longer in rain?",
                      "Average duration mixes long and short trips. Here each trip is divided by the usual time for the same pickup zone, drop-off zone, hour, day type and month.",
                      [f"Average duration in rain: {interval(get('avg_duration'))}.", f"Average distance in rain: {interval(get('avg_distance'))}.", f"Time for the same journey in rain: {interval(get('journey_time'))}.", f"Average speed: {interval(get('avg_speed'))}."],
                      "Two changes cancel out: journeys take longer, and people take shorter ones. A dashboard of average duration would report that rain has no effect.",
                      CAUTION + f" The index covers journeys with at least 20 trips in the month, {study.one('select sum(journey_trips)::double / (select count(*) from fact_trips) as s from journey_hours')['s']:.0%} of all trips.")
    return [who, slower]


def lags(study: Study) -> Analysis:
    """Rain before and after the hour. Rain that has not fallen yet cannot cause demand, so it serves as a placebo."""
    hours = city_hours(study)
    keep = ~hours["is_holiday"].to_numpy()
    rain = ((hours["precipitation_mm"].to_numpy() > 0) & (hours["snowfall_cm"].to_numpy() == 0)).astype(float)
    snow = (hours["snowfall_cm"].to_numpy() > 0).astype(float)
    temperature = hours["temperature_c"].to_numpy().astype(float)
    dates = hours["full_date"].rank("dense").to_numpy()
    shifts = range(-6, 7)

    def shifted(values, k):
        out = np.full(len(values), np.nan)
        out[max(k, 0):len(values) + min(k, 0)] = values[max(-k, 0):len(values) - max(k, 0)]
        return out
    tables = {}
    calendar = group_codes(hours, "month", "day_of_week", "hour_key")
    for outcome in ("trips", "street_trips"):
        y = np.log(np.maximum(hours[outcome].to_numpy().astype(float), 1))
        for name, series in [("Rain", rain), ("Snow", snow)]:
            for k in shifts:
                x = shifted(series, k)
                use = keep & ~np.isnan(x)
                tables[outcome, name, k] = clustered_ols(y[use], x[use][:, None], calendar[use], dates[use])[0]
    y = np.log(hours["trips"].to_numpy().astype(float))
    change = temperature - shifted(temperature, 3)
    use = keep & ~np.isnan(change)
    warmth = clustered_ols(y[use], np.column_stack([temperature, change])[use], calendar[use], dates[use])
    # Same day, different hours: is demand higher in the wet hours than in the dry hours of that day?
    within = np.hstack([dummies(hours, "day_of_week", "hour_key"), dummies(hours, "full_date")])
    same_day = {o: clustered_ols(np.log(np.maximum(hours[o].to_numpy().astype(float), 1))[keep], np.column_stack([rain, snow])[keep], within[keep], dates[keep]) for o in ("trips", "street_trips", "flex_trips")}
    table = pl.DataFrame([{"outcome": LABELS[o], "weather": n, "hours_earlier": k, "difference_percent": 100 * (np.exp(r["effect"]) - 1), "low_percent": 100 * (np.exp(r["low"]) - 1), "high_percent": 100 * (np.exp(r["high"]) - 1), "p_value": r["p"]} for (o, n, k), r in tables.items()])
    rainy = table.filter((pl.col("outcome") == LABELS["trips"]) & (pl.col("weather") == "Rain"))
    now, before, after = (rainy.filter(pl.col("hours_earlier") == k).row(0, named=True) for k in (0, 3, -3))
    study.facts |= {"lag_now": now, "lag_before": before, "lag_after": after, "same_day": same_day}
    figure, ax = plt.subplots(figsize=(9.5, 3.6))
    ax.axvspan(-6.4, -0.5, color="#f4f4f4", zorder=0)
    e, lo, hi = (rainy[c].to_numpy() for c in ("difference_percent", "low_percent", "high_percent"))
    ax.errorbar(rainy["hours_earlier"], e, yerr=[e - lo, hi - e], fmt="o-", color=BLUE, ms=7, lw=1.5, elinewidth=1.5)
    ax.axhline(0, color="#999999", lw=1)
    ax.text(-6.2, ax.get_ylim()[1] * 0.93, "Rain has not fallen yet (placebo)", fontsize=9, color="#666666")
    ax.set(title="Demand is already higher hours before the rain arrives", xlabel="Hours between the rain and the trip (negative: rain comes later)", ylabel="Trips against comparable hours, %", xticks=list(shifts), xlim=(-6.4, 6.4))
    pct = lambda r: f"{100 * (np.exp(r['effect']) - 1):+.1f}% (95% interval {100 * (np.exp(r['low']) - 1):+.1f}% to {100 * (np.exp(r['high']) - 1):+.1f}%)"  # noqa: E731
    return Analysis("Before, during and after the rain", "Does rain have a delayed effect, and is the link real?",
                    "Regressions of hourly trips on rain or snow up to 6 hours earlier and up to 6 hours later, holding month, weekday and hour fixed; errors are clustered by date. A second test compares wet and dry hours of the same day.",
                    [f"Rain in the current hour goes with {now['difference_percent']:+.1f}% trips, rain three hours ago with {before['difference_percent']:+.1f}%, and rain that only falls three hours later with {after['difference_percent']:+.1f}%.",
                     f"Within the same day, rainy hours have {pct(same_day['trips'][0])} trips. For Flex Fare the figure is {pct(same_day['flex_trips'][0])}, and for all other trips {pct(same_day['street_trips'][0])}.",
                     f"Three-hour temperature change shows no clear link once temperature is known: {100 * warmth[1]['effect']:+.2f}% per °C (p = {warmth[1]['p']:.2f})." if warmth[1]["p"] > 0.05 else f"Each °C of warming over three hours goes with {100 * warmth[1]['effect']:+.2f}% trips (p = {warmth[1]['p']:.3f})."],
                    "Future rain 'predicts' demand about as well as current rain, so part of the link belongs to the day and not to the rain. People may act on the forecast, or wet days may simply have been busier days. There is no evidence of a delayed boost after rain stops. The Flex Fare link survives the same-day test.",
                    CAUTION + " Rain lasts for hours, so neighbouring lags overlap and cannot be fully separated.", tables=[("Every lag", table)], charts=[save_chart(study.cfg, figure, "adv_rain_lags", "Trips against comparable hours by time between rain and trip")])


def temperature(study: Study) -> Analysis:
    edges = study.cfg["weather"]["temperature_bands_c"]
    names = [f"Below {edges[0]} °C"] + [f"{a} to {b} °C" for a, b in zip(edges, edges[1:])] + [f"{edges[-1]} °C and over"]
    hours = city_hours(study).filter(~pl.col("is_holiday"))
    keys = ["month", "day_of_week", "hour_key"]
    measures = ["trips", "revenue", "avg_fare", "avg_distance", "journey_time"]
    hours = hours.with_columns(*[(pl.col(m) / pl.col(m).mean().over(keys)).alias(f"{m}_index") for m in measures], band=pl.col("temperature_c").cut(edges, labels=names, left_closed=True).cast(pl.String))
    table = pl.DataFrame({"band": names}).join(hours.group_by("band").agg(
        pl.len().alias("hours"), pl.col("full_date").n_unique().alias("days"), pl.col("trips").mean().alias("trips_per_hour"), pl.col("revenue").mean().alias("revenue_per_hour"),
        (pl.col("avg_fare") * pl.col("trips")).sum() / pl.col("trips").sum(), (pl.col("avg_duration") * pl.col("trips")).sum() / pl.col("trips").sum(), (pl.col("avg_distance") * pl.col("trips")).sum() / pl.col("trips").sum(),
        *[(100 * (pl.col(f"{m}_index").mean() - 1)).alias(f"{m}_against_usual_percent") for m in measures]), on="band", how="left", maintain_order="left").filter(pl.col("hours") > 0)
    dates = hours["full_date"].rank("dense").to_numpy()
    y, t = np.log(hours["trips"].to_numpy().astype(float)), hours["temperature_c"].to_numpy().astype(float)
    raw = np.corrcoef(t, hours["trips"].to_numpy().astype(float))[0, 1]
    slope = clustered_ols(y, t[:, None] / 10, group_codes(hours, *keys), dates)[0]
    dry = hours["precipitation_mm"].to_numpy() == 0
    slope_dry = clustered_ols(y[dry], t[dry][:, None] / 10, group_codes(hours.filter(pl.col("precipitation_mm") == 0), *keys), dates[dry])[0]
    study.facts |= {"temperature": slope, "temperature_raw": raw, "temperature_table": table, "temperature_max": hours["temperature_c"].max()}
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
    axes[0].bar(table["band"], table["trips_per_hour"], color=BLUE, width=0.6)
    axes[0].set(title="Unadjusted: warm hours look busy", ylabel="Trips per hour")
    axes[1].bar(table["band"], table["trips_against_usual_percent"], color=ORANGE, width=0.6)
    axes[1].axhline(0, color="#999999", lw=1)
    axes[1].set(title="Against the same month, weekday and hour", ylabel="Trips, % from usual", ylim=(-20, 20))
    for ax in axes:
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.grid(axis="x", visible=False)
    unit = lambda r: f"{100 * r['effect']:+.1f}% (95% interval {100 * r['low']:+.1f}% to {100 * r['high']:+.1f}%)"  # noqa: E731
    return Analysis("Temperature", "Do cold or mild hours have different demand?", "Hours in 5 °C bands, unadjusted and relative to the same month, weekday and hour, plus a regression with errors clustered by date.",
                    [f"Temperature and trips correlate at {raw:.2f} unadjusted. Holding the calendar fixed, 10 °C more goes with {unit(slope)} trips; in dry hours only, {unit(slope_dry)}.",
                     f"The coldest band runs {table['trips_against_usual_percent'][0]:+.1f}% and the warmest {table['trips_against_usual_percent'][-1]:+.1f}% against usual."],
                    "Temperature mostly tells you what time of day it is. No useful effect remains once that is removed.", CAUTION + f" The highest temperature was {hours['temperature_c'].max():.1f} °C, so nothing can be said about heat.",
                    tables=[("By temperature band", table)], charts=[save_chart(study.cfg, figure, "adv_temperature", "Trips by temperature band, unadjusted and adjusted")])


def combinations(study: Study) -> list[Analysis]:
    hours = city_hours(study)
    cold = pl.col("temperature_c") < 5
    heavy = study.cfg["weather"]["moderate_precip_mm"]
    hours = hours.with_columns(combined=pl.when(pl.col("wet") == "Clear").then(pl.when(cold).then(pl.lit("Dry, under 5 °C")).otherwise(pl.lit("Dry, 5 °C and over"))).when(pl.col("wet") == "Snow").then(pl.when(pl.col("temperature_c") < 0).then(pl.lit("Snow, below 0 °C")).otherwise(pl.lit("Snow, 0 °C and over")))
                               .when(cold).then(pl.lit("Rain, under 5 °C")).otherwise(pl.lit("Rain, 5 °C and over")),
                               peak_rain=pl.when(pl.col("wet") == "Snow").then(pl.lit("Snow")).when(pl.col("wet") == "Clear").then(pl.lit("Clear")).when((pl.col("precipitation_mm") >= heavy) & pl.col("is_peak")).then(pl.lit(f"Rain of {heavy:g} mm or more, peak")).when(pl.col("precipitation_mm") >= heavy).then(pl.lit(f"Rain of {heavy:g} mm or more, off-peak"))
                               .when(pl.col("is_peak")).then(pl.lit("Lighter rain, peak")).otherwise(pl.lit("Lighter rain, off-peak")))
    # Reference for temperature combinations is every dry hour, so the cold effect does not hide in the baseline.
    joined = hours.with_columns(combined=pl.when(pl.col("wet") == "Clear").then(pl.lit("Dry")).otherwise(pl.col("combined")))
    combined = matched_comparison(joined, ["trips", "street_trips", "journey_time"], group="combined", reference="Dry", draws=500)
    peak = matched_comparison(hours, ["trips", "street_trips", "journey_time"], group="peak_rain", draws=500)
    counts = hours.group_by("combined").agg(pl.len().alias("hours"), pl.col("full_date").n_unique().alias("days"), pl.col("trips").mean().alias("trips_per_hour"), pl.col("avg_duration").mean().alias("avg_duration_min")).sort("combined")
    study.exports["weather_impact_analysis"] = pl.concat([study.exports["weather_impact_analysis"], tidy(combined).with_columns(comparison=pl.lit("Temperature and precipitation together")), tidy(peak).with_columns(comparison=pl.lit("Rain intensity and peak"))])
    line = lambda frame, g: f"{g}: trips {interval(pick(frame, g, 'trips'))}, {pick(frame, g, 'trips')['days']} days"  # noqa: E731
    order = [g for g in ("Rain, under 5 °C", "Rain, 5 °C and over", "Snow, below 0 °C", "Snow, 0 °C and over") if g in combined["group"].to_list()]
    both = Analysis("Weather in combination", "Do temperature, rain, snow and rush hour act together?", f"Matched comparison with dry hours. Heat with rain cannot be tested: the warmest hour was {hours['temperature_c'].max():.1f} °C.",
                    [line(combined, g) + "." for g in order] + [line(peak, g) + "." for g in sorted(set(peak["group"])) if g != "Snow"],
                    "Compare the intervals, not the middle figures: most overlap, so no combination is clearly different from rain or snow alone.", CAUTION + " Some combinations rest on very few days.", tables=[("Hours in each combination", counts), ("Temperature with precipitation", tidy(combined)), ("Rain intensity and peak hours", tidy(peak))])

    # Snow days and the days after.
    daily = hours.group_by("full_date").agg(pl.col("snowfall_cm").sum().alias("snow_cm"), pl.col("trips").sum(), pl.col("street_trips").sum(), pl.col("journey_time").mean(), pl.col("month", "day_of_week").first(), pl.col("is_holiday").first()).sort("full_date")
    calm = daily.filter((pl.col("snow_cm") == 0) & ~pl.col("is_holiday"))
    usual = calm.group_by("month", "day_of_week").agg(pl.col("trips").mean().alias("usual_trips"), pl.col("journey_time").mean().alias("usual_time"))
    daily = daily.join(usual, on=["month", "day_of_week"], how="left").with_columns(against_usual_percent=100 * (pl.col("trips") / pl.col("usual_trips") - 1), journey_time_percent=100 * (pl.col("journey_time") / pl.col("usual_time") - 1)).sort("full_date")
    storms = daily.filter(pl.col("snow_cm") >= 3)["full_date"].to_list()
    rows = [daily.filter(pl.col("full_date").is_between(day, day + pl.duration(days=2))).with_columns(storm=pl.lit(f"{day:%-d %B}"), day_after=pl.int_range(pl.len())) for day in storms]
    after = pl.concat(rows).select("storm", "full_date", "day_after", "snow_cm", "trips", "against_usual_percent", "journey_time_percent", "is_holiday")
    first, second = (after.filter(pl.col("day_after") == k)["against_usual_percent"].mean() for k in (0, 1))
    big = after.filter(pl.col("day_after") == 0).sort("snow_cm").row(-1, named=True)
    nxt = after.filter((pl.col("storm") == big["storm"]) & (pl.col("day_after") == 1)).row(0, named=True)
    study.facts |= {"storms": after, "storm_day": first, "storm_next": second, "big_storm": big, "big_next": nxt}
    snow = Analysis("Snow days and the days after", "Does demand return after a snowstorm?", "Days with 3 cm of snow or more, and the two days after, against snow-free days of the same month and weekday.",
                    [f"{len(storms)} days had 3 cm or more. Trips averaged {first:+.0f}% on those days and {second:+.0f}% the day after.", f"The largest storm, {big['storm']} ({big['snow_cm']:.0f} cm), brought {big['against_usual_percent']:+.0f}% trips and {big['journey_time_percent']:+.0f}% on the time for the same journey. The next day was {nxt['against_usual_percent']:+.0f}%."],
                    "Storm losses do not carry over: demand is back to normal or above the next day. In the largest storm the remaining taxis moved faster, which fits emptier streets.", CAUTION + " Four storms are examples, not a sample. 14 February was also Valentine's Day.", tables=[("Snow days and the two days after", after)])
    return [both, snow]


def explorer(study: Study) -> str:
    """A small filterable view of hourly trips, drawn in the page from embedded data."""
    rows = study.q("""select case when borough in ('Manhattan', 'Queens', 'Brooklyn', 'Bronx') then borough else 'Other' end as borough, date_key, hour_key, any_value(day_of_week) as dow, any_value(weather_category) as weather, sum(trip_count)::int as trips, round(sum(total_revenue))::int as revenue, weather_key
        from agg_hourly_demand join dim_date using (date_key) group by all order by weather_key, borough""")
    names, kinds = [*BOROUGHS, "Other"], ORDER
    first = rows.filter(pl.col("borough") == names[0])
    data = {"date": first["date_key"].to_list(), "hour": first["hour_key"].to_list(), "dow": first["dow"].to_list(), "weather": [kinds.index(w) if w in kinds else -1 for w in first["weather"]],
            "trips": {b: rows.filter(pl.col("borough") == b)["trips"].to_list() for b in names}, "revenue": {b: rows.filter(pl.col("borough") == b)["revenue"].to_list() for b in names}}
    if {len(v) for v in data["trips"].values()} != {first.height}:
        raise ValueError("explorer series have different lengths")
    dates = (f"{study.facts['first']:%Y-%m-%d}", f"{study.facts['last']:%Y-%m-%d}")
    options = lambda items: "".join(f'<option value="{v}">{t}</option>' for v, t in items)  # noqa: E731
    return f"""<div class="explorer"><div class="controls">
<label>Borough <select id="x-borough">{options([("all", "All"), *[(b, b) for b in names]])}</select></label>
<label>Weather <select id="x-weather">{options([("all", "All"), *[(i, k) for i, k in enumerate(kinds)]])}</select></label>
<label>Days <select id="x-days">{options([("all", "All"), ("week", "Weekdays"), ("end", "Weekends")])}</select></label>
<label>From <input type="date" id="x-from" value="{dates[0]}" min="{dates[0]}" max="{dates[1]}"></label>
<label>To <input type="date" id="x-to" value="{dates[1]}" min="{dates[0]}" max="{dates[1]}"></label>
<label>Hours <input type="number" id="x-h0" value="0" min="0" max="23"> to <input type="number" id="x-h1" value="23" min="0" max="23"></label>
<label>Measure <select id="x-measure"><option value="trips">Trips</option><option value="revenue">Revenue, $</option></select></label></div>
<p id="x-summary" aria-live="polite"></p><div id="x-hour"></div><div id="x-day"></div></div>
<script>(() => {{
const D = {json.dumps(data, separators=(",", ":"))}, el = id => document.getElementById("x-" + id), num = n => Math.round(n).toLocaleString("en-US");
function draw() {{
  const b = el("borough").value, w = el("weather").value, d = el("days").value, m = el("measure").value, from = +el("from").value.replaceAll("-", ""), to = +el("to").value.replaceAll("-", ""), h0 = +el("h0").value, h1 = +el("h1").value;
  const series = b === "all" ? Object.values(D[m]) : [D[m][b]], sum = Array(24).fill(0), n = Array(24).fill(0), days = new Map();
  let total = 0, hours = 0;
  D.date.forEach((date, i) => {{
    if (date < from || date > to || D.hour[i] < h0 || D.hour[i] > h1 || (w !== "all" && D.weather[i] !== +w) || (d === "week" && D.dow[i] > 5) || (d === "end" && D.dow[i] < 6)) return;
    const v = series.reduce((a, s) => a + s[i], 0), h = D.hour[i];
    sum[h] += v; n[h]++; total += v; hours++; days.set(date, (days.get(date) || 0) + v);
  }});
  el("summary").textContent = hours ? `${{num(total)}} ${{m === "trips" ? "trips" : "dollars"}} in ${{num(hours)}} hours on ${{days.size}} days, ${{num(total / hours)}} per hour.` : "No hours match these filters.";
  const unit = m === "trips" ? "Trips" : "Revenue, $", base = {{template: "plotly_white", height: 300, margin: {{l: 60, r: 20, t: 44, b: 44}}, font: {{family: "system-ui, sans-serif", size: 12, color: "#191919"}}}};
  const show = (id, x, y, title, type, axis) => Plotly.react(el(id), [{{x, y, type: "bar", marker: {{color: "#257de0"}}}}], {{...base, title: {{text: title, font: {{size: 14}}, x: 0, xref: "paper"}}, xaxis: {{title: {{text: axis}}, type, dtick: type === "linear" ? 3 : undefined}}, yaxis: {{title: {{text: unit}}, rangemode: "tozero", gridcolor: "#e7e7e7"}}}}, {{displaylogo: false, responsive: true}});
  show("hour", [...Array(24).keys()], sum.map((s, i) => n[i] ? s / n[i] : null), "Average per matching hour", "linear", "Hour of pickup");
  const keys = [...days.keys()]; show("day", keys.map(k => String(k).replace(/(....)(..)(..)/, "$1-$2-$3")), keys.map(k => days.get(k)), "Total of matching hours by date", "date", "Date");
}}
document.querySelectorAll(".explorer select, .explorer input").forEach(e => e.addEventListener("change", draw)); draw();
}})();</script>"""


def analyse(study: Study) -> list[Analysis]:
    return [overview(study), *rain_investigation(study), lags(study), temperature(study), *combinations(study)]
