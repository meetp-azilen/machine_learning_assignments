"""When people travel, how regular it is, and when it changed."""
import numpy as np
import plotly.graph_objects as go
import polars as pl

from src.eda.advanced.base import BOROUGHS, SERIES, Study, absorb, change_point, city_hours, dummies, interactive, p_text, robust_z
from src.eda.common import BLUE, ORANGE, Analysis, change, plt, save_chart
from src.eda.temporal_analysis import DAYS, MONTHS, hour_label

BLUE_SCALE = [[0, "#ffffff"], [0.25, "#cce3fd"], [0.65, "#338ced"], [1, "#0e3d7e"]]


def daily_table(study: Study) -> pl.DataFrame:
    return study.q("""select full_date, any_value(month) as month, any_value(day_of_week) as day_of_week, any_value(is_holiday) as is_holiday, count(*) as trips,
        count(*) filter (payment_type = 'Flex Fare') as flex_trips, sum(net_revenue)::double as revenue, avg(valid_fare) as avg_fare, avg(valid_duration) as avg_duration,
        avg(valid_distance) as avg_distance from trips_enriched group by 1 order by 1""")


def rhythm(study: Study) -> Analysis:
    hours = city_hours(study)
    grid = hours.group_by("day_of_week", "hour_key").agg(pl.col("trips").mean()).sort("day_of_week", "hour_key")
    matrix = grid.pivot(on="hour_key", index="day_of_week", values="trips").drop("day_of_week").to_numpy()
    profile = hours.group_by("hour_key").agg(
        pl.col("trips").mean().alias("trips_per_hour"), pl.col("trips").filter(~pl.col("is_weekend")).mean().alias("weekday"), pl.col("trips").filter(pl.col("is_weekend")).mean().alias("weekend"),
        (pl.col("revenue").sum() / pl.col("trips").sum()).alias("revenue_per_trip"), pl.col("revenue").mean().alias("revenue_per_hour")).sort("hour_key")
    money = study.q("""select hour_key, avg(valid_fare) as avg_fare, median(valid_fare) as median_fare, avg(valid_duration) as avg_duration_min, avg(valid_distance) as avg_distance_mi,
        60 * sum(valid_distance) filter (valid_duration is not null) / sum(valid_duration) filter (valid_distance is not null) as speed_mph from trips_enriched group by 1 order by 1""")
    dropoffs = study.q("select hour(dropoff_at)::int as hour_key, count(*) as dropoffs from fact_trips group by 1 order by 1")
    slots = grid.sort("trips", descending=True)
    top_fifth = slots.head(34)["trips"].sum() / slots["trips"].sum()
    parts = hours.with_columns(part=pl.when(pl.col("hour_key") < 6).then(pl.lit("Night (0-6)")).when(pl.col("hour_key") < 12).then(pl.lit("Morning (6-12)"))
                               .when(pl.col("hour_key") < 17).then(pl.lit("Afternoon (12-17)")).when(pl.col("hour_key") < 21).then(pl.lit("Evening (17-21)")).otherwise(pl.lit("Late evening (21-24)")))
    parts = parts.group_by("part").agg(pl.col("trips").mean().alias("trips_per_hour"), (100 * pl.col("trips").sum() / hours["trips"].sum()).alias("percent_of_trips"),
                                       (pl.col("revenue").sum() / pl.col("trips").sum()).alias("revenue_per_trip")).sort("trips_per_hour", descending=True)
    figure = go.Figure(go.Heatmap(z=matrix, x=[hour_label(h) for h in range(24)], y=DAYS, colorscale=BLUE_SCALE, zmin=0, xgap=2, ygap=2, colorbar={"title": "Trips/hour"},
                                  hovertemplate="%{y} %{x}<br>%{z:,.0f} trips an hour<extra></extra>"))
    figure.update_yaxes(autorange="reversed", title="Weekday")
    figure.update_xaxes(title="Hour of pickup")
    high, low = profile.sort("trips_per_hour").row(-1, named=True), profile.sort("trips_per_hour").row(0, named=True)
    first, last = slots.row(0, named=True), slots.row(-1, named=True)
    study.facts |= {"peak_hour": high, "low_hour": low, "top_fifth": top_fifth, "profile": profile, "hour_money": money}
    study.exports["hourly_demand_analysis"] = hours.select(
        "weather_key", "hour_local", "month", "day_of_week", "hour_key", "is_holiday", "is_peak", "trips", "flex_trips", "street_trips", "revenue", "avg_fare", "avg_duration", "avg_distance",
        "journey_time", "temperature_c", "precipitation_mm", "snowfall_cm", "weather_category")
    return Analysis("The weekly rhythm", "When is demand highest and lowest?",
                    "Average trips per hour for each weekday and hour, so months of different length compare fairly.",
                    [f"The busiest hour is {hour_label(high['hour_key'])} with {high['trips_per_hour']:,.0f} trips on average, {high['trips_per_hour'] / low['trips_per_hour']:.0f} times the {hour_label(low['hour_key'])} low of {low['trips_per_hour']:,.0f}.",
                     f"The busiest slot of the week is {DAYS[first['day_of_week'] - 1]} {hour_label(first['hour_key'])} ({first['trips']:,.0f} trips); the quietest is {DAYS[last['day_of_week'] - 1]} {hour_label(last['hour_key'])} ({last['trips']:,.0f}).",
                     f"The busiest fifth of the week's 168 hours carries {top_fifth:.0%} of all trips."],
                    "Weekday demand is an evening story; weekends stay busy past midnight. The slots are predictable enough to roster against.",
                    "Completed trips only: people who found no taxi are not counted.",
                    tables=[("By hour of pickup", profile.join(money, on="hour_key").join(dropoffs, on="hour_key").sort("hour_key")), ("By part of the day", parts)],
                    embeds=[interactive(figure, "heatmap", "Average trips by weekday and hour", 360)])


def what_explains_demand(study: Study) -> Analysis:
    hours = city_hours(study).filter(~pl.col("is_holiday"))
    y = np.log(hours["trips"].cast(pl.Float64).to_numpy())
    weather = np.column_stack([hours["temperature_c"].to_numpy(), hours["precipitation_mm"].to_numpy() > 0, hours["precipitation_mm"].to_numpy() >= 2.5, hours["snowfall_cm"].to_numpy() > 0]).astype(float)
    total = ((y - y.mean()) ** 2).sum()

    def share(controls):  # adjusted for the number of columns used
        rank = np.linalg.matrix_rank(controls)
        return 1 - (absorb(controls, y)[0] ** 2).sum() / (len(y) - rank) / (total / (len(y) - 1))
    slot, month = dummies(hours, "day_of_week", "hour_key"), dummies(hours, "month")
    steps = [("Hour of day", share(dummies(hours, "hour_key"))), ("+ weekday (each weekday has its own daily shape)", share(slot)),
             ("+ month", share(np.hstack([slot, month]))), ("+ weather (temperature, rain, heavy rain, snow)", share(np.hstack([slot, month, weather])))]
    table = pl.DataFrame(steps, schema=["model", "variation_explained"], orient="row").with_columns(pl.col("variation_explained") * 100).with_columns(added=pl.col("variation_explained").diff().fill_null(pl.col("variation_explained")))
    alone = 100 * share(np.hstack([np.ones((len(y), 1)), weather]))
    study.facts |= {"explained": table, "weather_added": table["added"][-1], "weather_of_rest": table["added"][-1] / (100 - table["variation_explained"][-2]), "hour_explained": table["added"][0], "weather_alone": alone}
    figure, ax = plt.subplots(figsize=(9, 2.6))
    ax.barh(table["model"], table["added"], left=[0] + table["variation_explained"].to_list()[:-1], color=[SERIES[0]] * 3 + [ORANGE], height=0.6)
    for i, (added, end) in enumerate(table.select("added", "variation_explained").rows()):
        ax.text(end + 1, i, f"+{added:.1f}", va="center", fontsize=9)
    ax.set(title="Each step adds this much to the explained variation", xlabel="% of the variation in hourly demand explained", xlim=(0, 110))
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    return Analysis("What explains demand", "How much does weather matter next to the clock and the calendar?",
                    "Linear models of the logarithm of hourly trips, adding one group of variables at a time. Shares are adjusted for the number of variables. Holidays left out.",
                    [f"The hour of day alone explains {table['added'][0]:.0f}% of the variation; adding the weekday brings it to {table['variation_explained'][1]:.0f}%.",
                     f"Once hour, weekday and month are known, weather explains {table['added'][-1] / (100 - table['variation_explained'][-2]):.1%} of what is left ({table['added'][-1]:.2f} percentage points). On its own it appears to explain {alone:.0f}%, mostly because warm hours are daytime hours."],
                    "Rosters built on the weekly pattern already capture almost everything. Weather is a fine adjustment, not a driver.",
                    "The logarithm gives quiet hours as much weight as busy ones.", tables=[("Variation explained", table)],
                    charts=[save_chart(study.cfg, figure, "adv_variance_explained", "Share of demand variation explained by hour, weekday, month and weather")])


def trend(study: Study) -> list[Analysis]:
    daily = daily_table(study)
    trips = daily["trips"].cast(pl.Float64).to_numpy()
    weekday = daily["day_of_week"].to_numpy()
    # Classical decomposition: centred 7-day mean, then weekday effect, then what is left.
    smooth = np.full(len(trips), np.nan)
    smooth[3:-3] = np.convolve(trips, np.ones(7) / 7, "valid")
    off = trips / smooth
    ordinary = ~daily["is_holiday"].to_numpy()
    season = np.array([np.nanmean(off[(weekday == d) & ordinary]) for d in range(1, 8)])
    season /= season.mean()
    residual = off / season[weekday - 1] - 1
    z = robust_z(residual)
    daily = daily.with_columns(rolling_mean_7d=pl.col("trips").rolling_mean(7), rolling_std_7d=pl.col("trips").rolling_std(7), change_from_previous_day_percent=100 * pl.col("trips").pct_change(),
                               change_from_same_day_last_week_percent=100 * pl.col("trips").pct_change(7), trend=pl.Series(smooth), unexplained_percent=pl.Series(100 * residual), robust_z=pl.Series(z)).with_columns(
        pl.col("trend", "unexplained_percent", "robust_z").fill_nan(None))
    weather = study.q("select hour_local::date as full_date, sum(precipitation_mm) as rain_mm, sum(snowfall_cm) as snow_cm from dim_weather group by 1")
    unusual = daily.filter(pl.col("robust_z").abs() > 3).join(weather, on="full_date").sort("full_date").select(
        "full_date", pl.col("day_of_week").map_elements(lambda d: DAYS[d - 1], pl.String).alias("day"), "trips", "unexplained_percent", "robust_z", "is_holiday", "rain_mm", "snow_cm")
    known = np.isfinite(residual)
    logs = {"Trend": np.log(smooth[known]), "Weekday": np.log(season[weekday - 1][known]), "Unexplained": np.log1p(residual[known])}
    parts = pl.DataFrame([(k, 100 * v.var() / sum(x.var() for x in logs.values())) for k, v in logs.items()], schema=["component", "share_of_variation_percent"], orient="row")
    weekly = study.q("""select date_trunc('week', full_date)::date as week_starting, count(*) as trips, count(distinct full_date) as days, count(*) filter (payment_type = 'Flex Fare') as flex_trips,
        sum(net_revenue)::double as revenue, avg(valid_fare) as avg_fare, avg(valid_duration) as avg_duration_min from trips_enriched group by 1 order by 1""").with_columns(
        change_percent=100 * pl.col("trips").pct_change())

    figure = go.Figure()
    figure.add_scatter(x=daily["full_date"], y=daily["trips"], name="Trips per day", line={"color": "#84b9f3", "width": 1.5}, hovertemplate="%{x|%a %b %-d}: %{y:,} trips<extra></extra>")
    figure.add_scatter(x=daily["full_date"], y=smooth, name="7-day average", line={"color": "#0e3d7e", "width": 2.5}, hovertemplate="%{y:,.0f}<extra>7-day average</extra>")
    odd = daily.filter(pl.col("robust_z").abs() > 3)
    figure.add_scatter(x=odd["full_date"], y=odd["trips"], mode="markers", name="Unusual day", marker={"color": ORANGE, "size": 10}, customdata=odd["unexplained_percent"], hovertemplate="%{x|%a %b %-d}: %{y:,} trips, %{customdata:+.0f}% against expected<extra></extra>")
    figure.update_yaxes(title="Trips", rangemode="tozero")
    figure.update_xaxes(title="Date")
    share = dict(parts.iter_rows())
    worst = unusual.sort("unexplained_percent").row(0, named=True)
    study.facts |= {"daily": daily, "unusual_days": unusual, "worst_day": worst}
    decomposition = Analysis(
        "Trend, weekly cycle and unusual days", "Is demand stable, growing, cyclical or erratic?",
        "Each day is split into a 7-day average, a weekday effect and an unexplained rest. Days whose rest is more than 3 robust standard deviations from normal are marked. The first and last three days have no centred average.",
        [f"The weekday cycle makes up {share['Weekday']:.0f}% of the variation between days, the trend {share['Trend']:.0f}%, and {share['Unexplained']:.0f}% is left over.",
         f"{unusual.height} days stand out. The largest shortfall was {worst['full_date']:%A %-d %B} at {worst['unexplained_percent']:+.0f}% of the expected level, with {worst['snow_cm']:.0f} cm of snow.",
         f"Between full weeks, trips changed by {weekly.filter(pl.col('days') == 7)['change_percent'].min():+.0f}% to {weekly.filter(pl.col('days') == 7)['change_percent'].max():+.0f}% on the week before."],
        "Demand has a strong weekly cycle and rose through the quarter. True surprises are rare and most have a visible cause: a holiday, a storm, or the days beside them.",
        "Three months cannot separate growth from the usual spring rise. January starts from the New Year low.",
        tables=[("Unusual days", unusual), ("Share of day-to-day variation", parts), ("By week", weekly), ("By day", daily.drop("month", "trend"))],
        embeds=[interactive(figure, "daily", "Trips per day, with unusual days marked")])

    # Change points: remove the weekday pattern and holidays first.
    tips = study.q("select full_date, avg(tip_rate) as tip_rate from tipped_trips group by 1 order by 1")
    slow = study.q("""with b as (select pickup_zone_id, dropoff_zone_id, is_weekend, hour_key, sum(typical_duration * trips) / sum(trips) as typical from journeys group by all)
        select full_date, sum(valid_duration)::double / sum(typical) as journey_time from comparable_trips join b using (pickup_zone_id, dropoff_zone_id, is_weekend, hour_key) group by 1 order by 1""")
    series = daily.filter(~pl.col("is_holiday")).join(tips, on="full_date").join(slow, on="full_date").sort("full_date").with_columns(
        flex_share=pl.col("flex_trips") / pl.col("trips"), street_trips=pl.col("trips") - pl.col("flex_trips"))
    rows = []
    for column, label in [("trips", "All trips"), ("street_trips", "Trips other than Flex Fare"), ("flex_share", "Flex Fare share of trips"), ("avg_fare", "Average fare"), ("avg_distance", "Average distance"), ("avg_duration", "Average duration"),
                          ("journey_time", "Time for the same journey"), ("tip_rate", "Card tip rate")]:
        values = series[column].cast(pl.Float64).to_numpy()
        days = series["day_of_week"].to_numpy()
        adjusted = values - np.array([values[days == d].mean() for d in range(1, 8)])[days - 1]
        at, p = change_point(adjusted)
        before, after = values.mean() + adjusted[:at].mean(), values.mean() + adjusted[at:].mean()
        rows.append({"measure": label, "best_split": series["full_date"][at], "level_before": before, "level_after": after, "change_percent": 100 * (after / before - 1), "p_value": p})
    points = pl.DataFrame(rows)
    by = {r["measure"]: r for r in rows}
    flex, journey = by["Flex Fare share of trips"], by["Time for the same journey"]
    months = study.q("""select month, count(distinct full_date) as days, count(*) / count(distinct full_date) as trips_per_day, count(*) filter (payment_type = 'Flex Fare') / count(distinct full_date) as flex_per_day,
        sum(net_revenue)::double / count(distinct full_date) as revenue_per_day from trips_enriched group by 1 order by 1""")
    first, last = months.row(0, named=True), months.row(-1, named=True)
    growth = last["trips_per_day"] - first["trips_per_day"]
    flex_part = (last["flex_per_day"] - first["flex_per_day"]) / growth
    study.facts |= {"points": points, "growth": growth / first["trips_per_day"], "flex_growth_share": flex_part, "flex_change": flex, "journey_change": journey, "months": months,
                    "street_growth": (last["trips_per_day"] - last["flex_per_day"]) / (first["trips_per_day"] - first["flex_per_day"]) - 1}
    figure2, axes = plt.subplots(1, 3, figsize=(12, 3.3), layout="constrained")
    for ax, column, title, scale in [(axes[0], "street_trips", "Trips other than Flex Fare (thousands a day)", 1e-3), (axes[1], "flex_share", "Flex Fare share (%)", 100), (axes[2], "journey_time", "Time for the same journey (1.0 = typical)", 1)]:
        ax.plot(series["full_date"], series[column] * scale, color=BLUE, lw=1.5)
        split = by[{"street_trips": "Trips other than Flex Fare", "flex_share": "Flex Fare share of trips", "journey_time": "Time for the same journey"}[column]]
        ax.hlines(split["level_before"] * scale, series["full_date"][0], split["best_split"], color=ORANGE, lw=2)
        ax.hlines(split["level_after"] * scale, split["best_split"], series["full_date"][-1], color=ORANGE, lw=2)
        ax.set_title(title, fontsize=10)
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b"))
        ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator())
    shifts = Analysis(
        "When did things change?", "Did demand, fares, traffic or payment shift during the quarter?",
        "For each daily series the weekday pattern is removed, then the split that best separates two levels is found (CUSUM). P-values shuffle whole weeks. A steady rise also counts as a change.",
        [f"Trips per day rose {growth / first['trips_per_day']:.0%} from {MONTHS[first['month']]} to {MONTHS[last['month']]}. Flex Fare trips account for {flex_part:.0%} of that rise.",
         f"The Flex Fare share moved from {flex['level_before']:.1%} to {flex['level_after']:.1%} of trips around {flex['best_split']:%-d %B} ({p_text(flex['p_value'])}).",
         f"The same journey took {change(journey['level_after'] / journey['level_before'] - 1).replace('higher', 'longer').replace('lower', 'less')} after {journey['best_split']:%-d %B} ({p_text(journey['p_value'])})."],
        "The growth has two parts: ordinary taxi demand recovering from January, and a newer kind of booking that grew much faster. They need separate forecasts.",
        "Eight series were tested and the p-values are not corrected for that. The quarter opens with the New Year lull, which exaggerates any rise.",
        tables=[("Best single split per series", points), ("By month, per day", months)], charts=[save_chart(study.cfg, figure2, "adv_change_points", "Daily series with the level before and after the best split")])
    return [decomposition, shifts]


def volatility(study: Study) -> Analysis:
    def spread(frame, *groups):  # variation around the usual level for the same month, weekday and hour
        keys = [*[g for g in groups if g != "hour_key"], "month", "day_of_week", "hour_key"]
        return (frame.filter(~pl.col("is_holiday")).with_columns(index=pl.col("trips") / pl.col("trips").mean().over(keys)).filter(pl.col("index").is_finite())
                .group_by(groups).agg(pl.col("trips").mean().alias("trips_per_hour"), (100 * pl.col("index").std()).alias("variation_percent")))
    hours = spread(city_hours(study), "hour_key").sort("hour_key")
    boroughs = spread(study.q("""select borough, hour_key, month(hour_local) as month, isodow(hour_local) as day_of_week, trip_count as trips, d.is_holiday
        from agg_hourly_demand a join dim_date d using (date_key)""").filter(pl.col("borough").is_in(BOROUGHS)), "borough").sort("trips_per_hour", descending=True)
    # Zones by day, so that quiet hours do not swamp the measure. Random counts alone vary by 1 / sqrt(mean): compare with that.
    zones = study.q("""with d as (select pickup_zone_id, pickup_zone as zone, pickup_borough as borough, full_date, month, day_of_week, count(*) as n from trips_enriched where not is_holiday and pickup_zone_id < 264 group by all),
        i as (select *, avg(n) over (partition by pickup_zone_id, month, day_of_week) as m from d)
        select zone, borough, avg(n) as trips_per_day, 100 * stddev(n / m) as variation_percent, 100 / sqrt(avg(n)) as variation_from_chance_percent from i group by pickup_zone_id, zone, borough having avg(n) >= 100 order by variation_percent desc""")
    figure, ax = plt.subplots(figsize=(9, 3.2))
    ax.bar(hours["hour_key"], hours["variation_percent"], color=BLUE, width=0.7)
    ax.set(title="Late evening and the small hours are the least predictable", xlabel="Hour of pickup", ylabel="Variation around normal, %", xticks=range(0, 24, 2))
    ax.grid(axis="x", visible=False)
    wild, calm = hours.sort("variation_percent").row(-1, named=True), hours.sort("variation_percent").row(0, named=True)
    study.facts |= {"wild": wild, "calm": calm, "zone_volatility": zones, "borough_volatility": boroughs}
    return Analysis("Where demand is hard to predict", "Which hours and places vary most from their own normal?",
                    "Standard deviation of trips around the average for the same month, weekday and hour. Zones are measured by day and need at least 100 pickups a day.",
                    [f"{hour_label(wild['hour_key'])} varies most ({wild['variation_percent']:.0f}% around normal) and {hour_label(calm['hour_key'])} least ({calm['variation_percent']:.0f}%).",
                     f"{boroughs.sort('variation_percent')['borough'][0]} is the steadiest borough ({boroughs['variation_percent'].min():.0f}%).",
                     f"The most erratic zones are {', '.join(zones['zone'].head(3))}."],
                    "Daytime can run on a fixed roster. Late evening needs a reserve that can be called in.",
                    "Small zones vary partly by chance; the table shows how much chance alone would give. Each normal rests on four or five days, which understates the variation a little.",
                    tables=[("By hour", hours), ("By borough", boroughs), ("Fifteen most variable zones", zones.head(15)), ("Ten steadiest zones", zones.tail(10))],
                    charts=[save_chart(study.cfg, figure, "adv_volatility", "Variation around normal demand by hour")])


def calendar(study: Study) -> Analysis:
    daily = daily_table(study).filter(~pl.col("is_holiday"))
    daily = daily.with_columns(index=pl.col("trips") / pl.col("trips").mean().over("month", "day_of_week"), day=pl.col("full_date").dt.day(), last=pl.col("full_date").dt.month_end().dt.day())
    table = daily.with_columns(part=pl.when(pl.col("day") <= 3).then(pl.lit("First three days")).when(pl.col("day") > pl.col("last") - 3).then(pl.lit("Last three days")).otherwise(pl.lit("Middle"))).group_by("part").agg(
        pl.len().alias("days"), (100 * (pl.col("index").mean() - 1)).alias("against_usual_percent"), (100 * pl.col("index").std()).alias("spread_percent")).sort("part")
    spikes = study.q("""with z as (select pickup_zone as zone, pickup_zone_id, full_date, hour_key, day_of_week, weather_category, count(*) as trips from trips_enriched where not is_holiday group by all),
        b as (select *, median(trips) over (partition by pickup_zone_id, day_of_week, hour_key) as usual from z)
        select zone, full_date, hour_key, trips, usual, trips / usual as times_usual, weather_category from b where trips >= 250 and trips >= 3 * usual order by times_usual desc""")
    zones = spikes["zone"].value_counts(sort=True)
    night = spikes.filter((pl.col("hour_key") >= 22) | (pl.col("hour_key") <= 1)).height
    ends = dict(table.select("part", "against_usual_percent").iter_rows())
    study.facts |= {"spikes": spikes, "spike_zones": zones, "spike_night": night}
    return Analysis("Month ends and sudden spikes", "Does demand jump at month boundaries, or in particular places?",
                    "Days are compared with the usual level for the same month and weekday. A spike is a zone and hour with at least 250 pickups and three times its own median for that weekday and hour. Holidays left out.",
                    [f"The first three days of a month run {ends['First three days']:+.1f}% and the last three {ends['Last three days']:+.1f}% against usual, on nine days or fewer each.",
                     f"{spikes.height} zone-hours spiked. {night} fell between 22:00 and 02:00; {zones['zone'][0]} had the most ({zones['count'][0]})."],
                    "No month-end pattern is established: the first days include the New Year week. Spikes cluster at airports and near large venues and stations late in the evening, which fits delayed flights and event finishes. The data does not name the cause.",
                    "Matching spikes to flight delays or an events calendar would test that.", tables=[("Start, middle and end of month", table), ("Largest spikes", spikes.head(20)), ("Spikes per zone", zones)])


def analyse(study: Study) -> list[Analysis]:
    return [rhythm(study), what_explains_demand(study), *trend(study), volatility(study), calendar(study)]
