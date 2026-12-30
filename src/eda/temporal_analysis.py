"""When people travel."""
import duckdb
import polars as pl

from src.eda.common import BLUE, BLUES, ORANGE, Analysis, change, plt, save_chart
from src.utils.config import Config
from src.utils.db import query

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def hour_label(hour: int) -> str:
    return f"{hour:02d}:00"


def demand_by_hour(cfg: Config, con: duckdb.DuckDBPyConnection) -> Analysis:
    hourly = query(con, """select hour_key, avg(trips) filter (day_of_week <= 5) as weekday_trips_per_hour,
        avg(trips) filter (day_of_week >= 6) as weekend_trips_per_hour, avg(trips) as trips_per_hour
        from city_hours group by 1 order by 1""")
    grid = query(con, "select day_of_week, hour_key, avg(trips) as trips from city_hours group by all order by all")
    dropoffs = query(con, """with p as (select hour_key, count(*) as pickups from fact_trips group by 1),
        d as (select hour(dropoff_at) as hour_key, count(*) as dropoffs from fact_trips group by 1)
        select hour_key, pickups, dropoffs, dropoffs - pickups as net_arrivals from p join d using (hour_key) order by 1""")
    parts = query(con, """select case when hour_key between 6 and 11 then 'Morning (06-12)'
        when hour_key between 17 and 20 then 'Evening (17-21)' end as period, avg(trips) as trips_per_hour
        from city_hours where period is not null group by 1 order by 1""")
    peak = query(con, """select is_peak, count(*) as trips, count(*) / count(distinct weather_key) as trips_per_hour,
        avg(valid_fare) as avg_fare, avg(valid_duration) as avg_duration_min, sum(net_revenue) as revenue
        from trips_enriched where not is_weekend group by 1 order by 1 desc""")

    figure, ax = plt.subplots()
    ax.plot(hourly["hour_key"], hourly["weekday_trips_per_hour"], lw=2, color=BLUE, label="Weekday")
    ax.plot(hourly["hour_key"], hourly["weekend_trips_per_hour"], lw=2, color=ORANGE, label="Weekend")
    ax.set(title="Weekdays climb to an early evening peak; weekends stay busy past midnight", xlabel="Hour of pickup",
           ylabel="Average trips per hour", xticks=range(0, 24, 3), ylim=(0, None))
    ax.legend()
    charts = [save_chart(cfg, figure, "demand_by_hour", "Average trips by hour, weekday against weekend")]

    matrix = grid.pivot(on="hour_key", index="day_of_week", values="trips").drop("day_of_week").to_numpy()
    figure, ax = plt.subplots(figsize=(10, 3.4))
    image = ax.imshow(matrix, aspect="auto", cmap=BLUES, vmin=0)
    ax.set(title="Average trips by weekday and hour", xlabel="Hour of pickup", xticks=range(0, 24, 2), yticks=range(7), yticklabels=DAYS)
    ax.grid(False)
    figure.colorbar(image, label="Trips per hour")
    charts.append(save_chart(cfg, figure, "demand_heatmap", "Heatmap of average trips by weekday and hour"))

    figure, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(dropoffs["hour_key"], dropoffs["pickups"] / 1000, lw=2, color=BLUE, label="Pickups")
    ax.plot(dropoffs["hour_key"], dropoffs["dropoffs"] / 1000, lw=2, color=ORANGE, label="Drop-offs")
    ax.set(title="Drop-offs follow pickups with a short delay", xlabel="Hour of day", ylabel="Trips (thousands)", xticks=range(0, 24, 3), ylim=(0, None))
    ax.legend()
    charts.append(save_chart(cfg, figure, "pickups_dropoffs_by_hour", "Pickups and drop-offs by hour"))

    top = hourly.sort("trips_per_hour", descending=True)
    busiest = grid.sort("trips", descending=True).row(0, named=True)
    on_peak, off_peak = peak.rows(named=True)
    return Analysis(
        "Demand by hour", "When during the day is demand highest?",
        "Average trips per hour of the day, so weekdays and weekends compare fairly despite there being more weekdays. "
        f"Peak hours are {', '.join(map(str, cfg['peak_hours']))} on weekdays.",
        [f"The busiest hour is {hour_label(top['hour_key'][0])} with {top['trips_per_hour'][0]:,.0f} trips on average; the quietest is "
         f"{hour_label(top['hour_key'][-1])} with {top['trips_per_hour'][-1]:,.0f}.",
         f"The single busiest slot of the week is {DAYS[busiest['day_of_week'] - 1]} {hour_label(busiest['hour_key'])}, with {busiest['trips']:,.0f} trips.",
         f"Evening hours average {parts['trips_per_hour'][0]:,.0f} trips against {parts['trips_per_hour'][1]:,.0f} in the morning.",
         f"On weekdays, peak hours carry {on_peak['trips_per_hour']:,.0f} trips per hour against {off_peak['trips_per_hour']:,.0f} off-peak, "
         f"with an average fare of ${on_peak['avg_fare']:.2f} against ${off_peak['avg_fare']:.2f}."],
        "Driver supply matters most in the late afternoon and early evening, and on weekend nights. Any comparison across "
        "weather or zones must hold the hour constant, because the hour alone moves demand many times over.",
        "Only completed yellow taxi trips are recorded. People who could not find a taxi, and app-based rides, are not visible.",
        headline=f"Demand peaks at {hour_label(top['hour_key'][0])} with {top['trips_per_hour'][0]:,.0f} trips an hour, "
                 f"{top['trips_per_hour'][0] / top['trips_per_hour'][-1]:.0f} times the {hour_label(top['hour_key'][-1])} low.",
        tables=[("Trips per hour", hourly), ("Peak against off-peak, weekdays", peak), ("Pickups and drop-offs by hour", dropoffs)],
        charts=charts)


def demand_by_date(cfg: Config, con: duckdb.DuckDBPyConnection) -> Analysis:
    daily = query(con, """select full_date, any_value(day_of_week) as day_of_week, any_value(is_holiday) as is_holiday,
        sum(trips)::bigint as trips, sum(revenue) as revenue, sum(snowfall_cm) as snowfall_cm, sum(precipitation_mm) as precipitation_mm
        from city_hours group by 1 order by 1""")
    weekday = query(con, """with d as (select full_date, any_value(day_of_week) as dow, sum(trips) as trips, sum(revenue) as revenue
        from city_hours group by 1) select dow as day_of_week, avg(trips) as trips_per_day, avg(revenue) as revenue_per_day
        from d group by 1 order by 1""").with_columns(day=pl.Series(DAYS)).select("day", "trips_per_day", "revenue_per_day")
    weekly = query(con, """select date_trunc('week', full_date)::date as week_starting, count(distinct full_date) as days,
        sum(trips)::bigint as trips, sum(trips) / count(distinct full_date) as trips_per_day, sum(revenue) as revenue
        from city_hours group by 1 order by 1""")
    monthly = query(con, """select month, count(distinct full_date) as days, sum(trips)::bigint as trips,
        sum(trips) / count(distinct full_date) as trips_per_day, sum(revenue) as revenue,
        sum(revenue) / count(distinct full_date) as revenue_per_day from city_hours group by 1 order by 1""")
    split = query(con, """select case when is_weekend then 'Weekend' else 'Weekday' end as day_type,
        count(*) / count(distinct full_date) as trips_per_day, avg(valid_fare) as avg_fare, avg(valid_duration) as avg_duration_min,
        sum(net_revenue)::double / count(distinct full_date) as revenue_per_day from trips_enriched group by 1 order by 1""")

    figure, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(daily["full_date"], daily["trips"] / 1000, lw=1.8, color=BLUE)
    for row, note in [(daily.sort("trips").row(0, named=True), "quietest"), (daily.sort("trips").row(-1, named=True), "busiest")]:
        ax.scatter([row["full_date"]], [row["trips"] / 1000], color=ORANGE, zorder=3, s=45)
        ax.annotate(f"{row['full_date']:%b %-d}, {note}", (row["full_date"], row["trips"] / 1000), xytext=(8, -4), textcoords="offset points", fontsize=9)
    ax.set(title="Trips per day", ylabel="Trips (thousands)", ylim=(0, None))
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %-d"))
    charts = [save_chart(cfg, figure, "demand_by_day", "Trips per day")]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained", width_ratios=[7, 4])
    for ax, labels, values, title in [(axes[0], DAYS, weekday["trips_per_day"], "Average trips per day, by weekday"),
                                      (axes[1], [MONTHS[m] for m in monthly["month"]], monthly["trips_per_day"], "Average trips per day, by month")]:
        ax.bar_label(ax.bar(labels, values / 1000, color=BLUE, width=0.6), fmt="%.0fk", padding=3, fontsize=9)
        ax.set(title=title, ylabel="Trips (thousands)")
        ax.grid(axis="x", visible=False)
    charts.append(save_chart(cfg, figure, "demand_by_weekday_month", "Average trips per day by weekday and by month"))

    low, high = daily.sort("trips").row(0, named=True), daily.sort("trips").row(-1, named=True)
    best, worst = weekday.sort("trips_per_day").row(-1, named=True), weekday.sort("trips_per_day").row(0, named=True)
    first, last = monthly.row(0, named=True), monthly.row(-1, named=True)
    growth = last["trips_per_day"] / first["trips_per_day"] - 1
    return Analysis(
        "Demand by day, week and month", "Which days are busiest, and is demand growing?",
        "Daily totals, averaged by weekday and by month. Months are compared per day because they differ in length.",
        [f"{best['day']} is the busiest weekday at {best['trips_per_day']:,.0f} trips and {worst['day']} the quietest at {worst['trips_per_day']:,.0f}.",
         f"Trips per day were {change(growth)} in {MONTHS[last['month']]} than in {MONTHS[first['month']]} "
         f"({first['trips_per_day']:,.0f} to {last['trips_per_day']:,.0f}).",
         f"The busiest day was {high['full_date']:%A, %B %-d} ({high['trips']:,} trips, {high['precipitation_mm']:.0f} mm of precipitation) and the "
         f"quietest {low['full_date']:%A, %B %-d} ({low['trips']:,} trips, {low['snowfall_cm']:.0f} cm of snow).",
         f"Weekdays average {split['trips_per_day'][0]:,.0f} trips a day and weekends {split['trips_per_day'][1]:,.0f}."],
        "Demand rises over the quarter and through the week. Because the months also get warmer, demand and temperature "
        "rise together for reasons that need not be connected. The weather sections compare within the same month.",
        "Three months cannot separate a seasonal pattern from growth.",
        headline=f"Trips per day were {change(growth)} in {MONTHS[last['month']]} than in {MONTHS[first['month']]}; {best['day']} is the busiest day of the week.",
        tables=[("By month", monthly.with_columns(month=pl.Series([MONTHS[m] for m in monthly["month"]]))), ("By weekday", weekday),
                ("Weekday against weekend", split), ("By week (first and last weeks may be partial)", weekly),
                ("By day", daily.drop("is_holiday", "day_of_week"))],
        charts=charts)


def fare_and_duration_by_hour(cfg: Config, con: duckdb.DuckDBPyConnection) -> Analysis:
    hourly = query(con, """select hour_key, avg(valid_fare) as avg_fare, median(valid_fare) as median_fare,
        avg(valid_duration) as avg_duration_min, avg(valid_distance) as avg_distance_mi,
        sum(valid_distance) filter (valid_duration is not null) / sum(valid_duration) filter (valid_distance is not null) * 60 as avg_speed_mph
        from trips_enriched group by 1 order by 1""")
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
    for ax, column, title, unit in [(axes[0], "avg_fare", "Average fare by hour", "US dollars"),
                                    (axes[1], "avg_duration_min", "Average duration by hour", "Minutes")]:
        ax.plot(hourly["hour_key"], hourly[column], lw=2, color=BLUE)
        ax.set(title=title, xlabel="Hour of pickup", ylabel=unit, xticks=range(0, 24, 3), ylim=(0, None))
    fare, slow = hourly.sort("avg_fare").row(-1, named=True), hourly.sort("avg_speed_mph").row(0, named=True)
    long, fast = hourly.sort("avg_duration_min").row(-1, named=True), hourly.sort("avg_speed_mph").row(-1, named=True)
    return Analysis(
        "Fare and duration by hour", "When are trips longest and most expensive?",
        "Averages by pickup hour, leaving out flagged fares, durations and distances.",
        [f"Average fare peaks at {hour_label(fare['hour_key'])} (${fare['avg_fare']:.2f}), when the average trip is {fare['avg_distance_mi']:.1f} miles.",
         f"Average duration peaks at {hour_label(long['hour_key'])} ({long['avg_duration_min']:.1f} minutes).",
         f"Traffic is slowest at {hour_label(slow['hour_key'])} ({slow['avg_speed_mph']:.1f} mph) and fastest at {hour_label(fast['hour_key'])} ({fast['avg_speed_mph']:.1f} mph)."],
        "High early-morning fares come from longer trips, not higher prices. Afternoon trips take longer because traffic is slow.",
        tables=[("By hour", hourly)],
        charts=[save_chart(cfg, figure, "fare_duration_by_hour", "Average fare and average duration by hour")])


def analyse(cfg: Config, con: duckdb.DuckDBPyConnection) -> list[Analysis]:
    return [demand_by_hour(cfg, con), demand_by_date(cfg, con), fare_and_duration_by_hour(cfg, con)]
