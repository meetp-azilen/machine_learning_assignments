"""What trips earn. Revenue is net_revenue: the total charged, tips and fees included, less any matched refund."""
import duckdb
import polars as pl

from src.eda.common import BLUE, Analysis, bars, plt, save_chart
from src.utils.config import Config
from src.utils.db import query


def revenue(cfg: Config, con: duckdb.DuckDBPyConnection) -> Analysis:
    totals = query(con, """select sum(net_revenue) as revenue, sum(fare_amount) filter (not is_refunded) as fares, avg(valid_fare) as avg_fare,
        median(valid_fare) as median_fare, avg(net_revenue) as revenue_per_trip, quantile_cont(valid_fare, 0.95) as p95_fare from trips_enriched""").row(0, named=True)
    charges = query(con, """unpivot (select sum(fare_amount) as fare, sum(tip_amount) as tips, sum(tolls_amount) as tolls,
        sum(congestion_surcharge) as congestion_surcharge, sum(extra) as extra, sum(airport_fee) as airport_fee,
        sum(improvement_surcharge) as improvement_surcharge, sum(mta_tax) as mta_tax from fact_trips where not is_refunded)
        on * into name charge value amount""").with_columns(percent=100 * pl.col("amount") / pl.col("amount").sum()).sort("amount", descending=True)
    time = query(con, """select time_of_day, sum(net_revenue) as revenue, 100.0 * sum(net_revenue) / sum(sum(net_revenue)) over () as percent,
        sum(net_revenue)::double / count(distinct weather_key) as revenue_per_hour, avg(net_revenue) as revenue_per_trip
        from trips_enriched group by 1 order by 2 desc""")
    days = query(con, """select case when is_weekend then 'Weekend' else 'Weekday' end as day_type, sum(net_revenue) as revenue,
        sum(net_revenue)::double / count(distinct full_date) as revenue_per_day, avg(net_revenue) as revenue_per_trip from trips_enriched group by 1 order by 1""")
    zones = query(con, """select pickup_zone, pickup_borough, count(*) as trips, sum(net_revenue) as revenue, avg(net_revenue) as revenue_per_trip,
        100.0 * sum(net_revenue) / (select sum(net_revenue) from fact_trips) as percent_of_revenue
        from trips_enriched group by all order by revenue desc limit 10""")
    airports = query(con, """select sum(net_revenue) / (select sum(net_revenue) from fact_trips) as revenue_share,
        count(*) / (select count(*) from fact_trips) as trip_share from trips_enriched where pickup_zone in ('JFK Airport', 'LaGuardia Airport')""").row(0, named=True)
    histogram = query(con, "select floor(valid_fare / 2.5) * 2.5 as fare, count(*) as trips from trips_enriched where valid_fare < 100 group by 1 order by 1")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    axes[0].bar(histogram["fare"], histogram["trips"] / 1000, width=2.1, align="edge", color=BLUE)
    axes[0].set(title="Most fares are under $20; the bump near $70 is the JFK flat fare", xlabel="Fare, US dollars (fares over $100 not shown)", ylabel="Trips (thousands)")
    bars(axes[1], zones["pickup_zone"], zones["revenue"] / 1e6, "Top 10 pickup zones by revenue ($M)", "{:,.1f}")
    return Analysis(
        "Revenue and fares", "Where and when is money earned?",
        "Revenue means the total amount charged, including tips, tolls and fees, less matched refunds. Fare means the metered fare only. "
        "Average fare leaves out refunded, zero and negative fares.",
        [f"Revenue was ${totals['revenue'] / 1e6:,.1f}M, or ${totals['revenue_per_trip']:.2f} per trip. Fares made up ${totals['fares'] / 1e6:,.1f}M of the charges.",
         f"The average fare is ${totals['avg_fare']:.2f} and the median ${totals['median_fare']:.2f}: a small share of long trips lifts the average. 5% of fares exceed ${totals['p95_fare']:.2f}.",
         f"JFK and LaGuardia pickups bring in {airports['revenue_share']:.1%} of revenue from {airports['trip_share']:.1%} of trips.",
         f"{time['time_of_day'][0]} hours earn the most in total (${time['revenue'][0] / 1e6:,.1f}M); "
         f"{time.sort('revenue_per_hour')['time_of_day'][-1].lower()} hours earn the most per hour (${time['revenue_per_hour'].max():,.0f}).",
         f"A weekday earns ${days['revenue_per_day'][0]:,.0f} and a weekend day ${days['revenue_per_day'][1]:,.0f}."],
        "Airport trips are worth several times an average trip, so airport supply matters more for revenue than for trip counts.",
        "Revenue is what passengers were charged, not what drivers or operators kept. The individual charges do not always add up to the recorded total, so the total is used.",
        headline=f"Revenue was ${totals['revenue'] / 1e6:,.1f}M; JFK and LaGuardia brought in {airports['revenue_share']:.0%} of it from {airports['trip_share']:.0%} of trips.",
        tables=[("Charges on trips that were not refunded", charges), ("Revenue by time of day", time), ("Weekday against weekend", days), ("Top 10 pickup zones by revenue", zones)],
        charts=[save_chart(cfg, figure, "fares_and_revenue", "Fare distribution, and top pickup zones by revenue")])


def tips_and_payment(cfg: Config, con: duckdb.DuckDBPyConnection) -> Analysis:
    payment = query(con, """select payment_type, count(*) as trips, 100.0 * count(*) / sum(count(*)) over () as percent_of_trips,
        avg(valid_fare) as avg_fare, avg(tip_amount) as avg_tip, sum(net_revenue) as revenue from trips_enriched group by 1 order by 2 desc""")
    tips = query(con, """select avg(tip_amount) as avg_tip, median(tip_amount) as median_tip, sum(tip_amount) / sum(fare_amount) as tip_share,
        median(tip_amount / fare_amount) as median_rate, avg((tip_amount = 0)::int) as no_tip
        from trips_enriched where payment_type = 'Credit card' and valid_fare > 0""").row(0, named=True)
    histogram = query(con, """select floor(100 * tip_amount / fare_amount / 2) * 2 as rate, count(*) as trips from trips_enriched
        where payment_type = 'Credit card' and valid_fare > 0 and tip_amount < 0.6 * fare_amount group by 1 order by 1""")
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    axes[0].bar(histogram["rate"], histogram["trips"] / 1000, width=1.7, align="edge", color=BLUE)
    axes[0].set(title="Card tips cluster around preset percentages", xlabel="Tip as % of fare (60% and over not shown)", ylabel="Trips (thousands)")
    bars(axes[1], payment["payment_type"], payment["percent_of_trips"], "Trips by payment type (%)", "{:.1f}")
    return Analysis(
        "Tips and payment", "How do people pay, and how much do they tip?",
        "Payment types from the TLC data dictionary. Tips are analysed for card payments only, because cash tips are not recorded.",
        [f"{payment['payment_type'][0]} pays for {payment['percent_of_trips'][0]:.1f}% of trips, followed by {payment['payment_type'][1].lower()} ({payment['percent_of_trips'][1]:.1f}%).",
         f"The median card tip is ${tips['median_tip']:.2f}, or {tips['median_rate']:.0%} of the fare. Card tips add up to {tips['tip_share']:.1%} of card fares.",
         f"{tips['no_tip']:.1%} of card trips have no tip."],
        "Preset buttons on the payment screen probably shape how much people tip.",
        "A cash trip with no recorded tip does not mean no tip was given. Never compare tips across payment types.",
        tables=[("By payment type", payment)], charts=[save_chart(cfg, figure, "tips_and_payment", "Tip rate distribution and payment type shares")])


def analyse(cfg: Config, con: duckdb.DuckDBPyConnection) -> list[Analysis]:
    return [revenue(cfg, con), tips_and_payment(cfg, con)]
