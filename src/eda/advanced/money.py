"""What trips earn, how passengers pay and tip, and how vendors differ."""
import numpy as np
import plotly.graph_objects as go
import polars as pl

from src.eda.advanced.base import CARD, FLEX, UNTIPPED_RATE_CODE, Study, interactive
from src.eda.common import BLUE, ORANGE, Analysis, bars, plt, save_chart
from src.eda.temporal_analysis import hour_label


def revenue(study: Study) -> Analysis:
    total = study.one("""select count(*) as trips, sum(net_revenue)::double as revenue, sum(total_amount)::double as charged, sum(refund_amount)::double as refunds, sum(fare_amount) filter (not is_refunded)::double as fares,
        avg(valid_fare) as avg_fare, median(valid_fare) as median_fare, avg(net_revenue) as per_trip, median(net_revenue)::double as median_per_trip from trips_enriched""")
    if abs(total["charged"] + total["refunds"] - total["revenue"]) > 1:
        raise ValueError("revenue does not equal charges less refunds")
    group = lambda name, sql, where="true": study.q(f"""select '{name}' as dimension, ({sql})::varchar as value, count(*) as trips, sum(net_revenue)::double as revenue, avg(net_revenue) as revenue_per_trip,
        avg(valid_fare) as avg_fare, median(valid_fare)::double as median_fare from trips_enriched where {where} group by all order by value""")  # noqa: E731
    cuts = [group("hour", "lpad(hour_key::varchar, 2, '0')"), group("date", "full_date"), group("month", "month"), group("pickup borough", "pickup_borough"), group("payment type", "payment_type"), group("time of day", "time_of_day"),
            group("pickup zone", "pickup_zone_id || ' ' || pickup_zone")]
    for cut in cuts:  # every breakdown must add up to the same totals
        if cut["trips"].sum() != total["trips"] or abs(cut["revenue"].sum() - total["revenue"]) > 1:
            raise ValueError(f"revenue by {cut['dimension'][0]} does not reconcile")
    study.exports["revenue_analysis"] = pl.concat(cuts)
    charges = study.q("""unpivot (select sum(fare_amount) as fare, sum(tip_amount) as tips, sum(tolls_amount) as tolls, sum(congestion_surcharge) as congestion_surcharge, sum(extra) as extra, sum(airport_fee) as airport_fee,
        sum(improvement_surcharge) as improvement_surcharge, sum(mta_tax) as mta_tax, sum(total_amount) - sum(fare_amount) - sum(tip_amount) - sum(tolls_amount) - sum(coalesce(congestion_surcharge, 0)) - sum(extra) - sum(coalesce(airport_fee, 0)) - sum(improvement_surcharge) - sum(mta_tax) as not_itemised
        from fact_trips where not is_refunded) on * into name charge value amount""").with_columns(percent=100 * pl.col("amount") / pl.col("amount").sum()).sort("amount", descending=True)
    study.facts |= {"revenue": total, "charges": charges, "payment_cut": cuts[4]}
    payment = cuts[4].sort("revenue", descending=True)
    return Analysis("What revenue is made of", "How much was charged, and for what?",
                    "Revenue is the total charged (fare, tip, tolls, taxes and fees) less matched refunds. Fare is the metered or agreed fare alone. The parts are never added to the total, so nothing is counted twice.",
                    [f"Revenue was ${total['revenue'] / 1e6:,.1f}M on {total['trips']:,} trips: ${total['per_trip']:.2f} on average and ${total['median_per_trip']:.2f} at the median.",
                     f"Fares are {charges.filter(pl.col('charge') == 'fare')['percent'][0]:.0f}% of the charges and tips {charges.filter(pl.col('charge') == 'tips')['percent'][0]:.0f}%.",
                     f"The average fare is ${total['avg_fare']:.2f} and the median ${total['median_fare']:.2f}.", f"Revenue by hour, date, month, borough, zone and payment type each adds up to the same total."],
                    "Quote the median for a typical trip and the mean for budgets.", "Revenue is what passengers were charged, not what drivers or fleets kept. The recorded total is used because the parts do not always add up to it.",
                    tables=[("Make-up of charges, trips without a refund", charges), ("By time of day", cuts[5].sort("revenue", descending=True)), ("By payment type", payment), ("By month", cuts[2])])


def efficiency(study: Study) -> Analysis:
    hourly = study.q("""select hour_key, count(*) as trips, sum(valid_fare)::double / sum(valid_duration)::double as fare_per_minute, sum(valid_fare)::double / sum(valid_distance)::double as fare_per_mile, avg(net_revenue) as revenue_per_trip
        from trips_enriched where valid_fare is not null and valid_duration is not null and valid_distance is not null group by 1 order by 1""")
    zones = study.facts["zones"].filter(pl.col("pickups") >= 10_000)
    jfk = study.q("""select hour_key, count(*) as trips, median(valid_duration)::double as median_minutes, sum(valid_fare)::double / sum(valid_duration)::double as fare_per_minute from trips_enriched
        where rate_code_id = 2 and valid_duration > 10 and valid_fare is not null group by 1 order by 1""")
    best, worst = hourly.sort("fare_per_minute").row(-1, named=True), hourly.sort("fare_per_minute").row(0, named=True)
    fast, slow = jfk.sort("median_minutes").row(0, named=True), jfk.sort("median_minutes").row(-1, named=True)
    correlation = study.facts["profile"].join(hourly, on="hour_key").select(pl.corr("trips_per_hour", "fare_per_minute", method="spearman")).item()
    figure = go.Figure()
    for borough, color in [("Manhattan", "#257de0"), ("Queens", "#f47230"), ("Brooklyn", "#00b894")]:
        rows = zones.filter(pl.col("borough") == borough)
        figure.add_scatter(x=rows["pickups"], y=rows["revenue_per_trip"], mode="markers", name=borough, marker={"color": color, "size": (rows["revenue"] / 1e5).sqrt() * 1.6 + 6, "opacity": 0.75, "line": {"color": "white", "width": 1.5}},
                           customdata=rows.select("zone", "revenue", "fare_per_minute").rows(), hovertemplate="<b>%{customdata[0]}</b><br>%{x:,} trips, $%{y:.2f} each<br>Revenue $%{customdata[1]:,.0f}<br>$%{customdata[2]:.2f} fare a minute<extra></extra>")
    figure.update_xaxes(title="Pickups (log scale)", type="log")
    figure.update_yaxes(title="Revenue per trip, $")
    figure2, axes = plt.subplots(1, 2, figsize=(11, 3.2), layout="constrained")
    axes[0].plot(hourly["hour_key"], hourly["fare_per_minute"], color=BLUE, lw=2)
    axes[0].set(title="Fare earned per minute with a passenger", ylabel="$ per minute", ylim=(0, None))
    axes[1].plot(jfk["hour_key"], jfk["median_minutes"], color=ORANGE, lw=2)
    axes[1].set(title="Median minutes for the same JFK flat fare", ylabel="Minutes", ylim=(0, None))
    for ax in axes:
        ax.set(xlabel="Hour of pickup", xticks=range(0, 24, 3))
    busy = zones.filter((pl.col("pickups") > zones["pickups"].quantile(0.75)) & (pl.col("revenue_per_trip") < zones["revenue_per_trip"].median())).sort("pickups", descending=True)
    study.facts |= {"minute_best": best, "minute_worst": worst, "minute_demand_correlation": correlation, "jfk_fast": fast, "jfk_slow": slow, "busy_low": busy}
    return Analysis("Earning efficiency", "Are busy hours and busy zones also the best paid?", "Fares divided by minutes and miles with a passenger, from totals. Zones need at least 10,000 pickups. Larger circles mean more revenue.",
                    [f"A minute with a passenger earns ${best['fare_per_minute']:.2f} at {hour_label(best['hour_key'])} and ${worst['fare_per_minute']:.2f} at {hour_label(worst['hour_key'])}.",
                     f"Demand and fare per minute move in opposite directions across the day (Spearman {correlation:.2f}).",
                     f"The JFK flat fare pays the same for {fast['median_minutes']:.0f} minutes at {hour_label(fast['hour_key'])} and {slow['median_minutes']:.0f} at {hour_label(slow['hour_key'])}.",
                     f"{busy.height} busy zones earn less per trip than the median zone, led by {', '.join(busy['zone'].head(3))}."],
                    "Traffic, not demand, sets what a minute is worth. Busy hours pay through more trips, not better ones.", "Only minutes with a passenger are recorded. Waiting and empty driving would lower the quiet hours most, so 5 am is not necessarily the best hour to work.",
                    tables=[("By hour", hourly), ("JFK flat fare trips by hour", jfk), ("Busy zones with low revenue per trip", busy.select("zone", "borough", "pickups", "revenue_per_trip", "fare_per_minute").head(10))],
                    charts=[save_chart(study.cfg, figure2, "adv_efficiency", "Fare per minute by hour, and duration of JFK flat fare trips by hour")], embeds=[interactive(figure, "zones-value", "Zones: volume against revenue per trip", 460)])


def fares(study: Study) -> list[Analysis]:
    metered = study.q("""select month, valid_fare::double as fare, valid_distance::double as miles, valid_duration::double as minutes from trips_enriched
        where rate_code_id = 1 and valid_fare is not null and valid_distance is not null and valid_duration is not null and hash(trip_key) % 40 = 0 order by trip_key""")
    x = np.column_stack([np.ones(metered.height), metered["miles"], metered["minutes"]])
    y = metered["fare"].to_numpy()
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    by_month = {m: np.linalg.lstsq(x[metered["month"].to_numpy() == m], y[metered["month"].to_numpy() == m], rcond=None)[0] for m in sorted(metered["month"].unique())}
    r2 = 1 - ((y - x @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    # Same routes in the first and last month, to separate "trips changed" from "the same trip costs more".
    months = [int(m[-2:]) for m in (study.cfg.months[0], study.cfg.months[-1])]
    mix = study.one(f"""with m as (select pickup_zone_id, dropoff_zone_id, month, count(*) as n, avg(valid_fare)::double as fare from trips_enriched where valid_fare is not null group by all)
        select sum(a.n * a.fare) / sum(a.n) as first, sum(b.n * b.fare) / sum(b.n) as last, sum(a.n * b.fare) / sum(a.n) as same_routes, sum(a.n)::double / (select sum(n) from m where month = {months[0]})::double as covered
        from m a join m b using (pickup_zone_id, dropoff_zone_id) where a.month = {months[0]} and b.month = {months[1]}""")
    same = (mix["same_routes"] - mix["first"]) / (mix["last"] - mix["first"])
    bands = study.q("""select case when valid_distance < 1 then '1. Under 1' when valid_distance < 2 then '2. 1 to 2' when valid_distance < 5 then '3. 2 to 5' when valid_distance < 10 then '4. 5 to 10' when valid_distance < 20 then '5. 10 to 20' else '6. 20 and over' end as miles,
        count(*) as trips, 100.0 * count(*) / sum(count(*)) over () as percent_of_trips, 100.0 * sum(net_revenue) / sum(sum(net_revenue)) over () as percent_of_revenue, avg(valid_fare) as avg_fare, median(valid_fare)::double as median_fare,
        sum(valid_fare)::double / sum(valid_distance)::double as fare_per_mile, avg(valid_duration) as avg_minutes from trips_enriched where valid_distance is not null and valid_fare is not null group by 1 order by 1""")
    histogram = study.q("select floor(valid_fare / 2) * 2 as fare, count(*) as trips from trips_enriched where valid_fare < 100 group by 1 order by 1")
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.3), layout="constrained")
    axes[0].bar(histogram["fare"], histogram["trips"] / 1000, width=1.6, align="edge", color=BLUE)
    axes[0].set(title="Fares: one hump, plus the JFK flat fare at $70", xlabel="Fare, $ (over $100 not shown)", ylabel="Trips (thousands)")
    shown = metered.head(5000)
    axes[1].scatter(shown["miles"], shown["fare"], s=7, alpha=0.25, color=BLUE, linewidths=0)
    axes[1].set(title="Standard-rate fares follow distance and time", xlabel="Miles", ylabel="Fare, $", xlim=(0, 20), ylim=(0, 90))
    short = bands.head(2)
    study.facts |= {"fare_model": (beta, r2), "fare_mix": mix, "fare_same_share": same, "bands": bands}
    return [
        Analysis("How fares are set", "What does an extra mile or minute add?", "Least squares on 1 in 40 standard-rate trips, chosen by a hash of the trip key so the sample never changes.",
                 [f"Fare ≈ ${beta[0]:.2f} + ${beta[1]:.2f} a mile + ${beta[2]:.2f} a minute, which explains {r2:.0%} of the variation.",
                  f"Trips under 2 miles are {short['percent_of_trips'].sum():.0f}% of trips and {short['percent_of_revenue'].sum():.0f}% of revenue. Trips of 10 miles or more are {bands.tail(2)['percent_of_trips'].sum():.0f}% and {bands.tail(2)['percent_of_revenue'].sum():.0f}%."],
                 "Fares are regulated, so fare 'behaviour' is really trip behaviour: anything that changes the average fare does so through distance, time or rate type.", "Flat and negotiated fares are left out of the model.",
                 tables=[("By distance", bands)], charts=[save_chart(study.cfg, figure, "adv_fares", "Fare histogram, and fare against distance for standard-rate trips")]),
        Analysis("Why the average fare rose", "Did the same trips cost more, or did people take different trips?", "Average fare in the first and last month, and the last month's fares applied to the first month's mix of routes.",
                 [f"On routes used in both months, the average fare went from ${mix['first']:.2f} to ${mix['last']:.2f}.", f"{same:.0%} of the rise is the same routes costing more; the rest is a shift towards dearer routes. These routes cover {mix['covered']:.0%} of the first month's trips.",
                  "Fitted standard-rate fare by month: " + "; ".join(f"month {m}: ${b[0]:.2f} + ${b[1]:.2f} a mile + ${b[2]:.2f} a minute" for m, b in by_month.items()) + f". A 3-mile, 15-minute trip works out at " + ", ".join(f"${b @ [1, 3, 15]:.2f}" for b in by_month.values()) + "."],
                 "Same routes, almost the same formula, higher fares: slower journeys add minutes to the meter. That is the likely reason, with the growing share of Flex Fare prices as another candidate.", "Time of day within a route is not held constant here.")]


def tips(study: Study) -> Analysis:
    cut = lambda sql: study.q(f"""select {sql} as value, count(*) as card_trips, avg(tip_amount) as avg_tip, median(tip_amount)::double as median_tip, 100 * avg(tip_rate) as avg_rate_percent, 100 * median(tip_rate)::double as median_rate_percent,
        100.0 * count(*) filter (tip_amount = 0) / count(*) as untipped_percent from tipped_trips where {sql} is not null group by 1 order by 1""")  # noqa: E731
    borough = cut("case when pickup_borough in ('Manhattan', 'Queens', 'Brooklyn', 'Bronx') then pickup_borough end")
    hour, miles = cut("hour_key"), cut("case when valid_distance < 1 then '1. Under 1 mi' when valid_distance < 2 then '2. 1 to 2' when valid_distance < 5 then '3. 2 to 5' when valid_distance < 10 then '4. 5 to 10' when valid_distance >= 10 then '5. 10 and over' end")
    fare = cut("case when valid_fare < 10 then '1. Under $10' when valid_fare < 20 then '2. $10 to 20' when valid_fare < 40 then '3. $20 to 40' when valid_fare < 70 then '4. $40 to 70' else '5. $70 and over' end")
    overall = study.one(f"""select avg(tip_amount) as mean, median(tip_amount)::double as median, median(tip_rate)::double as rate, count(*) filter (round(100 * tip_rate, 1) = 20) * 1.0 / count(*) as exactly_20,
        count(*) filter (round(100 * tip_rate, 1) in (20, 25, 30)) * 1.0 / count(*) as presets, count(*) filter (tip_amount = 0) * 1.0 / count(*) as none from tipped_trips""")
    slow = study.q("""with t as (select valid_duration / typical_duration as slowness, tip_rate, tip_amount, trip_key from tipped_trips join journeys using (pickup_zone_id, dropoff_zone_id, is_weekend, hour_key, month) where valid_duration >= 1),
        k as (select *, ntile(5) over (order by slowness, trip_key) as fifth from t) select fifth, count(*) as trips, avg(slowness)::double as times_usual_duration, 100 * avg(tip_rate) as avg_rate_percent, 100.0 * count(*) filter (tip_amount = 0) / count(*) as untipped_percent from k group by 1 order by 1""")
    raw = study.q("select payment_type, count(*) as trips, avg(tip_amount) as avg_tip, 100.0 * count(*) filter (tip_amount > 0) / count(*) as with_a_tip_percent from trips_enriched group by 1 order by 2 desc")
    bins = study.q("select floor(100 * tip_rate + 0.5) as rate, count(*) as trips from tipped_trips where tip_rate < 0.4 group by 1 order by 1")
    figure, ax = plt.subplots(figsize=(9, 3.3))
    ax.bar(bins["rate"], bins["trips"] / 1e6, width=0.75, color=[ORANGE if r in (20, 25, 30) else BLUE for r in bins["rate"]])
    ax.set(title="Tips cluster at 20%, 25% and 30% (orange)", xlabel="Tip as % of everything else on the bill", ylabel="Card trips (millions)")
    ax.grid(axis="x", visible=False)
    study.facts |= {"tips": overall, "tip_slow": slow, "tip_hour": hour, "tip_borough": borough}
    spread = slow["avg_rate_percent"].max() - slow["avg_rate_percent"].min()
    return Analysis("Tipping", "What decides how much people tip?", f"Card trips with a recorded tip, without rate code {UNTIPPED_RATE_CODE}. The rate is the tip divided by the rest of the bill. A slow trip is one that took longer than usual for the same journey and hour.",
                    [f"The median tip is ${overall['median']:.2f}, or {overall['rate']:.0%} of the bill. {overall['none']:.1%} of trips have no tip.",
                     f"{overall['exactly_20']:.0%} of card trips tip 20.0% when rounded to one decimal, and {overall['presets']:.0%} tip 20, 25 or 30%.",
                     f"Slow journeys are barely punished: between the fastest and slowest fifths, the average rate differs by {spread:.1f} percentage points although the slowest took {slow['times_usual_duration'][4] / slow['times_usual_duration'][0]:.1f} times as long.",
                     f"The rate falls from {fare['avg_rate_percent'][0]:.1f}% on fares under $10 to {fare['avg_rate_percent'][4]:.1f}% at $70 and over."],
                    "The payment screen seems to set the tip more than the ride does.", "The preset explanation is inferred from the clustering; the data does not record which button was pressed. Cash tips are never recorded.",
                    tables=[("Tip fields by payment type: only cards are usable", raw), ("By pickup borough", borough), ("By fare", fare), ("By distance", miles), ("By hour", hour), ("By how slow the journey was", slow)],
                    charts=[save_chart(study.cfg, figure, "adv_tips", "Distribution of card tip rates")])


def payment_and_passengers(study: Study) -> list[Analysis]:
    payment = study.q("""select payment_type, count(*) as trips, 100.0 * count(*) / sum(count(*)) over () as percent_of_trips, sum(net_revenue)::double as revenue, avg(valid_fare) as avg_fare, avg(tip_amount) as avg_recorded_tip, median(valid_distance)::double as median_miles,
        100.0 * count(*) filter (is_weekend) / count(*) as weekend_percent, 100.0 * count(*) filter (hour_key >= 20 or hour_key < 5) / count(*) as night_percent, 100.0 * count(*) filter (is_refunded) / count(*) as refunded_percent from trips_enriched group by 1 order by 2 desc""")
    borough = study.q("""select pickup_borough as borough, payment_type, 100.0 * count(*) / sum(count(*)) over (partition by pickup_borough) as percent from trips_enriched where pickup_borough in ('Manhattan', 'Queens', 'Brooklyn', 'Bronx') group by pickup_borough, payment_type order by 1, 2""").pivot(on="payment_type", index="borough", values="percent")
    hourly = study.q("select hour_key, payment_type, 100.0 * count(*) / sum(count(*)) over (partition by hour_key) as percent from trips_enriched group by hour_key, payment_type order by 1, 2").pivot(on="payment_type", index="hour_key", values="percent")
    by = {r["payment_type"]: r for r in payment.iter_rows(named=True)}
    flex, card = by[FLEX], by[CARD]
    study.facts |= {"payment": by, "flex_brooklyn": borough.filter(pl.col("borough") == "Brooklyn")[FLEX][0], "flex_manhattan": borough.filter(pl.col("borough") == "Manhattan")[FLEX][0]}
    passengers = study.q("""select passenger_count, count(*) as trips, 100.0 * count(*) / sum(count(*)) over () as percent, avg(valid_fare) as avg_fare, avg(valid_distance) as avg_distance_mi, avg(valid_duration) as avg_duration_min, 100.0 * count(*) filter (is_weekend) / count(*) as weekend_percent,
        100.0 * count(*) filter (pickup_zone in ('JFK Airport', 'LaGuardia Airport')) / count(*) as airport_pickup_percent from trips_enriched where passenger_count between 1 and 6 group by 1 order by 1""")
    when = study.q("""select hour_key, avg(passenger_count) filter (not is_weekend) as weekday, avg(passenger_count) filter (is_weekend) as weekend from trips_enriched where passenger_count between 1 and 6 group by 1 order by 1""")
    where = study.q("""select pickup_borough as borough, avg(passenger_count) as avg_passengers, 100.0 * count(*) filter (passenger_count = 1) / count(*) as alone_percent, 100.0 * count(*) filter (passenger_count >= 3) / count(*) as three_or_more_percent from trips_enriched
        where passenger_count between 1 and 6 and pickup_borough in ('Manhattan', 'Queens', 'Brooklyn', 'Bronx') group by 1 order by 2 desc""")
    days = study.q("""select case when is_weekend then 'Weekend' else 'Weekday' end as day_type, count(*) / count(distinct full_date) as trips_per_day, avg(valid_fare) as avg_fare, avg(valid_distance) as avg_distance_mi, avg(valid_duration) as avg_duration_min, avg(passenger_count) filter (passenger_count between 1 and 6) as avg_passengers from trips_enriched group by 1 order by 1""")
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.2), layout="constrained")
    axes[0].plot(hourly["hour_key"], hourly[FLEX], color=BLUE, lw=2)
    axes[0].set(title="Flex Fare share of trips by hour, %", xlabel="Hour of pickup", ylabel="%", xticks=range(0, 24, 3), ylim=(0, None))
    axes[1].plot(when["hour_key"], when["weekday"], color=BLUE, lw=2, label="Weekday")
    axes[1].plot(when["hour_key"], when["weekend"], color=ORANGE, lw=2, label="Weekend")
    axes[1].set(title="Average passengers by hour", xlabel="Hour of pickup", ylabel="Passengers", xticks=range(0, 24, 3), ylim=(1, None))
    axes[1].legend()
    chart = save_chart(study.cfg, figure, "adv_flex_and_passengers", "Flex Fare share and average passengers by hour")
    one, four = passengers.row(0, named=True), passengers.row(3, named=True)
    vendor = study.q("""select vendor_id, count(*) as trips, 100.0 * count(*) / sum(count(*)) over () as percent_of_trips, sum(net_revenue)::double as revenue, avg(valid_fare) as avg_fare, avg(valid_distance) as avg_distance_mi, avg(valid_duration) as avg_duration_min,
        100.0 * count(*) filter (is_missing_passenger_info) / count(*) as missing_passengers_percent, 100.0 * count(*) filter (is_zero_distance) / count(*) as zero_distance_percent, 100.0 * count(*) filter (is_refunded) / count(*) as refunded_percent from trips_enriched group by 1 order by 1""")
    matched = study.one("""with v as (select pickup_zone_id, dropoff_zone_id, hour_key, is_weekend, vendor_id, count(*) as n, avg(valid_fare)::double as fare, avg(valid_duration)::double as minutes, avg(valid_distance)::double as miles from trips_enriched
            where vendor_id in (1, 2) and rate_code_id = 1 and valid_fare is not null and valid_duration is not null and valid_distance is not null group by all),
        j as (select least(a.n, b.n) as w, a.fare as f1, b.fare as f2, a.minutes as m1, b.minutes as m2, a.miles as d1, b.miles as d2 from v a join v b using (pickup_zone_id, dropoff_zone_id, hour_key, is_weekend) where a.vendor_id = 1 and b.vendor_id = 2)
        select sum(w * f2) / sum(w * f1) - 1 as fare, sum(w * m2) / sum(w * m1) - 1 as minutes, sum(w * d2) / sum(w * d1) - 1 as miles from j""")
    a, b = vendor.row(0, named=True), vendor.row(1, named=True)
    study.facts |= {"vendor_table": vendor, "vendor_matched": matched}
    return [
        Analysis("Payment methods and Flex Fare", "How do people pay, and what is different about Flex Fare?", "TLC payment codes. Flex Fare (code 0) marks trips whose price is agreed in advance, usually booked in an app.",
                 [f"Cards pay for {card['percent_of_trips']:.0f}% of trips and Flex Fare {flex['percent_of_trips']:.0f}%.", f"Flex Fare trips are longer (median {flex['median_miles']:.1f} miles against {card['median_miles']:.1f} by card) and happen more at night ({flex['night_percent']:.0f}% against {card['night_percent']:.0f}%) and at weekends ({flex['weekend_percent']:.0f}% against {card['weekend_percent']:.0f}%).",
                  f"They are {study.facts['flex_brooklyn']:.0f}% of Brooklyn pickups and {study.facts['flex_manhattan']:.0f}% of Manhattan ones."],
                 "Flex Fare behaves like a separate product: later, longer, and stronger outside Manhattan.", "Flex Fare rows carry no passenger count, rate code or store-and-forward flag. Their tips are only partly recorded, so they are left out of tip analysis.",
                 tables=[("By payment type", payment), ("Share of trips by borough, %", borough), ("Share of trips by hour, %", hourly)], charts=[chart]),
        Analysis("Passengers", "Do groups travel differently?", "Trips with one to six recorded passengers. Drivers type the number in, so treat it as approximate.",
                 [f"{one['percent']:.0f}% of trips carry one passenger. Trips with four travel {four['avg_distance_mi'] / one['avg_distance_mi'] - 1:+.0%} further and cost ${four['avg_fare']:.2f} against ${one['avg_fare']:.2f}.", f"{four['weekend_percent']:.0f}% of four-passenger trips are at weekends, against {one['weekend_percent']:.0f}% of single ones."],
                 "Groups point to leisure and airport travel. Larger vehicles matter most on weekend evenings.", "The data identifies no customers, so nothing can be said about who they are.",
                 tables=[("By passenger count", passengers), ("By borough", where), ("Weekday against weekend", days), ("Average passengers by hour", when)]),
        Analysis("Vendors", "Do vendors differ once the trips are comparable?", "First as recorded, then on standard-rate trips with the same route, hour and day type.",
                 [f"As recorded, vendor 2's average fare is {b['avg_fare'] / a['avg_fare'] - 1:+.1%} against vendor 1. On comparable trips the gap is {matched['fare']:+.1%}, with distance {matched['miles']:+.1%} and duration {matched['minutes']:+.1%}."],
                 "Much of the gap comes from which trips each vendor carries. What remains is small and may be measurement. This is not a performance ranking.", "Vendor 1 shows no refunds at all, so revenue is not comparable between vendors. Vendor 6 has too few trips to assess.", tables=[("By vendor", vendor)])]


def analyse(study: Study) -> list[Analysis]:
    return [revenue(study), efficiency(study), *fares(study), tips(study), *payment_and_passengers(study)]
