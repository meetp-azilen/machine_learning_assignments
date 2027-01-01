"""Twelve further questions that the brief did not ask, each answered from the data."""
import polars as pl

from src.eda.advanced.base import Study, city_hours
from src.eda.common import BLUE, ORANGE, Analysis, plt, save_chart
from src.eda.statistical_analysis import matched_comparison
from src.eda.temporal_analysis import DAYS, hour_label
from src.eda.weather_analysis import interval


def analyse(study: Study) -> list[Analysis]:
    hours = city_hours(study)
    out = []
    first, last = (int(m[-2:]) for m in (study.cfg.months[0], study.cfg.months[-1]))

    slower = study.q(f"""with m as (select pickup_zone_id, dropoff_zone_id, is_weekend, hour_key, month, typical_duration::double as d, trips from journeys where not is_weekend)
        select a.hour_key, 100 * (sum(least(a.trips, b.trips) * b.d) / sum(least(a.trips, b.trips) * a.d) - 1) as longer_percent, sum(least(a.trips, b.trips))::bigint as matched_trips from m a join m b using (pickup_zone_id, dropoff_zone_id, is_weekend, hour_key)
        where a.month = {first} and b.month = {last} group by 1 having sum(least(a.trips, b.trips)) >= 1000 order by 1""")
    worst = slower.sort("longer_percent").row(-1, named=True)
    study.facts |= {"slower_hours": slower, "slower_worst": worst}
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.2), layout="constrained")
    axes[0].bar(slower["hour_key"], slower["longer_percent"], color=BLUE, width=0.7)
    axes[0].set(title="Same weekday journey: last month against first", xlabel="Hour of pickup", ylabel="% longer", xticks=range(0, 24, 3))

    reliability = study.q("""select hour_key, count(*) as trips, median(valid_duration)::double as median_minutes, quantile_cont(valid_duration::double, 0.9) as p90_minutes from trips_enriched
        where pickup_borough = 'Manhattan' and dropoff_zone = 'JFK Airport' and not is_weekend and valid_duration > 10 group by 1 having count(*) >= 100 order by 1""").with_columns(buffer_minutes=pl.col("p90_minutes") - pl.col("median_minutes"))
    tight, loose = reliability.sort("p90_minutes").row(0, named=True), reliability.sort("p90_minutes").row(-1, named=True)
    study.facts |= {"jfk_loose": loose, "jfk_tight": tight}
    axes[1].plot(reliability["hour_key"], reliability["p90_minutes"], color=ORANGE, lw=2, label="9 in 10 trips are faster than this")
    axes[1].plot(reliability["hour_key"], reliability["median_minutes"], color=BLUE, lw=2, label="Median")
    axes[1].set(title="Manhattan to JFK on weekdays, minutes", xlabel="Hour of pickup", ylabel="Minutes", xticks=range(0, 24, 3), ylim=(0, None))
    axes[1].legend(fontsize=8)
    chart = save_chart(study.cfg, figure, "adv_discoveries_time", "Change in journey time by hour, and Manhattan to JFK duration")
    out.append(Analysis("1. At which hours did the city slow down?", "Is the slowdown through the quarter spread evenly over the day?", "Why it matters: a slowdown cuts trips per shift. Columns: zones, pickup and drop-off times. Same route and hour, weekdays, first month against last.",
                        [f"The same weekday journey took {slower['longer_percent'].min():+.0f}% to {slower['longer_percent'].max():+.0f}% longer depending on the hour; {hour_label(worst['hour_key'])} changed most."], "Expect fewer trips per shift in the slowed hours, and allow for it in schedules.", "January traffic is usually light, so part of this is seasonal.", tables=[("By hour", slower)], charts=[chart]))
    out.append(Analysis("2. How much time should a passenger allow for JFK?", "How unreliable is the trip to the airport?", "Why it matters: people plan flights by the bad case, not the median. Columns: zones, times. Weekday trips from Manhattan to JFK.",
                        [f"At {hour_label(loose['hour_key'])} the median trip takes {loose['median_minutes']:.0f} minutes, but one in ten takes over {loose['p90_minutes']:.0f}. At {hour_label(tight['hour_key'])} the figures are {tight['median_minutes']:.0f} and {tight['p90_minutes']:.0f}."], "A booking app could quote the 90% time and pre-book earlier pickups in the afternoon.", tables=[("By hour", reliability)]))

    replaced = hours.filter(~pl.col("is_holiday")).group_by("full_date").agg(pl.col("flex_trips", "street_trips").sum(), pl.col("month", "day_of_week").first()).with_columns(
        (pl.col("flex_trips") / pl.col("flex_trips").mean().over("month", "day_of_week") - 1).alias("flex"), (pl.col("street_trips") / pl.col("street_trips").mean().over("month", "day_of_week") - 1).alias("street")).sort("full_date")
    link = replaced.select(pl.corr("flex", "street", method="spearman")).item()
    study.facts["flex_street_link"] = link
    out.append(Analysis("3. Does Flex Fare replace ordinary trips or add to them?", "On days with more Flex Fare trips than usual, are there fewer ordinary ones?", "Why it matters: replacement would make growth an illusion. Columns: payment type, date. Days compared with the same month and weekday.",
                        [f"Daily Flex Fare and ordinary trips move {'together' if link > 0.1 else 'in opposite directions' if link < -0.1 else 'independently'} (Spearman {link:.2f} over {replaced.height} days)."], "No sign of day-by-day replacement. A slow shift over months would not show up here.", "Both could rise on a busy day, which hides some replacement."))

    price = study.one("""with g as (select pickup_zone_id, dropoff_zone_id, hour_key, is_weekend, month, payment_type, count(*) as n, avg(valid_fare)::double as fare, avg(valid_distance)::double as miles, avg(valid_duration)::double as minutes from trips_enriched
            where payment_type in ('Flex Fare', 'Credit card') and valid_fare is not null and valid_distance is not null and valid_duration is not null and pickup_zone_id < 264 and dropoff_zone_id < 264 group by all having count(*) >= 5),
        j as (select least(a.n, b.n) as w, a.fare as fa, b.fare as fb, a.miles as ma, b.miles as mb, a.minutes as ta, b.minutes as tb from g a join g b using (pickup_zone_id, dropoff_zone_id, hour_key, is_weekend, month) where a.payment_type = 'Credit card' and b.payment_type = 'Flex Fare')
        select sum(w)::bigint as trips, sum(w * fa) / sum(w) as card, sum(w * fb) / sum(w) as flex, sum(w * mb) / sum(w * ma) - 1 as miles, sum(w * tb) / sum(w * ta) - 1 as minutes from j""")
    study.facts["flex_price"] = price
    out.append(Analysis("4. Is a Flex Fare trip dearer than the meter?", "On the same route and hour, how do agreed prices compare with metered fares?", "Why it matters: it shows whether the product is priced as a premium or a discount. Columns: payment type, zones, hour, fare. Card trips are the comparison.",
                        [f"On comparable trips the average Flex Fare price was ${price['flex']:.2f} against ${price['card']:.2f} on the meter ({price['flex'] / price['card'] - 1:+.0%}), with distance {price['miles']:+.0%} and duration {price['minutes']:+.0%}."], "Pricing deserves its own review before Flex Fare grows further.", "Extras and fees are itemised differently for Flex Fare, so the fare field may not mean exactly the same thing. Only busy routes have enough of both kinds."))

    short = study.q("""select weather_category as weather, count(*) as trips, 100.0 * count(*) filter (valid_distance < 0.5) / count(*) as under_half_mile_percent, 100.0 * count(*) filter (valid_distance < 1) / count(*) as under_one_mile_percent from trips_enriched where valid_distance is not null group by 1 order by 1""")
    walk = study.one("select count(*) filter (valid_distance < 1) * 1.0 / count(*) as share, sum(net_revenue) filter (valid_distance < 1)::double / sum(net_revenue)::double as revenue, median(valid_duration) filter (valid_distance < 1)::double as minutes from trips_enriched where valid_distance is not null")
    s = {r["weather"]: r["under_one_mile_percent"] for r in short.iter_rows(named=True)}
    study.facts |= {"walkable": walk, "short_weather": s}
    out.append(Analysis("5. How many trips could have been walked?", "How large is the under-one-mile market, and does rain enlarge it?", "Why it matters: these trips block taxis at busy hours for little money. Columns: distance, weather.",
                        [f"{walk['share']:.0%} of trips are under a mile. They bring {walk['revenue']:.0%} of revenue and take a median of {walk['minutes']:.0f} minutes.", f"Their share is {s['Clear']:.1f}% in clear hours, {s['Rainy']:.1f}% in rain and {s['Heavy rain']:.1f}% in heavy rain."], "Part of the shorter average distance in rain comes from people riding where they would normally walk.", "The weather shares are not adjusted for time of day.", tables=[("Short trips by weather", short)]))

    crawl = study.q("""select hour_key, 100.0 * count(*) filter (avg_speed_mph < 4) / count(*) as under_4_mph_percent, 100.0 * count(*) filter (avg_speed_mph < 6) / count(*) as under_6_mph_percent from trips_enriched
        where not is_weekend and pickup_borough = 'Manhattan' and dropoff_borough = 'Manhattan' and valid_distance >= 0.3 and valid_duration >= 2 group by 1 order by 1""")
    peak = crawl.sort("under_4_mph_percent").row(-1, named=True)
    study.facts["crawl"] = peak
    out.append(Analysis("6. When is a taxi no faster than walking?", "What share of Manhattan trips crawl?", "Why it matters: slow trips cost drivers time and disappoint passengers. Columns: distance, times. Weekday trips within Manhattan; brisk walking is about 4 mph.",
                        [f"At {hour_label(peak['hour_key'])}, {peak['under_4_mph_percent']:.0f}% of trips average under 4 mph and {peak['under_6_mph_percent']:.0f}% under 6 mph."], "Speed information at booking would help both sides at midday.", "Average speed includes time spent stopped.", tables=[("By hour", crawl)]))

    week = hours.filter(~pl.col("is_holiday")).group_by("day_of_week").agg((pl.col("trips").sum() / pl.col("full_date").n_unique()).alias("trips_per_day"), pl.col("trips").filter(pl.col("hour_key").is_between(17, 20)).mean().alias("evening_trips_per_hour"),
                                                                        pl.col("trips").filter(pl.col("hour_key").is_between(7, 9)).mean().alias("morning_trips_per_hour")).sort("day_of_week").with_columns(day=pl.Series(DAYS)).select("day", "trips_per_day", "morning_trips_per_hour", "evening_trips_per_hour")
    by = {r["day"]: r for r in week.iter_rows(named=True)}
    study.facts["week"] = by
    out.append(Analysis("7. Is Thursday the new Friday?", "Which weekday evening and morning are busiest?", "Why it matters: rosters often assume a Friday peak. Columns: pickup time.",
                        [f"Thursday carries {by['Thu']['trips_per_day']:,.0f} trips a day against {by['Fri']['trips_per_day']:,.0f} on Friday. Its evening runs at {by['Thu']['evening_trips_per_hour']:,.0f} an hour against {by['Fri']['evening_trips_per_hour']:,.0f}.",
                         f"Monday is the weakest weekday morning at {by['Mon']['morning_trips_per_hour']:,.0f} an hour; the strongest is {max(DAYS[:5], key=lambda d: by[d]['morning_trips_per_hour'])}."], "The working week is concentrated midweek, which fits office attendance patterns. Schedule for Thursday first.", tables=[("By weekday", week)]))

    top = study.facts["zones"].sort("pickups", descending=True).head(30)
    zone_hours = study.q(f"""select z.zone_id, w.hour_local, d.full_date, d.month, d.day_of_week, w.hour_key, d.is_holiday, w.weather_category, coalesce(n, 0) as trips from dim_weather w join dim_date d using (date_key)
        cross join (select unnest({top['zone_id'].to_list()}) as zone_id) z left join (select pickup_zone_id as zone_id, weather_key, count(*) as n from fact_trips group by all) t using (zone_id, weather_key)""").with_columns(wet=pl.col("weather_category").replace({"Rainy": "Rain", "Heavy rain": "Rain", "Snowy": "Snow"}))
    parts = zone_hours.partition_by("zone_id", as_dict=True)
    sensitive = pl.concat([matched_comparison(parts[(z,)], ["trips"], group="wet", draws=200).filter(pl.col("group") == "Rain").with_columns(zone=pl.lit(name)) for z, name in top.select("zone_id", "zone").rows()]).sort("effect", descending=True)
    shown = sensitive.select("zone", (100 * pl.col("effect")).alias("trips_in_rain_percent"), (100 * pl.col("low")).alias("low_percent"), (100 * pl.col("high")).alias("high_percent"), "clear_of_zero")
    high, low = sensitive.row(0, named=True), sensitive.row(-1, named=True)
    study.facts |= {"sensitive": sensitive, "sensitive_high": high, "sensitive_low": low}
    figure, ax = plt.subplots(figsize=(9, 6))
    e, lo, hi = (shown[c].to_numpy() for c in ("trips_in_rain_percent", "low_percent", "high_percent"))
    ax.errorbar(e, range(shown.height), xerr=[e - lo, hi - e], fmt="o", color=BLUE, ms=6, elinewidth=1.5)
    ax.axvline(0, color="#999999", lw=1)
    ax.set(title="Trips in rain against matched clear hours, 30 busiest zones", xlabel="% difference, 95% interval", yticks=range(shown.height), yticklabels=shown["zone"])
    ax.tick_params(axis="y", labelsize=8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    out.append(Analysis("8. Which zones react most to rain?", "Is the rain effect the same everywhere?", "Why it matters: a wet-weather plan needs places, not a city average. Columns: pickup zone, time, precipitation. The matched comparison for each of the 30 busiest zones.",
                        [f"Largest rise: {high['zone']}, {interval(high)}.", f"Largest fall: {low['zone']}, {interval(low)}.", f"{int(sensitive['clear_of_zero'].sum())} of {sensitive.height} zones have an interval clear of zero."], "A wet-weather plan can name zones: start with those whose interval lies above zero, and leave the airports as they are if theirs does not.",
                        "With 30 zones, one or two would look significant by chance alone.", tables=[("By zone", shown)], charts=[save_chart(study.cfg, figure, "adv_zone_rain", "Rain effect on trips for the 30 busiest zones")]))

    months = pl.concat([matched_comparison(hours.filter(pl.col("month") == m), ["trips", "street_trips", "flex_trips"], group="wet", draws=400).filter(pl.col("group") == "Rain").with_columns(month=pl.lit(m)) for m in sorted(hours["month"].unique())])
    rain = months.filter(pl.col("metric") == "trips")
    table = months.select("month", pl.col("metric").replace({"trips": "All trips", "street_trips": "Without Flex Fare", "flex_trips": "Flex Fare"}).alias("trips"), "days", (100 * pl.col("effect")).alias("difference_percent"), (100 * pl.col("low")).alias("low_percent"), (100 * pl.col("high")).alias("high_percent"), "clear_of_zero")
    out.append(Analysis("9. Is the link between rain and demand stable?", "Would a rule learned in January hold in March?", "Why it matters: forecasting assumes stable relationships. Columns: time, precipitation, payment type. The matched comparison month by month.",
                        [f"Month {r['month']}: {interval(r)}, on {r['days']} days." for r in rain.iter_rows(named=True)], "Refit any weather term each month until a full year is available.", f"Each month has only {rain['days'].min()} to {rain['days'].max()} rainy days, so the intervals are wide.", tables=[("Rain effect by month", table)]))

    series = hours.sort("weather_key").with_columns(previous=pl.col("trips").shift(168)).drop_nulls("previous")
    errors = series.group_by("hour_key").agg((100 * (pl.col("trips") - pl.col("previous")).abs().sum() / pl.col("trips").sum()).alias("error_percent")).sort("hour_key")
    kinds = series.with_columns(kind=pl.when(pl.col("is_holiday")).then(pl.lit("Holiday")).when(pl.col("wet") == "Snow").then(pl.lit("Snow")).when(pl.col("wet") == "Rain").then(pl.lit("Rain")).otherwise(pl.lit("Clear"))).group_by("kind").agg(pl.len().alias("hours"), (100 * (pl.col("trips") - pl.col("previous")).abs().sum() / pl.col("trips").sum()).alias("error_percent")).sort("error_percent")
    overall = 100 * (series["trips"] - series["previous"]).abs().sum() / series["trips"].sum()
    k = dict(kinds.select("kind", "error_percent").iter_rows())
    study.facts |= {"naive": overall, "naive_kinds": k}
    out.append(Analysis("10. When does 'same as last week' fail?", "How good is the simplest forecast, and where does it break?", "Why it matters: it sets the bar for any model and shows where one is needed. Columns: pickup time. Each hour predicted by the same hour a week earlier.",
                        [f"The average error is {overall:.0f}% of trips: {k['Clear']:.0f}% in clear hours, {k['Rain']:.0f}% in rain, {k['Snow']:.0f}% in snow and {k['Holiday']:.0f}% on holidays."], "A model earns its keep on holidays and storms. On ordinary days there is little left to win.", "Two of the three holidays are covered; the first week has no earlier week to copy.", tables=[("By weather or holiday", kinds), ("By hour", errors)]))

    refunds = study.q("""select payment_type, count(*) as trips, count(*) filter (is_refunded) as refunded_trips, 100.0 * count(*) filter (is_refunded) / count(*) as refunded_percent, -sum(refund_amount)::double as refunded_dollars, sum(net_revenue)::double / sum(total_amount)::double * 100 as kept_percent from trips_enriched where vendor_id = 2 group by 1 order by 5 desc""")
    main = refunds.row(0, named=True)
    study.facts["refunds"] = refunds
    out.append(Analysis("11. Where do refunds come from?", "Which payments are reversed, and how completely?", "Why it matters: refunds are revenue already earned and then lost. Columns: payment type, total, matched negative rows. Vendor 2 only, because vendor 1 reports no refunds.",
                        [f"{main['payment_type']} has the most refunded money (${main['refunded_dollars'] / 1e6:.2f}M); {main['refunded_percent']:.0f}% of its trips are reversed.", f"All refunds matched to a trip add up to ${refunds['refunded_dollars'].sum() / 1e6:.2f}M."], "Review why disputed trips end in a refund, starting with the largest amounts.", "The records show that a charge was reversed, not why.", tables=[("Refunds by payment type, vendor 2", refunds)]))

    segments = study.q("""select case when pickup_zone in ('JFK Airport', 'LaGuardia Airport') or dropoff_zone in ('JFK Airport', 'LaGuardia Airport', 'Newark Airport') then '1. Airport'
            when payment_type = 'Flex Fare' then '2. Flex Fare, not airport' when hour_key < 5 or (hour_key >= 22) then '3. Night, 22:00 to 05:00' when valid_distance < 1 then '4. Short hop, under a mile' when is_peak then '5. Weekday peak' when is_weekend then '6. Weekend day' else '7. Weekday off-peak' end as segment,
        count(*) as trips, 100.0 * count(*) / sum(count(*)) over () as percent_of_trips, 100.0 * sum(net_revenue) / sum(sum(net_revenue)) over () as percent_of_revenue, avg(net_revenue) as revenue_per_trip, avg(valid_distance) as avg_miles, avg(valid_duration) as avg_minutes,
        sum(valid_fare) filter (valid_duration is not null)::double / sum(valid_duration) filter (valid_fare is not null)::double as fare_per_minute from trips_enriched group by 1 order by 1""")
    if segments["trips"].sum() != study.facts["kept"]:
        raise ValueError("segments do not add up to all trips")
    study.facts["segments"] = segments
    air = segments.row(0, named=True)
    hop = segments.row(3, named=True)
    out.append(Analysis("12. What kinds of trip make up the business?", "Can every trip be put in one plain segment?", "Why it matters: each segment needs different supply. Columns: zones, payment type, hour, distance. Rules are applied in order and each trip falls in the first that fits.",
                        [f"Airport trips are {air['percent_of_trips']:.0f}% of trips and {air['percent_of_revenue']:.0f}% of revenue, at ${air['revenue_per_trip']:.2f} each and ${air['fare_per_minute']:.2f} of fare a minute.", f"Daytime short hops are {hop['percent_of_trips']:.0f}% of trips and {hop['percent_of_revenue']:.0f}% of revenue."], "Plain rules were preferred to clustering here, because an operations team can apply them to a new trip.", tables=[("Segments", segments)]))
    return out
