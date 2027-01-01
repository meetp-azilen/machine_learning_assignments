"""What the files contain, column by column, and which strange records have a common cause."""
import json

import plotly.graph_objects as go
import polars as pl

from src.eda.advanced.base import UNTIPPED_RATE_CODE, Study, interactive
from src.eda.common import BLUE, ORANGE, Analysis, bars, plt, save_chart
from src.quality.anomalies import anomaly_examples, anomaly_summary, before_and_after, open_silver
from src.transformations.weather_processing import parse_weather
from src.utils.db import connect, query

PERCENTILES = [5, 10, 25, 50, 75, 90, 95]
DICTIONARY = {  # column: (meaning, analytical use)
    "VendorID": ("Company that supplied the meter record", "Reporting differences"),
    "tpep_pickup_datetime": ("Meter switched on, New York time", "Demand by time; weather join"),
    "tpep_dropoff_datetime": ("Meter switched off, New York time", "Duration, arrivals"),
    "passenger_count": ("Passengers, typed in by the driver", "Group size, with care"),
    "trip_distance": ("Miles on the meter", "Distance, speed, fare per mile"),
    "RatecodeID": ("Rate: 1 standard, 2 JFK, 3 Newark, 4 Nassau/Westchester, 5 negotiated, 6 group, 99 unknown", "Separates flat and metered fares"),
    "store_and_fwd_flag": ("Y if the record was held in the vehicle before sending", "Data delivery"),
    "PULocationID": ("Pickup taxi zone", "Geography, routes"), "DOLocationID": ("Drop-off taxi zone", "Geography, routes"),
    "payment_type": ("0 Flex Fare, 1 card, 2 cash, 3 no charge, 4 dispute", "Payment mix, tip validity"),
    "fare_amount": ("Fare by the meter or agreed in advance, US dollars", "Fare analysis"),
    "extra": ("Rush hour, overnight and other extras", "Revenue make-up"), "mta_tax": ("MTA tax", "Revenue make-up"),
    "tip_amount": ("Tip, recorded for cards only", "Tipping"), "tolls_amount": ("Tolls paid on the trip", "Revenue make-up"),
    "improvement_surcharge": ("Improvement surcharge", "Revenue make-up"),
    "total_amount": ("Total charged, cash tips excluded", "Revenue"),
    "congestion_surcharge": ("New York State congestion surcharge", "Revenue make-up"),
    "Airport_fee": ("Fee for pickups at JFK and LaGuardia", "Revenue make-up"),
    "LocationID": ("Taxi zone number", "Join key"), "Borough": ("Borough", "Grouping"), "Zone": ("Zone name", "Labels"),
    "service_zone": ("Yellow, Boro, Airports or EWR", "Grouping"),
    "hour_utc": ("Hour of the reading, UTC", "Join key"), "temperature_c": ("Air temperature at that moment, °C", "Weather"),
    "precipitation_mm": ("Rain and melted snow in the hour before the reading, mm", "Weather"),
    "snowfall_cm": ("Snowfall in the hour before the reading, cm", "Weather")}


def profile_columns(con, relation: str, source: str) -> pl.DataFrame:
    """Every column of a raw source: completeness, range, percentiles and shape."""
    size = query(con, f"select count(*) as n from {relation}")["n"][0]
    rows = []
    for name, dtype, *_ in con.execute(f"describe select * from {relation}").fetchall():
        c, numeric = f'"{name}"', any(t in dtype for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL"))
        parts = [f"count(*) - count({c}) as nulls", f"count(distinct {c}) as unique_values", f"min({c})::varchar as minimum", f"max({c})::varchar as maximum",
                 f"quantile_disc({c}, 0.5)::varchar as example"]
        if numeric:
            parts += [f"avg({c})::double as mean", f"stddev({c})::double as std", f"var_samp({c})::double as variance", f"skewness({c})::double as skewness",
                      f"kurtosis({c})::double as kurtosis", f"quantile_cont({c}::double, {[p / 100 for p in PERCENTILES]}) as p"]
        row = query(con, f"select {', '.join(parts)} from {relation}").row(0, named=True)
        # Ties go to the smallest value, so that a re-run gives the same answer.
        common = query(con, f"select {c}::varchar as mode, count(*) as n from {relation} where {c} is not null group by {c} order by n desc, {c} limit 1").row(0, named=True)
        percentiles = dict(zip([f"p{p}" for p in PERCENTILES], row.pop("p", [None] * len(PERCENTILES))))
        rows.append({"source": source, "column": name, "type": dtype, "rows": size, "null_percent": 100 * row.pop("nulls") / size,
                     "most_common_percent": 100 * common["n"] / size, "mode": common["mode"]} | row | percentiles)
    numbers = ["mean", "std", "variance", "skewness", "kurtosis"]
    return pl.DataFrame(rows, infer_schema_length=None, schema_overrides=dict.fromkeys(numbers + [f"p{p}" for p in PERCENTILES], pl.Float64)).with_columns(
        iqr=pl.col("p75") - pl.col("p25"))


def profiles(study: Study) -> list[Analysis]:
    cfg = study.cfg
    files = [str(cfg.bronze_taxi(m)) for m in cfg.months]
    with connect() as con:
        weather = pl.concat(parse_weather(json.loads(cfg.bronze_weather(m).read_text())) for m in cfg.months).unique("hour_utc").sort("hour_utc")
        con.execute("create table weather (hour_utc timestamp, temperature_c double, precipitation_mm double, snowfall_cm double)")
        con.executemany("insert into weather values (?, ?, ?, ?)", [(t.replace(tzinfo=None), *rest) for t, *rest in weather.select(
            "hour_utc", "temperature_c", "precipitation_mm", "snowfall_cm").iter_rows()])
        profile = pl.concat([profile_columns(con, f"read_parquet({files}, hive_partitioning = false)", "Taxi trips"),
                             profile_columns(con, f"read_csv('{cfg.bronze_zones}', header = true)", "Taxi zones"),
                             profile_columns(con, "weather", "Weather")], how="diagonal_relaxed")
    study.exports["data_profile"] = profile
    dictionary = profile.select("source", "column", "type", pl.col("column").replace_strict({k: v[0] for k, v in DICTIONARY.items()}, default="Not documented").alias("description"),
                                "example", "null_percent", "unique_values",
                                pl.col("column").replace_strict({k: v[1] for k, v in DICTIONARY.items()}, default="None").alias("analytical_use"))
    shape = profile.filter(pl.col("skewness").is_not_null() & ~pl.col("column").is_in(["VendorID", "RatecodeID", "PULocationID", "DOLocationID", "payment_type", "LocationID"]))
    skewed = shape.filter(pl.col("skewness").abs() > 2)["column"].to_list()
    constant = profile.filter(pl.col("most_common_percent") > 95)["column"].to_list()
    trips, distance = profile["rows"][0], profile.filter(pl.col("column") == "trip_distance").row(0, named=True)
    span = study.one("select min(pickup_at) as first, max(pickup_at) as last from fact_trips")
    study.facts |= {"raw_rows": trips, "first": span["first"], "last": span["last"]}
    support = pl.DataFrame([
        ("Demand, revenue, duration, distance, routes", "Direct", "All fields present"),
        ("Speed, fare per mile and minute, route and weather categories", "After feature engineering", "Built from existing columns; see the feature table"),
        ("Weather by borough", "Partly", "One weather point serves the whole city"),
        ("Tipping", "Partly", "Card trips only; cash tips are never recorded"),
        ("Taxi shortages, waiting time, empty mileage", "Not possible", "No record of vehicles, drivers or unmet requests"),
        ("Hot weather, yearly seasons", "Not possible", "Three winter months only"),
        ("Individual customers, demographics", "Not possible", "No customer or vehicle identifier"),
        ("Driver earnings", "Not possible", "Charges to passengers are known; commission and costs are not")],
        schema=["analysis", "supported", "why"], orient="row")
    return [
        Analysis("What the files contain", "What data is there, and what can it answer?",
                 "Every column of the raw files, before cleaning. Trips analysed are those kept by the pipeline's cleaning rules.",
                 [f"{trips:,} taxi rows with 19 columns, 265 zones and {profile.filter(pl.col('source') == 'Weather')['rows'][0]:,} hourly weather readings.",
                  f"Trips analysed run from {span['first']:%-d %B %Y %H:%M} to {span['last']:%-d %B %Y %H:%M}, New York time.",
                  f"Nearly constant columns (one value in over 95% of rows): {', '.join(constant)}."],
                 "The files describe completed trips well. They hold nothing about vehicles waiting, passengers who gave up, or other services.",
                 tables=[("Data dictionary", dictionary), ("What this data can and cannot support", support)]),
        Analysis("Distribution of each numeric column", "Is the mean or the median the better summary?",
                 "Percentiles and shape on the raw rows. Skewness above 2 in size means a few extreme values pull the mean; kurtosis measures how heavy the tails are.",
                 [f"Strongly skewed columns: {', '.join(skewed)}. Use the median for a typical trip and the mean only for totals.",
                  f"Raw trip distance has a mean of {distance['mean']:.2f} miles against a median of {distance['p50']:.2f}: its largest value is {float(distance['maximum']):,.0f} miles."],
                 "Averages in this report always leave out flagged values, and the median is shown beside the mean where they differ.",
                 tables=[("Numeric profile, raw rows", shape.select("source", "column", "minimum", *[f"p{p}" for p in PERCENTILES], "maximum", "mean", "mode", "std", "variance", "iqr", "skewness", "kurtosis"))])]


def quality(study: Study) -> list[Analysis]:
    cfg = study.cfg
    with open_silver(cfg) as con:
        summary, examples, stages = anomaly_summary(con, cfg), anomaly_examples(con, cfg), before_and_after(con)
        vendors = query(con, """select vendor_id, count(*) as raw_rows, 100.0 * count(*) filter (total_amount < 0) / count(*) as negative_total_percent,
            100.0 * count(*) filter (passenger_count = 0) / count(*) as zero_passengers_percent, 100.0 * count(*) filter (passenger_count is null) / count(*) as missing_passengers_percent,
            100.0 * count(*) filter (trip_distance_mi = 0) / count(*) as zero_distance_percent, 100.0 * count(*) filter (duration_min > 1200) / count(*) as over_20_hours_percent,
            100.0 * count(*) filter (rate_code_id = 99) / count(*) as rate_code_99_percent from all_rows group by 1 order by 1""")
    raw, kept, _ = stages["rows"]
    study.exports["data_quality_summary"] = summary
    study.facts |= {"kept": kept, "rejected": raw - kept, "vendors": vendors}
    if raw != study.facts["raw_rows"]:
        raise ValueError(f"cleaning saw {raw} rows but the files hold {study.facts['raw_rows']}")
    shown = summary.filter(pl.col("rows") > 0).sort("rows", descending=True)
    figure, ax = plt.subplots(figsize=(9, 5))
    bars(ax, shown["anomaly"], shown["rows"], "Rows affected by each quality issue (log scale)")
    ax.set(xscale="log", xlim=(None, 5e6), xlabel="Rows")
    ax.xaxis.set_major_formatter("{x:,.0f}")
    one, two = vendors.row(0, named=True), vendors.row(1, named=True)
    return [
        Analysis("Quality of the raw data", "How much of the data can be trusted?",
                 "Invalid rows (cannot be a trip) are rejected with a recorded reason. Unusual but possible trips are kept, flagged, and left out only of the averages they would distort.",
                 [f"{raw - kept:,} of {raw:,} rows were rejected ({(raw - kept) / raw:.2%}); {kept:,} were kept. The two add up to the raw total.",
                  f"Cleaning moves the mean distance from {stages['mean_distance_mi'][0]:.2f} to {stages['mean_distance_mi'][2]:.2f} miles and the mean fare from ${stages['mean_fare'][0]:.2f} to ${stages['mean_fare'][2]:.2f}."],
                 "The data is sound for totals and medians. Raw means are not safe to quote.",
                 "Flags overlap, so do not add the flagged counts together.",
                 tables=[("Quality issues and treatment", summary), ("Effect of cleaning", stages), ("Example records", examples)],
                 charts=[save_chart(cfg, figure, "adv_quality_issues", "Rows affected by each data quality issue")]),
        Analysis("Quality problems differ by vendor", "Do the vendors record trips the same way?",
                 "Problem rates per vendor on every raw row, before cleaning.",
                 [f"Vendor 2 sends refunds as negative rows ({two['negative_total_percent']:.2f}% of its rows); vendor 1 sends {'none' if one['negative_total_percent'] == 0 else format(one['negative_total_percent'], '.2f') + '%'}.",
                  f"Vendor 1 records zero passengers on {one['zero_passengers_percent']:.1f}% of rows against {two['zero_passengers_percent']:.2f}% for vendor 2, and zero distance on {one['zero_distance_percent']:.1f}% against {two['zero_distance_percent']:.1f}%.",
                  f"Trips over 20 hours are {two['over_20_hours_percent']:.3f}% of vendor 2 rows and {one['over_20_hours_percent']:.4f}% of vendor 1 rows."],
                 "These are reporting habits, not performance. Refunds in particular are invisible for vendor 1, so its revenue may be overstated.",
                 "The data cannot show whether vendor 1 has no refunds or does not report them.", tables=[("Problem rates by vendor, raw rows", vendors)])]


def anomalies(study: Study) -> list[Analysis]:
    cfg = study.cfg
    # 1. Trips of 20 to 24 hours.
    durations = study.q("select vendor_id, floor(duration_min / 60) as hours, count(*) as trips from fact_trips where duration_min >= 180 and duration_min < 1500 group by all order by 2, 1")
    rollover = study.one("""select count(*) as trips, count(*) filter (vendor_id = 2) as vendor_2, median(trip_distance_mi) as miles, median(fare_amount)::double as fare
        from fact_trips where duration_min between 1200 and 1440""")
    # 2. Card trips on rate code 99.
    code = study.one(f"""select count(*) as trips, count(*) filter (vendor_id = 1) as vendor_1, avg((tip_amount = 0)::int) as untipped, count(*) filter (payment_type = 'Credit card') / count(*) as card
        from trips_enriched where rate_code_id = {UNTIPPED_RATE_CODE}""")
    tips = study.q(f"""select pickup_borough as borough, count(*) as card_trips, 100.0 * count(*) filter (tip_amount = 0) / count(*) as untipped_percent_all,
        100.0 * count(*) filter (rate_code_id = {UNTIPPED_RATE_CODE}) / count(*) as rate_code_99_percent,
        100.0 * count(*) filter (tip_amount = 0 and rate_code_id is distinct from {UNTIPPED_RATE_CODE}) / count(*) filter (rate_code_id is distinct from {UNTIPPED_RATE_CODE}) as untipped_percent_without_99
        from trips_enriched where payment_type = 'Credit card' and pickup_borough in ('Manhattan', 'Queens', 'Brooklyn', 'Bronx') group by 1 order by 2 desc""")
    # 3. Global against group limits, on distance and on fare for the distance.
    study.con.execute("""create or replace temp table scored as with t as (
            select trip_key, pickup_borough, hour_key, rate_code_id, valid_distance::double as miles, valid_fare::double as fare, valid_duration::double as minutes,
                   ln(valid_distance::double) as log_miles, ln(valid_fare::double / valid_distance::double) as log_rate, least(floor(valid_distance::double), 20) as mile_band
            from trips_enriched where valid_distance >= 0.1 and valid_fare > 0 and valid_duration >= 1),
        g as (select *, median(log_miles) over () as all_m, median(log_miles) over (partition by pickup_borough, hour_key) as grp_m, median(log_rate) over (partition by mile_band) as rate_m from t),
        d as (select *, median(abs(log_miles - all_m)) over () as all_d, median(abs(log_miles - grp_m)) over (partition by pickup_borough, hour_key) as grp_d,
              median(abs(log_rate - rate_m)) over (partition by mile_band) as rate_d from g)
        select *, abs(log_miles - all_m) / (1.4826 * all_d) > 3.5 as global_outlier, abs(log_miles - grp_m) / (1.4826 * grp_d) > 3.5 as group_outlier,
               (log_rate - rate_m) / (1.4826 * rate_d) as rate_z from d""")
    limits = study.q("""select pickup_borough as borough, count(*) as trips, median(miles) as median_miles, 100.0 * count(*) filter (global_outlier) / count(*) as global_limit_percent,
        100.0 * count(*) filter (group_outlier) / count(*) as group_limit_percent, 100.0 * count(*) filter (miles between 19 and 21 and group_outlier) / nullif(count(*) filter (miles between 19 and 21), 0) as unusual_among_20_mile_trips_percent
        from scored where pickup_borough in ('Manhattan', 'Queens', 'Brooklyn', 'Bronx') group by 1 order by 2 desc""")
    methods = study.one("""with q as (select quantile_cont(fare, 0.25) as a, quantile_cont(fare, 0.75) as b, avg(fare) as m, stddev(fare) as s, quantile_cont(fare, 0.999) as top, median(fare) as md from scored),
        d as (select median(abs(fare - (select md from q))) as mad from scored)
        select count(*) as trips, count(*) filter (fare > b + 1.5 * (b - a)) as iqr, count(*) filter (abs(fare - m) > 3 * s) as z,
        count(*) filter (abs(fare - md) > 3.5 * 1.4826 * mad) as robust, count(*) filter (fare > top) as top, count(*) filter (abs(rate_z) > 3.5) as rate from scored, q, d""")
    methods_table = pl.DataFrame([("IQR rule on fare", methods["iqr"]), ("Z-score over 3 on fare", methods["z"]), ("Robust z-score over 3.5 on fare", methods["robust"]),
                                  ("Top 0.1% of fares", methods["top"]), ("Robust z-score over 3.5 on fare per mile, within trips of similar distance", methods["rate"])],
                                 schema=["method", "trips_marked"], orient="row").with_columns(percent=100 * pl.col("trips_marked") / methods["trips"])
    combos = study.q("""select * from (
        select 'High fare, short distance: over $50 for under 1 mile' as pattern, count(*) as trips, 100.0 * count(*) filter (rate_code_id = 5) / count(*) as negotiated_percent, 100.0 * count(*) filter (rate_code_id = 2) / count(*) as jfk_flat_percent, median(valid_fare) as median_fare, median(duration_min) as median_minutes from trips_enriched where valid_fare > 50 and valid_distance < 1
        union all select 'Paid trip with zero distance: over $50', count(*), 100.0 * count(*) filter (rate_code_id = 5) / count(*), 100.0 * count(*) filter (rate_code_id = 2) / count(*), median(valid_fare), median(duration_min) from trips_enriched where valid_fare > 50 and is_zero_distance
        union all select 'Long duration, short distance: over 45 minutes for under 1 mile', count(*), 100.0 * count(*) filter (rate_code_id = 5) / count(*), 100.0 * count(*) filter (rate_code_id = 2) / count(*), median(valid_fare), median(duration_min) from trips_enriched where valid_duration > 45 and valid_distance < 1
        union all select 'Tip larger than the fare, fare of $10 or more', count(*), 100.0 * count(*) filter (rate_code_id = 5) / count(*), 100.0 * count(*) filter (rate_code_id = 2) / count(*), median(valid_fare), median(duration_min) from trips_enriched where tip_amount > fare_amount and valid_fare >= 10
        union all select 'Crawling: under 2 mph for over 10 minutes', count(*), 100.0 * count(*) filter (rate_code_id = 5) / count(*), 100.0 * count(*) filter (rate_code_id = 2) / count(*), median(valid_fare), median(duration_min) from trips_enriched where valid_distance > 0 and avg_speed_mph < 2 and valid_duration > 10) order by trips desc""")
    study.facts |= {"rollover": rollover, "code99": code, "tip_boroughs": tips, "short_expensive": combos.filter(pl.col("pattern").str.starts_with("High fare")).row(0, named=True)}

    kept = study.facts["kept"]
    def record(name, trips, method, example, explanation, action):
        return {"anomaly": name, "trips": trips, "percent_of_kept_trips": 100 * trips / kept, "detection": method, "example": example, "likely_explanation": explanation, "treatment": action}
    sample = {name: study.one(f"""select pickup_at::varchar || ', ' || round(duration_min, 1) || ' min, ' || round(trip_distance_mi, 2) || ' mi, fare $' || fare_amount as e
        from fact_trips where {where} order by source_month, source_row limit 1""")["e"] for name, where in {
            "rollover": "duration_min between 1200 and 1440", "code": f"rate_code_id = {UNTIPPED_RATE_CODE}", "short": "fare_amount > 50 and trip_distance_mi between 0.01 and 0.99 and not is_refunded",
            "slow": "avg_speed_mph < 2 and duration_min between 10 and 360 and trip_distance_mi > 0", "tip": "tip_amount > fare_amount and fare_amount >= 10"}.items()}
    count = dict(zip(combos["pattern"].str.split(":").list[0].str.split(",").list[0], combos["trips"]))
    study.exports["anomaly_report"] = report = pl.DataFrame([
        record("Trips of 20 to 24 hours", rollover["trips"], "Peak in the duration histogram, by vendor", sample["rollover"], "Drop-off date one day too late; distance and fare are those of a short trip", "Keep, flag; leave out of duration"),
        record("Card trips on rate code 99", code["trips"], "Tip rate by rate code and vendor", sample["code"], "Tips are not reported under this code", "Keep; leave out of tip analysis"),
        record("Over $50 for under a mile", count["High fare"], "Rule on fare and distance", sample["short"], "Negotiated or flat fares, or a trip ended early", "Keep, flag"),
        record("Under 2 mph for over 10 minutes", count["Crawling"], "Rule on speed", sample["slow"], "Heavy traffic, waiting, or a meter left on", "Keep, flag"),
        record("Tip larger than the fare", count["Tip larger than the fare"], "Rule on tip and fare", sample["tip"], "Generous tips or typing errors", "Keep; use medians"),
        record("Unusual fare per mile for the distance", methods["rate"], "Robust z-score over 3.5 within one-mile bands", "See the group table", "Flat fares, long waits, short hops", "Keep, flag")])

    figure = go.Figure()
    for vendor, color in [(1, BLUE), (2, ORANGE)]:
        rows = durations.filter(pl.col("vendor_id") == vendor)
        figure.add_bar(x=rows["hours"], y=rows["trips"], name=f"Vendor {vendor}", marker_color=color, hovertemplate="%{x} hours: %{y:,} trips<extra>Vendor " + str(vendor) + "</extra>")
    figure.update_xaxes(title="Recorded duration, whole hours", dtick=2)
    figure.update_yaxes(title="Trips")
    bronx = tips.filter(pl.col("borough") == "Bronx").row(0, named=True)
    figure2, ax = plt.subplots(figsize=(9, 3.2))
    y = range(tips.height)
    ax.barh([i - 0.2 for i in y], tips["untipped_percent_all"], height=0.36, color=BLUE, label="All card trips")
    ax.barh([i + 0.2 for i in y], tips["untipped_percent_without_99"], height=0.36, color=ORANGE, label="Without rate code 99")
    ax.set(title="Card trips with no tip, by pickup borough", xlabel="% of card trips", yticks=list(y), yticklabels=tips["borough"])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.legend()
    m, qn = limits.row(0, named=True), limits.filter(pl.col("borough") == "Queens").row(0, named=True)
    return [
        Analysis("The 24-hour trips are a date error", "Are there really thousands of day-long taxi rides?",
                 "Trips by recorded duration and vendor, then the distance and fare of the longest group.",
                 [f"{rollover['trips']:,} trips are recorded at 20 to 24 hours, {rollover['vendor_2']:,} of them from vendor 2, while durations of 6 to 20 hours are far rarer.",
                  f"Their median distance is {rollover['miles']:.1f} miles and median fare ${rollover['fare']:.2f}: an ordinary short trip."],
                 "A meter left running for a day would show waiting charges. These records look like a drop-off stamped with the wrong date. They stay in demand and revenue and are left out of duration.",
                 "The true drop-off time cannot be recovered.", embeds=[interactive(figure, "durations", "Trips of 3 hours or more: vendor 2 has a second peak near 24 hours", barmode="group")]),
        Analysis("'Untipped' boroughs are mostly a reporting gap", "Do passengers from the Bronx and Brooklyn really leave no tip?",
                 f"Share of card trips with no tip, with and without rate code {UNTIPPED_RATE_CODE} (unknown rate).",
                 [f"{code['trips']:,} trips use rate code {UNTIPPED_RATE_CODE}. {code['vendor_1']:,} come from vendor 1, and {code['untipped']:.2%} show a tip of exactly $0.",
                  f"The code covers {bronx['rate_code_99_percent']:.0f}% of Bronx card trips. Without it, the untipped share falls from {bronx['untipped_percent_all']:.0f}% to {bronx['untipped_percent_without_99']:.0f}% there."],
                 "A borough comparison of tips on the full data would blame passengers for a recording rule. All tip figures in this report leave these trips out.",
                 "The Bronx still has a high untipped share on the few card trips that remain.", tables=[("Untipped card trips by borough", tips)],
                 charts=[save_chart(cfg, figure2, "adv_untipped_boroughs", "Untipped card trips by borough, with and without rate code 99")]),
        Analysis("Outliers depend on the comparison", "Which trips are unusual once like is compared with like?",
                 "Robust z-scores (median and MAD, limit 3.5) on the logarithm of distance, first against the whole city and then within the same pickup borough and hour. Fare per mile is judged against trips of similar distance.",
                 [f"One citywide limit marks {qn['global_limit_percent']:.1f}% of Queens trips as unusually long or short; a limit within borough and hour marks {qn['group_limit_percent']:.1f}%. For Manhattan the figures are {m['global_limit_percent']:.1f}% and {m['group_limit_percent']:.1f}%.",
                  f"On fares alone, the methods disagree widely: the IQR rule marks {methods['iqr']:,} trips and a z-score {methods['z']:,}. Most are ordinary airport trips.",
                  f"{study.facts['short_expensive']['trips']:,} trips cost over $50 for under a mile; {study.facts['short_expensive']['negotiated_percent'] + study.facts['short_expensive']['jfk_flat_percent']:.0f}% used a negotiated or JFK flat rate."],
                 "Expensive short trips are mostly explained by the rate code, so they are flagged, not removed.",
                 "Isolation Forest was not used: these rules already explain the main groups, and a score without a reason would not help decide what to do with a record.",
                 tables=[("City limit against group limit", limits), ("How many trips each method marks", methods_table), ("Unusual combinations", combos), ("Anomaly report", report)])]


def features(study: Study) -> Analysis:
    rows = [
        ("duration_min", "drop-off minus pickup, both in UTC", "tpep_pickup_datetime, tpep_dropoff_datetime", "Trip time, correct across the clock change"),
        ("avg_speed_mph", "trip_distance / (duration_min / 60)", "trip_distance, timestamps", "Congestion; impossible trips"),
        ("fare per mile, fare per minute", "sum of fares / sum of miles or minutes", "fare_amount, trip_distance, timestamps", "Earning efficiency; totals, not averages of ratios"),
        ("net_revenue", "total_amount plus the matching negative row", "total_amount", "Revenue after refunds"),
        ("tip_rate", "tip / (total - tip)", "tip_amount, total_amount", "Card trips with a recorded tip field only"),
        ("journey_time", "duration / typical duration of the same zone pair, day type, hour and month", "timestamps, zones", "Slowness that is not caused by longer trips"),
        ("trips relative to typical", "trips / mean for the same month, weekday and hour", "pickup time", "Demand with the calendar removed"),
        ("is_peak", f"weekday and hour in {study.cfg['peak_hours']}", "pickup time", "Rush hour"),
        ("time_of_day, is_weekend, hour, weekday", "from the local pickup time", "pickup time", "Rhythm"),
        ("borough, route", "zone lookup; pickup zone to drop-off zone", "location IDs", "Geography"),
        ("weather_category", f"Snowy if snow > 0; Heavy rain from {study.cfg['weather']['heavy_precip_mm']} mm; Rainy above 0; else Clear", "precipitation, snowfall", "Weather groups"),
        ("rain, k hours earlier or later", "rain indicator shifted by k hours", "precipitation", "Lag and placebo tests"),
        ("rolling mean and spread", "7-day window over daily trips", "pickup time", "Trend and volatility")]
    return Analysis("Engineered features", "Which measures were derived, and how?", "Source files and the gold database are never changed; features live in the analysis layer.",
                    [f"{len(rows)} derived features or feature groups are used."], "Ratios are calculated from totals so that very short trips do not dominate them.",
                    tables=[("Features", pl.DataFrame(rows, schema=["feature", "formula", "source_columns", "purpose"], orient="row"))])
