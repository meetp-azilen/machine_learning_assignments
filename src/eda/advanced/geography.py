"""Where people travel, which places send out more taxis than they receive, and how routes differ."""
import json

import plotly.graph_objects as go
import polars as pl

from src.eda.advanced.base import BOROUGHS, Study, interactive, k_means
from src.eda.common import BLUE, ORANGE, Analysis, bars, plt, save_chart
from src.eda.temporal_analysis import hour_label

MIN_ZONE_TRIPS, MIN_ROUTE_TRIPS = 1000, 500  # averages below these counts are too unstable to rank


def boroughs(study: Study) -> Analysis:
    table = study.q("""with p as (select pickup_borough as borough, count(*) as pickups, sum(net_revenue)::double as revenue, avg(net_revenue) as revenue_per_trip, avg(valid_fare) as avg_fare, median(valid_fare) as median_fare,
            avg(valid_distance) as avg_distance_mi, avg(valid_duration) as avg_duration_min, avg(passenger_count) filter (passenger_count between 1 and 6) as avg_passengers,
            mode(hour_key) as busiest_pickup_hour from trips_enriched group by 1),
        d as (select dropoff_borough as borough, count(*) as dropoffs, mode(hour(dropoff_at)) as busiest_dropoff_hour from trips_enriched group by 1)
        select borough, pickups, dropoffs, 100.0 * pickups / sum(pickups) over () as percent_of_pickups, pickups * 1.0 / dropoffs as pickups_per_dropoff, revenue,
               100.0 * revenue / sum(revenue) over () as percent_of_revenue, revenue_per_trip, avg_fare, median_fare, avg_distance_mi, avg_duration_min, avg_passengers, busiest_pickup_hour, busiest_dropoff_hour
        from p join d using (borough) order by pickups desc""")
    study.exports["borough_analysis"] = table
    by = {r["borough"]: r for r in table.iter_rows(named=True)}
    m, q, b, x = (by[n] for n in BOROUGHS)
    study.facts |= {"boroughs": by}
    figure, axes = plt.subplots(1, 2, figsize=(11, 3), layout="constrained")
    shown = table.filter(pl.col("borough").is_in(BOROUGHS))
    y = range(shown.height)
    for ax, first, second, title, labels in [(axes[0], "percent_of_pickups", "percent_of_revenue", "Share of pickups and revenue, %", ("Pickups", "Revenue")), (axes[1], "avg_fare", "median_fare", "Fare by pickup borough, $", ("Average", "Median"))]:
        for shift, column, color, label in [(-0.2, first, BLUE, labels[0]), (0.2, second, ORANGE, labels[1])]:
            ax.bar_label(ax.barh([i + shift for i in y], shown[column], height=0.36, color=color, label=label), fmt="%.1f", padding=3, fontsize=8)
        ax.set(title=title, yticks=list(y), yticklabels=shown["borough"])
        ax.invert_yaxis()
        ax.margins(x=0.15)
        ax.grid(axis="y", visible=False)
        ax.legend(loc="lower right")
    return Analysis("Boroughs", "Which boroughs bring demand, and which bring money?", "Trips by borough of pickup and drop-off. Averages are by pickup borough.",
                    [f"Manhattan has {m['percent_of_pickups']:.1f}% of pickups and {m['percent_of_revenue']:.1f}% of revenue.",
                     f"Queens, home of both airports, has {q['percent_of_pickups']:.1f}% of pickups but {q['percent_of_revenue']:.1f}% of revenue: ${q['revenue_per_trip']:.2f} a trip against ${m['revenue_per_trip']:.2f} in Manhattan.",
                     f"Brooklyn sends out {b['pickups_per_dropoff']:.2f} trips for each one it receives, and the Bronx {x['pickups_per_dropoff']:.2f}. Queens sends out {q['pickups_per_dropoff']:.2f}."],
                    "Brooklyn and the Bronx are destinations; Queens is an origin. Taxis that drop passengers in Brooklyn mostly leave without one, as far as yellow taxi records show.",
                    "Green taxis and app services cover the outer boroughs and are not in this data. Staten Island and EWR have too few pickups to rank.",
                    tables=[("By borough", table)], charts=[save_chart(study.cfg, figure, "adv_boroughs", "Share of pickups and revenue, and fares, by borough")])


def zone_table(study: Study) -> pl.DataFrame:
    return study.q("""with p as (select pickup_zone_id as zone_id, count(*) as pickups, sum(net_revenue)::double as revenue, avg(net_revenue) as revenue_per_trip, avg(valid_fare) as avg_fare,
            avg(valid_distance) as avg_distance_mi, avg(valid_duration) as avg_duration_min,
            sum(valid_fare) filter (valid_duration is not null) / nullif(sum(valid_duration) filter (valid_fare is not null), 0) as fare_per_minute from trips_enriched group by 1),
        d as (select dropoff_zone_id as zone_id, count(*) as dropoffs from fact_trips group by 1)
        select z.zone_id, zone_name as zone, borough, coalesce(pickups, 0) as pickups, coalesce(dropoffs, 0) as dropoffs, coalesce(pickups, 0) - coalesce(dropoffs, 0) as net_departures,
               coalesce(revenue, 0) as revenue, revenue_per_trip, avg_fare, avg_distance_mi, avg_duration_min, fare_per_minute
        from dim_zone z left join p using (zone_id) left join d using (zone_id) where zone_id < 264 order by zone_id""")


def zone_map(study: Study, zones: pl.DataFrame) -> str:
    shapes = json.loads(study.cfg.bronze_shapes.read_text(), parse_float=lambda n: round(float(n), 4))  # about 10 metres; saves megabytes
    enough = zones.with_columns(pl.when(pl.col("pickups") >= MIN_ZONE_TRIPS).then(pl.col("revenue_per_trip")).alias("shown_revenue"))
    logs = zones.select(pl.max_horizontal("pickups", 1).log10())["pickups"].to_list()
    signed = zones.select(pl.col("net_departures").sign() * (1 + pl.col("net_departures").abs()).log10())["net_departures"].to_list()
    data = zones.select("zone", "borough", "pickups", "dropoffs", "net_departures", "revenue_per_trip").with_columns(pl.col("revenue_per_trip").fill_null(0)).rows()
    blue = [[0, "#efefef"], [0.3, "#cce3fd"], [0.65, "#338ced"], [1, "#0e3d7e"]]
    diverging = [[0, "#ec4647"], [0.5, "#efefef"], [1, "#257de0"]]
    views = [("Pickups", logs, blue, 0, 5.7, [0, 2, 4, 5], ["0-1", "100", "10K", "100K"]),
             ("Departures minus arrivals", signed, diverging, -5.5, 5.5, [-5, -3, 0, 3, 5], ["-100K", "-1K", "0", "+1K", "+100K"]),
             ("Revenue per trip", enough["shown_revenue"].to_list(), blue, 15, 90, [20, 40, 60, 80], ["$20", "$40", "$60", "$80"])]
    figure = go.Figure([go.Choropleth(geojson=shapes if i == 0 else None, featureidkey="properties.locationid", locations=[str(z) for z in zones["zone_id"]], z=z, customdata=data, visible=i == 0,
                                      colorscale=scale, zmin=low, zmax=high, marker_line_width=0.4, marker_line_color="white", colorbar={"tickvals": ticks, "ticktext": text, "thickness": 14},
                                      hovertemplate="<b>%{customdata[0]}</b>, %{customdata[1]}<br>%{customdata[2]:,} pickups, %{customdata[3]:,} drop-offs<br>Net %{customdata[4]:+,}<br>$%{customdata[5]:.2f} a trip<extra></extra>")
                        for i, (_, z, scale, low, high, ticks, text) in enumerate(views[:1])])
    name, z, scale, low, high, ticks, text = views[0]
    figure.update_layout(updatemenus=[{"type": "buttons", "direction": "right", "x": 0, "y": 1.0, "xanchor": "left", "yanchor": "bottom", "buttons": [
        {"label": label, "method": "restyle", "args": [{"z": [values], "colorscale": [colors], "zmin": lo, "zmax": hi, "colorbar.tickvals": [tv], "colorbar.ticktext": [tt]}]}
        for label, values, colors, lo, hi, tv, tt in views]}])
    figure.update_geos(fitbounds="locations", visible=False)
    html = interactive(figure, "zone-map", "", 580)
    return "<p><b>Map of the taxi zones.</b> Choose a measure. Colour scales for counts are logarithmic. Zones with under 1,000 pickups show no revenue figure.</p>" + html


def zones(study: Study) -> list[Analysis]:
    table = zone_table(study)
    ranked = table.sort("pickups", descending=True)
    total = study.facts["kept"]
    enough = table.filter(pl.col("pickups") >= MIN_ZONE_TRIPS)
    share = lambda n: ranked.head(n)["pickups"].sum() / total  # noqa: E731
    half = (ranked["pickups"].cum_sum() < 0.5 * total).sum() + 1
    most = (ranked["pickups"].cum_sum() < 0.8 * total).sum() + 1
    quiet = table.filter(pl.col("pickups") < 91)  # under one a day
    figure, axes = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained")
    pareto = 100 * ranked["pickups"].cum_sum() / total
    axes[0].plot(range(1, ranked.height + 1), pareto, color=BLUE, lw=2)
    axes[0].scatter([10, most], [pareto[9], pareto[most - 1]], color=ORANGE, zorder=3)
    axes[0].annotate(f"10 zones: {pareto[9]:.0f}%", (10, pareto[9]), xytext=(10, -4), textcoords="offset points", fontsize=9)
    axes[0].annotate(f"{most} zones: 80%", (most, pareto[most - 1]), xytext=(10, -8), textcoords="offset points", fontsize=9)
    axes[0].set(title="A small part of the city supplies most trips", xlabel="Zones, busiest first", ylabel="Cumulative % of pickups", ylim=(0, 104))
    top = ranked.head(10)
    bars(axes[1], top["zone"], top["pickups"] / 1000, "Ten busiest pickup zones (thousand trips)")
    study.facts |= {"zones": table, "top10": share(10), "top5": share(5), "zones_for_80": most, "zones_for_50": half}
    where = Analysis("Zones: concentration", "How concentrated is demand?", f"Pickups per official taxi zone. Averages are ranked only for the {enough.height} zones with at least {MIN_ZONE_TRIPS:,} pickups.",
                     [f"The 5 busiest zones hold {share(5):.0%} of pickups, the 10 busiest {share(10):.0%}. Half of all trips start in {half} zones and 80% in {most} of {table.height}.",
                      f"{ranked['zone'][0]} is busiest ({ranked['pickups'][0]:,}). {quiet.height} zones see less than one pickup a day.",
                      f"Highest revenue per trip: {enough.sort('revenue_per_trip', descending=True)['zone'][0]} (${enough['revenue_per_trip'].max():.2f}). Longest average trip: {enough.sort('avg_duration_min', descending=True)['zone'][0]} ({enough['avg_duration_min'].max():.0f} minutes)."],
                     f"Placing taxis well in about {most} zones covers four trips in five.", "Low pickup counts in outer zones reflect where yellow taxis go, not how much people travel.",
                     tables=[("Ten busiest pickup zones", top), ("Ten busiest drop-off zones", table.sort("dropoffs", descending=True).head(10)), ("Ten zones with fewest pickups", ranked.tail(10)),
                             ("Highest revenue per trip", enough.sort("revenue_per_trip", descending=True).head(10)), ("Longest average duration", enough.sort("avg_duration_min", descending=True).head(10)),
                             ("Highest average distance", enough.sort("avg_distance_mi", descending=True).head(10))],
                     charts=[save_chart(study.cfg, figure, "adv_zone_concentration", "Cumulative share of pickups by zone, and the ten busiest zones")], embeds=[zone_map(study, table)])

    # Imbalance by zone and hour. Arrivals count in the hour of drop-off.
    airports = study.q("""with p as (select pickup_zone as zone, hour_key, count(*) as departures from trips_enriched where pickup_zone in ('JFK Airport', 'LaGuardia Airport') group by all),
        d as (select dropoff_zone as zone, hour(dropoff_at)::int as hour_key, count(*) as arrivals from trips_enriched where dropoff_zone in ('JFK Airport', 'LaGuardia Airport') group by all)
        select zone, hour_key, departures / 91.0 as departures_per_day, arrivals / 91.0 as arrivals_per_day, (departures - arrivals) / 91.0 as net_per_day from p join d using (zone, hour_key) order by 1, 2""")
    jfk = table.filter(pl.col("zone") == "JFK Airport").row(0, named=True)
    lga = table.filter(pl.col("zone") == "LaGuardia Airport").row(0, named=True)
    big = table.filter(pl.col("pickups") + pl.col("dropoffs") >= 20_000).with_columns(pickups_per_dropoff=pl.col("pickups") / pl.col("dropoffs"))
    sources, sinks = big.sort("net_departures", descending=True).head(10), big.sort("net_departures").head(10)
    figure2, axes = plt.subplots(1, 2, figsize=(11, 3.3), layout="constrained", sharey=True)
    for ax, name in zip(axes, ["JFK Airport", "LaGuardia Airport"]):
        rows = airports.filter(pl.col("zone") == name)
        ax.plot(rows["hour_key"], rows["departures_per_day"], color=BLUE, lw=2, label="Taxis leaving with passengers")
        ax.plot(rows["hour_key"], rows["arrivals_per_day"], color=ORANGE, lw=2, label="Taxis arriving with passengers")
        ax.set(title=name, xlabel="Hour of day", ylabel="Trips per day in that hour", xticks=range(0, 24, 3), ylim=(0, None))
    axes[0].legend(fontsize=8)
    worst = airports.sort("net_per_day").row(-1, named=True)
    morning = airports.filter((pl.col("zone") == "LaGuardia Airport") & (pl.col("net_per_day") < 0))
    gap = (jfk["net_departures"] + lga["net_departures"]) / 91
    study.facts |= {"jfk": jfk, "lga": lga, "airport_gap_per_day": gap, "airport_worst": worst, "sources": sources, "sinks": sinks}
    imbalance = Analysis("Zones: arrivals against departures", "Where do trips leave taxis in the wrong place?",
                         "Passenger trips starting in a zone minus those ending there. The data has no record of empty taxis, so this shows trip-flow imbalance, not a confirmed shortage.",
                         [f"JFK sends out {jfk['pickups'] / jfk['dropoffs']:.1f} passenger trips for each one it receives, and LaGuardia {lga['pickups'] / lga['dropoffs']:.1f}. About {gap:,.0f} taxis a day must reach the two airports without a yellow taxi passenger.",
                          f"The largest hourly gap is at {worst['zone'].removesuffix(' Airport')} at {hour_label(worst['hour_key'])}: {worst['net_per_day']:,.0f} more departures than arrivals a day.",
                          (f"LaGuardia reverses early in the day: from {hour_label(morning['hour_key'].min())} to {hour_label(morning['hour_key'].max())} more trips arrive than leave." if morning.height else "Neither airport reverses at any hour."),
                          f"In Manhattan, {sinks['zone'][0]} and {sinks['zone'][1]} receive far more trips than they send out."],
                         "Airports run on taxis that arrive empty. Uptown and riverside zones do the opposite and release empty taxis.",
                         "People may reach the airport by app car, train or private car, and leave by taxi.", tables=[("Zones that send out more than they receive", sources), ("Zones that receive more than they send out", sinks), ("Airports by hour", airports)],
                         charts=[save_chart(study.cfg, figure2, "adv_airport_imbalance", "Hourly arrivals and departures at JFK and LaGuardia")])
    return [where, imbalance]


def zone_types(study: Study) -> Analysis:
    shape = study.q("""select pickup_zone_id as zone_id, pickup_zone as zone, is_weekend, hour_key, count(*) as n from trips_enriched where not is_holiday and pickup_zone_id < 264
        group by pickup_zone_id, pickup_zone, is_weekend, hour_key qualify sum(count(*)) over (partition by pickup_zone_id) >= 20000 order by zone_id, is_weekend, hour_key""")
    wide = shape.with_columns(slot=pl.when(pl.col("is_weekend")).then(pl.lit("weekend ")).otherwise(pl.lit("weekday ")) + pl.col("hour_key").cast(pl.String).str.zfill(2)).pivot(on="slot", index=["zone_id", "zone"], values="n", sort_columns=True).fill_null(0).sort("zone_id")
    counts = wide.drop("zone_id", "zone").to_numpy().astype(float)
    shares = counts / counts.sum(1, keepdims=True)
    labels = k_means(shares, 4)
    slots = [c for c in wide.columns if c not in ("zone_id", "zone")]
    zones, rows, lines = study.facts["zones"], [], {}
    for k in range(4):
        member = labels == k
        average = shares[member].mean(0)
        weekday, weekend = average[:24], average[24:]
        info = zones.filter(pl.col("zone_id").is_in(wide["zone_id"].to_numpy()[member].tolist()))
        rows.append({"cluster": k, "zones": int(member.sum()), "peak_weekday_hour": hour_label(int(weekday.argmax())), "weekend_share_percent": 100 * weekend.sum(), "night_share_percent": 100 * (average[[0, 1, 2, 3, 4]].sum() + average[24:29].sum()),
                     "morning_share_percent": 100 * weekday[6:10].sum(), "revenue_per_trip": info["revenue"].sum() / info["pickups"].sum(), "pickups": info["pickups"].sum(),
                     "largest_zones": ", ".join(info.sort("pickups", descending=True)["zone"].head(4))})
        lines[k] = 100 * weekday
    table = pl.DataFrame(rows)
    # Names follow from the numbers, so they cannot drift from the clusters.
    night, morning = table.sort("night_share_percent")["cluster"][-1], table.filter(pl.col("cluster") != table.sort("night_share_percent")["cluster"][-1]).sort("morning_share_percent")["cluster"][-1]
    rest = table.filter(~pl.col("cluster").is_in([night, morning])).sort("peak_weekday_hour")["cluster"].to_list()
    names = {night: "Night-time", morning: "Morning start", rest[0]: "Afternoon", rest[1]: "Evening"}
    if table.filter(pl.col("cluster") == rest[0])["peak_weekday_hour"][0] == table.filter(pl.col("cluster") == rest[1])["peak_weekday_hour"][0]:
        order = table.filter(pl.col("cluster").is_in(rest)).sort("weekend_share_percent")["cluster"].to_list()
        names |= {order[0]: "Weekday evening", order[1]: "All-week evening"}
    table = table.with_columns(type=pl.col("cluster").replace_strict(names)).select("type", pl.exclude("type", "cluster")).sort("pickups", descending=True)
    figure, ax = plt.subplots(figsize=(9, 3.4))
    for color, (k, line) in zip([BLUE, ORANGE, "#00b894", "#6a4ce2"], sorted(lines.items(), key=lambda i: names[i[0]])):
        ax.plot(range(24), line, lw=2, color=color, label=names[k])
    ax.set(title="Weekday pickup pattern of each zone type", xlabel="Hour of pickup", ylabel="% of the zone's pickups", xticks=range(0, 24, 3), ylim=(0, 1.18 * max(v.max() for v in lines.values())))
    ax.legend(ncol=4, fontsize=8)
    n = table.filter(pl.col("type") == "Night-time").row(0, named=True)
    am = table.filter(pl.col("type") == "Morning start").row(0, named=True)
    study.facts |= {"zone_types": table}
    return Analysis("Zone types", "Do zones fall into groups with their own daily rhythm?",
                    f"K-means (four groups) on when each zone's pickups happen, for the {len(labels)} zones with at least 20,000 pickups. Volume is ignored; only the shape counts. Names are taken from each group's figures.",
                    [f"{n['zones']} zones are night-time zones, with {n['night_share_percent']:.0f}% of pickups between midnight and 5 am: {n['largest_zones']}.", f"{am['zones']} zones start their day early, with {am['morning_share_percent']:.0f}% of pickups on weekday mornings: {am['largest_zones']}."],
                    "Zone types make better rostering units than boroughs, because Manhattan contains all of them.", "Four groups is a choice for readability; the borders between groups are gradual.",
                    tables=[("Zone types", table)], charts=[save_chart(study.cfg, figure, "adv_zone_types", "Weekday hourly pattern for each zone type")])


def routes(study: Study) -> list[Analysis]:
    study.con.execute("""create or replace temp table routes as select pickup_zone_id, dropoff_zone_id, any_value(pickup_zone) as pickup_zone, any_value(dropoff_zone) as dropoff_zone,
        any_value(pickup_borough) as pickup_borough, any_value(dropoff_borough) as dropoff_borough, count(*) as trips, sum(net_revenue)::double as revenue, avg(net_revenue) as revenue_per_trip, avg(valid_fare) as avg_fare,
        avg(valid_distance) as avg_distance_mi, avg(valid_duration) as avg_duration_min, sum(valid_fare) filter (valid_distance is not null)::double / nullif(sum(valid_distance) filter (valid_fare is not null), 0)::double as fare_per_mile,
        sum(valid_fare) filter (valid_duration is not null)::double / nullif(sum(valid_duration) filter (valid_fare is not null), 0)::double as fare_per_minute,
        60 * sum(valid_distance) filter (valid_duration is not null)::double / nullif(sum(valid_duration) filter (valid_distance is not null), 0)::double as speed_mph,
        count(*) filter (is_weekend) as weekend_trips, count(*) filter (not is_weekend and hour_key between 7 and 9) as morning_peak_trips, count(*) filter (not is_weekend and hour_key between 16 and 19) as evening_peak_trips,
        count(*) filter (weather_category in ('Rainy', 'Heavy rain')) as rain_trips
        from trips_enriched where pickup_zone_id < 264 and dropoff_zone_id < 264 group by 1, 2""")
    table = study.q("select * from routes order by trips desc, pickup_zone_id, dropoff_zone_id")
    study.exports["route_analysis"] = table.drop("pickup_zone_id", "dropoff_zone_id")
    solid = table.filter(pl.col("trips") >= MIN_ROUTE_TRIPS).with_columns(route=pl.col("pickup_zone") + " → " + pl.col("dropoff_zone"))
    columns = ["route", "trips", "revenue", "revenue_per_trip", "avg_fare", "avg_distance_mi", "avg_duration_min", "fare_per_mile", "fare_per_minute", "speed_mph"]
    def top(by, n=10, descending=True):
        return solid.sort(by, descending=descending).select(columns).head(n)
    def leaders(column):
        return solid.sort(column, descending=True).select("route", pl.col(column).alias("trips")).head(10)
    popular, rich = top("trips"), top("revenue")
    times = pl.concat([leaders(c).with_row_index("rank", 1).with_columns(period=pl.lit(n)) for c, n in [("morning_peak_trips", "Weekday 7-10"), ("evening_peak_trips", "Weekday 16-20"), ("weekend_trips", "Weekend")]]).pivot(on="period", index="rank", values="route")
    morning, evening, weekend = (set(leaders(c)["route"]) for c in ("morning_peak_trips", "evening_peak_trips", "weekend_trips"))
    ranks = {c: solid.select(pl.corr("trips", c, method="spearman")).item() for c in ("rain_trips",)}
    airport = solid.filter(pl.col("route").str.contains("JFK Airport|LaGuardia Airport"))
    counted = table["trips"].sum()
    trip_share, revenue_share = airport["trips"].sum() / counted, airport["revenue"].sum() / table["revenue"].sum()
    opposite = study.q("""select a.pickup_zone || ' → ' || a.dropoff_zone as busier_direction, a.trips, b.trips as trips_other_way, a.trips * 1.0 / b.trips as ratio from routes a join routes b on a.pickup_zone_id = b.dropoff_zone_id and a.dropoff_zone_id = b.pickup_zone_id
        where a.trips >= 5000 and b.trips >= 500 and a.trips > b.trips order by ratio desc limit 10""")
    pays = solid.filter((pl.col("revenue_per_trip") > solid["revenue_per_trip"].quantile(0.9)) & (pl.col("trips") < 2000)).sort("revenue", descending=True)
    study.facts |= {"routes": solid, "route_count": table.height, "airport_route_trips": trip_share, "airport_route_revenue": revenue_share, "top10_route_trips": popular["trips"].sum() / counted, "top10_route_revenue": rich["revenue"].sum() / table["revenue"].sum()}
    figure, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
    bars(axes[0], popular["route"], popular["trips"] / 1000, "Ten busiest routes (thousand trips)", "{:.1f}")
    bars(axes[1], rich["route"], rich["revenue"] / 1e6, "Ten routes with most revenue ($M)", "{:.2f}", ORANGE)
    for ax in axes:
        ax.tick_params(axis="y", labelsize=8)
    overlap = len(set(popular["route"]) & set(rich["route"]))
    volume = Analysis("Routes: volume against revenue", "Are the busiest routes also the most valuable?",
                      f"Pairs of pickup and drop-off zones. {table.height:,} routes were used; averages are ranked for the {solid.height:,} with at least {MIN_ROUTE_TRIPS} trips.",
                      [f"The busiest route is {popular['route'][0]} ({popular['trips'][0]:,} trips, ${popular['revenue_per_trip'][0]:.2f} each). The most valuable is {rich['route'][0]} (${rich['revenue'][0] / 1e6:.2f}M).",
                       f"{overlap} of the ten busiest routes are among the ten most valuable. The top ten by revenue bring in {study.facts['top10_route_revenue']:.1%} of revenue.",
                       f"Routes to or from JFK and LaGuardia make up {trip_share:.0%} of trips and {revenue_share:.0%} of revenue.",
                       f"{pays.height} routes with under 2,000 trips are in the top tenth for revenue per trip."],
                      "Popular routes are short hops on the Upper East Side; money comes from airport runs.", "Routes with an unknown zone or outside the city are left out of this section, not of the totals.",
                      tables=[("Busiest routes", popular), ("Most revenue", rich), ("Low volume, high revenue per trip", pays.select(columns).head(10)), ("Highest average fare", top("avg_fare")), ("Longest duration", top("avg_duration_min")), ("Highest average distance", top("avg_distance_mi")),
                              ("Highest fare per mile", top("fare_per_mile")), ("Fastest", top("speed_mph")), ("Slowest", top("speed_mph", descending=False))],
                      charts=[save_chart(study.cfg, figure, "adv_routes", "Ten busiest routes and ten routes with most revenue")])
    slow = top("speed_mph", descending=False)
    when = Analysis("Routes: time, direction and weather", "Do popular routes change with the time of day, the weekend or rain?",
                    "The ten busiest routes in each period, routes that run mostly one way, and the rank correlation between rain-hour and overall popularity.",
                    [f"Morning and evening peaks share {len(morning & evening)} of their ten busiest routes; weekday evenings and weekends share {len(evening & weekend)}.",
                     f"The most one-sided busy route is {opposite['busier_direction'][0]}: {opposite['ratio'][0]:.1f} trips for each one the other way.",
                     f"Route popularity in rain follows overall popularity closely (Spearman {ranks['rain_trips']:.2f}): rain does not redraw the map.",
                     f"The slowest busy route is {slow['route'][0]}, at {slow['speed_mph'][0]:.1f} mph."],
                    "Route rosters should differ by time of day, but need no separate wet-weather version.", tables=[("Ten busiest routes by period", times), ("Most one-sided routes", opposite)])
    return [volume, when]


def analyse(study: Study) -> list[Analysis]:
    return [boroughs(study), *zones(study), zone_types(study), *routes(study)]
