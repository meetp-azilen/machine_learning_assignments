"""Where people travel."""
import json

import duckdb
import plotly.graph_objects as go
import polars as pl

from src.eda.common import BLUE, ORANGE, Analysis, bars, plt, save_chart
from src.utils.config import Config
from src.utils.db import query


def boroughs(cfg: Config, con: duckdb.DuckDBPyConnection) -> Analysis:
    table = query(con, """with d as (select dropoff_borough as borough, count(*) as dropoffs from trips_enriched group by 1),
        p as (select pickup_borough as borough, count(*) as pickups, avg(valid_fare) as avg_fare, avg(valid_duration) as avg_duration_min,
              avg(valid_distance) as avg_distance_mi, sum(net_revenue) as revenue from trips_enriched group by 1)
        select borough, pickups, dropoffs, 100.0 * pickups / sum(pickups) over () as percent_of_pickups, avg_fare,
               avg_duration_min, avg_distance_mi, revenue, 100.0 * revenue / sum(revenue) over () as percent_of_revenue
        from p full join d using (borough) order by pickups desc nulls last""")
    weekend = query(con, """select pickup_borough as borough,
        count(*) filter (not is_weekend) / (select count(*) from dim_date where not is_weekend) as weekday_trips_per_day,
        count(*) filter (is_weekend) / (select count(*) from dim_date where is_weekend) as weekend_trips_per_day
        from trips_enriched group by 1 order by 2 desc""").with_columns(
        weekend_change_percent=100 * (pl.col("weekend_trips_per_day") / pl.col("weekday_trips_per_day") - 1))
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    names = table["borough"]
    y = range(len(names))
    axes[0].barh([i - 0.2 for i in y], table["pickups"], height=0.36, color=BLUE, label="Pickups")
    axes[0].barh([i + 0.2 for i in y], table["dropoffs"], height=0.36, color=ORANGE, label="Drop-offs")
    axes[0].set(title="Pickups and drop-offs (log scale)", xscale="log", yticks=list(y), yticklabels=names)
    axes[0].invert_yaxis()
    axes[0].grid(axis="y", visible=False)
    axes[0].legend(loc="lower right")
    bars(axes[1], names, table["revenue"] / 1e6, "Revenue by pickup borough ($M)", "{:,.1f}")
    by = {r["borough"]: r for r in table.iter_rows(named=True)}
    manhattan, queens, brooklyn = by["Manhattan"], by["Queens"], by["Brooklyn"]
    weekend_by = {r["borough"]: r["weekend_change_percent"] for r in weekend.iter_rows(named=True)}
    return Analysis(
        "Boroughs", "Which boroughs drive demand and revenue?",
        "Trips by pickup and drop-off borough, with averages and revenue by pickup borough. Weekends are compared per day.",
        [f"Manhattan has {manhattan['percent_of_pickups']:.1f}% of pickups and {manhattan['percent_of_revenue']:.1f}% of revenue.",
         f"Queens has {queens['percent_of_pickups']:.1f}% of pickups but {queens['percent_of_revenue']:.1f}% of revenue: its average fare is "
         f"${queens['avg_fare']:.2f} against ${manhattan['avg_fare']:.2f} in Manhattan, over {queens['avg_distance_mi']:.1f} miles against {manhattan['avg_distance_mi']:.1f}.",
         f"Brooklyn receives {brooklyn['dropoffs'] / brooklyn['pickups']:.1f} drop-offs for every pickup.",
         f"At weekends, daily pickups change by {weekend_by['Manhattan']:+.0f}% in Manhattan, {weekend_by['Queens']:+.0f}% in Queens and {weekend_by['Brooklyn']:+.0f}% in Brooklyn."],
        "Yellow taxis are a Manhattan and airport business. Most taxis that arrive in Brooklyn do not pick up there, "
        "which suggests empty return journeys.",
        "Yellow taxis are not a measure of all travel: green taxis and app-based services cover the outer boroughs. "
        "Boroughs with few pickups (Staten Island, EWR) have unstable averages.",
        headline=f"Manhattan has {manhattan['percent_of_pickups']:.0f}% of pickups; Queens has {queens['percent_of_pickups']:.0f}% of pickups but {queens['percent_of_revenue']:.0f}% of revenue.",
        tables=[("By borough", table), ("Trips per day by pickup borough, weekday against weekend", weekend)],
        charts=[save_chart(cfg, figure, "boroughs", "Pickups, drop-offs and revenue by borough")])


def zone_map(cfg: Config, con: duckdb.DuckDBPyConnection) -> str:
    """Interactive map using the official NYC zone boundaries. The report supplies plotly.js."""
    # Four decimals is about 10 metres, and cuts the size of the report by several megabytes.
    shapes = json.loads(cfg.bronze_shapes.read_text(), parse_float=lambda number: round(float(number), 4))
    zones = query(con, """select zone_id, zone_name, borough, count(trip_key) as pickups from dim_zone
        left join fact_trips on pickup_zone_id = zone_id where zone_id < 264 group by all order by zone_id""")
    logs = zones.select(pl.max_horizontal("pickups", 1).log10())["pickups"].to_list()
    figure = go.Figure(go.Choropleth(
        geojson=shapes, featureidkey="properties.locationid", locations=[str(z) for z in zones["zone_id"]], z=logs,
        customdata=zones.select("zone_name", "borough", "pickups").rows(), marker_line_width=0.4, marker_line_color="white",
        colorscale=[[0, "#efefef"], [0.3, "#cce3fd"], [0.65, "#338ced"], [1, "#0e3d7e"]],
        colorbar={"title": "Pickups", "tickvals": [0, 2, 4, 5], "ticktext": ["0-1", "100", "10K", "100K"]},
        hovertemplate="%{customdata[0]}, %{customdata[1]}<br>%{customdata[2]:,} pickups<extra></extra>"))
    figure.update_geos(fitbounds="locations", visible=False)
    figure.update_layout(title="Pickups by taxi zone (log colour scale)", height=560, margin={"l": 0, "r": 0, "t": 48, "b": 0})
    return figure.to_html(full_html=False, include_plotlyjs=False, div_id="zone-map")


def zones_and_routes(cfg: Config, con: duckdb.DuckDBPyConnection) -> Analysis:
    def top(side):
        return query(con, f"""select {side}_zone as zone, {side}_borough as borough, count(*) as trips,
            100.0 * count(*) / (select count(*) from fact_trips) as percent_of_trips
            from trips_enriched group by all order by trips desc limit 10""")
    pickups, dropoffs = top("pickup"), top("dropoff")
    routes = query(con, """select pickup_zone, dropoff_zone, count(*) as trips, avg(valid_fare) as avg_fare,
        avg(valid_duration) as avg_duration_min, sum(net_revenue) as revenue from trips_enriched
        where pickup_zone_id < 264 and dropoff_zone_id < 264 group by pickup_zone_id, dropoff_zone_id, pickup_zone, dropoff_zone order by trips desc limit 10""")
    flows = query(con, """select pickup_borough, dropoff_borough, count(*) as trips, 100.0 * count(*) / (select count(*) from fact_trips)
        as percent_of_trips from trips_enriched group by all order by trips desc limit 10""")
    concentration = query(con, """with z as (select pickup_zone_id, count(*) as n from fact_trips group by 1)
        select sum(n) filter (r <= 10) * 1.0 / sum(n) as top10, count(*) filter (running < 0.8 * total) + 1 as zones_for_80
        from (select n, row_number() over (order by n desc) as r, sum(n) over (order by n desc rows unbounded preceding) as running,
              sum(n) over () as total from z)""").row(0, named=True)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    bars(axes[0], pickups["zone"], pickups["trips"] / 1000, "Top 10 pickup zones (thousand trips)")
    bars(axes[1], dropoffs["zone"], dropoffs["trips"] / 1000, "Top 10 drop-off zones (thousand trips)", color=ORANGE)
    charts = [save_chart(cfg, figure, "top_zones", "Top 10 pickup and drop-off zones")]
    figure, ax = plt.subplots(figsize=(9, 4))
    bars(ax, [f"{p} → {d}" for p, d in routes.select("pickup_zone", "dropoff_zone").rows()], routes["trips"] / 1000, "Ten most common routes (thousand trips)", "{:,.1f}")
    charts.append(save_chart(cfg, figure, "top_routes", "Ten most common routes"))
    return Analysis(
        "Zones and routes", "Which zones and routes are busiest?",
        "Trips counted by pickup zone, drop-off zone, and pairs of zones. Boundaries on the map are the official NYC Open Data taxi zones.",
        [f"{pickups['zone'][0]} is the busiest pickup zone ({pickups['trips'][0]:,} trips, {pickups['percent_of_trips'][0]:.1f}%); "
         f"{dropoffs['zone'][0]} is the busiest for drop-offs ({dropoffs['trips'][0]:,}).",
         f"The ten busiest pickup zones hold {concentration['top10']:.0%} of trips, and {concentration['zones_for_80']} zones hold 80%.",
         f"The most common route is {routes['pickup_zone'][0]} to {routes['dropoff_zone'][0]} ({routes['trips'][0]:,} trips, {routes['avg_duration_min'][0]:.1f} minutes on average).",
         f"{flows['pickup_borough'][0]} to {flows['dropoff_borough'][0]} accounts for {flows['percent_of_trips'][0]:.1f}% of all trips."],
        "Demand is concentrated enough that positioning taxis in a few dozen zones covers most of it. The most common routes "
        "are short trips, which bring in little revenue each.",
        "Zones 264 (unknown) and 265 (outside the city) have no boundary and are left off the map and the route list.",
        tables=[("Top 10 pickup zones", pickups), ("Top 10 drop-off zones", dropoffs), ("Top 10 routes", routes), ("Top 10 borough pairs", flows)],
        charts=charts, embeds=[zone_map(cfg, con)])


def analyse(cfg: Config, con: duckdb.DuckDBPyConnection) -> list[Analysis]:
    return [boroughs(cfg, con), zones_and_routes(cfg, con)]
