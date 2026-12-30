-- Gold star schema. Reads the silver Parquet files through the views silver_trips, silver_weather and
-- silver_zones, which src/modeling/gold_models.py creates. Runs against a new, empty database file.

-- Grain: one TLC taxi zone.
create table dim_zone as
select zone_id, borough, zone_name, service_zone from silver_zones order by zone_id;

-- Grain: one calendar date in New York.
create table dim_date as
select cast(strftime(day, '%Y%m%d') as integer) as date_key, day as full_date, year(day) as year,
       quarter(day) as quarter, month(day) as month, strftime(day, '%B') as month_name, day(day) as day_of_month,
       isodow(day) as day_of_week, strftime(day, '%A') as day_name, weekofyear(day) as iso_week,
       isodow(day) >= 6 as is_weekend, day in (select holiday from holidays) as is_holiday
from (select distinct cast(hour_local as date) as day from silver_weather) order by day;

-- Grain: one hour of the day.
create table dim_hour as
select cast(h as tinyint) as hour_key, lpad(cast(h as varchar), 2, '0') || ':00' as hour_label,
       case when h < 6 then 'Night' when h < 12 then 'Morning' when h < 17 then 'Afternoon'
            when h < 21 then 'Evening' else 'Late evening' end as time_of_day,
       h in (select peak_hour from peak_hours) as is_peak_hour
from range(24) as r(h);

-- Grain: one real hour. Keyed on UTC, so the repeated November hour stays two rows and trips never double.
create table dim_weather as
select strftime(hour_utc at time zone 'UTC', '%Y%m%d%H')::integer as weather_key,
       hour_utc at time zone 'UTC' as hour_utc, hour_local,
       cast(strftime(hour_local, '%Y%m%d') as integer) as date_key, cast(hour(hour_local) as tinyint) as hour_key,
       temperature_c, precipitation_mm, snowfall_cm, weather_category
from silver_weather order by hour_utc;

-- Grain: one payment type in the TLC data dictionary.
create table dim_payment_type as
select * from (values (0, 'Flex Fare'), (1, 'Credit card'), (2, 'Cash'), (3, 'No charge'), (4, 'Dispute'),
                      (5, 'Unknown'), (6, 'Voided trip')) as t(payment_type_id, payment_type);

-- Grain: one completed trip. TLC supplies no trip ID, so trip_key hashes the fields that identify a trip.
create table fact_trips as
select md5(concat_ws('|', vendor_id, pickup_at, dropoff_at, pickup_zone_id, dropoff_zone_id, trip_distance_mi,
                     total_amount)) as trip_key,
       source_month, source_row, vendor_id, pickup_at, dropoff_at,
       cast(strftime(pickup_at, '%Y%m%d') as integer) as date_key,
       cast(hour(pickup_at) as tinyint) as hour_key,
       cast(strftime(pickup_hour_utc at time zone 'UTC', '%Y%m%d%H') as integer) as weather_key,
       pickup_zone_id, dropoff_zone_id, payment_type_id, rate_code_id, store_and_fwd_flag,
       passenger_count, trip_distance_mi, duration_min, avg_speed_mph,
       cast(fare_amount as decimal(10, 2)) as fare_amount, cast(extra as decimal(10, 2)) as extra,
       cast(mta_tax as decimal(10, 2)) as mta_tax, cast(tip_amount as decimal(10, 2)) as tip_amount,
       cast(tolls_amount as decimal(10, 2)) as tolls_amount,
       cast(improvement_surcharge as decimal(10, 2)) as improvement_surcharge,
       cast(congestion_surcharge as decimal(10, 2)) as congestion_surcharge,
       cast(airport_fee as decimal(10, 2)) as airport_fee, cast(total_amount as decimal(10, 2)) as total_amount,
       cast(refund_amount as decimal(10, 2)) as refund_amount, cast(net_revenue as decimal(10, 2)) as net_revenue,
       is_refunded, is_negative_fare, is_zero_fare, is_extreme_fare, is_duration_outlier, is_distance_outlier,
       is_zero_distance, is_missing_passenger_info, is_invalid_passenger_count
from silver_trips;

-- The star, joined for BI. valid_* columns are NULL where a trip must be left out of that average,
-- so avg(valid_fare), avg(valid_duration) and avg(valid_distance) are always safe. They are decimals because
-- parallel sums of floating-point numbers differ in the last digits from run to run.
create view trips_enriched as
select f.*, pz.borough as pickup_borough, pz.zone_name as pickup_zone, dz.borough as dropoff_borough,
       dz.zone_name as dropoff_zone, d.full_date, d.month, d.day_of_week, d.day_name, d.is_weekend, d.is_holiday,
       h.time_of_day, h.is_peak_hour and not d.is_weekend as is_peak, p.payment_type,
       w.hour_local, w.temperature_c, w.precipitation_mm, w.snowfall_cm, w.weather_category,
       case when fare_amount > 0 and not is_refunded then fare_amount end as valid_fare,
       case when not is_duration_outlier then cast(duration_min as decimal(18, 6)) end as valid_duration,
       case when not is_distance_outlier and not is_zero_distance then cast(trip_distance_mi as decimal(18, 6)) end as valid_distance
from fact_trips f
join dim_zone pz on pz.zone_id = f.pickup_zone_id
join dim_zone dz on dz.zone_id = f.dropoff_zone_id
join dim_date d using (date_key)
join dim_hour h using (hour_key)
join dim_weather w using (weather_key)
left join dim_payment_type p using (payment_type_id);

-- Grain: pickup borough x real hour, including hours with no trips. Precipitation and snowfall describe the
-- whole city for that hour: do not add them up across boroughs.
create table agg_hourly_demand as
with trips as (
    select pickup_borough, weather_key, count(*) as trip_count, avg(valid_fare) as avg_fare,
           sum(net_revenue) as total_revenue, avg(valid_distance) as avg_distance_mi,
           avg(valid_duration) as avg_duration_min
    from trips_enriched group by all)
select w.weather_key, w.hour_utc, w.hour_local, w.date_key, w.hour_key, b.borough,
       coalesce(t.trip_count, 0) as trip_count, t.avg_fare, coalesce(t.total_revenue, 0) as total_revenue,
       t.avg_distance_mi, t.avg_duration_min, w.temperature_c as avg_temperature_c,
       w.precipitation_mm as total_precipitation_mm, w.snowfall_cm as total_snowfall_cm, w.weather_category
from dim_weather w cross join (select distinct borough from dim_zone) b
left join trips t on t.weather_key = w.weather_key and t.pickup_borough = b.borough
order by w.hour_utc, b.borough;

-- Grain: as agg_hourly_demand. Every feature uses only earlier hours, so nothing leaks from the hour predicted.
create view forecast_features_hourly as
select a.borough, a.hour_utc, a.hour_local, a.trip_count as target_trip_count, a.hour_key, d.day_of_week,
       d.is_weekend, d.is_holiday, a.avg_temperature_c, a.total_precipitation_mm, a.total_snowfall_cm,
       lag(a.trip_count, 1) over series as trips_lag_1h, lag(a.trip_count, 24) over series as trips_lag_24h,
       lag(a.trip_count, 168) over series as trips_lag_168h,
       case when row_number() over series > 24
            then avg(a.trip_count) over (series rows between 24 preceding and 1 preceding) end as trips_mean_prev_24h,
       case when row_number() over series > 168
            then avg(a.trip_count) over (series rows between 168 preceding and 1 preceding) end as trips_mean_prev_168h
from agg_hourly_demand a join dim_date d using (date_key)
window series as (partition by a.borough order by a.hour_utc);
