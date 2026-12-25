# Data dictionary

> **All data in this project is synthetic.** The district, its buildings, people, meters and problems are invented. The files contain no
> measurement of a real building and no record of a utility or authority in Qatar. Only the average temperature of each month follows
> published climate normals.

- [Where the data comes from](#where-the-data-comes-from)
- [Files](#files)
- [Meter readings](#meter-readings)
- [Hidden truth](#hidden-truth)
- [Buildings, zones and meters](#buildings-zones-and-meters)
- [Schedules and calendar](#schedules-and-calendar)
- [Uploading your own data](#uploading-your-own-data)
- [Database](#database)
- [Example queries](#example-queries)
- [Sources and licensing](#sources-and-licensing)

## Where the data comes from

`python scripts/generate_demo_data.py` simulates one year of hourly readings for ten meters, from 1 October 2025 to 30 September 2026.
The same seed (42) gives the same data every time. The simulator combines occupancy, weather, irrigation, cleaning and cooling with random
variation, and adds 30 problems and events. The formula is in the [mathematical model](mathematical_model.md#1-the-simulated-year).

The simulator knows the true cause of every liter. That is why the project can check how well its methods work. The detection, forecasting and
optimization code never reads this truth. Only the evaluation uses it.

## Files

| File | Rows | Content |
|---|---:|---|
| `data/raw/readings.csv` | 87,600 | What the meters report, with weather, occupancy and schedules |
| `data/raw/ground_truth_components.csv` | 87,600 | True water use per purpose. For evaluation only |
| `data/raw/ground_truth_events.csv` | 30 | True problems and events. For evaluation only |
| `data/raw/simulation.json` | | Start, length and seed of the simulation |
| `data/processed/waterwise.db` | | SQLite database |
| `data/processed/models.joblib` | | Fitted models |
| `data/sample/upload_example.csv` | 1,344 | Example for the upload page: 8 weeks of the hotel guest rooms with a simulated leak |
| `data/sample/upload_minimal.csv` | 1,344 | The smallest valid file: only time and consumption |
| `data/sample/upload_messy.csv` | 501 | A file with typical errors, to show the data check |

Git does not track `data/raw` and `data/processed`. The scripts create both folders again in about a minute.

## Meter readings

One row per meter and hour in `readings.csv`.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `timestamp` | date and time | local time | Start of the hour |
| `building_id` | text | | Building, for example `HTL-01` |
| `building_type` | text | | `hotel`, `residential`, `school`, `mall` or `landscaping` |
| `zone_id` | text | | Metered area, for example `HTL-GR` |
| `meter_id` | text | | `MTR-` followed by the zone |
| `consumption_l` | number | liters per hour | Water use in this hour, rounded to 10 liters. Empty if the reading is missing |
| `occupancy` | number | people | People in the building. Empty for irrigation meters |
| `temperature_c` | number | °C | Air temperature |
| `humidity_pct` | number | % | Relative humidity |
| `irrigation_on` | 0 or 1 | | Irrigation is scheduled in this hour |
| `cleaning_on` | 0 or 1 | | Cleaning or laundry is scheduled in this hour |
| `event_flag` | 0 or 1 | | An event with many visitors was announced |
| `meter_status` | text | | `ok` or `missing`. The data check adds `invalid` for impossible values |
| `simulated_anomaly` | text | | True simulated problem in this hour, or `none`. For evaluation only |

297 readings are missing on purpose (0.34%).

## Hidden truth

**`ground_truth_components.csv`** splits each hour into `indoor`, `restrooms`, `kitchens`, `hotel_rooms`, `irrigation`, `cleaning`, `cooling` and
`unknown`. The sum is `total`. The column `abnormal` is the part of `unknown` that a problem caused. All values are liters per hour before
the meter rounds them.

**`ground_truth_events.csv`** lists every simulated problem and event with place, start, end and size.

| `event_type` | Events | Meaning | `magnitude` |
|---|---:|---|---|
| `gradual_leak` | 7 | Leak that grows over days | extra liters per hour at full size |
| `sudden_pipe_event` | 5 | Sudden pipe leak | extra liters per hour |
| `irrigation_wrong_time` | 4 | Irrigation outside its schedule | extra liters per hour |
| `valve_passing` | 3 | Irrigation valve that does not close | extra liters per hour |
| `sensor_dropout` | 4 | Meter without data | not used |
| `sensor_stuck` | 1 | Meter repeats one value | not used |
| `occupancy_spike` | 6 | Event with many people. Not a problem, but it looks like one | extra people |

Five events are still active at the end of the data, so the dashboard has current alerts to show.

## Buildings, zones and meters

| Building | Name | Floor area | Design population | Zones |
|---|---|---:|---:|---|
| `HTL-01` | District Hotel | 24,000 m² | 520 | `HTL-GR` guest rooms, `HTL-PD` podium |
| `RES-01` | Residential Tower A | 21,000 m² | 380 | `RSA-AP` apartments |
| `RES-02` | Residential Tower B | 14,500 m² | 260 | `RSB-AP` apartments |
| `SCH-01` | District School | 9,500 m² | 900 | `SCH-BL` whole building |
| `MAL-01` | District Mall | 32,000 m² | 1,650 | `MAL-RT` retail and food court, `MAL-CP` cooling plant |
| `LND-01` | Landscape Services | | | `IRR-Z1`, `IRR-Z2`, `IRR-Z3` irrigated areas of 3,500, 8,000 and 5,000 m² |

Each zone has one meter. `src/waterwise/data/district.py` defines everything in this table.

## Schedules and calendar

| Program | Times |
|---|---|
| Irrigation, zone 1 | Winter 06:00 and 17:00 (1 hour each). Spring and autumn 05:00 (2 h) and 18:00 (1 h). Summer 05:00 and 18:00 (2 h each) |
| Irrigation, zone 2 | Winter 06:00 (2 h). Spring and autumn 06:00 (2 h) and 17:00 (1 h). Summer 06:00 (2 h) and 17:00 (3 h) |
| Irrigation, zone 3 | Winter 16:00 (2 h). Spring and autumn 05:00 (1 h) and 16:00 (2 h). Summer 05:00 and 16:00 (2 h each) |
| Hotel housekeeping and laundry | Daily from 10:00 (4 h) and from 08:00 (8 h) |
| Cleaning of the towers | Sunday, Tuesday and Thursday from 08:00 (2 h) |
| Cleaning of the school | School days from 15:00 (2 h) |
| Washdown in the mall | Daily from 06:00 (3 h) |

Winter runs from 16 November to 15 March and summer from 16 May to 30 September.

The weekend is Friday and Saturday. The dates of Ramadan and Eid are approximate, and the school holidays are invented. This is not an official
calendar.

## Uploading your own data

The dashboard page "Upload data" accepts a CSV file of up to 50 MB. **Only two columns are required:** `timestamp` and `consumption_l`
(or `consumption_m3`). Occupancy and temperature make the results better.

| Topic | What is accepted |
|---|---|
| Time step | One hour or finer. Finer values are summed to hours. Coarser data is rejected |
| Length | At least 14 days to look for problems, 28 days for a forecast |
| Dates | ISO 8601 such as `2026-05-31 14:00`, or day first such as `31/05/2026 14:00` |
| Time zones | Times with an offset are converted to `Asia/Qatar`. Other times count as local time |
| Separators | Comma, semicolon, tab or `\|` |
| Encoding | UTF-8 or Windows-1252 |
| Other column names | Common variants such as `date_time`, `liters`, `m3`, `people` or `temp_c` |

The check never changes data silently. It reports every correction:

| Finding | Treatment |
|---|---|
| Unreadable date, or year before 2000 or after 2100 | Row removed |
| Negative value, text instead of a number, or more than the meter can pass | Treated as missing |
| Same meter and hour twice | Identical rows removed. For different values the last one counts |
| Missing hours | Added as empty readings, not estimated |
| Gaps of up to 3 hours in weather or occupancy | Interpolated |

Uploaded data stays in the browser session. The app does not store it in the database or send it anywhere.

## Database

SQLite by default, defined with SQLAlchemy in `src/waterwise/database/models.py`. Row counts are for the demonstration data.

| Table | Rows | Content |
|---|---:|---|
| `buildings` | 6 | Buildings with type, floor area and design population |
| `zones` | 10 | Metered areas |
| `meters` | 10 | Meters with resolution and maximum flow |
| `irrigation_schedules` | 16 | Start hour and duration by zone and season |
| `water_readings` | 87,600 | Hourly readings with status and planned irrigation and cleaning |
| `weather_readings` | 8,760 | Hourly temperature and humidity |
| `occupancy_readings` | 43,800 | People per building and hour, with announced events |
| `simulated_events` | 30 | True problems and events (evaluation only) |
| `anomalies` | 62 | Alerts with class, cause, size, leak probability, evidence and explanation |
| `inspections` | 1 | Results of site visits. The demo contains one simulated inspection |
| `forecasts` | 3,281 | Forecasts with intervals for the district, each building and each meter |
| `conservation_recommendations` | 13 | Ranked actions with savings, costs and reasons |
| `optimization_runs` | 1 | Scenario, main results and schedule of the planned day |
| `game_theory_results` | 5 | Results of the current schedule and of the four ways to run the district |
| `building_utilities` | 35 | Cost and gain of every participant |
| `savings_allocations` | 21 | Shares by the three sharing rules |
| `evaluation_runs` | 0 | Metrics of evaluation runs. `python scripts/run_evaluation.py` adds 230 rows |
| `dataset_info` | 5 | Label, seed, size and status of the dataset |

The tables are linked by foreign keys, which the database enforces. The [architecture](architecture.md#database) shows them in a diagram.

**Classes of alerts** in `anomalies.classification`:

| Value | Shown as | Meaning |
|---|---|---|
| `possible_leak` | Possible leak | The pattern looks like a leak. Not confirmed |
| `confirmed_leak` | Confirmed leak | An inspection found a leak. The software never sets this class by itself |
| `operational_fault` | Operational issue | For example irrigation at the wrong time |
| `sensor_anomaly` | Sensor anomaly | Missing or frozen readings |
| `explainable_usage` | Unusual but explainable | High use that matches more people |

## Example queries

These queries work in any SQLite client on `data/processed/waterwise.db`. The same queries are available in Python in
`waterwise.database.queries`.

**Water per building and day**

```sql
SELECT date(r.timestamp) AS day, b.name, round(sum(r.consumption_l) / 1000.0, 1) AS water_m3
FROM water_readings AS r
JOIN meters AS m ON m.meter_id = r.meter_id
JOIN zones AS z ON z.zone_id = m.zone_id
JOIN buildings AS b ON b.building_id = z.building_id
WHERE r.timestamp >= '2026-09-29' AND r.timestamp < '2026-10-01'
GROUP BY day, b.name
ORDER BY day, water_m3 DESC;
```

**Night flow per meter**, a simple first look for leaks

```sql
SELECT meter_id,
       round(avg(CASE WHEN strftime('%H', timestamp) IN ('02', '03', '04') THEN consumption_l END)) AS night_lph,
       round(avg(consumption_l)) AS mean_lph
FROM water_readings
WHERE timestamp >= '2026-09-24' AND timestamp < '2026-10-01'
GROUP BY meter_id
ORDER BY night_lph DESC;
```

**Share of missing readings**

```sql
SELECT meter_id, round(100.0 * avg(consumption_l IS NULL), 2) AS missing_pct
FROM water_readings
GROUP BY meter_id
ORDER BY missing_pct DESC;
```

**Active alerts by class**

```sql
SELECT classification, count(*) AS alerts, round(sum(abnormal_l_per_day)) AS liters_per_day
FROM anomalies
WHERE status = 'active'
GROUP BY classification
ORDER BY alerts DESC;
```

| classification | alerts | liters_per_day |
|---|---:|---:|
| `possible_leak` | 2 | 18,717 |
| `explainable_usage` | 1 | 0 |
| `operational_fault` | 1 | 27,570 |
| `sensor_anomaly` | 1 | 0 |

## Sources and licensing

The synthetic data and the code are under the [MIT license](../LICENSE). The project contains no third-party dataset.

| Value | Source |
|---|---|
| Mean temperature of each month in Doha | [Climate normals for station 41170](https://www.data.jma.go.jp/gmd/cpd/monitor/nrmlist/NrmMonth.php?stn=41170), listed by the Japan Meteorological Agency |
| Sprinkler losses by day and night | [Playan et al., 2005](https://ideas.repec.org/a/eee/agiwat/v76y2005i3p139-159.html), measured in Spain |
| Crop coefficient of warm-season turf | [Brown et al., 2001](https://doi.org/10.2135/cropsci2001.4141197x), measured in Arizona |
| Evapotranspiration formula | [FAO Irrigation and Drainage Paper 56](https://www.fao.org/4/X0490E/x0490e07.htm) |
| Flow of efficient faucets | [US Department of Energy](https://www.energy.gov/eere/femp/best-management-practice-7-faucets-and-showerheads) |
| Friday and Saturday weekend, National Day on 18 December | General knowledge |
| Prices, comfort costs, occupancy, humidity, water use per person, sizes of leaks | **Assumptions of this project** |

These sources were found with web searches. The pages themselves could not be opened from the development environment, so please check a value
at the source before you rely on it.

The dashboard uses the [Inter](https://github.com/rsms/inter) typeface under the SIL Open Font License 1.1. The license text is in `app/static`.
