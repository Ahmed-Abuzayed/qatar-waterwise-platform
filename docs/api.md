# API guide

The API gives other programs access to the readings, forecasts, alerts and simulations of the dashboard. Start it with:

```bash
uvicorn src.waterwise.api.main:app --reload
```

http://localhost:8000/docs then shows an interactive version of this page: open an endpoint, press "Try it out" and "Execute". That page needs an
internet connection for its layout, the API does not.

The API only reads data and runs simulations. It has no login, so keep it on your own computer.

- [Rules](#rules)
- [Errors](#errors)
- [Requests and answers](#requests-and-answers)
  - Status and data: [health](#get-health), [buildings](#get-buildings), [meters](#get-meters), [readings](#get-readings)
  - Analysis: [forecast](#post-forecast), [detect-anomalies](#post-detect-anomalies), [recommendations](#post-recommendations)
  - Simulation: [optimize-district](#post-optimize-district), [game-theory/analyze](#post-game-theoryanalyze)
  - Evaluation: [evaluate](#post-evaluate)

## Rules

- **Times** are local time in Doha, without a time zone. A time with a zone, such as `2026-05-01T00:00:00Z`, is converted.
- **Units** are at the end of a name: `_l` liters, `_lph` liters per hour, `_m3` cubic meters, `_m3h` cubic meters per hour, `_kwh` kilowatt hours,
  `_qar` Qatari riyals, `_pct` percent, `_h` hours.
- **Missing values** are `null`.
- **Estimates** have at most six significant digits.
- **Pages:** `/readings` returns at most 10,000 readings. Use `offset` for the next ones.
- **Unknown fields** in a request are rejected, so that a typing error does not stay unnoticed.
- **Your own readings:** `/detect-anomalies` accepts them in the field `readings`. It needs at least 14 days of hourly values and stores nothing.

## Errors

| Status | Meaning |
|---|---|
| 400 | The request is complete, but it cannot be calculated. Example: the start is after the end |
| 404 | The building or the meter does not exist |
| 422 | A field is missing, unknown, of the wrong type or outside the allowed range |
| 500 | Unexpected error. Only the log of the server has the details |
| 503 | The database was not created yet |

Except for 422, which has the standard format of FastAPI, every error looks like this:

```json
{"error": {"code": "not_found", "message": "Unknown building 'NOPE'. See GET /buildings."}}
```

## Requests and answers

These are real answers for the default data. Everything in them is simulated, and the last digit can differ on another computer. After a change of
the API, `python scripts/update_api_docs.py` writes this section again.

<!-- examples:start -->
### GET /health

Report whether the service can answer requests.

**Example:** State of the service

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "version": "1.0.0",
  "dataset": "Doha Mixed-Use District (synthetic)",
  "first_reading": "2025-10-01T00:00:00",
  "last_reading": "2026-09-30T23:00:00",
  "notice": "Synthetic demonstration data. No real building, meter, tariff or utility record is used."
}
```

### GET /buildings

List all buildings of the simulated district.

**Example:** All buildings

```bash
curl http://localhost:8000/buildings
```

```json
[
  {
    "building_id": "HTL-01",
    "name": "District Hotel",
    "building_type": "hotel",
    "floor_area_m2": 24000.0,
    "design_population": 520,
    "description": "280-room hotel with restaurants, laundry and a pool deck.",
    "zones": 2,
    "is_synthetic": true
  }
]
```

Shortened lists: `answer` (1 of 6).

### GET /meters

List all meters, optionally of one building.

**Example:** Meters of the hotel

```bash
curl 'http://localhost:8000/meters?building_id=HTL-01'
```

```json
[
  {
    "meter_id": "MTR-HTL-GR",
    "zone_id": "HTL-GR",
    "zone_name": "Guest rooms",
    "zone_kind": "indoor",
    "building_id": "HTL-01",
    "building_name": "District Hotel",
    "building_type": "hotel",
    "resolution_l": 10.0,
    "max_flow_lph": 30000.0
  },
  {
    "meter_id": "MTR-HTL-PD",
    "zone_id": "HTL-PD",
    "zone_name": "Podium (kitchens, laundry, public areas)",
    "zone_kind": "indoor",
    "building_id": "HTL-01",
    "building_name": "District Hotel",
    "building_type": "hotel",
    "resolution_l": 10.0,
    "max_flow_lph": 25000.0
  }
]
```

### GET /readings

Return hourly readings, sorted by meter and time.

**Example:** Two hours of one meter

```bash
curl 'http://localhost:8000/readings?meter_id=MTR-HTL-GR&start=2026-09-30T06:00:00&limit=2'
```

```json
{
  "count": 2,
  "limit": 2,
  "offset": 0,
  "readings": [
    {
      "timestamp": "2026-09-30T06:00:00",
      "building_id": "HTL-01",
      "zone_id": "HTL-GR",
      "meter_id": "MTR-HTL-GR",
      "consumption_l": 10690.0,
      "occupancy": 376.0,
      "temperature_c": 31.3,
      "humidity_pct": 62.0,
      "irrigation_on": 0,
      "cleaning_on": 0,
      "event_flag": 0,
      "meter_status": "ok"
    },
    {
      "timestamp": "2026-09-30T07:00:00",
      "building_id": "HTL-01",
      "zone_id": "HTL-GR",
      "meter_id": "MTR-HTL-GR",
      "consumption_l": 13700.0,
      "occupancy": 363.0,
      "temperature_c": 32.7,
      "humidity_pct": 60.0,
      "irrigation_on": 0,
      "cleaning_on": 0,
      "event_flag": 0,
      "meter_status": "ok"
    }
  ]
}
```

### POST /forecast

Forecast the hours that follow the last reading, with a prediction interval.

**Example:** District, next day

```bash
curl -X POST http://localhost:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{"horizon": "day"}'
```

```json
{
  "horizon": "day",
  "scope": "district",
  "scope_id": null,
  "model": "blend",
  "origin_time": "2026-09-30T23:00:00",
  "interval_level": 0.9,
  "total_predicted_m3": 654.741,
  "points": [
    {"target_time": "2026-10-01T00:00:00", "predicted_l": 9068.42, "lower_l": 8224.03, "upper_l": 10408.4},
    {"target_time": "2026-10-01T01:00:00", "predicted_l": 6703.2, "lower_l": 6071.15, "upper_l": 7706.25},
    {"target_time": "2026-10-01T02:00:00", "predicted_l": 5819.32, "lower_l": 5231.29, "upper_l": 6752.51}
  ]
}
```

Shortened lists: `points` (3 of 24).

Other requests:

- Hotel, next day: `{"horizon": "day", "scope": "building", "scope_id": "HTL-01"}`
- One meter, next week: `{"horizon": "week", "scope": "meter", "scope_id": "MTR-HTL-GR"}`

### POST /detect-anomalies

Return explained alerts for the stored data or for readings in the request.

**Example:** Open alerts of the hotel

```bash
curl -X POST http://localhost:8000/detect-anomalies \
  -H "Content-Type: application/json" \
  -d '{"active_only": true, "building_id": "HTL-01"}'
```

```json
{
  "count": 1,
  "skipped_meters": {},
  "anomalies": [
    {
      "anomaly_id": "ANM-0057",
      "building_id": "HTL-01",
      "zone_id": "HTL-GR",
      "meter_id": "MTR-HTL-GR",
      "classification": "possible_leak",
      "classification_label": "Possible leak",
      "cause": "rising_night_flow",
      "severity": "high",
      "status": "active",
      "start_time": "2026-09-19T01:00:00",
      "detected_at": "2026-09-23T03:00:00",
      "end_time": "2026-10-01T00:00:00",
      "duration_h": 287.0,
      "abnormal_l_per_day": 10265.2,
      "leak_probability": 0.993152,
      "confidence": "high",
      "methods": ["residual_spike", "continuous_night_flow", "cusum_drift"],
      "title": "Possible leak: night flow is rising in Guest rooms",
      "explanation": "Night flow rose slowly to about 1,840 liters per hour over 12 nights, while 1,420 is normal for these conditions. Occupancy was at its usual level (308 people, normally 293). Weather and scheduled work do not explain the increase. This pattern is consistent with a possible leak in Guest rooms. Estimated abnormal use: 10,300 liters per day.",
      "evidence": [
        {"observation": "Night flow", "value": "1,844 L/h", "normal": "1,416 L/h"},
        {"observation": "Nights affected", "value": "12", "normal": "0"},
        {"observation": "People present", "value": "308", "normal": "293"}
      ],
      "recommended_action": "Inspect toilets, risers and plant connections in Guest rooms between 01:00 and 05:00, when normal flow is lowest. Close the zone valve briefly: if the meter keeps counting, the leak is between meter and valve."
    }
  ]
}
```

Shortened lists: `evidence` (3 of 5).

Other requests:

- All open alerts: `{"active_only": true}`
- All possible leaks of the year: `{"classifications": ["possible_leak"]}`

### POST /recommendations

Return ranked conservation actions with savings, costs, reasons and downsides.

**Example:** Most important action

```bash
curl -X POST http://localhost:8000/recommendations \
  -H "Content-Type: application/json" \
  -d '{"limit": 1}'
```

```json
[
  {
    "priority": 1,
    "action": "fix_controller",
    "title": "Correct the irrigation controller of Irrigation Zone 2 (central park)",
    "building_id": "LND-01",
    "zone_id": "IRR-Z2",
    "anomaly_id": "ANM-0060",
    "water_saving_l_per_day": 27570.0,
    "cost_saving_qar_per_day": 181.893,
    "peak_reduction_lph": 0.0,
    "implementation_cost_qar": 200.0,
    "payback_days": 1.09955,
    "disruption": "none",
    "confidence": "high",
    "reason": "Do this first, because it has the highest estimated water loss of all open findings, the assumed cost is low and occupants are not affected. Unscheduled cycles use about 27,600 liters on each day they occur.",
    "downside": "If somebody irrigated on purpose, for example for new plants, the plants may need another plan.",
    "estimate_basis": "Measured flow minus expected flow of the alert. The saving is only real if the finding is right."
  }
]
```

Other requests:

- All actions, with a higher water price: `{"scenario": {"water_price": 9}}`

### POST /optimize-district

Compare the current schedule with the coordinated one for a simulated day.

**Example:** Expected day

```bash
curl -X POST http://localhost:8000/optimize-district \
  -H "Content-Type: application/json" \
  -d '{}'
```

```json
{
  "date": "2026-10-01T00:00:00",
  "before": {
    "regime": "current",
    "label": "Current schedule",
    "water_m3": 596.957,
    "water_saved_pct": 0.0,
    "peak_m3h": 52.2469,
    "peak_reduction_pct": 0.0,
    "peak_hour": 6,
    "hours_over_limit": 2,
    "energy_kwh": 2387.83,
    "energy_cost_qar": 384.694,
    "disruption_qar": 0.0,
    "total_cost_qar": 4432.86,
    "improvement_share": 0.0,
    "limit_kept_share": 0.0,
    "fairness": null
  },
  "after": {
    "regime": "centralized",
    "label": "Centralized optimization",
    "water_m3": 567.012,
    "water_saved_pct": 5.01624,
    "peak_m3h": 27.153,
    "peak_reduction_pct": 48.0294,
    "peak_hour": 0,
    "hours_over_limit": 0,
    "energy_kwh": 2268.05,
    "energy_cost_qar": 326.892,
    "disruption_qar": 228.598,
    "total_cost_qar": 4187.16,
    "improvement_share": 1.0,
    "limit_kept_share": 1.0,
    "fairness": 0.94083
  },
  "target_pct": 5.0,
  "target_reached": true,
  "largest_possible_saving_pct": 7.95663,
  "confidence": "high",
  "load_before_m3h": [8.47499, 6.0528, 5.15527],
  "load_after_m3h": [27.153, 26.9475, 26.8713],
  "schedule": [
    {
      "task_id": "cleaning:HTL-PD",
      "building_id": "HTL-01",
      "task": "Laundry and washdown",
      "current_m3h": [0.0, 0.0, 0.0],
      "proposed_m3h": [0.0, 0.0, 0.0]
    }
  ],
  "findings": ["Today's schedule peaks at 52.2 m3 per hour at 06:00 and is above the shared limit of 45 m3 per hour for 2 hours."],
  "notice": "Simulated result for a fictional district. It supports decisions and does not control any equipment."
}
```

Shortened lists: `load_before_m3h` (3 of 24), `load_after_m3h` (3 of 24), `schedule` (1 of 13), `current_m3h` (3 of 24), `proposed_m3h` (3 of 24), `findings` (1 of 7).

Other requests:

- Hot day with a mall event and a tight limit: `{"scenario": {"temperature_offset_c": 5, "visitors": 1500, "peak_limit_m3h": 36, "conservation_target_pct": 6}}`

### POST /game-theory/analyze

Compare independent, centralized, cooperative and incentive-based behavior.

**Example:** Expected day

```bash
curl -X POST http://localhost:8000/game-theory/analyze \
  -H "Content-Type: application/json" \
  -d '{}'
```

```json
{
  "date": "2026-10-01T00:00:00",
  "price_of_anarchy": 1.01015,
  "cooperative_gain_qar": 42.5156,
  "equilibrium_deviation_bound_qar": 3e-06,
  "superadditive": true,
  "chosen_allocation": "shapley",
  "regimes": [
    {
      "regime": "current",
      "label": "Current schedule",
      "water_m3": 596.957,
      "water_saved_pct": 0.0,
      "peak_m3h": 52.2469,
      "peak_reduction_pct": 0.0,
      "peak_hour": 6,
      "hours_over_limit": 2,
      "energy_kwh": 2387.83,
      "energy_cost_qar": 384.694,
      "disruption_qar": 0.0,
      "total_cost_qar": 4432.86,
      "improvement_share": 0.0,
      "limit_kept_share": 0.0,
      "fairness": null
    }
  ],
  "utilities": [
    {"regime": "current", "player_id": "HTL-01", "player": "District Hotel", "cost_qar": 1277.08, "gain_qar": 0.0},
    {"regime": "current", "player_id": "RES-01", "player": "Residential Tower A", "cost_qar": 680.716, "gain_qar": 0.0},
    {"regime": "current", "player_id": "RES-02", "player": "Residential Tower B", "cost_qar": 493.963, "gain_qar": 0.0}
  ],
  "allocations": [
    {
      "method": "proportional",
      "label": "Proportional to use",
      "stable": false,
      "largest_group_gain_from_leaving_qar": 7.66889,
      "gains_qar": {
        "HTL-01": 12.3706, "RES-01": 6.61972, "RES-02": 4.80371, "SCH-01": 2.20867,
        "MAL-01": 9.3386, "LND-01": 7.17429, "OPERATOR": 0.0
      },
      "transfers_qar": {
        "HTL-01": 9.1558, "RES-01": 4.65892, "RES-02": 3.64217, "SCH-01": 2.05518,
        "MAL-01": 5.21013, "LND-01": 34.4228, "OPERATOR": -59.145
      }
    },
    {
      "method": "nash_bargaining",
      "label": "Nash bargaining",
      "stable": false,
      "largest_group_gain_from_leaving_qar": 4.13322,
      "gains_qar": {
        "HTL-01": 6.07366, "RES-01": 6.07366, "RES-02": 6.07366, "SCH-01": 6.07366,
        "MAL-01": 6.07366, "LND-01": 6.07366, "OPERATOR": 6.07366
      },
      "transfers_qar": {
        "HTL-01": 2.85882, "RES-01": 4.11286, "RES-02": 4.91212, "SCH-01": 5.92016,
        "MAL-01": 1.94519, "LND-01": 33.3222, "OPERATOR": -53.0713
      }
    },
    {
      "method": "shapley",
      "label": "Shapley value",
      "stable": true,
      "largest_group_gain_from_leaving_qar": -1.12338,
      "gains_qar": {
        "HTL-01": 5.03377, "RES-01": 2.74489, "RES-02": 2.05672, "SCH-01": 1.12338,
        "MAL-01": 3.71521, "LND-01": 13.9778, "OPERATOR": 13.8638
      },
      "transfers_qar": {
        "HTL-01": 1.81892, "RES-01": 0.784086, "RES-02": 0.895172, "SCH-01": 0.969879,
        "MAL-01": -0.413262, "LND-01": 41.2264, "OPERATOR": -45.2812
      }
    }
  ],
  "regret": [
    {
      "plan": "Keep the current schedule",
      "regret_qar": {
        "As expected": 245.697, "Hot day (+5 °C)": 273.581, "Mall event (+1,500 visitors)": 332.806, "Quiet day (-20% people)": 185.102
      },
      "worst_regret_qar": 332.806,
      "chosen": false
    }
  ],
  "findings": ["Today's schedule peaks at 52.2 m3 per hour at 06:00 and is above the shared limit of 45 m3 per hour for 2 hours."],
  "notice": "Simulated result for a fictional district. It supports decisions and does not control any equipment."
}
```

Shortened lists: `regimes` (1 of 5), `utilities` (3 of 35), `regret` (1 of 5), `findings` (1 of 7).

Other requests:

- Only the hotel and the irrigated areas: `{"buildings": ["HTL-01", "LND-01"]}`

### POST /evaluate

Compute quality metrics for the loaded dataset.

**Example:** Forecasts only

```bash
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{"components": ["forecasting"]}'
```

```json
{
  "dataset": "Doha Mixed-Use District (synthetic)",
  "metrics": [
    {"component": "forecasting", "subject": "pooled/hour/seasonal_naive", "metric": "mae", "value": 352.503},
    {"component": "forecasting", "subject": "pooled/hour/seasonal_naive", "metric": "rmse", "value": 827.033},
    {"component": "forecasting", "subject": "pooled/hour/seasonal_naive", "metric": "mape", "value": 16.4054}
  ],
  "notice": "Synthetic demonstration data. No real building, meter, tariff or utility record is used."
}
```

Shortened lists: `metrics` (3 of 180).

Other requests:

- All parts: `{}`
<!-- examples:end -->
