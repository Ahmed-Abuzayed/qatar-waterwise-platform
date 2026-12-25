# Architecture

Qatar WaterWise is one Python package, `waterwise`, with two front ends: a Streamlit dashboard and a FastAPI service. Both use the same
service object, so they always show the same numbers.

- [Overview](#overview)
- [Packages](#packages)
- [What happens when](#what-happens-when)
- [Database](#database)
- [Design decisions](#design-decisions)
- [Security and privacy](#security-and-privacy)
- [Connecting real data](#connecting-real-data)

## Overview

```mermaid
flowchart TB
    subgraph prepare["Preparation, about a minute"]
        GEN["Simulator<br/>one year, hourly"] --> CHECK["Data check"]
        CHECK --> DB[("SQLite database")]
        CHECK --> TRAIN["Learn normal use<br/>Find anomalies<br/>Train forecasts"]
        TRAIN --> MODELS[("Saved models")]
    end
    subgraph analyze["Analysis on request"]
        SERVICE["WaterWise service"]
        SERVICE --> FORECAST["Forecasts"]
        SERVICE --> ALERTS["Alerts with reasons"]
        SERVICE --> PLAN["Optimization and<br/>game theory"]
        PLAN --> ACTIONS["Recommendations"]
        ALERTS --> ACTIONS
    end
    DB --> SERVICE
    MODELS --> SERVICE
    CSV["Uploaded CSV file"] --> CHECK2["Same data check"] --> APP
    SERVICE --> APP["Streamlit dashboard"]
    SERVICE --> API["FastAPI service"]
    TRUTH["Hidden truth of<br/>the simulator"] --> EVAL["Evaluation"]
    SERVICE --> EVAL
    EVAL --> REPORT["Report, charts and<br/>README numbers"]
```

The hidden truth of the simulator has only one arrow, and it goes to the evaluation. No forecast, alert or recommendation can see it.

## Packages

| Package | Task |
|---|---|
| `waterwise.config` | Paths, settings from environment variables, prices |
| `waterwise.data` | The fictional district, calendar, simulator, data check, CSV files |
| `waterwise.database` | Tables, sessions, loading, queries |
| `waterwise.explainability` | Demand model, water use by purpose, reasons for changes |
| `waterwise.forecasting` | Features, models, backtest, intervals |
| `waterwise.anomaly_detection` | Rules, statistics, Isolation Forest, leak probability, alerts with explanations |
| `waterwise.optimization` | Scheduling problem, solver, scenarios, irrigation need, recommendations |
| `waterwise.game_theory` | Current schedule and four ways to run the district, sharing rules, stability, regret |
| `waterwise.reinforcement_learning` | Simulated environment, policies, experiment |
| `waterwise.evaluation` | All studies, charts, report |
| `waterwise.pipeline` | Creates the database and trains the models |
| `waterwise.service` | One object with all analyses for the dashboard, the API and the scripts |
| `waterwise.api` | FastAPI routes, schemas and examples. See the [API guide](api.md) |

`app/` contains the dashboard: one file per page in `app/views` and shared charts and components in `app/ui`. It contains no analysis code of
its own.

## What happens when

| Step | When | Work | Time* |
|---|---|---|---:|
| `generate_demo_data.py` | once | Simulate 87,600 readings | 2 s |
| `initialize_database.py` | once | Check the data, fill the database, look for anomalies in one year, train the forecasts, plan the next day | 45-60 s |
| Dashboard or API start | each start | Load database and saved models | seconds |
| Change a scenario | on request | Solve the scheduling problem, the game with 128 groups and the risk test | about 1 s |
| `run_evaluation.py` | when wanted | Simulate held-out years and run all studies | 4-5 min |

*On the 4-core machine used for development.

`models.joblib` carries the ID of the database it was trained on. If the two do not match, or if the file comes from another library version,
the service trains the models again.

## Database

```mermaid
erDiagram
    buildings ||--o{ zones : has
    zones ||--|| meters : "measured by"
    zones ||--o{ irrigation_schedules : follows
    meters ||--o{ water_readings : records
    buildings ||--o{ occupancy_readings : has
    meters ||--o{ anomalies : shows
    anomalies ||--o{ inspections : "checked by"
    anomalies |o--o{ conservation_recommendations : "leads to"
    meters |o--o{ simulated_events : affects
    optimization_runs ||--|{ game_theory_results : compares
    optimization_runs ||--|{ building_utilities : contains
    optimization_runs ||--|{ savings_allocations : contains
```

`weather_readings`, `forecasts`, `evaluation_runs` and `dataset_info` have no foreign key. All 18 tables and example queries are in the
[data dictionary](data_dictionary.md#database).

## Design decisions

| Decision | Reason |
|---|---|
| Hourly data for one year | Contains summer, winter, Ramadan and school holidays |
| One meter per zone, no sub-meters | Typical for buildings. The split by purpose has to be an honest estimate that can be checked against the simulator |
| One demand model for detection, explanations and scenarios | One explanation for the whole product. Its terms are physical and easy to read |
| Forecasts from features that are at least as old as the horizon | Prevents data leakage by design. A test checks it |
| Weekly refits and causal detection | The alerts on past data are the ones an operator would have seen at that time |
| Thresholds chosen on development seeds, scores from other seeds | The published scores are not tuned to the test data |
| Several detection methods | Rules raise few false alerts, and statistical charts find more of the slowly growing leaks. The [evaluation](evaluation_report.md#is-the-combination-worth-it) also shows that the Isolation Forest adds little |
| Quadratic network cost with fixed shares | Gives a weighted potential game with exactly one Nash equilibrium, which can be computed and verified |
| The operator takes part in the sharing | It pays for overload, so it gains from coordination too |
| Own solver in NumPy, compared with SciPy in the tests | Solves many similar problems at once, which 128 groups and hundreds of scenarios need |
| Tabular Q-learning | Small enough to inspect. It is compared with simple rules and with an optimizer on the same simulated days |
| SQLite | No server and no password. SQLAlchemy keeps the way to another database open |
| Read-only API | A prototype should not change data or control equipment |

## Security and privacy

- The project needs no API key and no account. After the installation it works without an internet connection, except for the layout of the API page
  `/docs`.
- The dashboard and the API have **no login**. With the documented commands, both only answer on your own computer, also in Docker. Do not put the app
  on a public server without adding authentication.
- Neither part can control equipment. There is no connection to valves, pumps or controllers.
- Uploaded files stay in the memory of the running app. They are not stored in the database.
- Occupancy data can be personal data in small buildings. The project only uses the number of people per building and hour.
- `models.joblib` uses the pickle format, which can run code when it is loaded. Only use files that you created yourself.
- The container runs without root rights and can write only to `data` and `evaluation`.

## Connecting real data

The project contains no connection to a real building. These are the places to change:

1. **Buildings and meters:** `src/waterwise/data/district.py` lists buildings, zones, meters, schedules and capacities.
2. **Readings:** bring them into the format of the [data dictionary](data_dictionary.md#meter-readings) and pass them to
   `waterwise.data.validate_readings`. The API endpoint `POST /detect-anomalies` accepts own readings directly.
3. **Prices and costs:** `src/waterwise/config.py` for prices, `district.py` for flexible tasks.
4. **Database:** set `WATERWISE_DATABASE_URL`. Only SQLite has been tested, and two example queries use SQLite functions.
5. **Schedule of retraining:** the prototype trains once. A real system would load new readings every hour and refit every week.

Before any real use, read the [limitations](methodology_limitations.md#before-real-use).
