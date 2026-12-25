<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/static/logo-dark.svg">
    <img src="app/static/logo-light.svg" alt="Qatar WaterWise" width="320">
  </picture>
</h1>

<p align="center">
  Explainable AI for water demand forecasting, leak detection and cooperative conservation
</p>

> [!IMPORTANT]
> This is a decision-support and simulation prototype. **All data is synthetic.** The district is fictional, prices are assumptions, and nothing
> was measured in a real building. The project is not an official system, has no connection to Kahramaa or any other organization, and does not
> control equipment.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview-dark.png">
  <img src="docs/images/overview-light.png" alt="Overview page with water use, alerts, a site plan and a forecast">
</picture>

Buildings often notice a leak only when the bill arrives. Qatar WaterWise shows how software could help the manager of a building or district earlier:

- **Why did water use go up?** More people, hotter weather, irrigation, a broken sensor or a possible leak?
- **How much water will we need** in the next hour, day and week?
- **What should we do first?** Which action saves the most with the least disruption, and what speaks against it?
- **How can several buildings lower their shared peak** and split the savings fairly?

It runs on your computer without an API key, an account or a real meter.

## Results

<!-- results:start -->
All results come from simulated data (run of 25 December 2026). They say nothing about savings in real
buildings.

| Part | Result | Compared with | Test |
|---|---|---|---|
| Forecast | 5.2% error for the next day, 6.9% for the next week | 7.5% for repeating last week | 31 test weeks, district total |
| Detection | 97% of leaks and irrigation faults found, 85% of the alerts right | 82% and 45% for a simple threshold | 160 simulated problems in 8 held-out years |
| Coordination | 48% lower peak, 5% less water | 35% and 1% if every building optimizes alone | 24 days planned ahead and scored afterwards |
| Learning agent | 247 QAR per day | 199 for simple rules, 247 for rules with the coordinated plan | 400 unseen periods |

Independent decisions cost 1.0% more than the best joint plan on average, so the price of
anarchy is only 1.010. The full [evaluation report](docs/evaluation_report.md) also shows what does not
work well.
<!-- results:end -->

## Quick start

You need Python 3.12 or newer. The setup takes about two minutes.

```bash
git clone https://github.com/Ahmed-Abuzayed/qatar-waterwise-platform.git
cd qatar-waterwise-platform
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/generate_demo_data.py
python scripts/initialize_database.py
```

**Start the dashboard** on http://localhost:8501

```bash
streamlit run app/streamlit_app.py
```

**Start the API** on http://localhost:8000/docs

```bash
uvicorn src.waterwise.api.main:app --reload
```

**Or use Docker.** This starts both and creates the data on the first run:

```bash
docker compose up --build
```

`make` lists shortcuts for all commands. If something does not work, see [Troubleshooting](docs/troubleshooting.md).

## Tour

**Alerts explain themselves.** Each one says what was seen, what would be normal, which methods agree and what to do next. A leak is only called
"confirmed" after an inspection.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/alerts-dark.png">
  <img src="docs/images/alerts-light.png" alt="Alerts page with a list of findings and the evidence for a possible leak">
</picture>

**Cooperation pays off.** The page compares four ways to run the district, from independent decisions to a common plan, and calculates a fair share for
every owner.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cooperation-dark.png">
  <img src="docs/images/cooperation-light.png" alt="Cooperation page with four ways to run the district and the hourly load of each">
</picture>

**What if it gets six degrees hotter?** The simulator changes weather, people, irrigation, leaks and prices. "Optimize District" then plans the day.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/simulator-dark.png">
  <img src="docs/images/simulator-light.png" alt="Simulator page with sliders and the load before and after optimization">
</picture>

<details>
<summary><b>Forecast page</b></summary>
<br>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/forecast-dark.png">
  <img src="docs/images/forecast-light.png" alt="Forecast page with the next 24 hours, the interval and the drivers">
</picture>
</details>

More pages: site map, ranked savings, learning agent, upload of your own data, and methods with test results. The [demo script](docs/demo_script.md) leads
through the app in five minutes.

## How it works

```mermaid
flowchart LR
    DATA["Hourly readings<br/>water, weather, people, schedules"] --> NORMAL["Demand model<br/>What is normal?"]
    NORMAL --> WHY["Explanations<br/>Where does the water go?<br/>Why did use change?"]
    NORMAL --> DETECT["Detection<br/>Rules, statistics, Isolation Forest"]
    DATA --> FORECAST["Forecast<br/>Hour, day, week"]
    NORMAL --> PLAN["Optimization and<br/>game theory"]
    DETECT --> ACT["Ranked actions<br/>with reasons"]
    PLAN --> ACT
```

| Part | Method |
|---|---|
| Normal use | Regression with physical terms for people, heat, irrigation and cleaning. No effect can be negative |
| Forecast | Average of ridge regression and gradient boosting, compared with simple baselines. Conformal intervals |
| Detection | Transparent rules, control charts, CUSUM for slow leaks, Isolation Forest, Bayesian leak probability |
| Coordination | Convex optimization of irrigation, cleaning and tank refills under a shared limit |
| Game theory | Nash equilibrium of a potential game, price of anarchy, Shapley value, stability check, minimax regret, incentives |
| Learning agent | Tabular Q-learning in a simulation, compared with simple rules and with an optimizer |

The [mathematical model](docs/mathematical_model.md) contains all formulas and assumptions. The [architecture](docs/architecture.md) explains the code.

## What kind of number is this?

| Label | Meaning |
|---|---|
| Measured | A meter reading. In this demo, a simulator wrote it |
| Estimated | Derived from readings, such as normal use or liters lost |
| Predicted | A forecast, always with an interval |
| Simulated | Schedules, savings, costs and scenarios. They follow from the model |
| Assumed | Prices, comfort costs, tank sizes |
| Confirmed | A leak found by an inspection. The one in the demo is simulated too |

## Limitations

- **Synthetic data.** The simulator and the detector come from the same author, so the scores are better than they would be on real meters.
- **No official data or tariffs.** Savings in QAR depend on assumed prices.
- **A leak needs an inspection.** The software only sees patterns in water use.
- **Every building is different.** The models need at least two weeks of history for alerts and four weeks for forecasts.
- **Simulated savings are not real savings.** They assume that every owner takes part.
- **No automatic control, on purpose.** A false alarm could damage equipment or cause hygiene problems.

The [full list](docs/methodology_limitations.md) also says what was not tested and what a real project would need.

## API example

```bash
curl -X POST http://localhost:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{"horizon": "day", "scope": "building", "scope_id": "HTL-01"}'
```

The answer, shortened to the first hour:

```json
{
  "horizon": "day",
  "scope": "building",
  "scope_id": "HTL-01",
  "model": "blend",
  "origin_time": "2026-09-30T23:00:00",
  "interval_level": 0.9,
  "total_predicted_m3": 185.908,
  "points": [
    {"target_time": "2026-10-01T00:00:00", "predicted_l": 3669.38, "lower_l": 3127.43, "upper_l": 4336.11}
  ]
}
```

| Endpoint | Purpose |
|---|---|
| `GET /health`, `/buildings`, `/meters`, `/readings` | Status and data |
| `POST /forecast` | Demand of the district, a building or a meter |
| `POST /detect-anomalies` | Alerts of the district, or of readings that you send |
| `POST /recommendations` | Ranked actions |
| `POST /optimize-district` | Coordinated schedule for a scenario |
| `POST /game-theory/analyze` | Equilibrium, sharing rules and regret |
| `POST /evaluate` | Accuracy on the loaded data |

The [API guide](docs/api.md) shows a request and a real answer for every endpoint. The API only reads data and runs simulations. It has no login, so
keep it on your own computer.

## Your own data

The page "Upload data" accepts a CSV file with hourly readings. Only `timestamp` and `consumption_l` are required. The file is checked, every correction is
listed, and nothing is stored. The [data dictionary](docs/data_dictionary.md#uploading-your-own-data) describes the format, and `data/sample` has
examples.

## Project structure

```text
app/                  Streamlit dashboard: one file per page, shared charts and components
src/waterwise/        Python package
  data/                 fictional district, simulator, data check
  database/             tables and queries (SQLAlchemy, SQLite)
  explainability/       demand model, water by purpose, reasons for changes
  forecasting/          features, models, backtest, intervals
  anomaly_detection/    rules, statistics, Isolation Forest, explanations
  optimization/         scheduling, scenarios, recommendations
  game_theory/          equilibrium, fair shares, incentives, regret
  reinforcement_learning/  simulated environment and agent
  evaluation/           studies, charts and report
  api/                  FastAPI service
scripts/              create data, create database, run the evaluation, update the API guide
notebooks/            guided tour through the analysis
tests/                automated tests
evaluation/           published results and charts
docs/                 documentation
data/sample/          example files for the upload
```

## Tests

```bash
python -m pytest
```

The tests check, among other things, that forecasts never use future data, that the solver agrees with SciPy, that no building can improve its equilibrium
schedule and that every page of the dashboard opens without an error. They take a few minutes. The published results can be
[reproduced](docs/reproducibility.md) with one command:

```bash
python scripts/run_evaluation.py
```

## Documentation

| Document | Content |
|---|---|
| [Evaluation report](docs/evaluation_report.md) | All test results, including what does not work well |
| [Walkthrough notebook](notebooks/walkthrough.ipynb) | The analysis in six short steps, with charts |
| [Mathematical model](docs/mathematical_model.md) | Formulas, assumptions, references |
| [Methodology and limitations](docs/methodology_limitations.md) | Exact and heuristic methods, what was not tested |
| [Architecture](docs/architecture.md) | Code structure, database, design decisions, security |
| [Data dictionary](docs/data_dictionary.md) | Files, columns, tables, example queries, sources |
| [API guide](docs/api.md) | Rules, errors, one request and one real answer for every endpoint |
| [Reproducibility](docs/reproducibility.md) | Seeds, versions, running times |
| [Troubleshooting](docs/troubleshooting.md) | Common problems |
| [Demo script](docs/demo_script.md) | Five-minute presentation and likely questions |
| [Portfolio texts](docs/portfolio.md) | LinkedIn post, resume bullets, interview explanation |
| [Build plan](docs/build_plan.md) and [final status](docs/final_status.md) | How the project was built and what is open |

## License

The code and the synthetic data are under the [MIT license](LICENSE). The dashboard uses the [Inter](https://github.com/rsms/inter) typeface under the
[SIL Open Font License](app/static/inter-LICENSE.txt). The [data dictionary](docs/data_dictionary.md#sources-and-licensing) lists the sources of the few
published values.
