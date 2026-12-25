# Final status

State on 25 December 2026. Qatar WaterWise is a decision-support and simulation prototype. All its data is synthetic, and it is not an official
system.

- [Summary](#summary)
- [Test results](#test-results)
- [Evaluation results](#evaluation-results)
- [Acceptance criteria](#acceptance-criteria)
- [Limitations](#limitations)
- [Open items](#open-items)

## Summary

All parts of the brief are built and work together:

- a simulator that creates one year of hourly readings for ten meters, with a hidden truth for scoring,
- a data check, a SQLite database and an upload page for your own CSV files,
- forecasts with intervals for one hour, one day and one week,
- alerts for leaks, wrong irrigation times and broken sensors, each with reasons and a next step,
- an estimate of what the water is used for and why use has changed,
- ranked actions, joint schedules for the district, and scenarios,
- game theory: Nash equilibrium, price of anarchy, incentives, fair shares and their stability,
- a learning agent in a separate simulation,
- a dashboard with ten pages, an [API](api.md) with ten endpoints, a notebook, and containers for Docker,
- an evaluation that writes its own report, and automatic tests.

## Test results

Checked on Linux in new clones of this repository, with the commands from the README:

| Check | Result |
|---|---|
| Installation, data, database | Works in about a minute, also with the shortcuts of `make` |
| Dashboard | All ten pages open without an error. The [demo script](demo_script.md) was followed step by step |
| API | All ten endpoints answer. The commands in the [API guide](api.md) return the answers shown there. In a container, one number differed in the sixth digit |
| `python -m pytest` | 382 passed, 0 failed, with Python 3.13 and with Python 3.12 |
| `python -m pytest -m slow` | 1 passed. This test runs a small evaluation from start to end |
| `python scripts/run_evaluation.py`, repeated | Same report and same tables. Raw values differ by less than one millionth |
| `docker compose up --build` | Dashboard and API are ready after about a minute. A restart keeps the data |
| `notebooks/walkthrough.ipynb` | Runs from start to end and gives the saved results again |

The last round of checks found more problems, which are fixed:

- One test left a changed energy price behind, and three later tests failed in the complete run. The tests now ignore local settings and leave none behind. They
  also pass in random order.
- The dashboard answered other computers in the same network, although it has no login. Now it only answers on your own computer.
- The architecture guide said that the Isolation Forest adds little, without a measurement. The evaluation now includes a version without it.
- GitHub's page garbled the ">" sign in four formulas.
- Some texts of the dashboard were cut off on phones and at a window width of 1,280 pixels.
- Data from another seed replaced the example files for the upload, and one test then failed. The examples now always stay the same.
- A comparison with the brief showed two gaps: most endpoints of the API had no example answer, and the report did not mention the fairness across
  buildings. Both were added.

## Evaluation results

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
anarchy is only 1.010. The full [evaluation report](evaluation_report.md) also shows what does not
work well.
<!-- results:end -->

## Acceptance criteria

| Criterion | Met | Evidence |
|---|---|---|
| The data generator works | Yes | 87,600 readings. The same seed gives the same data |
| The database initializes | Yes | 18 tables, filled in about 45 seconds |
| The dashboard launches | Yes | Opened in a browser from a new clone |
| Buildings and zones can be inspected | Yes | Pages "Overview" and "Site map" |
| Forecasts are generated | Yes | For the district, every building and every meter |
| Anomalies are detected | Yes | 62 alerts in the demonstration year, 5 of them still active |
| Alerts contain explanations | Yes | A test checks this for every alert |
| Recommendations are generated | Yes | 13 ranked actions for the current situation |
| District optimization works | Yes | The tests compare the solver with SciPy |
| Game theory uses the simulation | Yes | Calculated from the costs of the planned day |
| Before-and-after comparisons are shown | Yes | Pages "Savings", "Cooperation" and "Simulator" |
| The API starts | Yes | Answers within about two seconds |
| Tests pass | Yes | See [test results](#test-results) |
| Evaluation results come from actual runs | Yes | The program writes them. Tests compare the texts with the saved results |
| The README has working commands | Yes | Every command was run |
| No invented numbers or unsupported claims | Yes | Every value is labeled as measured, estimated, predicted, simulated or assumed |
| Ready to show in public | Yes | Every page was viewed in light and dark mode and at phone width |

## Limitations

- **Synthetic data only.** The simulator and the detector come from the same author, so the scores are better than they would be on real meters.
- **No official data or tariffs.** All prices and costs are assumptions.
- **A leak needs an inspection.** The software only sees patterns in water use.
- **Simulated savings are not real savings.** They assume that every owner takes part and that the costs are known.
- **The learning agent does not beat good rules.** It reaches the same reward as rules that use the joint plan.
- **The Isolation Forest adds little.** Rules and statistical charts find the same problems.
- **No automatic control, on purpose.**

[Methodology and limitations](methodology_limitations.md) has the full list.

## Open items

Nothing from the brief is missing. These points are open or were not checked:

- No test with real meters or with people who run buildings.
- macOS and Windows were not checked.
- Only SQLite was tested. Other databases may need small changes.
- There is no hosted demo. The app has no login, so it should not run on a public server as it is.
- No check with a screen reader.
- The pages of the cited sources could not be opened from the development environment. Their values come from search results.
