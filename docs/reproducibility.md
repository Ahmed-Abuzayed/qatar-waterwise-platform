# Reproducibility guide

Everything in this repository can be rebuilt from the code: the data, the models, the results, the charts and the report. Nothing has to be
downloaded except the Python packages.

## Rebuild everything

Follow the [quick start](../README.md#quick-start) first. Then run:

```bash
python scripts/generate_demo_data.py
```

```bash
python scripts/initialize_database.py
```

```bash
python scripts/run_evaluation.py
```

| Step | Writes | Time* |
|---|---|---:|
| Generate data | `data/raw`, `data/sample` (always the same files) | 2 s |
| Create database | `data/processed` | 45-60 s |
| Run evaluation | `evaluation/results`, `evaluation/charts`, `docs/evaluation_report.md`, the result table in `README.md` and in `docs/final_status.md` | 4-5 min |

*On a machine with 4 processor cores.

The evaluation replaces the published results. Two variants leave them alone:

| Command | Purpose |
|---|---|
| `python scripts/run_evaluation.py --quick` | A small run of about one minute in `evaluation/quick`. Its numbers are too noisy to be published |
| `python scripts/run_evaluation.py --report-only` | Rebuilds charts and texts from the saved results without new calculations |

The answers in the [API guide](api.md) are saved results too. `python scripts/update_api_docs.py` replaces them with new answers for the default
dataset.

## What makes the results repeatable

- **Fixed random numbers.** Every random process has a seed.
- **Exact package versions** in `requirements.txt`. Other versions can change the last digits or more.
- **Default settings.** Another price or seed in `.env` or in the shell changes the results.
- **Results are written by the program.** The report and the result tables in the README and the final status come from `evaluation/results`. Tests check
  that they match, and that the numbers in the portfolio texts are right.

With the same versions and the same type of processor the results repeat to within rounding. On other processors small differences are possible,
because the order of additions in parallel code can differ.

| Seed | Used for |
|---|---|
| 42 | Demonstration year, shown in the app |
| 1 to 6 | Development years, for choosing thresholds and the default forecast model |
| 101 to 108 | Held-out years, never used for any choice. Detection uses all eight, explanations four, forecasts three, coordination two |
| 7, 17, 27, 37, 47 | Five training runs of the learning agent |
| 2024 | Test periods of the learning agent |

## Another dataset

Set the seed for both steps, then start the app as usual:

```bash
WATERWISE_SEED=7 python scripts/generate_demo_data.py
```

```bash
WATERWISE_SEED=7 python scripts/initialize_database.py
```

The planned problems stay the same, but weather, occupancy and random variation change. The published results and the example files in `data/sample`
still belong to seed 42.

## Notebook

The [walkthrough notebook](../notebooks/walkthrough.ipynb) can be read on GitHub. To run it, create the demo data first and add Jupyter, which is not part of
`requirements.txt`:

```bash
pip install jupyterlab
```

```bash
jupyter lab notebooks/walkthrough.ipynb
```

A test runs the code of the notebook, so it cannot silently go out of date.

## Tests

```bash
python -m pytest
```

This runs all quick tests in two to three minutes. One more test runs a small evaluation from start to end:

```bash
python -m pytest -m slow
```

The tests use their own small datasets in a temporary folder and the default settings. They do not touch your database and ignore your `.env` file.

## Checked environments

| Environment | Checked |
|---|---|
| Linux, Python 3.13.18 | Installation, app, API, tests and the published evaluation |
| Linux, Python 3.12.3 | Installation, database and tests |
| Docker with `python:3.13-slim` | Build, app, API and restart |
| macOS and Windows | **Not checked** |
