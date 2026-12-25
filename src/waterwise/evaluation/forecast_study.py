"""Replay the forecasting of the app week by week and score it on weeks it had not seen.

For every test week the study does what the app does when it is initialized: it compares all models on the five
weeks before, picks one per horizon and sets the width of the intervals from the errors of those weeks. Then it
predicts the test week. Nothing from the test week or later is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..data import SimulationConfig, generate_dataset, split_by_meter, validate_readings
from ..forecasting.backtest import aggregate, run_backtest, score, select_champions
from ..forecasting.features import HORIZONS
from ..forecasting.intervals import DEFAULT_LEVEL, calibrate
from ..forecasting.metrics import wape
from ..forecasting.models import MODEL_LABELS, SEASONAL_NAIVE
from ..forecasting.service import VALIDATION_WEEKS

#: The model that the app would have picked for each week.
APP_CHOICE = "app_choice"
STUDY_LABELS: dict[str, str] = {**MODEL_LABELS, APP_CHOICE: "Automatic choice (used by the app)"}

Frames = dict[str, pd.DataFrame]


@dataclass(frozen=True)
class ForecastStudy:
    """Scores of all models and of the app's own choice on the test weeks."""

    pooled: pd.DataFrame
    district: pd.DataFrame
    building: pd.DataFrame
    meter: pd.DataFrame
    #: Error of the district forecast per test week, for the app and the simplest baseline.
    by_week: pd.DataFrame
    coverage: pd.DataFrame
    #: Model picked per horizon and test week.
    choices: pd.DataFrame
    #: District forecast for the coming day in the last two test weeks, with intervals.
    example: pd.DataFrame
    test_weeks: int
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def simulated_frames(seed: int) -> Frames:
    """Readings of a simulated year with random events."""
    dataset = generate_dataset(SimulationConfig(seed=seed, event_mode="random"))
    readings, _ = validate_readings(dataset.readings)
    return split_by_meter(readings)


def backtest_horizon(job: tuple[Frames, str, int]) -> pd.DataFrame:
    """Backtest all models for one horizon (one job of the process pool)."""
    frames, horizon, folds = job
    return run_backtest(frames, n_folds=folds, horizons=(horizon,))


def replay_app(backtest: pd.DataFrame, window: int = VALIDATION_WEEKS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pick models and intervals for every week from the ``window`` weeks before it.

    Returns:
        District and meter forecasts of the picked models with interval bounds, and the picks.
    """
    rows, picks = [], []
    for horizon, table in backtest.groupby("horizon", sort=False):
        for fold in range(window, int(table["fold"].max()) + 1):
            past = table[(table["fold"] >= fold - window) & (table["fold"] < fold)]
            model = select_champions(past)[str(horizon)]
            week = table[(table["fold"] == fold) & (table["model"] == model)]
            picks.append({"horizon": horizon, "fold": fold, "week_start": week["timestamp"].min(), "model": model})
            errors = past[past["model"] == model]
            known = week[week["actual"].notna()]
            pairs = [
                ("meter", errors.rename(columns={"meter_id": "group"}), known.rename(columns={"meter_id": "group"}))
            ]
            pairs.append(("district", aggregate(errors), aggregate(known)))
            for scope, before, current in pairs:
                for group, series in current.groupby("group", sort=False):
                    history = before[before["group"] == group]
                    residuals = pd.Series(
                        (history["actual"] - history["predicted"]).to_numpy(),
                        index=pd.DatetimeIndex(history["timestamp"]),
                    )
                    lower, upper = calibrate(residuals, DEFAULT_LEVEL).bounds(
                        pd.DatetimeIndex(series["timestamp"]), series["predicted"].to_numpy()
                    )
                    rows.append(
                        series[["horizon", "fold", "group", "timestamp", "actual", "predicted"]].assign(
                            scope=scope, lower=lower, upper=upper
                        )
                    )
    return pd.concat(rows, ignore_index=True), pd.DataFrame(picks)


def summarize_backtest(
    parts: list[pd.DataFrame], meter_to_building: dict[str, str], window: int = VALIDATION_WEEKS
) -> ForecastStudy:
    """Score the backtests of all horizons of one simulated year."""
    backtest = pd.concat(parts, ignore_index=True)
    replayed, choices = replay_app(backtest, window)
    test = backtest[backtest["fold"] >= window]
    picked = choices.set_index(["horizon", "fold"])["model"]
    chosen = test[
        test["model"].to_numpy() == picked.loc[pd.MultiIndex.from_frame(test[["horizon", "fold"]])].to_numpy()
    ]
    tables = score(pd.concat([test, chosen.assign(model=APP_CHOICE)], ignore_index=True), meter_to_building)
    district = replayed[replayed["scope"] == "district"]
    daily = district[district["horizon"] == "day"]
    return ForecastStudy(
        **tables,
        by_week=_by_week(aggregate(test), district),
        coverage=_coverage(replayed),
        choices=choices,
        example=daily[daily["fold"] >= daily["fold"].max() - 1][["timestamp", "actual", "predicted", "lower", "upper"]],
        test_weeks=int(choices["fold"].nunique()),
        test_start=test["timestamp"].min(),
        test_end=test["timestamp"].max(),
    )


def _by_week(models: pd.DataFrame, app: pd.DataFrame) -> pd.DataFrame:
    naive = models[models["model"] == SEASONAL_NAIVE]
    rows = []
    for (horizon, fold), week in app.groupby(["horizon", "fold"], sort=False):
        same = naive[(naive["horizon"] == horizon) & (naive["fold"] == fold)]
        rows.append(
            {
                "horizon": horizon,
                "week_start": week["timestamp"].min(),
                "app_wape": wape(week["actual"], week["predicted"]),
                "naive_wape": wape(same["actual"], same["predicted"]),
            }
        )
    return pd.DataFrame(rows)


def _coverage(replayed: pd.DataFrame) -> pd.DataFrame:
    inside = replayed["actual"].between(replayed["lower"], replayed["upper"])
    use = replayed.groupby(["scope", "horizon", "group"])["actual"].transform("mean")
    table = replayed.assign(inside=100.0 * inside, width=100.0 * (replayed["upper"] - replayed["lower"]) / use)
    result = table.groupby(["scope", "horizon"], sort=False).agg(
        coverage_pct=("inside", "mean"), mean_width_pct_of_use=("width", "mean"), hours=("inside", "size")
    )
    result.insert(0, "nominal_pct", 100.0 * DEFAULT_LEVEL)
    return result.reset_index()


def robustness_rows(name: str, study: ForecastStudy) -> list[dict[str, object]]:
    """Error of the app and of the simplest baseline for one simulated year."""
    rows = []
    for level, table in (("meters", study.pooled), ("district", study.district)):
        error = table.set_index(["horizon", "model"])["wape"]
        for horizon in HORIZONS:
            app, naive = float(error[horizon, APP_CHOICE]), float(error[horizon, SEASONAL_NAIVE])
            rows.append(
                {
                    "dataset": name,
                    "level": level,
                    "horizon": horizon,
                    "test_weeks": study.test_weeks,
                    "app_wape": app,
                    "naive_wape": naive,
                    "improvement_pct": 100.0 * (1.0 - app / naive),
                }
            )
    return rows


__all__ = [
    "APP_CHOICE",
    "STUDY_LABELS",
    "ForecastStudy",
    "backtest_horizon",
    "replay_app",
    "robustness_rows",
    "simulated_frames",
    "summarize_backtest",
]
