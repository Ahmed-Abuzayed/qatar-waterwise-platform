"""Rolling-origin backtest: repeatedly train on the past and predict the following week."""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np
import pandas as pd

from .features import HORIZONS, WARM_UP_HOURS, build_feature_table
from .metrics import peak_errors, summarize, wape
from .models import BLEND, BOOSTING, LINEAR, MODEL_LABELS, make_model

logger = logging.getLogger(__name__)

#: Used unless recent weeks clearly speak against it. This model had the lowest error for every horizon in weekly
#: backtests of the demonstration year and of three other simulated years that were used for development.
DEFAULT_MODEL = BLEND
#: Another model replaces the default only if its recent error is lower by this relative margin. A few weeks are
#: weak evidence, so small differences are ignored.
SWITCH_MARGIN = 0.05


def fold_starts(last_timestamp: pd.Timestamp, n_folds: int, fold_days: int = 7) -> list[pd.Timestamp]:
    """Return the start of each fold. The last fold ends at the end of the data."""
    end = last_timestamp.floor("h") + pd.Timedelta(hours=1)
    return [end - pd.Timedelta(days=fold_days * (n_folds - i)) for i in range(n_folds)]


def run_backtest(
    frames: dict[str, pd.DataFrame],
    *,
    n_folds: int = 12,
    fold_days: int = 7,
    models: Iterable[str] = tuple(MODEL_LABELS),
    horizons: Iterable[str] = tuple(HORIZONS),
) -> pd.DataFrame:
    """Backtest models on consecutive folds at the end of the data.

    For a horizon of ``H`` hours the training set of a fold stops ``H`` hours before the fold starts,
    so neither the features nor the training targets contain information from the future.

    Returns:
        Long table with ``horizon``, ``model``, ``fold``, ``meter_id``, ``timestamp``, ``actual`` and
        ``predicted``.
    """
    first = min(frame.index[0] for frame in frames.values())
    last = max(frame.index[-1] for frame in frames.values())
    starts = fold_starts(last, n_folds, fold_days)
    if starts[0] - first < pd.Timedelta(hours=WARM_UP_HOURS + 7 * 24):
        raise ValueError("Not enough history for this many folds: at least 3 weeks must precede the first fold.")
    results: list[pd.DataFrame] = []
    for horizon in horizons:
        lead = HORIZONS[horizon]
        table = build_feature_table(frames, lead)
        times = table.index
        usable = table["target"].notna().to_numpy() & (times >= first + pd.Timedelta(hours=WARM_UP_HOURS))
        for fold, start in enumerate(starts):
            train = table[usable & (times <= start - pd.Timedelta(hours=lead))]
            test = table[(times >= start) & (times < start + pd.Timedelta(days=fold_days))]
            predictions: dict[str, np.ndarray] = {}
            for name in models:
                if name == BLEND and {LINEAR, BOOSTING} <= predictions.keys():
                    # Reuse the members that were just fitted on the same data.
                    predicted = (predictions[LINEAR] + predictions[BOOSTING]) / 2
                else:
                    predicted = make_model(name).fit(train).predict(test)
                predictions[name] = predicted
                results.append(
                    pd.DataFrame(
                        {
                            "horizon": horizon,
                            "model": name,
                            "fold": fold,
                            "meter_id": test["meter_id"].to_numpy(),
                            "timestamp": test.index,
                            "actual": test["target"].to_numpy(),
                            "predicted": predicted,
                        }
                    )
                )
        logger.info("Backtest finished for horizon '%s' (%d folds).", horizon, n_folds)
    return pd.concat(results, ignore_index=True)


def select_champions(backtest: pd.DataFrame) -> dict[str, str]:
    """Pick the model for each horizon from its errors in recent weeks.

    The default model stays unless another one was clearly better. Without the default (short histories offer only
    the baselines) the model with the lowest error wins, and the simpler one if they are equal.
    """
    champions: dict[str, str] = {}
    order = [m for m in MODEL_LABELS if m in set(backtest["model"])]
    for horizon, group in backtest.groupby("horizon", sort=False):
        errors = {m: wape(g["actual"], g["predicted"]) for m, g in group.groupby("model", sort=False)}
        best = min(order, key=errors.__getitem__)
        if DEFAULT_MODEL in errors and errors[best] > errors[DEFAULT_MODEL] * (1 - SWITCH_MARGIN):
            best = DEFAULT_MODEL
        champions[str(horizon)] = best
    return champions


def aggregate(backtest: pd.DataFrame, by: dict[str, str] | None = None) -> pd.DataFrame:
    """Sum meter-level results to a coarser level.

    Args:
        backtest: Output of :func:`run_backtest`.
        by: Mapping from meter id to group id. ``None`` sums everything to the district.

    Hours with a missing reading are left out of both the actual and the predicted sum.
    """
    known = backtest[backtest["actual"].notna()]
    group = known["meter_id"].map(by) if by else pd.Series("DISTRICT", index=known.index)
    keys = ["horizon", "model", "fold"]
    return (
        known.assign(group=group)
        .groupby([*keys, "group", "timestamp"], as_index=False, sort=False)[["actual", "predicted"]]
        .sum()
    )


def score(backtest: pd.DataFrame, meter_to_building: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Score a backtest at meter, building and district level.

    Returns:
        ``pooled`` (all meters together), ``district`` (including peak errors), ``building`` and
        ``meter`` tables.
    """

    def by_keys(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        rows = []
        for key, group in frame.groupby(keys, sort=False):
            values = key if isinstance(key, tuple) else (key,)
            rows.append({**dict(zip(keys, values, strict=True)), **summarize(group["actual"], group["predicted"])})
        return pd.DataFrame(rows)

    district = aggregate(backtest)
    district_scores = by_keys(district, ["horizon", "model"])
    peaks = []
    for (horizon, model), group in district.groupby(["horizon", "model"], sort=False):
        series = group.set_index("timestamp")
        size, timing = peak_errors(series["actual"], series["predicted"])
        peaks.append({"horizon": horizon, "model": model, "peak_error_pct": size, "peak_timing_error_h": timing})
    district_scores = district_scores.merge(pd.DataFrame(peaks), on=["horizon", "model"])

    buildings = aggregate(backtest, meter_to_building).rename(columns={"group": "building_id"})
    return {
        "pooled": by_keys(backtest, ["horizon", "model"]),
        "district": district_scores,
        "building": by_keys(buildings, ["horizon", "model", "building_id"]),
        "meter": by_keys(backtest, ["horizon", "model", "meter_id"]),
    }


def improvement(table: pd.DataFrame, model: str, baseline: str, metric: str = "mae") -> dict[str, float]:
    """Relative error reduction of ``model`` against ``baseline`` per horizon, in percent."""
    pivot = table.pivot_table(index="horizon", columns="model", values=metric)
    gain = 100 * (1 - pivot[model] / pivot[baseline])
    return {str(h): float(v) for h, v in gain.items() if np.isfinite(v)}
