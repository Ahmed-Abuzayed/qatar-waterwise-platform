"""Forecast accuracy metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

#: MAPE ignores hours whose actual use is below this share of the mean, where a percentage is meaningless.
MAPE_MIN_SHARE = 0.10


def _clean(actual: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted values must have the same shape.")
    ok = np.isfinite(actual) & np.isfinite(predicted)
    return actual[ok], predicted[ok]


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute error."""
    a, p = _clean(actual, predicted)
    return float(np.mean(np.abs(a - p))) if len(a) else float("nan")


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root mean squared error."""
    a, p = _clean(actual, predicted)
    return float(np.sqrt(np.mean((a - p) ** 2))) if len(a) else float("nan")


def mape(actual: np.ndarray, predicted: np.ndarray, min_share: float = MAPE_MIN_SHARE) -> float:
    """Mean absolute percentage error over hours with meaningful use, in percent."""
    a, p = _clean(actual, predicted)
    if not len(a) or np.mean(a) <= 0:
        return float("nan")
    keep = a >= min_share * np.mean(a)
    return float(100 * np.mean(np.abs(a[keep] - p[keep]) / a[keep])) if keep.any() else float("nan")


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Total absolute error as a percentage of total use. Defined even when some hours are zero."""
    a, p = _clean(actual, predicted)
    total = np.sum(np.abs(a))
    return float(100 * np.sum(np.abs(a - p)) / total) if total > 0 else float("nan")


def bias(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean signed error as a percentage of mean use. Positive means over-forecasting."""
    a, p = _clean(actual, predicted)
    return float(100 * np.sum(p - a) / np.sum(a)) if len(a) and np.sum(a) > 0 else float("nan")


def peak_errors(actual: pd.Series, predicted: pd.Series) -> tuple[float, float]:
    """Compare the daily peak of two hourly series.

    Returns:
        Mean absolute error of the daily peak height in percent, and mean absolute error of the peak
        hour in hours. Only complete days are used.
    """
    frame = pd.DataFrame({"actual": actual, "predicted": predicted}).dropna()
    size_errors, timing_errors = [], []
    for _, day in frame.groupby(frame.index.normalize()):
        if len(day) < 24 or day["actual"].max() <= 0:
            continue
        true_peak = day["actual"].max()
        size_errors.append(abs(day["predicted"].max() - true_peak) / true_peak)
        gap = abs(int(day["predicted"].to_numpy().argmax()) - int(day["actual"].to_numpy().argmax()))
        timing_errors.append(gap)
    if not size_errors:
        return float("nan"), float("nan")
    return 100 * float(np.mean(size_errors)), float(np.mean(timing_errors))


def summarize(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Return every point-forecast metric."""
    return {
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "mape": mape(actual, predicted),
        "wape": wape(actual, predicted),
        "bias_pct": bias(actual, predicted),
    }
