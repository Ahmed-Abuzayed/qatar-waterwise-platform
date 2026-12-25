"""Prediction intervals from out-of-sample errors (split conformal prediction).

The interval says: "given how wrong recent forecasts were at this hour of the day, the actual value
should fall in this band about 90 percent of the time". It makes no assumption about the shape of the
errors. The guarantee assumes that future errors resemble recent ones, which is only approximately true
for time series, so the evaluation reports the coverage that was really achieved.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_LEVEL = 0.90


@dataclass(frozen=True)
class ConformalInterval:
    """Hour-of-day scaled conformal interval for one series."""

    hourly_scale: np.ndarray
    lower_quantile: float
    upper_quantile: float
    level: float
    n_calibration: int

    def bounds(self, times: pd.DatetimeIndex, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return lower and upper bounds, never below zero and always containing the forecast."""
        predicted = np.asarray(predicted, dtype=float)
        scale = self.hourly_scale[np.asarray(pd.DatetimeIndex(times).hour)]
        lower = np.maximum(predicted + min(self.lower_quantile, 0.0) * scale, 0.0)
        upper = predicted + max(self.upper_quantile, 0.0) * scale
        return np.minimum(lower, predicted), np.maximum(upper, predicted)


def calibrate(residuals: pd.Series, level: float = DEFAULT_LEVEL) -> ConformalInterval:
    """Calibrate an interval from out-of-sample errors.

    Args:
        residuals: Actual minus predicted, indexed by target time.
        level: Desired coverage between 0 and 1.
    """
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1.")
    errors = residuals.dropna()
    if len(errors) < 48:
        raise ValueError("At least 48 out-of-sample errors are needed to calibrate an interval.")
    size = errors.abs()
    by_hour = size.groupby(errors.index.hour).mean().reindex(range(24)).fillna(size.mean()).to_numpy()
    smooth = 0.25 * np.roll(by_hour, 1) + 0.5 * by_hour + 0.25 * np.roll(by_hour, -1)
    scale = np.maximum(smooth, 0.05 * max(size.mean(), 1e-9) + 1e-6)
    scores = np.sort(errors.to_numpy() / scale[errors.index.hour])
    n = len(scores)
    tail = (1 - level) / 2
    # Finite-sample correction: use the next order statistic outwards.
    upper_rank = min(int(np.ceil((n + 1) * (1 - tail))), n) - 1
    lower_rank = max(int(np.floor((n + 1) * tail)), 1) - 1
    return ConformalInterval(scale, float(scores[lower_rank]), float(scores[upper_rank]), level, n)
