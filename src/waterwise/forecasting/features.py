"""Leakage-free features for direct multi-horizon forecasting.

For a horizon of ``H`` hours, the forecast for hour ``t`` may only use measurements up to ``t - H``.
Every lag and rolling statistic below respects that rule. Weather and occupancy at the target hour are
unknown when a forecast is issued, so they are replaced by simple expectations built from past values.
Calendar features and planned schedules (irrigation, cleaning, announced events) are known in advance.

When the irrigation program changes, yesterday's use at the same hour says little about today. Past values from
hours with another irrigation state are therefore replaced by the recent average in the planned state.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.calendar import calendar_features
from ..data.io import causal_fill

HORIZONS: dict[str, int] = {"hour": 1, "day": 24, "week": 168}
HORIZON_LABELS: dict[str, str] = {"hour": "Next hour", "day": "Next day", "week": "Next week"}

_LAGS: dict[int, tuple[int, ...]] = {
    1: (1, 2, 3, 24, 48, 168, 336),
    24: (24, 48, 72, 168, 336),
    168: (168, 336, 504),
}

WARM_UP_HOURS = 14 * 24
#: Plain past values for the two baselines. The other models do not see them.
BASELINE_LAST_WEEK, BASELINE_SAME_HOUR = "baseline_last_week", "baseline_same_hour"


def _shift(values: np.ndarray, lag: int) -> np.ndarray:
    shifted = np.full(len(values), np.nan)
    if lag < len(values):
        shifted[lag:] = values[: len(values) - lag]
    return shifted


def _mean_of_lags(values: np.ndarray, lags: list[int]) -> np.ndarray:
    return _mean(np.vstack([_shift(values, lag) for lag in lags]))


def _mean(stack: np.ndarray) -> np.ndarray:
    counts = np.isfinite(stack).sum(axis=0)
    total = np.nansum(stack, axis=0)
    return np.divide(total, counts, out=np.full(stack.shape[1], np.nan), where=counts > 0)


class _PastUse:
    """Past consumption that is comparable with the irrigation state planned for the target hour."""

    def __init__(self, use: np.ndarray, irrigation: np.ndarray, horizon_h: int) -> None:
        self.use, self.state = use, irrigation
        self.level = np.full(len(use), np.nan)
        for state in np.unique(irrigation[np.isfinite(irrigation)]):
            here = np.where(irrigation == state, use, np.nan)
            recent = _shift(pd.Series(here).rolling(WARM_UP_HOURS, min_periods=1).mean().to_numpy(), horizon_h)
            self.level = np.where(irrigation == state, recent, self.level)

    def lag(self, hours: int) -> np.ndarray:
        """Use ``hours`` earlier, or the recent average in the planned state if the state was different."""
        value, state = _shift(self.use, hours), _shift(self.state, hours)
        return np.where(np.isfinite(state) & (state != self.state), self.level, value)

    def mean_of_lags(self, lags: list[int]) -> np.ndarray:
        """Average of several lags."""
        return _mean(np.vstack([self.lag(hours) for hours in lags]))


def _trailing_mean(values: np.ndarray, window: int, lag: int) -> np.ndarray:
    rolled = pd.Series(values).rolling(window, min_periods=max(window // 2, 1)).mean().to_numpy()
    return _shift(rolled, lag)


def meter_features(frame: pd.DataFrame, horizon_h: int) -> pd.DataFrame:
    """Build the feature table of one meter for one horizon.

    Args:
        frame: Regular hourly frame of one meter, indexed by time. Future rows may be appended with an
            empty ``consumption_l``; they receive features like any other hour.
        horizon_h: Minimum age in hours of every measurement that is used.
    """
    if horizon_h not in _LAGS:
        raise ValueError(f"Unsupported horizon of {horizon_h} hours. Choose from {sorted(_LAGS)}.")
    index = pd.DatetimeIndex(frame.index)
    use = causal_fill(frame["consumption_l"].to_numpy(dtype=float))
    calendar = calendar_features(index)
    features: dict[str, np.ndarray] = {}

    past = _PastUse(use, frame["irrigation_on"].to_numpy(dtype=float), horizon_h)
    first_day = max(int(np.ceil(horizon_h / 24)), 1)
    last_days = [24 * d for d in range(first_day, first_day + 7)]
    features[BASELINE_LAST_WEEK] = _shift(use, 168)
    features[BASELINE_SAME_HOUR] = _mean_of_lags(use, last_days)
    for lag in _LAGS[horizon_h]:
        features[f"lag_{lag}"] = past.lag(lag)
    features["same_hour_mean_7d"] = past.mean_of_lags(last_days)
    features["same_weekhour_mean_4w"] = past.mean_of_lags([168 * w for w in range(1, 5)])
    features["mean_last_day"] = _trailing_mean(use, 24, horizon_h)
    features["mean_last_week"] = _trailing_mean(use, 168, horizon_h)

    people = frame["occupancy"].to_numpy(dtype=float)
    typical_people = _mean_of_lags(people, [168 * w for w in range(1, 5)])
    recent = _trailing_mean(people, 24, horizon_h)
    before = _trailing_mean(people, 24 * 7, horizon_h)
    features["expected_occupancy"] = typical_people
    features["occupancy_trend"] = np.divide(recent, before, out=np.ones(len(use)), where=before > 0)

    for column, name in (("temperature_c", "expected_temperature"), ("humidity_pct", "expected_humidity")):
        values = frame[column].to_numpy(dtype=float)
        if horizon_h == 1:
            expected = _shift(values, 1) + (_shift(values, 24) - _shift(values, 25))
        else:
            expected = _mean_of_lags(values, [24 * d for d in range(first_day, first_day + 3)])
        features[name] = expected

    hour = calendar["hour"].to_numpy()
    features["hour"] = hour.astype(float)
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    features["day_of_week"] = calendar["dow"].to_numpy(dtype=float)
    for name in ("is_weekend", "is_holiday", "is_ramadan", "is_school_day"):
        features[name] = calendar[name].to_numpy(dtype=float)
    for name in ("irrigation_on", "cleaning_on", "event_flag"):
        features[name] = frame[name].to_numpy(dtype=float)

    table = pd.DataFrame(features, index=index)
    table["target"] = frame["consumption_l"].to_numpy(dtype=float)
    return table


def feature_names(table: pd.DataFrame) -> list[str]:
    """Return the model inputs (everything except the target, the meter id and the baseline columns)."""
    other = {"target", "meter_id", BASELINE_LAST_WEEK, BASELINE_SAME_HOUR}
    return [c for c in table.columns if c not in other]


def build_feature_table(frames: dict[str, pd.DataFrame], horizon_h: int) -> pd.DataFrame:
    """Stack the feature tables of all meters, with a ``meter_id`` column."""
    tables = []
    for meter_id, frame in frames.items():
        table = meter_features(frame, horizon_h)
        table.insert(0, "meter_id", meter_id)
        tables.append(table)
    return pd.concat(tables)
