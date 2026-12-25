"""Forecasting models, from simple baselines to gradient boosting.

All models share the same interface and receive the same leakage-free feature table. Complexity is only
justified if the backtest shows a real improvement over the baselines.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import BASELINE_LAST_WEEK, BASELINE_SAME_HOUR, feature_names

SEASONAL_NAIVE = "seasonal_naive"
MOVING_AVERAGE = "moving_average"
LINEAR = "linear_regression"
BOOSTING = "gradient_boosting"
BLEND = "blend"

MODEL_LABELS: dict[str, str] = {
    SEASONAL_NAIVE: "Seasonal naive (same hour last week)",
    MOVING_AVERAGE: "Moving average (same hour, 7 days)",
    LINEAR: "Linear regression (ridge)",
    BOOSTING: "Gradient boosting",
    BLEND: "Average of linear and boosting",
}


class ForecastModel(ABC):
    """Common interface. Tables carry a ``meter_id`` column, features and a ``target``."""

    name: str

    @abstractmethod
    def fit(self, table: pd.DataFrame) -> ForecastModel:
        """Fit on rows with a known target."""

    @abstractmethod
    def predict(self, table: pd.DataFrame) -> np.ndarray:
        """Return non-negative predictions in liters per hour."""


class SeasonalNaive(ForecastModel):
    """Repeat the value of the same hour one week earlier."""

    name = SEASONAL_NAIVE

    def fit(self, table: pd.DataFrame) -> SeasonalNaive:
        """Nothing to learn."""
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        """Return the value 168 hours earlier."""
        return table[BASELINE_LAST_WEEK].fillna(table[BASELINE_SAME_HOUR]).to_numpy(dtype=float)


class MovingAverage(ForecastModel):
    """Average of the same hour over the seven most recent available days."""

    name = MOVING_AVERAGE

    def fit(self, table: pd.DataFrame) -> MovingAverage:
        """Nothing to learn."""
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        """Return the seasonal moving average."""
        return table[BASELINE_SAME_HOUR].to_numpy(dtype=float)


class LinearModel(ForecastModel):
    """One ridge regression per meter with hour-of-day effects."""

    name = LINEAR

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = alpha
        self._models: dict[str, object] = {}
        self._columns: list[str] = []

    @staticmethod
    def _expand(table: pd.DataFrame, columns: list[str]) -> np.ndarray:
        numeric = table[columns].to_numpy(dtype=float)
        hours = np.eye(24)[table["hour"].to_numpy(dtype=int)]
        weekend = table["is_weekend"].to_numpy(dtype=float)[:, None]
        people = np.nan_to_num(table["expected_occupancy"].to_numpy(dtype=float))[:, None]
        school = table["is_school_day"].to_numpy(dtype=float)[:, None]
        return np.hstack([numeric, hours, hours * weekend, hours * school, hours * people])

    def fit(self, table: pd.DataFrame) -> LinearModel:
        """Fit one regression per meter."""
        self._columns = feature_names(table)
        for meter_id, group in table.groupby("meter_id", sort=False):
            group = group[group["target"].notna()]
            model = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                StandardScaler(),
                Ridge(alpha=self.alpha),
            )
            model.fit(self._expand(group, self._columns), group["target"].to_numpy(dtype=float))
            self._models[str(meter_id)] = model
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        """Predict each meter with its own regression."""
        result = np.zeros(len(table))
        meters = table["meter_id"].to_numpy()
        for meter_id in pd.unique(meters):
            rows = np.flatnonzero(meters == meter_id)
            result[rows] = self._models[str(meter_id)].predict(self._expand(table.iloc[rows], self._columns))
        return np.maximum(result, 0.0)


class GradientBoosting(ForecastModel):
    """One histogram gradient-boosting model for all meters.

    The target and all consumption features are divided by the meter's mean use, so large meters do not
    dominate and patterns are shared between similar meters.
    """

    name = BOOSTING

    def __init__(self, max_iter: int = 260, learning_rate: float = 0.06, seed: int = 0) -> None:
        self.model = HistGradientBoostingRegressor(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            l2_regularization=1.0,
            categorical_features=[0],
            random_state=seed,
        )
        self._scale: dict[str, float] = {}
        self._codes: dict[str, int] = {}
        self._columns: list[str] = []

    def _inputs(self, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        scale = table["meter_id"].map(self._scale).to_numpy(dtype=float)
        codes = table["meter_id"].map(self._codes).to_numpy(dtype=float)
        columns = [codes]
        for name in self._columns:
            values = table[name].to_numpy(dtype=float)
            is_use = name.startswith(("lag_", "same_", "mean_last"))
            columns.append(values / scale if is_use else values)
        return np.column_stack(columns), scale

    def fit(self, table: pd.DataFrame) -> GradientBoosting:
        """Fit the pooled model."""
        table = table[table["target"].notna()]
        self._columns = feature_names(table)
        means = table.groupby("meter_id")["target"].mean()
        self._scale = {str(k): max(float(v), 1.0) for k, v in means.items()}
        self._codes = {meter_id: i for i, meter_id in enumerate(self._scale)}
        inputs, scale = self._inputs(table)
        self.model.fit(inputs, table["target"].to_numpy(dtype=float) / scale)
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        """Predict with the pooled model."""
        inputs, scale = self._inputs(table)
        return np.maximum(self.model.predict(inputs) * scale, 0.0)

    @property
    def input_names(self) -> list[str]:
        """Names of the model inputs, in order."""
        return ["meter_id", *self._columns]


class Blend(ForecastModel):
    """Plain average of the linear and the boosting forecast.

    The two models make different kinds of errors, so averaging them cancels part of the noise.
    """

    name = BLEND

    def __init__(self) -> None:
        self.members: tuple[ForecastModel, ...] = (LinearModel(), GradientBoosting())

    def fit(self, table: pd.DataFrame) -> Blend:
        """Fit both members."""
        for member in self.members:
            member.fit(table)
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        """Average both members."""
        return np.mean([member.predict(table) for member in self.members], axis=0)


def make_model(name: str) -> ForecastModel:
    """Create a model by name."""
    factories = {
        SEASONAL_NAIVE: SeasonalNaive,
        MOVING_AVERAGE: MovingAverage,
        LINEAR: LinearModel,
        BOOSTING: GradientBoosting,
        BLEND: Blend,
    }
    if name not in factories:
        raise ValueError(f"Unknown model {name!r}. Choose from {sorted(factories)}.")
    return factories[name]()
