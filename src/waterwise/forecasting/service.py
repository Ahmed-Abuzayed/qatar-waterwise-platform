"""Training, persistence and live forecasting."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..data.district import ZONE_BY_METER, cleaning_schedule, irrigation_schedule
from .backtest import aggregate, run_backtest, select_champions
from .features import HORIZONS, WARM_UP_HOURS, build_feature_table
from .intervals import DEFAULT_LEVEL, calibrate
from .models import MODEL_LABELS, MOVING_AVERAGE, SEASONAL_NAIVE, ForecastModel, make_model

logger = logging.getLogger(__name__)

DISTRICT = "DISTRICT"
MIN_HISTORY_DAYS = 28
#: Most recent weeks that decide which model is used and how wide the intervals are.
VALIDATION_WEEKS = 5


class ForecastError(ValueError):
    """Raised when a forecast cannot be produced from the supplied data."""


@dataclass
class ForecastService:
    """Champion models per horizon plus the out-of-sample errors used for intervals."""

    trained_until: pd.Timestamp
    champions: dict[str, str]
    models: dict[str, ForecastModel]
    #: Champion backtest rows (horizon, model, fold, meter_id, timestamp, actual, predicted).
    calibration: pd.DataFrame
    meter_to_building: dict[str, str]
    validation: pd.DataFrame = field(default_factory=pd.DataFrame)

    @classmethod
    def train(cls, frames: dict[str, pd.DataFrame], *, n_folds: int = VALIDATION_WEEKS) -> ForecastService:
        """Select, calibrate and fit the models on all available history.

        Short histories (such as uploads) use fewer folds and only the simple baselines.
        """
        if not frames:
            raise ForecastError("No meter data was supplied.")
        first = min(frame.index[0] for frame in frames.values())
        last = max(frame.index[-1] for frame in frames.values())
        history_days = (last - first) / pd.Timedelta(days=1)
        if history_days < MIN_HISTORY_DAYS:
            raise ForecastError(
                f"Forecasting needs at least {MIN_HISTORY_DAYS} days of hourly data. "
                f"This dataset covers {history_days:.0f} days."
            )
        candidates = tuple(MODEL_LABELS) if history_days >= 70 else (SEASONAL_NAIVE, MOVING_AVERAGE)
        n_folds = min(n_folds, max(int((history_days - WARM_UP_HOURS / 24 - 7) // 7), 1))
        backtest = run_backtest(frames, n_folds=n_folds, models=candidates)
        champions = select_champions(backtest)

        models: dict[str, ForecastModel] = {}
        for horizon, lead in HORIZONS.items():
            table = build_feature_table(frames, lead)
            usable = table["target"].notna() & (table.index >= first + pd.Timedelta(hours=WARM_UP_HOURS))
            models[horizon] = make_model(champions[horizon]).fit(table[usable])
        chosen = backtest["model"] == backtest["horizon"].map(champions)
        logger.info("Champion models: %s", champions)
        return cls(
            trained_until=last,
            champions=champions,
            models=models,
            calibration=backtest[chosen].reset_index(drop=True),
            meter_to_building={m: str(f["building_id"].iloc[0]) for m, f in frames.items()},
            validation=backtest,
        )

    def save(self, path: Path) -> None:
        """Persist the service."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: Path) -> ForecastService:
        """Load a service saved by :meth:`save`. Only load files you created yourself."""
        service = joblib.load(path)
        if not isinstance(service, ForecastService):
            raise ForecastError(f"{path} does not contain a trained forecast service.")
        return service

    # ----------------------------------------------------------------------------------------------

    def forecast(
        self,
        frames: dict[str, pd.DataFrame],
        horizon: str,
        *,
        scope: str = "district",
        scope_id: str | None = None,
        level: float = DEFAULT_LEVEL,
    ) -> pd.DataFrame:
        """Forecast the hours that follow the end of the data.

        Args:
            frames: History per meter, at least four weeks long.
            horizon: ``hour``, ``day`` or ``week``.
            scope: ``meter``, ``building`` or ``district``.
            scope_id: Meter or building id. Not needed for the district.
            level: Coverage of the prediction interval.

        Returns:
            Table with ``target_time``, ``predicted_l``, ``lower_l`` and ``upper_l``.
        """
        if horizon not in HORIZONS:
            raise ForecastError(f"Unknown horizon {horizon!r}. Choose from {sorted(HORIZONS)}.")
        meters = self._meters_in_scope(scope, scope_id)
        steps = HORIZONS[horizon]
        extended = {m: extend_frame(frames[m], steps) for m in meters if m in frames}
        if not extended:
            raise ForecastError("No data is available for the requested scope.")
        table = build_feature_table(extended, steps)
        origin = max(frame.index[-1] for frame in frames.values())
        future = table[(table.index > origin) & (table.index <= origin + pd.Timedelta(hours=steps))]
        predicted = pd.Series(self.models[horizon].predict(future), index=future.index)
        total = predicted.groupby(level=0).sum().sort_index()

        errors = self.errors(horizon, scope, scope_id)
        lower, upper = calibrate(errors, level).bounds(total.index, total.to_numpy())
        return pd.DataFrame(
            {
                "target_time": total.index,
                "predicted_l": total.to_numpy(),
                "lower_l": lower,
                "upper_l": upper,
            }
        )

    def errors(self, horizon: str, scope: str = "district", scope_id: str | None = None) -> pd.Series:
        """Return out-of-sample errors (actual minus predicted) for a scope, indexed by time."""
        rows = self.history(horizon, scope, scope_id)
        return (rows["actual"] - rows["predicted"]).dropna()

    def history(self, horizon: str, scope: str = "district", scope_id: str | None = None) -> pd.DataFrame:
        """Return out-of-sample predictions next to the actual use, summed over the scope."""
        meters = self._meters_in_scope(scope, scope_id)
        rows = self.calibration
        rows = rows[(rows["horizon"] == horizon) & rows["meter_id"].isin(meters)]
        totals = aggregate(rows)
        return totals.set_index("timestamp")[["actual", "predicted"]].sort_index()

    def _meters_in_scope(self, scope: str, scope_id: str | None) -> list[str]:
        if scope == "district":
            return list(self.meter_to_building)
        if scope == "building":
            meters = [m for m, b in self.meter_to_building.items() if b == scope_id]
        elif scope == "meter":
            meters = [m for m in self.meter_to_building if m == scope_id]
        else:
            raise ForecastError(f"Unknown scope {scope!r}. Choose meter, building or district.")
        if not meters:
            raise ForecastError(f"Unknown {scope} {scope_id!r}.")
        return meters


def extend_frame(frame: pd.DataFrame, hours: int) -> pd.DataFrame:
    """Append future rows with planned schedules and unknown measurements."""
    future_index = pd.date_range(
        frame.index[-1] + pd.Timedelta(hours=1), periods=hours, freq="h", name=frame.index.name
    )
    meter_id = str(frame["meter_id"].iloc[0])
    zone = ZONE_BY_METER.get(meter_id)
    future = pd.DataFrame(index=future_index, columns=frame.columns)
    for column in ("building_id", "building_type", "zone_id", "meter_id"):
        future[column] = frame[column].iloc[-1]
    future["meter_status"] = "missing"
    for column in ("consumption_l", "occupancy", "temperature_c", "humidity_pct"):
        future[column] = np.nan
    if zone is not None:
        future["irrigation_on"] = irrigation_schedule(zone.zone_id, future_index)
        future["cleaning_on"] = cleaning_schedule(zone.zone_id, future_index)
    else:
        # Unknown meters: repeat last week's schedule.
        for column in ("irrigation_on", "cleaning_on"):
            last_week = frame[column].reindex(future_index - pd.Timedelta(days=7)).fillna(0)
            future[column] = last_week.to_numpy(dtype=np.int8)
    future["event_flag"] = 0
    return pd.concat([frame, future.astype(frame.dtypes.to_dict())])
