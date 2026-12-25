"""Structural demand model: water use as a sum of non-negative, named drivers.

For one meter the expected use in hour ``t`` is

    expected(t) = base
                + occupancy(t) * rate[hour, day type]           people and routines
                + occupancy(t) * shape[hour, day type] * warmth(t) * b    extra use on hot days
                + cooling_degrees(t) * (c + d * dryness(t))     cooling towers
                + cleaning(t) * e + irrigation(t) * f           scheduled work

with every coefficient constrained to be non-negative. The coefficients are estimated from the meter
data by robust non-negative least squares. The model never sees the simulator's hidden parameters.

Because the model is additive, one fit answers four questions: where the water goes
(decomposition), why use changed (driver attribution), what is abnormal (residuals) and what would
happen under different conditions (what-if scenarios).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from ..data.calendar import DAY_TYPES, calendar_features
from ..data.district import ZONE_BY_METER, EndUse

#: Driver groups in display order.
GROUP_LABELS: dict[str, str] = {
    "occupancy": "Occupancy and routines",
    "warmth": "Hot-weather use per person",
    "cooling": "Cooling systems",
    "irrigation": "Irrigation schedule",
    "cleaning": "Cleaning schedule",
    "base": "Constant background flow",
}

COOLING_BASE_C = 20.0
WARMTH_BASE_C = 15.0
#: Upper bound for the extra use per person when it is 20 degrees warmer (assumption). Without a bound
#: the term would absorb cooling-tower use in zones that have both.
MAX_WARMTH_EFFECT = 0.15
MIN_TRAINING_HOURS = 7 * 24


class InsufficientDataError(ValueError):
    """Raised when there is too little history to fit a model."""


@dataclass(frozen=True)
class ModelSpec:
    """Which drivers exist for a meter, and how they are scaled."""

    kind: str
    has_occupancy: bool
    has_temperature: bool
    has_cooling: bool
    has_humidity: bool
    has_cleaning: bool
    has_irrigation: bool
    occupancy_scale: float
    #: Median occupancy by hour of week, used to bridge missing occupancy.
    occupancy_profile: np.ndarray
    day_types: tuple[str, ...]
    #: Relative size of the hot-weather effect by day type and hour. Heat scales what people do in
    #: that hour, so the effect is small at night. The shape is learned from the hourly rates.
    warmth_shape: np.ndarray | None = None


@dataclass
class DemandModel:
    """A fitted structural model for one meter."""

    meter_id: str
    spec: ModelSpec
    coefficients: np.ndarray
    column_groups: tuple[str, ...]
    sigma_floor: float
    sigma_slope: float
    training_hours: int
    r_squared: float
    mean_use_lph: float
    end_use_split: dict[str, float] = field(default_factory=dict)

    def contributions(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return liters per hour attributed to each driver group."""
        design, groups = _design_matrix(frame, self.spec)
        weighted = design * self.coefficients
        result = pd.DataFrame(0.0, index=frame.index, columns=list(GROUP_LABELS))
        for group in dict.fromkeys(groups):
            result[group] = weighted[:, [g == group for g in groups]].sum(axis=1)
        return result

    def expected(self, frame: pd.DataFrame) -> np.ndarray:
        """Return the expected use in liters per hour."""
        design, _ = _design_matrix(frame, self.spec)
        return design @ self.coefficients

    def sigma(self, expected: np.ndarray) -> np.ndarray:
        """Return the normal scatter around the expected use (one standard deviation)."""
        return self.sigma_floor + self.sigma_slope * np.asarray(expected, dtype=float)

    def night_scatter(self) -> float:
        """Scatter of the constant background flow, used as a floor for night-flow tests."""
        return self.sigma_floor


def _occupancy_profile(frame: pd.DataFrame) -> np.ndarray:
    hour_of_week = frame.index.day_of_week * 24 + frame.index.hour
    profile = frame["occupancy"].groupby(hour_of_week).median().reindex(range(168))
    overall = frame["occupancy"].median()
    return profile.fillna(overall if np.isfinite(overall) else 0.0).to_numpy(dtype=float)


def infer_spec(frame: pd.DataFrame, meter_id: str) -> ModelSpec:
    """Decide which drivers can be used, from the zone type and the available columns."""
    zone = ZONE_BY_METER.get(meter_id)
    kind = zone.kind if zone else "indoor"
    occupancy = frame["occupancy"]
    has_occupancy = bool(kind == "indoor" and occupancy.notna().mean() > 0.5 and occupancy.std() > 1e-6)
    has_temperature = bool(frame["temperature_c"].notna().mean() > 0.5)
    has_cooling = has_temperature and (zone is None or EndUse.COOLING in zone.end_uses)
    calendar = calendar_features(frame.index)
    counts = calendar["day_type"].value_counts()
    present = tuple(d for d in DAY_TYPES if counts.get(d, 0) >= 24 * (7 if d == "ramadan" else 2))
    scale = float(occupancy.quantile(0.95)) if has_occupancy else 1.0
    return ModelSpec(
        kind=kind,
        has_occupancy=has_occupancy,
        has_temperature=has_temperature,
        has_cooling=has_cooling and kind != "irrigation",
        has_humidity=bool(frame["humidity_pct"].notna().mean() > 0.5),
        has_cleaning=bool((frame["cleaning_on"] > 0).sum() >= 4),
        has_irrigation=bool((frame["irrigation_on"] > 0).sum() >= 4),
        occupancy_scale=max(scale, 1.0),
        occupancy_profile=_occupancy_profile(frame) if has_occupancy else np.zeros(168),
        day_types=present or ("workday",),
    )


def _known_day_types(day_type: np.ndarray, spec: ModelSpec) -> np.ndarray:
    """Position of each day type in the model. Unknown types borrow the closest known pattern."""
    fallback = "weekend" if "weekend" in spec.day_types else spec.day_types[0]
    result = np.full(len(day_type), spec.day_types.index(fallback))
    for number, name in enumerate(spec.day_types):
        result[day_type == name] = number
    return result


def _design_matrix(frame: pd.DataFrame, spec: ModelSpec) -> tuple[np.ndarray, tuple[str, ...]]:
    index = pd.DatetimeIndex(frame.index)
    n = len(index)
    columns: list[np.ndarray] = [np.ones(n)]
    groups: list[str] = ["base"]
    calendar = calendar_features(index)
    hour = calendar["hour"].to_numpy()

    temperature = None
    if spec.has_temperature:
        temperature = frame["temperature_c"].ffill().bfill().to_numpy(dtype=float)

    if spec.kind == "indoor":
        day_type = _known_day_types(calendar["day_type"].to_numpy(), spec)
        if spec.has_occupancy:
            typical = spec.occupancy_profile[calendar["dow"].to_numpy() * 24 + hour]
            people = frame["occupancy"].to_numpy(dtype=float)
            people = np.where(np.isfinite(people), people, typical) / spec.occupancy_scale
        else:
            people = np.ones(n)
        for number in range(len(spec.day_types)):
            in_type = day_type == number
            for h in range(24):
                columns.append(people * (in_type & (hour == h)))
                groups.append("occupancy")
        if spec.has_occupancy and temperature is not None:
            slow = pd.Series(temperature).rolling(24, min_periods=1).mean().to_numpy()
            warm = people * np.maximum(slow - WARMTH_BASE_C, 0.0) / 20.0
            if spec.warmth_shape is not None:
                warm = warm * spec.warmth_shape[day_type, hour]
            columns.append(warm)
            groups.append("warmth")

    if spec.has_cooling and temperature is not None:
        degrees = np.maximum(temperature - COOLING_BASE_C, 0.0) / 15.0
        operating = (hour >= 9) & (hour <= 22)
        columns += [degrees * operating, degrees * ~operating]
        groups += ["cooling", "cooling"]
        if spec.has_humidity:
            # Evaporative cooling uses more water in dry air.
            humidity = frame["humidity_pct"].ffill().bfill().to_numpy(dtype=float)
            columns.append(degrees * operating * (1.0 - humidity / 100.0))
            groups.append("cooling")
    if spec.has_cleaning:
        columns.append(frame["cleaning_on"].to_numpy(dtype=float))
        groups.append("cleaning")
    if spec.has_irrigation:
        columns.append(frame["irrigation_on"].to_numpy(dtype=float))
        groups.append("irrigation")
    return np.column_stack(columns), tuple(groups)


def _smoothness_rows(groups: tuple[str, ...], n_day_types: int, strength: float) -> np.ndarray:
    """Penalty rows that keep neighboring hourly rates similar (reduces noise)."""
    first = groups.index("occupancy")
    rows = []
    for d in range(n_day_types):
        for h in range(24):
            row = np.zeros(len(groups))
            row[first + d * 24 + h] = 1.0
            row[first + d * 24 + (h + 1) % 24] = -1.0
            rows.append(row * strength)
    return np.asarray(rows)


def _warmth_shape(coefficients: np.ndarray, groups: tuple[str, ...], n_day_types: int) -> np.ndarray:
    """Hourly rates per day type relative to their overall mean, kept away from zero."""
    first = groups.index("occupancy")
    rates = coefficients[first : first + 24 * n_day_types].reshape(n_day_types, 24)
    if rates.mean() <= 0:
        return np.ones_like(rates)
    return np.maximum(rates / rates.mean(), 0.05)


def _warmth_limit(coefficients: np.ndarray, groups: tuple[str, ...], spec: ModelSpec) -> float:
    """Largest plausible hot-weather coefficient, relative to the average hourly rate."""
    first = groups.index("occupancy")
    return MAX_WARMTH_EFFECT * float(coefficients[first : first + 24 * len(spec.day_types)].mean())


def _solve_non_negative(gram: np.ndarray, target: np.ndarray, fixed: tuple[int, float] | None = None) -> np.ndarray:
    """Solve the normal equations for non-negative coefficients, optionally with one of them fixed."""
    size = len(target)
    free = np.arange(size)
    result = np.zeros(size)
    if fixed is not None:
        column, value = fixed
        free = np.delete(free, column)
        result[column] = value
        target = target - gram[:, column] * value
    factor = np.linalg.cholesky(gram[np.ix_(free, free)]).T
    solution, _ = nnls(factor, np.linalg.solve(factor.T, target[free]), maxiter=20 * size)
    result[free] = solution
    return result


def fit_demand_model(
    frame: pd.DataFrame,
    meter_id: str,
    *,
    exclude: np.ndarray | None = None,
    half_life_days: float = 75.0,
    iterations: int = 4,
) -> DemandModel:
    """Fit the structural model to one meter's history.

    Args:
        frame: Time-indexed readings of a single meter.
        meter_id: Used to look up which end uses exist in the zone.
        exclude: Hours to ignore, for example earlier alerts.
        half_life_days: Older data counts less, so the model follows slow behavioral change.
        iterations: Robust re-weighting passes (Huber weights).
    """
    use = frame["consumption_l"].to_numpy(dtype=float)
    valid = np.isfinite(use)
    if exclude is not None:
        kept = valid & ~np.asarray(exclude, dtype=bool)
        if kept.sum() >= MIN_TRAINING_HOURS:
            valid = kept
    if valid.sum() < MIN_TRAINING_HOURS:
        raise InsufficientDataError(
            f"Meter {meter_id} has {int(valid.sum())} usable hours. At least {MIN_TRAINING_HOURS} are needed."
        )

    spec = infer_spec(frame, meter_id)
    design, groups = _design_matrix(frame, spec)
    x, y = design[valid], use[valid]
    age_days = (len(use) - 1 - np.flatnonzero(valid)) / 24.0
    decay = 0.5 ** (age_days / half_life_days)
    penalty = np.zeros((0, x.shape[1]))
    if "occupancy" in groups:
        penalty = _smoothness_rows(groups, len(spec.day_types), strength=0.02 * np.sqrt(decay.sum()))
    ridge = 1e-3 * np.sqrt(decay.sum()) * np.eye(x.shape[1])

    weights = decay.copy()
    coefficients = np.zeros(x.shape[1])
    floor, slope = 1.0, 0.1
    warmth_column = groups.index("warmth") if "warmth" in groups else None
    if warmth_column is not None:
        calendar = calendar_features(pd.DatetimeIndex(frame.index[valid]))
        slot = (_known_day_types(calendar["day_type"].to_numpy(), spec), calendar["hour"].to_numpy())
        plain_warmth = x[:, warmth_column].copy()
    for step in range(iterations):
        if warmth_column is not None and step > 0:
            shape = _warmth_shape(coefficients, groups, len(spec.day_types))
            spec = replace(spec, warmth_shape=shape)
            x[:, warmth_column] = plain_warmth * shape[slot]
        # Solve the weighted problem through its normal equations: fast for long histories.
        gram = (x * weights[:, None]).T @ x + penalty.T @ penalty + ridge.T @ ridge
        target = (x * weights[:, None]).T @ y
        coefficients = _solve_non_negative(gram, target)
        if warmth_column is not None:
            limit = _warmth_limit(coefficients, groups, spec)
            if coefficients[warmth_column] > limit:
                coefficients = _solve_non_negative(gram, target, fixed=(warmth_column, limit))
        fitted = x @ coefficients
        residual = y - fitted
        floor, slope = _fit_scatter(residual, fitted)
        standardized = np.abs(residual) / (floor + slope * fitted)
        weights = decay * np.minimum(1.0, 1.5 / np.maximum(standardized, 1e-9))

    fitted = x @ coefficients
    spread = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - float(np.sum((y - fitted) ** 2)) / spread if spread > 0 else 0.0
    zone = ZONE_BY_METER.get(meter_id)
    split = {k.value: v for k, v in zone.occupancy_split.items()} if zone else {EndUse.INDOOR.value: 1.0}
    return DemandModel(
        meter_id=meter_id,
        spec=spec,
        coefficients=coefficients,
        column_groups=groups,
        sigma_floor=floor,
        sigma_slope=slope,
        training_hours=int(valid.sum()),
        r_squared=r_squared,
        mean_use_lph=float(y.mean()),
        end_use_split=split,
    )


def _fit_scatter(residual: np.ndarray, fitted: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    """Fit ``sigma = floor + slope * fitted`` to the robust scatter in bins of similar use."""
    order = np.argsort(fitted, kind="stable")
    levels, scatters, sizes = [], [], []
    for part in np.array_split(order, n_bins):
        if len(part) < 10:
            continue
        centered = residual[part] - np.median(residual[part])
        levels.append(float(fitted[part].mean()))
        scatters.append(1.4826 * float(np.median(np.abs(centered))))
        sizes.append(len(part))
    minimum = max(0.004 * float(np.mean(np.abs(fitted))), 6.0)
    if len(levels) < 2:
        return max(1.4826 * float(np.median(np.abs(residual))), minimum), 0.01
    weight = np.sqrt(np.asarray(sizes, dtype=float))
    design = np.column_stack([np.ones(len(levels)), levels])
    (floor, slope), _ = nnls(design * weight[:, None], np.asarray(scatters) * weight)
    return max(float(floor), minimum), max(float(slope), 0.01)


def decompose(model: DemandModel, frame: pd.DataFrame) -> pd.Series:
    """Estimate liters by end use over the hours in ``frame`` that have a reading.

    Occupancy-driven use cannot be split between restrooms, kitchens and other fixtures from one
    meter, so the split uses the assumed shares of the zone. Constant flow counts as unknown, except on a
    meter that serves only a cooling plant, which never stops. The result is always an *estimate*.
    """
    measured_mask = frame["consumption_l"].notna().to_numpy()
    observed = frame.loc[measured_mask]
    totals = pd.Series(0.0, index=[use.value for use in EndUse])
    if observed.empty:
        return totals
    parts = model.contributions(observed).sum()
    people = parts["occupancy"] + parts["warmth"]
    for end_use, share in model.end_use_split.items():
        totals[end_use] += people * share
    if not model.end_use_split:
        totals[EndUse.UNKNOWN.value] += people
    totals[EndUse.COOLING.value] += parts["cooling"]
    if model.spec.kind == "cooling":
        totals[EndUse.COOLING.value] += parts["base"]
    totals[EndUse.CLEANING.value] += parts["cleaning"]
    totals[EndUse.IRRIGATION.value] += parts["irrigation"]

    measured = float(observed["consumption_l"].sum())
    explained = float(totals.sum())
    if explained > measured > 0:
        totals *= measured / explained
    totals[EndUse.UNKNOWN.value] += max(measured - explained, 0.0)
    return totals


@dataclass(frozen=True)
class ChangeExplanation:
    """Additive explanation of a change in average daily use between two periods."""

    reference_l_per_day: float
    current_l_per_day: float
    #: Change in liters per day attributed to each driver group, plus ``unexplained``.
    drivers: dict[str, float]

    @property
    def change_l_per_day(self) -> float:
        """Total change in average daily use."""
        return self.current_l_per_day - self.reference_l_per_day

    @property
    def main_driver(self) -> str:
        """Driver with the largest contribution in the direction of the change."""
        sign = 1.0 if self.change_l_per_day >= 0 else -1.0
        return max(self.drivers, key=lambda name: sign * self.drivers[name])


def explain_change(model: DemandModel, reference: pd.DataFrame, current: pd.DataFrame) -> ChangeExplanation:
    """Attribute the difference in use between two periods to the drivers.

    The attribution is exact: driver contributions plus the unexplained part add up to the measured
    change. Missing readings are bridged with the expected value, so they contribute nothing.
    """
    if reference.empty or current.empty:
        raise ValueError("Both periods need at least one hour of data.")

    def summarize(frame: pd.DataFrame) -> tuple[float, pd.Series, float]:
        parts = model.contributions(frame)
        expected = parts.sum(axis=1).to_numpy()
        measured = frame["consumption_l"].to_numpy(dtype=float)
        measured = np.where(np.isfinite(measured), measured, expected)
        return 24 * measured.mean(), 24 * parts.mean(), 24 * float((measured - expected).mean())

    ref_total, ref_parts, ref_residual = summarize(reference)
    cur_total, cur_parts, cur_residual = summarize(current)
    drivers = {group: float(cur_parts[group] - ref_parts[group]) for group in GROUP_LABELS if group != "base"}
    drivers["unexplained"] = cur_residual - ref_residual
    return ChangeExplanation(ref_total, cur_total, drivers)
