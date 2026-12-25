"""Per-meter context for detection: expected use, residuals and typical behavior.

Everything here is *causal*. The value stored for hour ``t`` depends only on data up to ``t`` (or on a
model fitted before ``t``), so results on historical data are what an operator would have seen live.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.calendar import calendar_features
from ..data.district import ZONE_BY_METER, Zone
from ..explainability.demand_model import (
    GROUP_LABELS,
    DemandModel,
    InsufficientDataError,
    fit_demand_model,
)

HOURS_PER_WEEK = 168
MIN_DETECTION_DAYS = 14


@dataclass(frozen=True)
class DetectionConfig:
    """Thresholds of the detection pipeline.

    The defaults were chosen on development datasets (seeds 1 to 6). The published scores come from
    different, held-out seeds.
    """

    commissioning_days: int = 56
    refit_days: int = 7
    #: Hours in which buildings are normally quiet.
    quiet_hours: tuple[int, ...] = (1, 2, 3, 4)

    # Rules
    missing_hours: int = 3
    stuck_hours: int = 6
    night_hours: int = 3
    night_min_excess_lph: float = 120.0
    night_relative_excess: float = 0.30
    night_sigmas: float = 1.6
    off_schedule_hours: int = 2
    off_schedule_min_lph: float = 100.0
    low_occupancy_share: float = 0.30
    low_occupancy_hours: int = 4

    # Statistical detectors
    spike_sigmas: float = 4.0
    spike_hours: int = 2
    spike_min_excess_lph: float = 250.0
    spike_relative_excess: float = 0.20
    cusum_slack: float = 0.5
    cusum_threshold: float = 8.0
    #: Smallest leak worth an alert: an absolute flow and a share of the meter's mean use.
    smallest_leak_lph: float = 120.0
    smallest_leak_share: float = 0.04

    # Isolation Forest
    forest_trees: int = 100
    forest_quantile: float = 0.995
    forest_hours: int = 3
    #: The forest supports other detectors. On its own it needs a longer signal to raise an alert.
    forest_alone_hours: int = 8

    # Explainable demand
    unusual_ratio: float = 1.30
    occupancy_ratio: float = 1.25
    explained_hours: int = 3

    # Incident building
    merge_gap_hours: int = 36
    sensor_merge_gap_hours: int = 6

    #: Tolerance factor while a routine (such as Ramadan) has not been observed for a week.
    unseen_routine_factor: float = 2.5


@dataclass
class MeterContext:
    """Arrays describing one meter, aligned with ``frame``."""

    meter_id: str
    zone: Zone | None
    frame: pd.DataFrame
    config: DetectionConfig
    commissioning_hours: int
    use: np.ndarray
    expected: np.ndarray
    sigma: np.ndarray
    contributions: pd.DataFrame
    typical_use: np.ndarray
    typical_occupancy: np.ndarray
    #: Median quiet-hour excess of recent normal nights (removes systematic model error).
    usual_excess: np.ndarray
    unseen_routine: np.ndarray
    model: DemandModel
    #: Hours already attributed to an alert. They are ignored when baselines are updated.
    flagged: np.ndarray
    leak_probability: np.ndarray
    #: Usual night-to-night variation in units of the hourly scatter (latest estimate).
    night_scatter: float = 1.0
    #: Arrays that never change, computed once.
    hour: np.ndarray = field(init=False)
    quiet: np.ndarray = field(init=False)
    occupancy: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.hour = np.asarray(self.index.hour)
        self.occupancy = self.frame["occupancy"].to_numpy(dtype=float)
        idle = (self.frame["irrigation_on"].to_numpy() == 0) & (self.frame["cleaning_on"].to_numpy() == 0)
        # An irrigation line should be dry whenever no cycle is scheduled. Buildings are quiet at night.
        self.quiet = idle if self.is_irrigation else idle & np.isin(self.hour, self.config.quiet_hours)

    @property
    def index(self) -> pd.DatetimeIndex:
        """Timestamps."""
        return pd.DatetimeIndex(self.frame.index)

    @property
    def is_irrigation(self) -> bool:
        """True for irrigation meters."""
        return self.zone is not None and self.zone.is_irrigation

    @property
    def excess(self) -> np.ndarray:
        """Use above the expectation in liters per hour."""
        return self.use - self.expected

    @property
    def z(self) -> np.ndarray:
        """Excess in units of the normal scatter."""
        return self.excess / self.sigma

    @property
    def off_schedule_limit(self) -> float:
        """Flow above which an idle irrigation line is considered to be running."""
        design = self.zone.design_flow_lph if self.zone else 0.0
        return max(self.config.off_schedule_min_lph, 0.01 * design)

    @property
    def full_cycle_flow(self) -> float:
        """Flow that indicates a complete irrigation cycle rather than a passing valve."""
        return 0.4 * self.zone.design_flow_lph if self.is_irrigation and self.zone else np.inf


def commissioning_hours(n_hours: int, config: DetectionConfig) -> int:
    """Length of the learning period: eight weeks, shorter for short uploads."""
    days = n_hours / 24
    return int(min(config.commissioning_days, max(MIN_DETECTION_DAYS, days / 3)) * 24)


def update_typical(context: MeterContext, start: int, stop: int, weeks: int = 6) -> None:
    """Store the median of the same hour in the previous weeks for the block ``start:stop``."""
    clean_use = np.where(context.flagged, np.nan, context.use)
    for source, target in ((clean_use, context.typical_use), (context.occupancy, context.typical_occupancy)):
        stack = np.full((weeks, stop - start), np.nan)
        for week in range(1, weeks + 1):
            lag = week * HOURS_PER_WEEK
            first = max(start, lag)
            if first < stop:
                stack[week - 1, first - start :] = source[first - lag : stop - lag]
        known = np.isfinite(stack).any(axis=0)
        block = np.full(stop - start, np.nan)
        block[known] = np.nanmedian(stack[:, known], axis=0)
        target[start:stop] = block


def initial_context(meter_id: str, frame: pd.DataFrame, config: DetectionConfig) -> MeterContext:
    """Fit the first model on the commissioning period and allocate the arrays."""
    n = len(frame)
    if n < MIN_DETECTION_DAYS * 24:
        raise InsufficientDataError(
            f"Meter {meter_id} has {n / 24:.0f} days of data. Detection needs at least {MIN_DETECTION_DAYS} days."
        )
    start = commissioning_hours(n, config)
    head = frame.iloc[:start]
    model = fit_demand_model(head, meter_id)
    expected = np.full(n, np.nan)
    sigma = np.full(n, np.nan)
    expected[:start] = model.expected(head)
    sigma[:start] = model.sigma(expected[:start])
    parts = np.zeros((n, len(GROUP_LABELS)))
    parts[:start] = model.contributions(head).to_numpy()
    return MeterContext(
        meter_id=meter_id,
        zone=ZONE_BY_METER.get(meter_id),
        frame=frame,
        config=config,
        commissioning_hours=start,
        use=frame["consumption_l"].to_numpy(dtype=float),
        expected=expected,
        sigma=sigma,
        contributions=pd.DataFrame(parts, index=frame.index, columns=list(GROUP_LABELS)),
        typical_use=np.full(n, np.nan),
        typical_occupancy=np.full(n, np.nan),
        usual_excess=np.zeros(n),
        unseen_routine=np.zeros(n, dtype=bool),
        model=model,
        flagged=np.zeros(n, dtype=bool),
        leak_probability=np.full(n, np.nan),
    )


def extend_expectation(context: MeterContext, start: int, stop: int) -> None:
    """Refit the model on data before ``start`` and predict the block ``start:stop`` in place."""
    frame, config = context.frame, context.config
    history = frame.iloc[:start]
    context.model = fit_demand_model(history, context.meter_id, exclude=context.flagged[:start], iterations=3)
    # Slow temperature effects need the hours just before the block.
    lead = min(start, 48)
    block = frame.iloc[start - lead : stop]
    parts = context.model.contributions(block).to_numpy()[lead:]
    expected = parts.sum(axis=1)
    sigma = context.model.sigma(expected)
    if context.model.spec.kind == "indoor":
        # Until a new routine has been observed for a week, widen the tolerance.
        day_types = calendar_features(pd.DatetimeIndex(frame.index[start:stop]))["day_type"].to_numpy()
        unseen = ~np.isin(day_types, context.model.spec.day_types)
        sigma = np.where(unseen, sigma * config.unseen_routine_factor, sigma)
        context.unseen_routine[start:stop] = unseen
    context.expected[start:stop] = expected
    context.sigma[start:stop] = sigma
    context.contributions.iloc[start:stop] = parts
    update_typical(context, start, stop)
