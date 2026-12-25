"""Turn raw detections into incidents: merge, measure, classify and rate them.

Every incident gets one of five classes:

* ``confirmed_leak``: only after a recorded on-site inspection, never from data alone
* ``possible_leak``: continuous or unexplained flow that is consistent with a leak
* ``operational_fault``: water is used at the wrong time or in unusual amounts, but it stops at night
* ``sensor_anomaly``: the meter, not the water system, is the problem
* ``explainable_usage``: unusual use that known drivers explain
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import detections as d
from .context import MeterContext
from .detections import Detection
from .rules import night_limit

CONFIRMED_LEAK = "confirmed_leak"
POSSIBLE_LEAK = "possible_leak"
OPERATIONAL_FAULT = "operational_fault"
SENSOR_ANOMALY = "sensor_anomaly"
EXPLAINABLE = "explainable_usage"

CLASS_LABELS: dict[str, str] = {
    CONFIRMED_LEAK: "Confirmed leak",
    POSSIBLE_LEAK: "Possible leak",
    OPERATIONAL_FAULT: "Operational issue",
    SENSOR_ANOMALY: "Sensor anomaly",
    EXPLAINABLE: "Unusual but explainable",
}

#: Classes that ask somebody to act.
ACTIONABLE_CLASSES = frozenset({CONFIRMED_LEAK, POSSIBLE_LEAK, OPERATIONAL_FAULT, SENSOR_ANOMALY})

RISING_FLOW = "rising_night_flow"
CONTINUOUS_FLOW = "continuous_flow"
SUDDEN_FLOW = "sudden_high_flow"
VALVE_PASSING = "valve_passing"
OFF_SCHEDULE_CYCLE = "irrigation_off_schedule"
UNUSUAL_CYCLE = "irrigation_flow_high"
UNUSUAL_DAYTIME = "unusual_daytime_use"
DATA_GAP = "data_gap"
STUCK_METER = "stuck_meter"
ZERO_READING = "zero_reading"
HIGH_OCCUPANCY = "high_occupancy"
NEW_ROUTINE = "new_routine"

CAUSE_LABELS: dict[str, str] = {
    RISING_FLOW: "Slowly rising night flow",
    CONTINUOUS_FLOW: "Continuous flow",
    SUDDEN_FLOW: "Sudden high flow",
    VALVE_PASSING: "Irrigation valve not closing",
    OFF_SCHEDULE_CYCLE: "Irrigation outside the schedule",
    UNUSUAL_CYCLE: "High flow during irrigation",
    UNUSUAL_DAYTIME: "Unexplained daytime use",
    DATA_GAP: "Missing meter data",
    STUCK_METER: "Stuck meter reading",
    ZERO_READING: "Meter reads zero",
    HIGH_OCCUPANCY: "More people than usual",
    NEW_ROUTINE: "New daily routine",
}

CAUSE_CLASS: dict[str, str] = {
    RISING_FLOW: POSSIBLE_LEAK,
    CONTINUOUS_FLOW: POSSIBLE_LEAK,
    SUDDEN_FLOW: POSSIBLE_LEAK,
    VALVE_PASSING: POSSIBLE_LEAK,
    OFF_SCHEDULE_CYCLE: OPERATIONAL_FAULT,
    UNUSUAL_CYCLE: OPERATIONAL_FAULT,
    UNUSUAL_DAYTIME: OPERATIONAL_FAULT,
    DATA_GAP: SENSOR_ANOMALY,
    STUCK_METER: SENSOR_ANOMALY,
    ZERO_READING: SENSOR_ANOMALY,
    HIGH_OCCUPANCY: EXPLAINABLE,
    NEW_ROUTINE: EXPLAINABLE,
}


@dataclass
class Measurements:
    """Numbers behind an incident. All of them come from the meter, the schedules or the model."""

    #: Typical abnormal flow now (last nights) in liters per hour.
    flow_lph: float = 0.0
    liters_per_day: float = 0.0
    total_liters: float = 0.0
    measured_lph: float = float("nan")
    expected_lph: float = float("nan")
    first_flow_lph: float = float("nan")
    abnormal_hours: int = 0
    nights: int = 0
    people: float = float("nan")
    typical_people: float = float("nan")
    active_hours_of_day: tuple[int, ...] = ()
    hours_per_day: float = float("nan")
    frozen_value: float = float("nan")
    #: Other buildings with the same kind of incident at the same time.
    peers: int = 0


@dataclass
class Incident:
    """One explained alert."""

    meter_id: str
    zone_id: str
    building_id: str
    classification: str
    cause: str
    severity: str
    status: str
    start_time: pd.Timestamp
    detected_at: pd.Timestamp
    end_time: pd.Timestamp
    duration_h: float
    abnormal_flow_lph: float
    abnormal_l_per_day: float
    abnormal_total_l: float
    leak_probability: float | None
    confidence: str
    methods: list[str]
    title: str = ""
    explanation: str = ""
    evidence: list[dict[str, str]] = field(default_factory=list)
    recommended_action: str = ""
    anomaly_id: str = ""
    #: Row numbers in the meter frame (for charts and scoring).
    first: int = 0
    last: int = 0
    #: Every hour at which a detector raised or renewed the alert.
    signals: list[int] = field(default_factory=list)
    measurements: Measurements = field(default_factory=Measurements)

    @property
    def is_actionable(self) -> bool:
        """True if somebody should do something about it."""
        return self.classification in ACTIONABLE_CLASSES


@dataclass
class _Group:
    """Detections that belong together. ``first`` and ``last`` can be refined after merging."""

    detections: list[Detection]
    first: int = field(init=False)
    last: int = field(init=False)

    def __post_init__(self) -> None:
        self.first = min(item.first for item in self.detections)
        self.last = max(item.last for item in self.detections)

    def add(self, item: Detection) -> None:
        self.detections.append(item)
        self.first = min(self.first, item.first)
        self.last = max(self.last, item.last)

    @property
    def detected(self) -> int:
        return max(min(item.detected for item in self.detections), self.first)

    @property
    def methods(self) -> list[str]:
        return list(dict.fromkeys(item.method for item in sorted(self.detections, key=lambda x: x.detected)))

    def mask(self, length: int, methods: Iterable[str] | None = None) -> np.ndarray:
        """Hours covered by the detections of the given methods."""
        chosen = None if methods is None else set(methods)
        result = np.zeros(length, dtype=bool)
        for item in self.detections:
            if chosen is None or item.method in chosen:
                result[item.first : item.last + 1] = True
        return result


def _merge(items: list[Detection], gap: int) -> list[_Group]:
    groups: list[_Group] = []
    for item in sorted(items, key=lambda x: (x.first, x.last)):
        if groups and item.first - groups[-1].last <= gap:
            groups[-1].add(item)
        else:
            groups.append(_Group([item]))
    return groups


def build_incidents(context: MeterContext, found: list[Detection]) -> list[Incident]:
    """Merge detections of one meter into classified incidents (texts are added separately)."""
    config = context.config
    start = context.commissioning_hours
    sensor = [x for x in found if x.method in d.SENSOR_METHODS and x.last >= start]
    faulty = np.zeros(len(context.use), dtype=bool)
    for item in sensor:
        faulty[item.first : item.last + 1] = True
    # High "flow" during a sensor fault is part of the fault. Continuous alerts only touch it briefly.
    flow = [x for x in found if x.method in d.FLOW_METHODS and faulty[x.first : x.last + 1].mean() < 0.5]
    explained = [x for x in found if x.method == d.EXPLAINED]
    incidents = [_sensor_incident(context, group) for group in _merge(sensor, config.sensor_merge_gap_hours)]
    flow_groups = _merge(flow, config.merge_gap_hours)
    incidents += [_flow_incident(context, group) for group in flow_groups]
    covered = np.zeros(len(context.use), dtype=bool)
    for group in flow_groups:
        covered[group.first : group.last + 1] = True
    quiet_explained = [x for x in explained if not covered[x.first : x.last + 1].any()]
    incidents += [_explained_incident(context, group) for group in _merge(quiet_explained, config.merge_gap_hours)]
    return sorted(incidents, key=lambda x: (x.start_time, x.cause))


# --------------------------------------------------------------------------------------------------
# Sensor problems
# --------------------------------------------------------------------------------------------------


def _sensor_incident(context: MeterContext, group: _Group) -> Incident:
    first, last = group.first, group.last
    missing = not np.isfinite(context.use[first : last + 1]).all()
    value = float(np.nanmedian(context.use[first : last + 1])) if not missing else float("nan")
    cause = DATA_GAP if d.MISSING in group.methods else (ZERO_READING if value == 0 else STUCK_METER)
    hours = last - first + 1
    numbers = Measurements(abnormal_hours=hours, frozen_value=value)
    numbers.expected_lph = float(np.nanmean(context.expected[first : last + 1]))
    severity = "high" if hours >= 48 else "medium" if hours >= 12 else "low"
    active = last >= len(context.use) - 2
    return _incident(context, group, cause, severity, active, numbers, confidence="high", probability=None)


# --------------------------------------------------------------------------------------------------
# Abnormal flow
# --------------------------------------------------------------------------------------------------


def _flow_incident(context: MeterContext, group: _Group) -> Incident:
    if context.is_irrigation:
        cause, numbers = _measure_irrigation(context, group)
    else:
        cause, numbers = _measure_indoor(context, group)
    active = _still_active(context, group, cause)
    if active and cause in (RISING_FLOW, CONTINUOUS_FLOW):
        # The flow has not stopped, so count the hours since the last night as well.
        extra = len(context.use) - 1 - group.last
        numbers.total_liters += numbers.flow_lph * extra
    probability = float(np.nanmax(context.leak_probability[group.detected : group.last + 1]))
    if CAUSE_CLASS[cause] != POSSIBLE_LEAK:
        probability = None
    return _incident(
        context,
        group,
        cause,
        _severity(cause, numbers),
        active,
        numbers,
        confidence=_confidence(group, numbers),
        probability=probability,
    )


def _measure_irrigation(context: MeterContext, group: _Group) -> tuple[str, Measurements]:
    # The CUSUM chart works on whole days. The schedule rule knows the exact hours.
    exact = [x for x in group.detections if x.method != d.CUSUM]
    if exact:
        group.first, group.last = min(x.first for x in exact), max(x.last for x in exact)
    span = slice(group.first, group.last + 1)
    use = context.use[span]
    idle = context.frame["irrigation_on"].to_numpy()[span] == 0
    running = idle & np.isfinite(use) & (use > context.off_schedule_limit)
    numbers = Measurements(expected_lph=0.0)
    if not running.any():
        # Flow was only unusual while a cycle was scheduled.
        z_hours = np.nan_to_num(context.z[span]) > context.config.spike_sigmas
        chosen = z_hours if z_hours.any() else np.isfinite(use)
        numbers.measured_lph = float(np.nanmedian(use[chosen]))
        numbers.expected_lph = float(np.nanmedian(context.expected[span][chosen]))
        numbers.flow_lph = max(numbers.measured_lph - numbers.expected_lph, 0.0)
        numbers.abnormal_hours = int(chosen.sum())
        numbers.total_liters = numbers.flow_lph * numbers.abnormal_hours
        numbers.liters_per_day = numbers.total_liters / max((group.last - group.first + 1) / 24, 1.0)
        return UNUSUAL_CYCLE, numbers

    flow = use[running]
    # Judge by the recent past, because a valve can get worse.
    recent = flow[-72:]
    numbers.flow_lph = float(np.median(recent))
    numbers.measured_lph = numbers.flow_lph
    numbers.abnormal_hours = int(running.sum())
    numbers.total_liters = float(flow.sum())
    full_cycle = numbers.flow_lph >= context.full_cycle_flow
    hours = context.hour[span][running]
    if full_cycle:
        days = max(pd.DatetimeIndex(context.index[span][running]).normalize().nunique(), 1)
        numbers.hours_per_day = numbers.abnormal_hours / days
        numbers.active_hours_of_day = tuple(sorted({int(h) for h in hours}))
        numbers.liters_per_day = numbers.total_liters / days
        return OFF_SCHEDULE_CYCLE, numbers
    window = slice(max(group.first, group.last - 167), group.last + 1)
    scheduled = context.frame["irrigation_on"].to_numpy()[window]
    numbers.hours_per_day = (
        float(24 * np.mean(scheduled == 0))
        if len(scheduled) >= 24
        else 24.0 - float(context.frame["irrigation_on"].to_numpy()[max(group.last - 23, 0) : group.last + 1].sum())
    )
    numbers.liters_per_day = numbers.flow_lph * numbers.hours_per_day
    return VALVE_PASSING, numbers


def _night_table(context: MeterContext, first: int, last: int) -> pd.DataFrame:
    """Mean measured, expected and excess night flow for every night between two hours."""
    positions = first + np.flatnonzero(context.quiet[first : last + 1])
    positions = positions[np.isfinite(context.use[positions])]
    columns = ["measured", "expected", "excess", "position", "first", "last", "hours"]
    if len(positions) == 0:
        return pd.DataFrame(columns=columns, dtype=float)
    expected = context.expected[positions] + context.usual_excess[positions]
    table = pd.DataFrame(
        {
            "night": context.index[positions].normalize(),
            "measured": context.use[positions],
            "expected": expected,
            "excess": context.use[positions] - expected,
            "position": positions,
        }
    )
    grouped = table.groupby("night")
    result = grouped.mean()
    result["first"] = grouped["position"].min()
    result["last"] = grouped["position"].max()
    result["hours"] = grouped.size()
    return result.loc[result["hours"] >= 2, columns]


def _trim_to_flow(group: _Group, nights: pd.DataFrame) -> pd.DataFrame:
    """Move the edges of the alert to the nights on which flow really was high.

    The CUSUM chart signals late and stops late. Starting from the highest night, the alert extends in both
    directions for as long as the smoothed excess stays above 30 percent of the peak.
    """
    if nights.empty or d.CUSUM not in group.methods:
        return nights
    smooth = nights["excess"].rolling(3, min_periods=1, center=True).mean().to_numpy()
    top = int(np.argmax(smooth))
    high = smooth >= 0.3 * smooth[top]
    low, up = top, top
    while low > 0 and high[low - 1]:
        low -= 1
    while up < len(high) - 1 and high[up + 1]:
        up += 1
    kept = nights.iloc[low : up + 1]
    exact = [x for x in group.detections if x.method != d.CUSUM]
    first = int(kept["first"].iloc[0])
    last = max(int(kept["last"].iloc[-1]), min(x.detected for x in group.detections))
    group.first = min([first, *(x.first for x in exact)])
    group.last = max([last, *(x.last for x in exact)])
    return nights[(nights["first"] >= group.first) & (nights["last"] <= group.last)]


def _measure_indoor(context: MeterContext, group: _Group) -> tuple[str, Measurements]:
    n = len(context.use)
    numbers = Measurements()
    methods = set(group.methods)
    night_methods = {d.NIGHT_FLOW, d.CUSUM} & methods
    nights = _night_table(context, group.first, group.last)
    new_routine = bool(context.unseen_routine[group.detected])
    nights = _trim_to_flow(group, nights)
    numbers.nights = len(nights)
    first, last = group.first, group.last
    span_hours = last - first + 1

    abrupt = group.mask(n, (d.SPIKE, d.LOW_OCCUPANCY, d.FOREST))
    marked = np.flatnonzero(abrupt & np.isfinite(context.use))
    if len(marked):
        numbers.people = _mean(context.occupancy[marked])
        numbers.typical_people = _mean(context.typical_occupancy[marked])

    if new_routine:
        learned = int(np.flatnonzero(context.unseen_routine[: last + 1])[-1]) + 1
        if last - learned < 14 * 24:
            _fill_from_nights(context, nights, numbers, span_hours)
            return NEW_ROUTINE, numbers
        # Still high two weeks after the routine was learned: judge only the time since then.
        group.first = learned
        nights = nights[nights["first"] >= learned]
        numbers.nights = len(nights)
        span_hours = last - learned + 1

    crowded = numbers.people > context.config.occupancy_ratio * max(numbers.typical_people, 1.0)
    if not night_methods and crowded and d.LOW_OCCUPANCY not in methods:
        _fill_from_hours(context, marked, numbers)
        return HIGH_OCCUPANCY, numbers

    if len(marked) and span_hours <= 72:
        level = float(np.nanmedian(context.excess[marked]))
        night_level = float(nights["excess"].max()) if len(nights) else 0.0
        if level >= 500 or not night_methods or night_level < 0.5 * level:
            _fill_from_hours(context, marked, numbers)
            return SUDDEN_FLOW, numbers
    if len(marked) and not night_methods:
        # Repeated high use that stops every night does not behave like a leak.
        _fill_from_hours(context, marked, numbers)
        numbers.liters_per_day = numbers.total_liters / max(span_hours / 24, 1.0)
        return UNUSUAL_DAYTIME, numbers

    _fill_from_nights(context, nights, numbers, span_hours)
    if len(nights) >= 5:
        edge = max(len(nights) // 4, 2)
        numbers.first_flow_lph = max(float(nights["excess"].iloc[:edge].mean()), 0.0)
        peak = float(nights["excess"].rolling(3, min_periods=1).mean().max())
        if numbers.first_flow_lph < 0.6 * peak:
            return RISING_FLOW, numbers
    return CONTINUOUS_FLOW, numbers


def _mean(values: np.ndarray) -> float:
    return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")


def _fill_from_hours(context: MeterContext, positions: np.ndarray, numbers: Measurements) -> None:
    """Measure a short event from its flagged hours."""
    if len(positions) == 0:
        return
    excess = context.excess[positions]
    numbers.flow_lph = max(float(np.median(excess)), 0.0)
    numbers.measured_lph = float(np.mean(context.use[positions]))
    numbers.expected_lph = float(np.mean(context.expected[positions]))
    numbers.abnormal_hours = len(positions)
    numbers.total_liters = max(float(excess.sum()), 0.0)
    # The rate that would apply if the flow continued all day.
    numbers.liters_per_day = 24.0 * numbers.flow_lph


def _fill_from_nights(context: MeterContext, nights: pd.DataFrame, numbers: Measurements, span_hours: int) -> None:
    """Measure a continuous flow from its night excess, when other use is lowest."""
    if nights.empty:
        return
    # Flow of the last three nights. If the flow has already dropped, use the highest three-night mean.
    smooth = nights[["measured", "expected", "excess"]].rolling(3, min_periods=1).mean()
    row = smooth.iloc[-1]
    if row["excess"] < 0.6 * smooth["excess"].max():
        row = smooth.loc[smooth["excess"].idxmax()]
    numbers.flow_lph = max(float(row["excess"]), 0.0)
    numbers.measured_lph = float(row["measured"])
    numbers.expected_lph = float(row["expected"])
    numbers.liters_per_day = 24.0 * numbers.flow_lph
    numbers.abnormal_hours = span_hours
    # Interpolate between nights, because a leak also runs during the day.
    hours = np.arange(span_hours) + float(nights["first"].iloc[0])
    flow = np.interp(hours, nights["position"].to_numpy(), nights["excess"].clip(lower=0).to_numpy())
    numbers.total_liters = float(flow.sum())
    positions = nights["position"].astype(int).to_numpy()
    numbers.people = _mean(context.occupancy[positions])
    numbers.typical_people = _mean(context.typical_occupancy[positions])


def _still_active(context: MeterContext, group: _Group, cause: str) -> bool:
    """True if nothing since the last flagged hour shows that flow is back to normal."""
    n = len(context.use)
    after = np.arange(group.last + 1, n)
    if len(after) > context.config.merge_gap_hours:
        return False
    use = context.use[after]
    known = np.isfinite(use)
    if cause == OFF_SCHEDULE_CYCLE:
        return True
    if cause == VALVE_PASSING:
        idle = context.frame["irrigation_on"].to_numpy()[after] == 0
        return bool((idle & known & (use <= context.off_schedule_limit)).sum() < 3)
    if cause in (RISING_FLOW, CONTINUOUS_FLOW, NEW_ROUTINE):
        quiet = context.quiet[after] & known
        calm = context.excess[after] - context.usual_excess[after] < 0.5 * night_limit(context, group.last + 1, n)
        return bool((quiet & calm).sum() < 3)
    return bool((known & (context.z[after] < 2.0)).sum() < 3)


def _severity(cause: str, numbers: Measurements) -> str:
    if CAUSE_CLASS[cause] == EXPLAINABLE:
        return "low"
    per_day = numbers.liters_per_day
    if cause == SUDDEN_FLOW:
        # A short event is rated by its flow, because it could have continued.
        return "critical" if per_day >= 60_000 else "high" if per_day >= 20_000 else "medium"
    if per_day >= 20_000:
        return "critical"
    if per_day >= 6_000:
        return "high"
    return "medium" if per_day >= 2_500 else "low"


def _confidence(group: _Group, numbers: Measurements) -> str:
    families = {d.METHOD_FAMILY[name] for name in group.methods}
    hours = group.last - group.first + 1
    if len(families) >= 2 and hours >= 6:
        return "high"
    return "medium" if len(families) >= 2 or hours >= 12 else "low"


# --------------------------------------------------------------------------------------------------
# Explained use
# --------------------------------------------------------------------------------------------------


def _explained_incident(context: MeterContext, group: _Group) -> Incident:
    positions = np.flatnonzero(group.mask(len(context.use)) & np.isfinite(context.use))
    numbers = Measurements(abnormal_hours=len(positions))
    numbers.measured_lph = float(np.mean(context.use[positions]))
    numbers.expected_lph = float(np.nanmean(context.typical_use[positions]))
    numbers.people = float(np.nanmean(context.occupancy[positions]))
    numbers.typical_people = float(np.nanmean(context.typical_occupancy[positions]))
    active = len(context.use) - 1 - group.last <= 14
    return _incident(context, group, HIGH_OCCUPANCY, "low", active, numbers, confidence="high", probability=None)


def _incident(
    context: MeterContext,
    group: _Group,
    cause: str,
    severity: str,
    active: bool,
    numbers: Measurements,
    *,
    confidence: str,
    probability: float | None,
) -> Incident:
    index = context.index
    first, last = group.first, len(index) - 1 if active else group.last
    hour = pd.Timedelta(hours=1)
    zone = context.zone
    abnormal = CAUSE_CLASS[cause] in (POSSIBLE_LEAK, OPERATIONAL_FAULT)
    return Incident(
        meter_id=context.meter_id,
        zone_id=zone.zone_id if zone else context.meter_id,
        building_id=zone.building_id if zone else str(context.frame["building_id"].iloc[0]),
        classification=CAUSE_CLASS[cause],
        cause=cause,
        severity=severity,
        status="active" if active else "resolved",
        start_time=index[first],
        detected_at=index[group.detected] + hour,
        end_time=index[last] + hour,
        duration_h=float(last - first + 1),
        abnormal_flow_lph=numbers.flow_lph if abnormal else 0.0,
        abnormal_l_per_day=numbers.liters_per_day if abnormal else 0.0,
        abnormal_total_l=numbers.total_liters if abnormal else 0.0,
        leak_probability=probability,
        confidence=confidence,
        methods=group.methods,
        first=first,
        last=group.last,
        signals=sorted({item.detected for item in group.detections}),
        measurements=numbers,
    )
