"""Detection quality on simulated districts that were never used for tuning, with ablations and calibration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..anomaly_detection import SENSOR_ANOMALY, DetectionResult, detect_anomalies
from ..anomaly_detection import detections as d
from ..anomaly_detection.context import MeterContext
from ..anomaly_detection.detections import Detection, runs
from ..anomaly_detection.incidents import build_incidents
from ..data import SimulationConfig, generate_dataset, split_by_meter, validate_readings
from ..data.events import GRADUAL_LEAK, SENSOR_DROPOUT, SENSOR_STUCK, SUDDEN_PIPE_EVENT, VALVE_PASSING
from .detection import DetectionScore, match, summarize

#: Seeds used while the thresholds were chosen. The evaluation must not use them.
DEVELOPMENT_SEEDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
HELD_OUT_SEEDS: tuple[int, ...] = (101, 102, 103, 104, 105, 106, 107, 108)

LEAKS = (GRADUAL_LEAK, SUDDEN_PIPE_EVENT, VALVE_PASSING)

THRESHOLD = "threshold"
RULES = "rules"
STATISTICS = "statistics"
FOREST = "forest"
WITHOUT_FOREST = "without_forest"
COMBINED = "combined"

APPROACH_LABELS: dict[str, str] = {
    THRESHOLD: "Simple threshold (mean + 3 SD)",
    RULES: "Rules only",
    STATISTICS: "Statistical charts only",
    FOREST: "Isolation Forest only",
    WITHOUT_FOREST: "Rules and charts, no forest",
    COMBINED: "All methods combined",
}
_FAMILIES: dict[str, frozenset[str]] = {
    RULES: frozenset({d.OFF_SCHEDULE, d.NIGHT_FLOW, d.LOW_OCCUPANCY}),
    STATISTICS: frozenset({d.SPIKE, d.CUSUM}),
    FOREST: frozenset({d.FOREST}),
    WITHOUT_FOREST: d.FLOW_METHODS - {d.FOREST},
    COMBINED: d.FLOW_METHODS,
}


@dataclass(frozen=True)
class SeedResult:
    """Everything that one simulated district contributes."""

    seed: int
    score: DetectionScore
    #: Water problems only, per approach.
    approaches: dict[str, DetectionScore]
    nights: pd.DataFrame


def study_seed(seed: int) -> SeedResult:
    """Simulate one district with random events, run the detector and score it."""
    dataset = generate_dataset(SimulationConfig(seed=seed, event_mode="random"))
    readings, _ = validate_readings(dataset.readings)
    result = detect_anomalies(split_by_meter(readings))
    index = {meter: context.index for meter, context in result.contexts.items()}
    water_events = dataset.events[~dataset.events["event_type"].isin((SENSOR_DROPOUT, SENSOR_STUCK))]

    def flow_score(choose: Callable[[MeterContext, list[Detection]], list[Detection]]) -> DetectionScore:
        incidents = [
            incident
            for meter, context in result.contexts.items()
            for incident in build_incidents(context, choose(context, result.detections[meter]))
            if incident.classification != SENSOR_ANOMALY
        ]
        return match(incidents, water_events, index)

    approaches = {THRESHOLD: flow_score(lambda context, _: threshold_detections(context) + _explained(context, _))}
    for name, methods in _FAMILIES.items():
        kept = methods | {d.EXPLAINED} | d.SENSOR_METHODS
        approaches[name] = flow_score(lambda _, found, kept=kept: [x for x in found if x.method in kept])
    return SeedResult(
        seed=seed,
        score=match(result.incidents, dataset.events, index),
        approaches=approaches,
        nights=night_table(result, dataset.components, dataset.events).assign(seed=seed),
    )


def _explained(_: MeterContext, found: list[Detection]) -> list[Detection]:
    """Keep the parts that all approaches share: sensor faults and explained demand."""
    return [x for x in found if x.method == d.EXPLAINED or x.method in d.SENSOR_METHODS]


def threshold_detections(context: MeterContext, weeks: int = 8, hours: int = 2) -> list[Detection]:
    """Classic alarm: use above the mean plus three standard deviations of the same hour in the last eight weeks.

    It uses no knowledge about people, weather or schedules and learns from all past data.
    """
    use = context.use
    days = len(use) // 24
    by_day = use[: days * 24].reshape(days, 24)
    mask = np.zeros(len(use), dtype=bool)
    for day in range(context.commissioning_hours // 24, days):
        past = by_day[max(day - 7 * weeks, 0) : day]
        known = np.isfinite(past).sum(axis=0) >= 7
        mean = np.where(known, np.nansum(past, axis=0) / np.maximum(np.isfinite(past).sum(axis=0), 1), np.nan)
        spread = np.sqrt(np.nansum((past - mean) ** 2, axis=0) / np.maximum(np.isfinite(past).sum(axis=0) - 1, 1))
        today = by_day[day]
        mask[day * 24 : (day + 1) * 24] = np.nan_to_num(today, nan=-np.inf) > mean + 3.0 * spread
    return [Detection(d.SPIKE, first, first + hours - 1, last) for first, last in runs(mask, hours)]


def night_table(result: DetectionResult, components: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Leak probability at 05:00 next to the true leak flow of the night before, for all meters and days."""
    truth = components.set_index(["meter_id", "timestamp"])["abnormal"]
    leaks = events[events["event_type"].isin(LEAKS)]
    tables = []
    for meter, context in result.contexts.items():
        leaking = np.zeros(len(context.index), dtype=bool)
        for event in leaks[leaks["meter_id"] == meter].itertuples():
            leaking |= (context.index >= event.start_time) & (context.index < event.end_time)
        flow = np.where(leaking, truth.loc[meter].reindex(context.index).to_numpy(), 0.0)
        mornings = np.flatnonzero(context.hour == 5)
        mornings = mornings[mornings >= context.commissioning_hours]
        tables.append(
            pd.DataFrame(
                {
                    "meter_id": meter,
                    "time": context.index[mornings],
                    "probability": context.leak_probability[mornings],
                    "leak_lph": [flow[i - 4 : i].mean() for i in mornings],
                    "known": [np.isfinite(context.use[i - 4 : i]).mean() for i in mornings],
                }
            )
        )
    table = pd.concat(tables, ignore_index=True)
    return table[(table["known"] > 0.5) & table["probability"].notna()].drop(columns="known")


@dataclass(frozen=True)
class DetectionStudy:
    """Pooled results of all held-out districts."""

    seeds: tuple[int, ...]
    headline: dict[str, float]
    by_seed: pd.DataFrame
    by_event: pd.DataFrame
    by_size: pd.DataFrame
    approaches: pd.DataFrame
    calibration: pd.DataFrame
    brier: float
    brier_reference: float
    events: pd.DataFrame
    alerts: pd.DataFrame


def combine(results: list[SeedResult]) -> DetectionStudy:
    """Pool the districts."""
    scores = [r.score for r in results]
    events = pd.concat([r.score.events.assign(seed=r.seed) for r in results], ignore_index=True)
    alerts = pd.concat([r.score.alerts.assign(seed=r.seed) for r in results], ignore_index=True)
    nights = pd.concat([r.nights for r in results], ignore_index=True)
    is_leak = (nights["leak_lph"] > 0).astype(float)
    rate = float(is_leak.mean())
    return DetectionStudy(
        seeds=tuple(r.seed for r in results),
        headline=summarize(scores),
        by_seed=pd.DataFrame([{"seed": r.seed, **summarize([r.score])} for r in results]),
        by_event=_by_event(events),
        by_size=_by_size(events),
        approaches=pd.DataFrame([_approach_row(x, [r.approaches[x] for r in results]) for x in APPROACH_LABELS]),
        calibration=_calibration(nights["probability"], is_leak),
        brier=float(((nights["probability"] - is_leak) ** 2).mean()),
        brier_reference=rate * (1.0 - rate),
        events=events,
        alerts=alerts,
    )


def _approach_row(name: str, scores: list[DetectionScore]) -> dict[str, object]:
    slow = pd.concat([s.events[s.events["event_type"] == GRADUAL_LEAK] for s in scores])
    return {
        "approach": name,
        "label": APPROACH_LABELS[name],
        **summarize(scores),
        "slow_leak_recall": float(slow["detected"].mean()),
    }


def _by_event(events: pd.DataFrame) -> pd.DataFrame:
    grouped = events.groupby("event_type")
    return pd.DataFrame(
        {
            "events": grouped.size(),
            "found_pct": 100.0 * grouped["detected"].mean(),
            "median_delay_h": grouped["delay_h"].median(),
            "slowest_delay_h": grouped["delay_h"].max(),
            "right_class_pct": 100.0
            * events[events["detected"]].groupby("event_type")["class_correct"].mean().reindex(list(grouped.groups)),
        }
    ).reset_index()


def _by_size(events: pd.DataFrame) -> pd.DataFrame:
    leaks = events[events["event_type"].isin(LEAKS)]
    bins = [0, 250, 500, 1_000, 2_000, np.inf]
    labels = ["up to 250", "250-500", "500-1,000", "1,000-2,000", "over 2,000"]
    size = pd.cut(leaks["magnitude"], bins, labels=labels)
    ratio = (leaks["estimated_lph"] / leaks["magnitude"]).where(leaks["event_type"] != GRADUAL_LEAK)
    grouped = leaks.assign(size=size, ratio=ratio).groupby("size", observed=True)
    return pd.DataFrame(
        {
            "leaks": grouped.size(),
            "found_pct": 100.0 * grouped["detected"].mean(),
            "median_delay_h": grouped["delay_h"].median(),
            "median_estimate_ratio": grouped["ratio"].median(),
        }
    ).reset_index()


def _calibration(probability: pd.Series, outcome: pd.Series) -> pd.DataFrame:
    bins = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0]
    group = pd.cut(probability, bins, include_lowest=True)
    grouped = pd.DataFrame({"p": probability, "y": outcome}).groupby(group, observed=True)
    table = grouped.agg(nights=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
    table.insert(0, "from", [interval.left for interval in table.index])
    table.insert(1, "to", [interval.right for interval in table.index])
    table["from"] = table["from"].clip(lower=0.0)
    return table.reset_index(drop=True)
