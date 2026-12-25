"""Walk through the history of one meter, week by week, and collect detections.

Each week the demand model is refitted on earlier data, the detectors run on the new week and hours that
belong to an alert are marked, so that later baselines are not learned from abnormal use.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import detections as d
from .context import DetectionConfig, MeterContext, extend_expectation, initial_context
from .detections import Detection, runs
from .probability import LeakFilterConfig, filter_probability
from .rules import low_occupancy_mask, missing_mask, night_mask, off_schedule_mask, stuck_mask
from .statistical import NightMonitor, spike_mask


def scan_meter(meter_id: str, frame: pd.DataFrame, config: DetectionConfig) -> tuple[MeterContext, list[Detection]]:
    """Run all single-meter detectors over the full history of one meter."""
    context = initial_context(meter_id, frame, config)
    n = len(frame)
    masks = {
        name: np.zeros(n, dtype=bool)
        for name in (d.MISSING, d.STUCK, d.OFF_SCHEDULE, d.LOW_OCCUPANCY, d.NIGHT_FLOW, d.SPIKE, d.EXPLAINED)
    }
    min_length = {
        d.MISSING: config.missing_hours,
        d.STUCK: 1,
        d.OFF_SCHEDULE: config.off_schedule_hours,
        d.LOW_OCCUPANCY: config.low_occupancy_hours,
        d.NIGHT_FLOW: config.night_hours,
        d.SPIKE: config.spike_hours,
        d.EXPLAINED: config.explained_hours,
    }
    monitor = NightMonitor(context)
    cusum: list[Detection] = []
    day_number = (context.index.normalize() - context.index[0].normalize()).days.to_numpy()
    learn_from_commissioning(context, monitor, day_number)

    step = config.refit_days * 24
    for start in [0, *range(context.commissioning_hours, n, step)]:
        learning = start == 0
        stop = context.commissioning_hours if learning else min(start + step, n)
        if not learning:
            extend_expectation(context, start, stop)
        masks[d.MISSING][start:stop] = missing_mask(context, start, stop)
        masks[d.STUCK][start:stop] = stuck_mask(context, start, stop)
        if not learning:
            usual, scatter = monitor.usual()
            context.usual_excess[start:stop] = usual * context.sigma[start:stop]
            masks[d.OFF_SCHEDULE][start:stop] = off_schedule_mask(context, start, stop)
            masks[d.LOW_OCCUPANCY][start:stop] = low_occupancy_mask(context, start, stop)
            masks[d.NIGHT_FLOW][start:stop] = night_mask(context, start, stop)
            masks[d.SPIKE][start:stop] = spike_mask(context, start, stop)
            masks[d.EXPLAINED][start:stop] = explained_mask(context, start, stop)
        mark_flagged(context, masks, min_length, stop)
        if not learning:
            cusum += run_cusum(context, monitor, day_number, start, stop)
            context.night_scatter = scatter
            context.leak_probability[start:stop] = leak_probability(context, start, stop, scatter)

    # A stuck meter is only recognized after several identical readings.
    needed = {**min_length, d.STUCK: config.stuck_hours}
    found = [
        Detection(name, first, min(first + needed[name] - 1, last), last)
        for name, mask in masks.items()
        for first, last in runs(mask, min_length[name])
    ]
    return context, sorted(found + cusum, key=lambda item: (item.first, item.method))


def explained_mask(context: MeterContext, start: int, stop: int) -> np.ndarray:
    """Hours with unusually high use that the known drivers explain (more people than usual)."""
    config = context.config
    spec = context.model.spec
    if not spec.has_occupancy:
        return np.zeros(stop - start, dtype=bool)
    use = np.nan_to_num(context.use[start:stop], nan=-1.0)
    typical_use = np.nan_to_num(context.typical_use[start:stop], nan=np.inf)
    people = np.nan_to_num(context.occupancy[start:stop], nan=-1.0)
    typical_people = np.nan_to_num(context.typical_occupancy[start:stop], nan=np.inf)
    relevant = typical_people > 0.15 * spec.occupancy_scale
    return (
        relevant
        & (use > config.unusual_ratio * typical_use)
        & (people > config.occupancy_ratio * typical_people)
        & (np.nan_to_num(context.z[start:stop], nan=np.inf) < 3.0)
    )


def mark_flagged(context: MeterContext, masks: dict[str, np.ndarray], min_length: dict[str, int], stop: int) -> None:
    """Mark hours that belong to an alert. Hours between two nearby alerts are marked as well."""
    gap = context.config.merge_gap_hours
    spans = []
    for name, mask in masks.items():
        if name == d.EXPLAINED:
            continue
        for first, last in runs(mask[:stop], min_length[name]):
            if name in d.SENSOR_METHODS:
                context.flagged[first : last + 1] = True
            else:
                spans.append((first, last))
    spans.sort()
    previous_last = None
    for first, last in spans:
        begin = first if previous_last is None or first - previous_last > gap else previous_last
        context.flagged[begin : last + 1] = True
        previous_last = last if previous_last is None else max(previous_last, last)
    # A new routine must be learned, even if it looks unusual at first.
    context.flagged &= ~context.unseen_routine


def quiet_level(context: MeterContext, positions: np.ndarray) -> tuple[float, float]:
    """Mean excess and mean scatter over the quiet hours of one night (NaN with too few readings)."""
    use = context.use[positions]
    usable = positions[np.isfinite(use) & (use < context.full_cycle_flow)]
    if len(usable) < 2:
        return float("nan"), float("nan")
    return float(context.excess[usable].mean()), float(context.sigma[usable].mean())


def nights_between(context: MeterContext, day_number: np.ndarray, start: int, stop: int) -> list[np.ndarray]:
    """Positions of the quiet hours of each day in ``start:stop``."""
    positions = start + np.flatnonzero(context.quiet[start:stop])
    if len(positions) == 0:
        return []
    return np.split(positions, np.flatnonzero(np.diff(day_number[positions])) + 1)


def learn_from_commissioning(context: MeterContext, monitor: NightMonitor, day_number: np.ndarray) -> None:
    """Fill the night history from the commissioning period."""
    for positions in nights_between(context, day_number, 0, context.commissioning_hours):
        excess, sigma = quiet_level(context, positions)
        if np.isfinite(excess):
            monitor.normal_nights.append(excess / sigma)


def run_cusum(
    context: MeterContext, monitor: NightMonitor, day_number: np.ndarray, start: int, stop: int
) -> list[Detection]:
    """Update the CUSUM chart with every night of the block."""
    found = []
    for positions in nights_between(context, day_number, start, stop):
        excess, sigma = quiet_level(context, positions)
        if not np.isfinite(excess) or context.unseen_routine[positions].any():
            # Without readings, or before a new routine has been learned, the night cannot be judged.
            continue
        already_flagged = bool(context.flagged[positions].any())
        signal = monitor.update(excess, sigma, int(positions[0]))
        last = int(positions[-1])
        if signal:
            first = monitor.onset if monitor.onset is not None else int(positions[0])
            found.append(Detection(d.CUSUM, int(first), last, last))
            context.flagged[first : last + 1] = True
        elif not already_flagged:
            monitor.normal_nights.append(excess / sigma)
    return found


def leak_probability(
    context: MeterContext, start: int, stop: int, night_scatter: float, config: LeakFilterConfig | None = None
) -> np.ndarray:
    """Run the Bayesian leak filter over one block.

    Quiet hours carry the evidence, because a hidden flow is easiest to see when nothing else runs. Busy
    hours only count if use is far above the expectation, which covers bursts during the day.
    """
    block = slice(start, stop)
    use, excess = context.use[block], context.excess[block] - context.usual_excess[block]
    informative = context.quiet[block] | (np.nan_to_num(context.z[block]) > context.config.spike_sigmas)
    # A complete irrigation cycle outside the schedule is a controller fault, not a leak. Before a new
    # routine has been learned, high use says nothing about leaks.
    informative &= (use < context.full_cycle_flow) & ~context.unseen_routine[block]
    # Add the night-to-night variation to the hourly scatter.
    scatter = context.sigma[block] * np.sqrt(1.0 + night_scatter**2)
    before = context.leak_probability[start - 1] if start > context.commissioning_hours else None
    return filter_probability(np.where(informative, excess, np.nan), scatter, config, initial=before)
