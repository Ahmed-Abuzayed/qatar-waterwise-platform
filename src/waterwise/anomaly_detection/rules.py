"""Rule-based detectors: transparent checks an experienced operator would apply."""

from __future__ import annotations

import numpy as np

from .context import MeterContext


def missing_mask(context: MeterContext, start: int, stop: int) -> np.ndarray:
    """Hours without a reading."""
    return ~np.isfinite(context.use[start:stop])


def stuck_mask(context: MeterContext, start: int, stop: int) -> np.ndarray:
    """Hours in which the meter repeats one value for longer than real use ever does.

    A run of zeros only counts if water should clearly be flowing, because idle irrigation lines and an
    empty school legitimately read zero.
    """
    length = context.config.stuck_hours
    begin = max(start - 4 * length, 0)
    use = context.use[begin:stop]
    expected = context.expected[begin:stop]
    resolution = context.zone.meter_resolution_l if context.zone else 1.0
    result = np.zeros(stop - begin, dtype=bool)
    run_start = 0
    for i in range(1, len(use) + 1):
        if i < len(use) and np.isfinite(use[i]) and use[i] == use[run_start]:
            continue
        run = slice(run_start, i)
        if i - run_start >= length and np.isfinite(use[run_start]):
            level = use[run_start]
            swing = np.ptp(expected[run])
            if level > 0:
                # Small constant flows can repeat by rounding, so the expected swing must be visible.
                suspicious = swing > 4 * resolution and level > 3 * resolution
            else:
                suspicious = expected[run].min() > 15 * resolution
            result[run] = suspicious
        run_start = i
    return result[start - begin :]


def off_schedule_mask(context: MeterContext, start: int, stop: int) -> np.ndarray:
    """Hours in which an irrigation meter runs although no cycle is scheduled."""
    if not context.is_irrigation:
        return np.zeros(stop - start, dtype=bool)
    limit = context.off_schedule_limit
    idle = context.frame["irrigation_on"].to_numpy()[start:stop] == 0
    use = np.nan_to_num(context.use[start:stop])
    return idle & (use > limit)


def low_occupancy_mask(context: MeterContext, start: int, stop: int) -> np.ndarray:
    """Hours with clearly excessive use while the building is nearly empty."""
    spec = context.model.spec
    if not spec.has_occupancy:
        return np.zeros(stop - start, dtype=bool)
    config = context.config
    people = context.occupancy[start:stop]
    nearly_empty = people < config.low_occupancy_share * spec.occupancy_scale
    excess = np.nan_to_num(context.excess[start:stop], nan=-np.inf)
    expected = context.expected[start:stop]
    limit = np.maximum(3.0 * context.sigma[start:stop], 0.35 * expected + 150.0)
    no_work = context.frame["cleaning_on"].to_numpy()[start:stop] == 0
    return nearly_empty & no_work & (excess > limit)


def night_limit(context: MeterContext, start: int, stop: int) -> np.ndarray:
    """Night-flow threshold in liters per hour above the expected use."""
    config = context.config
    return np.maximum(
        config.night_min_excess_lph,
        np.maximum(
            config.night_relative_excess * context.expected[start:stop],
            config.night_sigmas * context.sigma[start:stop],
        ),
    )


def night_mask(context: MeterContext, start: int, stop: int) -> np.ndarray:
    """Quiet hours in which flow stays above the normal night level."""
    excess = np.nan_to_num(context.excess[start:stop] - context.usual_excess[start:stop], nan=-np.inf)
    return context.quiet[start:stop] & (excess > night_limit(context, start, stop))
