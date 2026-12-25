"""Shared vocabulary for detectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Detector names, grouped by method family.
MISSING = "missing_data"
STUCK = "stuck_reading"
OFF_SCHEDULE = "off_schedule_flow"
NIGHT_FLOW = "continuous_night_flow"
LOW_OCCUPANCY = "use_without_occupancy"
SPIKE = "residual_spike"
CUSUM = "cusum_drift"
FOREST = "isolation_forest"
EXPLAINED = "explained_demand"

METHOD_LABELS: dict[str, str] = {
    MISSING: "Missing-data rule",
    STUCK: "Stuck-reading rule",
    OFF_SCHEDULE: "Irrigation-schedule rule",
    NIGHT_FLOW: "Continuous night-flow rule",
    LOW_OCCUPANCY: "Low-occupancy rule",
    SPIKE: "Residual control chart",
    CUSUM: "CUSUM drift chart",
    FOREST: "Isolation Forest",
    EXPLAINED: "Driver comparison",
}

METHOD_FAMILY: dict[str, str] = {
    MISSING: "rule",
    STUCK: "rule",
    OFF_SCHEDULE: "rule",
    NIGHT_FLOW: "rule",
    LOW_OCCUPANCY: "rule",
    SPIKE: "statistical",
    CUSUM: "statistical",
    FOREST: "machine learning",
    EXPLAINED: "statistical",
}

SENSOR_METHODS = frozenset({MISSING, STUCK})
FLOW_METHODS = frozenset({OFF_SCHEDULE, NIGHT_FLOW, LOW_OCCUPANCY, SPIKE, CUSUM, FOREST})


@dataclass(frozen=True)
class Detection:
    """One period flagged by one detector (positions are row numbers of the meter frame)."""

    method: str
    first: int
    #: Hour at which the criterion was met using only data available at that time.
    detected: int
    last: int


def runs(mask: np.ndarray, min_length: int = 1) -> list[tuple[int, int]]:
    """Return ``(first, last)`` positions of every run of True values of at least ``min_length``."""
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    starts, stops = edges[::2], edges[1::2] - 1
    long_enough = stops - starts + 1 >= min_length
    return list(zip(starts[long_enough].tolist(), stops[long_enough].tolist(), strict=True))
