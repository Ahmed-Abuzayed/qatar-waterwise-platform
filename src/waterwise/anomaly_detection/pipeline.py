"""Detection pipeline: from per-meter frames to explained incidents."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..explainability.demand_model import InsufficientDataError
from . import detections as d
from .context import DetectionConfig, MeterContext
from .detections import Detection, runs
from .explain import explain
from .incidents import NEW_ROUTINE, Incident, build_incidents
from .isolation import forest_masks
from .scan import scan_meter

logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    """Incidents of all meters plus the context needed to draw and score them."""

    incidents: list[Incident]
    contexts: dict[str, MeterContext]
    detections: dict[str, list[Detection]]
    #: Meters that could not be analyzed, with the reason.
    skipped: dict[str, str] = field(default_factory=dict)

    def active(self) -> list[Incident]:
        """Incidents that are still running at the end of the data."""
        return [x for x in self.incidents if x.status == "active"]

    def risk_by_meter(self) -> dict[str, float]:
        """Latest leak probability of every meter."""
        result = {}
        for meter_id, context in self.contexts.items():
            known = context.leak_probability[np.isfinite(context.leak_probability)]
            result[meter_id] = float(known[-1]) if len(known) else float("nan")
        return result


def detect_anomalies(
    frames: dict[str, pd.DataFrame], config: DetectionConfig | None = None, *, use_forest: bool = True
) -> DetectionResult:
    """Run all detectors on every meter and return explained incidents.

    Args:
        frames: One time-indexed frame per meter, as returned by ``split_by_meter``.
        config: Thresholds. The defaults were tuned on development data only.
        use_forest: Set to False to skip the Isolation Forest.
    """
    config = config or DetectionConfig()
    contexts: dict[str, MeterContext] = {}
    detections: dict[str, list[Detection]] = {}
    skipped: dict[str, str] = {}
    for meter_id, frame in frames.items():
        try:
            contexts[meter_id], detections[meter_id] = scan_meter(meter_id, frame, config)
        except InsufficientDataError as exc:
            skipped[meter_id] = str(exc)
            logger.warning("Skipped %s: %s", meter_id, exc)
    if use_forest and contexts:
        for meter_id, mask in forest_masks(contexts).items():
            detections[meter_id] += _forest_detections(mask, detections[meter_id], config)

    incidents: list[Incident] = []
    for meter_id, context in contexts.items():
        incidents += build_incidents(context, detections[meter_id])
    incidents.sort(key=lambda x: (x.start_time, x.meter_id, x.cause))
    _count_peers(incidents)
    for number, incident in enumerate(incidents, start=1):
        incident.anomaly_id = f"ANM-{number:04d}"
        explain(incident, contexts[incident.meter_id])
    return DetectionResult(incidents, contexts, detections, skipped)


def _count_peers(incidents: list[Incident]) -> None:
    """Count other buildings whose routine changed at the same time."""
    changes = [x for x in incidents if x.cause == NEW_ROUTINE]
    for incident in changes:
        others = {
            x.building_id
            for x in changes
            if x.building_id != incident.building_id
            and x.start_time < incident.end_time
            and x.end_time > incident.start_time
        }
        incident.measurements.peers = len(others)


def _forest_detections(mask: np.ndarray, others: list[Detection], config: DetectionConfig) -> list[Detection]:
    """Keep forest signals that support another detector or last long enough on their own."""
    known = np.zeros(len(mask), dtype=bool)
    for item in others:
        if item.method in d.FLOW_METHODS:
            known[max(item.first - 1, 0) : item.last + 2] = True
    kept = []
    for first, last in runs(mask, config.forest_hours):
        if known[first : last + 1].any() or last - first + 1 >= config.forest_alone_hours:
            kept.append(Detection(d.FOREST, first, first + config.forest_hours - 1, last))
    return kept
