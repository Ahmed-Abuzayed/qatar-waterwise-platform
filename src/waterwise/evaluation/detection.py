"""Score the anomaly detector against the simulator's ground truth.

Scoring is event based. An *event* is one ground-truth problem (a leak, a wrong irrigation cycle or a
sensor fault). An *alert* is one incident that asks for action.

* Recall: share of events with at least one overlapping alert on the same meter.
* Precision: share of alerts that overlap an event.
* Occupancy spikes are genuine demand. An alert during a spike counts as a false alert.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..anomaly_detection.incidents import EXPLAINABLE, Incident
from ..data.events import (
    GRADUAL_LEAK,
    IRRIGATION_WRONG_TIME,
    OCCUPANCY_SPIKE,
    SENSOR_DROPOUT,
    SENSOR_STUCK,
    SUDDEN_PIPE_EVENT,
    VALVE_PASSING,
)

#: Class that a correct diagnosis should report for each simulated event.
EXPECTED_CLASS: dict[str, str] = {
    GRADUAL_LEAK: "possible_leak",
    SUDDEN_PIPE_EVENT: "possible_leak",
    VALVE_PASSING: "possible_leak",
    IRRIGATION_WRONG_TIME: "operational_fault",
    SENSOR_DROPOUT: "sensor_anomaly",
    SENSOR_STUCK: "sensor_anomaly",
}

#: Alerts that end shortly after an event still belong to it.
TOLERANCE = pd.Timedelta(hours=36)

EVENT_TYPES = {"detected": bool, "delay_h": float, "class_correct": bool, "escalated": bool, "estimated_lph": float}
EVENT_COLUMNS = ["event_type", "zone_id", "start_time", "end_time", "magnitude", *EVENT_TYPES]
ALERT_COLUMNS = [
    "meter_id", "classification", "cause", "severity", "confidence", "start_time", "leak_probability", "methods",
    "matched", "event_type",
]  # fmt: skip


@dataclass(frozen=True)
class DetectionScore:
    """Matched events and alerts of one dataset."""

    #: One row per ground-truth event with ``detected``, ``delay_h`` and ``class_correct``.
    events: pd.DataFrame
    #: One row per alert with ``matched``.
    alerts: pd.DataFrame
    meter_months: float


def match(
    incidents: list[Incident], events: pd.DataFrame, index_by_meter: dict[str, pd.DatetimeIndex]
) -> DetectionScore:
    """Match incidents with ground-truth events."""
    alerts = [x for x in incidents if x.is_actionable]
    explained = [x for x in incidents if x.classification == EXPLAINABLE]
    matched = {id(x): "" for x in alerts}
    rows = []
    for event in events.itertuples(index=False):
        if event.event_type == OCCUPANCY_SPIKE:
            here = [x for x in explained if x.building_id == event.building_id and _overlap(x, event)]
            wrong = [x for x in alerts if x.building_id == event.building_id and _overlap(x, event, tolerance=False)]
            rows.append(_row(event, detected=bool(here), delay=np.nan, correct=bool(here), escalated=bool(wrong)))
            continue
        here = [x for x in alerts if x.meter_id == event.meter_id and _overlap(x, event)]
        for x in here:
            matched[id(x)] = event.event_type
        if not here:
            rows.append(_row(event, detected=False, delay=np.nan, correct=False, escalated=False))
            continue
        index = index_by_meter[event.meter_id]
        signals = [index[s] + pd.Timedelta(hours=1) for x in here for s in x.signals if index[s] >= event.start_time]
        delay = (min(signals) - event.start_time) / pd.Timedelta(hours=1) if signals else np.nan
        # Judge the diagnosis by the alert with the longest overlap.
        best = max(here, key=lambda x: min(x.end_time, event.end_time) - max(x.start_time, event.start_time))
        rows.append(
            _row(
                event,
                detected=True,
                delay=float(delay),
                correct=best.classification == EXPECTED_CLASS[event.event_type],
                escalated=False,
                estimated_lph=best.abnormal_flow_lph,
            )
        )
    alert_rows = [
        {
            "meter_id": x.meter_id,
            "classification": x.classification,
            "cause": x.cause,
            "severity": x.severity,
            "confidence": x.confidence,
            "start_time": x.start_time,
            "leak_probability": x.leak_probability,
            "methods": "+".join(x.methods),
            "matched": bool(matched[id(x)]),
            "event_type": matched[id(x)],
        }
        for x in alerts
    ]
    months = sum((index[-1] - index[0]) / pd.Timedelta(days=30.4) for index in index_by_meter.values())
    return DetectionScore(
        events=pd.DataFrame(rows, columns=EVENT_COLUMNS).astype(EVENT_TYPES),
        alerts=pd.DataFrame(alert_rows, columns=ALERT_COLUMNS).astype({"matched": bool}),
        meter_months=months,
    )


def _overlap(incident: Incident, event: object, tolerance: bool = True) -> bool:
    slack = TOLERANCE if tolerance else pd.Timedelta(0)
    return bool(incident.start_time < event.end_time + slack and incident.end_time > event.start_time)


def _row(
    event: object,
    *,
    detected: bool,
    delay: float,
    correct: bool,
    escalated: bool,
    estimated_lph: float = float("nan"),
) -> dict[str, object]:
    return {
        "event_type": event.event_type,
        "zone_id": event.zone_id or event.building_id,
        "start_time": event.start_time,
        "end_time": event.end_time,
        "magnitude": event.magnitude,
        "detected": detected,
        "delay_h": delay,
        "class_correct": correct,
        "escalated": escalated,
        "estimated_lph": estimated_lph,
    }


def summarize(scores: list[DetectionScore]) -> dict[str, float]:
    """Pool several datasets into headline metrics."""
    events = pd.concat([s.events for s in scores], ignore_index=True)
    alerts = pd.concat([s.alerts for s in scores], ignore_index=True)
    real = events[events["event_type"] != OCCUPANCY_SPIKE]
    spikes = events[events["event_type"] == OCCUPANCY_SPIKE]
    true_alerts = int(alerts["matched"].sum()) if len(alerts) else 0
    precision = true_alerts / len(alerts) if len(alerts) else float("nan")
    recall = float(real["detected"].mean()) if len(real) else float("nan")
    months = sum(s.meter_months for s in scores)
    found = real[real["detected"]]
    return {
        "events": len(real),
        "alerts": len(alerts),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0,
        "median_delay_h": float(found["delay_h"].median()) if len(found) else float("nan"),
        "mean_delay_h": float(found["delay_h"].mean()) if len(found) else float("nan"),
        "false_alerts": len(alerts) - true_alerts,
        "false_alerts_per_meter_month": (len(alerts) - true_alerts) / months if months else float("nan"),
        "class_accuracy": float(found["class_correct"].mean()) if len(found) else float("nan"),
        "spikes": len(spikes),
        "spikes_explained": float(spikes["detected"].mean()) if len(spikes) else float("nan"),
        "spikes_escalated": float(spikes["escalated"].mean()) if len(spikes) else float("nan"),
    }
