"""Ground-truth events injected into the synthetic data.

Because the simulator knows exactly when and where each event happens, the anomaly detector can be
scored objectively. Detection code never imports this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .district import BUILDINGS, ZONES

GRADUAL_LEAK = "gradual_leak"
SUDDEN_PIPE_EVENT = "sudden_pipe_event"
IRRIGATION_WRONG_TIME = "irrigation_wrong_time"
VALVE_PASSING = "valve_passing"
SENSOR_DROPOUT = "sensor_dropout"
SENSOR_STUCK = "sensor_stuck"
OCCUPANCY_SPIKE = "occupancy_spike"

EVENT_TYPES: tuple[str, ...] = (
    GRADUAL_LEAK,
    SUDDEN_PIPE_EVENT,
    IRRIGATION_WRONG_TIME,
    VALVE_PASSING,
    SENSOR_DROPOUT,
    SENSOR_STUCK,
    OCCUPANCY_SPIKE,
)

EVENT_LABELS: dict[str, str] = {
    GRADUAL_LEAK: "Slowly growing leak",
    SUDDEN_PIPE_EVENT: "Sudden pipe leak",
    VALVE_PASSING: "Valve that does not close",
    IRRIGATION_WRONG_TIME: "Irrigation at the wrong time",
    SENSOR_DROPOUT: "Sensor without data",
    SENSOR_STUCK: "Sensor stuck at one value",
    OCCUPANCY_SPIKE: "Event with many people",
}

#: Events that waste water or hide data. An occupancy spike is genuine use, so it is excluded.
ACTIONABLE_EVENTS: frozenset[str] = frozenset(set(EVENT_TYPES) - {OCCUPANCY_SPIKE})
LEAK_LIKE_EVENTS: frozenset[str] = frozenset({GRADUAL_LEAK, SUDDEN_PIPE_EVENT, VALVE_PASSING})
SENSOR_EVENTS: frozenset[str] = frozenset({SENSOR_DROPOUT, SENSOR_STUCK})


@dataclass(frozen=True)
class EventSpec:
    """One simulated event.

    ``target`` is a zone id, or a building id for occupancy spikes. ``magnitude`` is the extra flow
    in liters per hour for water events, the number of extra people for occupancy spikes and unused
    for sensor events. ``ramp_h`` is the time a gradual leak takes to reach its full size.
    """

    event_type: str
    target: str
    start: pd.Timestamp
    end: pd.Timestamp  # exclusive
    magnitude: float = 0.0
    ramp_h: int = 0
    #: Hours of the day for irrigation at the wrong time and for occupancy spikes.
    hours: tuple[int, ...] = ()
    #: Whether an occupancy spike was announced in the event calendar.
    announced: bool = False

    def __post_init__(self) -> None:
        if self.event_type not in EVENT_TYPES:
            raise ValueError(f"Unknown event type {self.event_type!r}.")
        if self.end <= self.start:
            raise ValueError("Event end must be after its start.")

    @property
    def duration_h(self) -> int:
        """Length of the event in hours."""
        return int((self.end - self.start) / pd.Timedelta(hours=1))


def _event(
    event_type: str,
    target: str,
    start: str,
    *,
    hours_long: float,
    magnitude: float = 0.0,
    ramp_h: int = 0,
    hours: tuple[int, ...] = (),
    announced: bool = False,
) -> EventSpec:
    begin = pd.Timestamp(start)
    return EventSpec(
        event_type,
        target,
        begin,
        begin + pd.Timedelta(hours=hours_long),
        magnitude,
        ramp_h,
        hours,
        announced,
    )


def scripted_events() -> tuple[EventSpec, ...]:
    """Return the hand-written events of the demonstration dataset.

    The first eight weeks are event free so that detectors have a clean commissioning period. The
    last events are still running on the final day, which gives the dashboard live alerts.
    """
    day = 24
    evening = tuple(range(10, 24))
    return (
        _event(IRRIGATION_WRONG_TIME, "IRR-Z2", "2025-12-02 11:00", hours_long=4 * day + 3,
               magnitude=14_000, hours=(11, 12, 13)),
        _event(OCCUPANCY_SPIKE, "HTL-01", "2025-12-08 08:00", hours_long=2 * day + 12,
               magnitude=320, hours=tuple(range(8, 20)), announced=True),
        _event(OCCUPANCY_SPIKE, "MAL-01", "2025-12-18 10:00", hours_long=day + 14,
               magnitude=1_250, hours=evening, announced=True),
        _event(GRADUAL_LEAK, "RSA-AP", "2025-12-28 03:00", hours_long=24 * day,
               magnitude=430, ramp_h=10 * day),
        _event(SENSOR_DROPOUT, "SCH-BL", "2026-01-14 09:00", hours_long=30),
        _event(SUDDEN_PIPE_EVENT, "MAL-RT", "2026-01-25 13:00", hours_long=14, magnitude=2_800),
        _event(VALVE_PASSING, "IRR-Z1", "2026-02-05 08:00", hours_long=8 * day, magnitude=520),
        _event(GRADUAL_LEAK, "HTL-PD", "2026-02-20 02:00", hours_long=26 * day,
               magnitude=610, ramp_h=12 * day),
        _event(SENSOR_STUCK, "RSB-AP", "2026-03-08 06:00", hours_long=20),
        _event(OCCUPANCY_SPIKE, "MAL-01", "2026-03-21 10:00", hours_long=2 * day + 14,
               magnitude=1_400, hours=evening, announced=True),
        _event(SUDDEN_PIPE_EVENT, "SCH-BL", "2026-04-03 21:00", hours_long=30, magnitude=1_600),
        _event(IRRIGATION_WRONG_TIME, "IRR-Z3", "2026-04-15 12:00", hours_long=3 * day + 3,
               magnitude=11_000, hours=(12, 13, 14)),
        _event(GRADUAL_LEAK, "HTL-GR", "2026-04-24 04:00", hours_long=21 * day,
               magnitude=560, ramp_h=9 * day),
        _event(SUDDEN_PIPE_EVENT, "RSA-AP", "2026-05-10 01:00", hours_long=9, magnitude=2_400),
        _event(SENSOR_DROPOUT, "MAL-CP", "2026-05-18 15:00", hours_long=44),
        _event(OCCUPANCY_SPIKE, "HTL-01", "2026-05-27 08:00", hours_long=2 * day + 12,
               magnitude=300, hours=tuple(range(8, 20)), announced=False),
        _event(GRADUAL_LEAK, "RSB-AP", "2026-06-10 05:00", hours_long=28 * day,
               magnitude=350, ramp_h=14 * day),
        _event(VALVE_PASSING, "IRR-Z2", "2026-06-25 09:00", hours_long=6 * day, magnitude=900),
        _event(GRADUAL_LEAK, "MAL-RT", "2026-07-06 02:00", hours_long=20 * day,
               magnitude=520, ramp_h=10 * day),
        _event(SUDDEN_PIPE_EVENT, "HTL-PD", "2026-07-20 16:00", hours_long=7, magnitude=3_200),
        _event(SENSOR_DROPOUT, "RSA-AP", "2026-08-05 11:00", hours_long=18),
        _event(OCCUPANCY_SPIKE, "MAL-01", "2026-08-13 10:00", hours_long=2 * day + 14,
               magnitude=1_300, hours=evening, announced=False),
        _event(IRRIGATION_WRONG_TIME, "IRR-Z1", "2026-08-20 13:00", hours_long=5 * day + 3,
               magnitude=7_900, hours=(13, 14, 15)),
        _event(GRADUAL_LEAK, "SCH-BL", "2026-08-30 02:00", hours_long=18 * day,
               magnitude=300, ramp_h=8 * day),
        _event(SUDDEN_PIPE_EVENT, "RSB-AP", "2026-09-12 02:00", hours_long=12, magnitude=1_900),
        # Still running at the end of the dataset.
        _event(GRADUAL_LEAK, "HTL-GR", "2026-09-17 03:00", hours_long=60 * day,
               magnitude=480, ramp_h=7 * day),
        _event(VALVE_PASSING, "IRR-Z3", "2026-09-24 07:00", hours_long=60 * day, magnitude=420),
        _event(IRRIGATION_WRONG_TIME, "IRR-Z2", "2026-09-28 11:00", hours_long=60 * day,
               magnitude=14_000, hours=(11, 12)),
        _event(SENSOR_DROPOUT, "RSB-AP", "2026-09-30 05:00", hours_long=60 * day),
        _event(OCCUPANCY_SPIKE, "MAL-01", "2026-09-29 10:00", hours_long=60 * day,
               magnitude=1_300, hours=evening, announced=True),
    )  # fmt: skip


@dataclass(frozen=True)
class RandomEventMix:
    """How many events of each type a randomized evaluation dataset contains."""

    gradual_leak: int = 6
    sudden_pipe_event: int = 6
    irrigation_wrong_time: int = 4
    valve_passing: int = 4
    sensor_dropout: int = 4
    sensor_stuck: int = 3
    occupancy_spike: int = 6


def random_events(
    rng: np.random.Generator,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    mix: RandomEventMix | None = None,
    min_gap_days: float = 9.0,
) -> tuple[EventSpec, ...]:
    """Draw a random event calendar for an evaluation dataset.

    Two events never overlap on the same zone and are at least ``min_gap_days`` apart there, so every
    alert can be attributed to one ground-truth event.
    """
    mix = mix or RandomEventMix()
    indoor = [z for z in ZONES if not z.is_irrigation]
    irrigation = [z for z in ZONES if z.is_irrigation]
    spike_buildings = [b.building_id for b in BUILDINGS if b.building_type in ("hotel", "mall", "school")]
    busy: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
    gap = pd.Timedelta(days=min_gap_days)
    total_hours = int((window_end - window_start) / pd.Timedelta(hours=1))
    events: list[EventSpec] = []

    def zones_touched(target: str) -> list[str]:
        if target in {b.building_id for b in BUILDINGS}:
            return [z.zone_id for z in ZONES if z.building_id == target]
        return [target]

    def try_place(event: EventSpec) -> bool:
        if event.end > window_end:
            return False
        for zone_id in zones_touched(event.target):
            for begin, finish in busy.get(zone_id, []):
                if event.start < finish + gap and event.end + gap > begin:
                    return False
        for zone_id in zones_touched(event.target):
            busy.setdefault(zone_id, []).append((event.start, event.end))
        events.append(event)
        return True

    def draw(event_type: str) -> EventSpec:
        start = window_start + pd.Timedelta(hours=int(rng.integers(0, max(total_hours - 24, 1))))
        if event_type == GRADUAL_LEAK:
            zone = indoor[rng.integers(len(indoor))]
            ramp = int(rng.integers(5, 15)) * 24
            hold = int(rng.integers(5, 13)) * 24
            size = float(np.exp(rng.uniform(np.log(150), np.log(900))))
            return EventSpec(event_type, zone.zone_id, start, start + pd.Timedelta(hours=ramp + hold), size, ramp)
        if event_type == SUDDEN_PIPE_EVENT:
            zone = indoor[rng.integers(len(indoor))]
            size = float(np.exp(rng.uniform(np.log(900), np.log(4_500))))
            return EventSpec(
                event_type, zone.zone_id, start, start + pd.Timedelta(hours=int(rng.integers(4, 37))), size
            )
        if event_type == IRRIGATION_WRONG_TIME:
            zone = irrigation[rng.integers(len(irrigation))]
            first = int(rng.choice([0, 1, 9, 10, 11, 12, 13, 21]))
            length = int(rng.integers(2, 4))
            hours = tuple((first + i) % 24 for i in range(length))
            start = start.normalize() + pd.Timedelta(hours=first)
            days = int(rng.integers(2, 7))
            end = start + pd.Timedelta(days=days - 1, hours=length)
            size = float(zone.design_flow_lph * rng.uniform(0.85, 1.05))
            return EventSpec(event_type, zone.zone_id, start, end, size, hours=hours)
        if event_type == VALVE_PASSING:
            zone = irrigation[rng.integers(len(irrigation))]
            size = float(np.exp(rng.uniform(np.log(200), np.log(1_200))))
            days = int(rng.integers(3, 11))
            return EventSpec(event_type, zone.zone_id, start, start + pd.Timedelta(days=days), size)
        if event_type == SENSOR_DROPOUT:
            zone = ZONES[rng.integers(len(ZONES))]
            return EventSpec(event_type, zone.zone_id, start, start + pd.Timedelta(hours=int(rng.integers(6, 61))))
        if event_type == SENSOR_STUCK:
            zone = indoor[rng.integers(len(indoor))]
            return EventSpec(event_type, zone.zone_id, start, start + pd.Timedelta(hours=int(rng.integers(10, 37))))
        building_id = spike_buildings[rng.integers(len(spike_buildings))]
        span = {"HTL-01": (8, 20), "MAL-01": (10, 24), "SCH-01": (9, 18)}[building_id]
        size = {"HTL-01": (220, 420), "MAL-01": (900, 1_700), "SCH-01": (350, 800)}[building_id]
        start = start.normalize() + pd.Timedelta(hours=span[0])
        days = int(rng.integers(1, 4))
        end = start + pd.Timedelta(days=days - 1, hours=span[1] - span[0])
        return EventSpec(
            OCCUPANCY_SPIKE,
            building_id,
            start,
            end,
            float(rng.uniform(*size)),
            hours=tuple(range(*span)),
            announced=bool(rng.random() < 0.5),
        )

    for event_type, count in asdict(mix).items():
        placed = 0
        for _ in range(400):
            if placed >= count:
                break
            placed += try_place(draw(event_type))
    return tuple(sorted(events, key=lambda e: (e.start, e.target)))


def events_to_frame(events: tuple[EventSpec, ...], data_end: pd.Timestamp) -> pd.DataFrame:
    """Return the event calendar as a table, clipped to the simulated period."""
    zone_building = {z.zone_id: z.building_id for z in ZONES}
    zone_meter = {z.zone_id: z.meter_id for z in ZONES}
    rows = []
    for number, event in enumerate(events, start=1):
        is_building = event.target not in zone_building
        rows.append(
            {
                "event_id": f"EVT-{number:03d}",
                "event_type": event.event_type,
                "building_id": event.target if is_building else zone_building[event.target],
                "zone_id": None if is_building else event.target,
                "meter_id": None if is_building else zone_meter[event.target],
                "start_time": event.start,
                "end_time": min(event.end, data_end + pd.Timedelta(hours=1)),
                "ongoing_at_end": bool(event.end > data_end + pd.Timedelta(hours=1)),
                "magnitude": event.magnitude,
                "ramp_h": event.ramp_h,
                "announced": event.announced,
            }
        )
    columns = [
        "event_id", "event_type", "building_id", "zone_id", "meter_id", "start_time", "end_time",
        "ongoing_at_end", "magnitude", "ramp_h", "announced",
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=columns)
