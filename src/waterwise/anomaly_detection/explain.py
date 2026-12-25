"""Plain-language explanations for incidents.

Every sentence is built from measured values, schedules or model output of the incident. Estimates are
called estimates, and a leak is never called certain without an inspection.
"""

from __future__ import annotations

import math

import pandas as pd

from ..data.calendar import calendar_features
from ..data.district import BUILDING_BY_ID
from . import detections as d
from .context import MeterContext
from .detections import METHOD_LABELS
from .incidents import (
    CONTINUOUS_FLOW,
    DATA_GAP,
    HIGH_OCCUPANCY,
    NEW_ROUTINE,
    OFF_SCHEDULE_CYCLE,
    RISING_FLOW,
    STUCK_METER,
    SUDDEN_FLOW,
    UNUSUAL_CYCLE,
    UNUSUAL_DAYTIME,
    VALVE_PASSING,
    ZERO_READING,
    Incident,
)
from .probability import LeakFilterConfig


def explain(incident: Incident, context: MeterContext) -> None:
    """Fill the title, explanation, evidence and next action of an incident in place."""
    place = context.zone.name if context.zone else context.meter_id
    writer = _WRITERS[incident.cause]
    incident.title, incident.explanation, incident.recommended_action = writer(incident, context, place)
    incident.evidence = _evidence(incident, context)


# --------------------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------------------


def _n(value: float) -> str:
    """Whole number with thousands separators."""
    return "n/a" if value is None or not math.isfinite(value) else f"{value:,.0f}"


def _percent(share: float) -> str:
    """Probability as text. Estimates are never shown as exactly 0 or 100 percent."""
    if share >= 0.99:
        return "over 99%"
    return "under 1%" if share < 0.01 else f"{100 * share:.0f}%"


def rounded(value: float) -> float:
    """Round an estimate to two or three meaningful digits."""
    if not math.isfinite(value) or value == 0:
        return 0.0
    digits = 2 if abs(value) < 1_000 else 3
    return round(value, digits - 1 - math.floor(math.log10(abs(value))))


def _span(hours: float) -> str:
    """Duration in words."""
    if hours < 48:
        return f"{hours:.0f} hours"
    return f"{hours / 24:.0f} days"


def _when(moment: pd.Timestamp) -> str:
    return f"{moment.day} {moment:%b}, {moment:%H:%M}"


def _hours_of_day(hours: tuple[int, ...]) -> str:
    """Compact text for a set of hours, such as ``11:00 to 13:00``."""
    if not hours:
        return "unscheduled hours"
    blocks: list[list[int]] = []
    for hour in sorted(hours):
        if blocks and hour == blocks[-1][-1] + 1:
            blocks[-1].append(hour)
        else:
            blocks.append([hour])
    return " and ".join(f"{b[0]:02d}:00 to {(b[-1] + 1) % 24:02d}:00" for b in blocks)


def _occupancy_phrase(incident: Incident) -> str:
    """Describe occupancy during the incident, if it is known."""
    people, typical = incident.measurements.people, incident.measurements.typical_people
    if not (math.isfinite(people) and math.isfinite(typical)) or typical < 1:
        return ""
    ratio = people / typical
    if ratio < 0.85:
        return f"Occupancy was lower than usual ({_n(people)} people, normally {_n(typical)})."
    if ratio <= 1.15:
        return f"Occupancy was at its usual level ({_n(people)} people, normally {_n(typical)})."
    return f"Occupancy was {100 * (ratio - 1):.0f} percent above normal, which explains only part of the use."


def _join(*sentences: str) -> str:
    return " ".join(s for s in sentences if s)


# --------------------------------------------------------------------------------------------------
# One writer per cause
# --------------------------------------------------------------------------------------------------


def _rising(incident: Incident, context: MeterContext, place: str) -> tuple[str, str, str]:
    m = incident.measurements
    text = _join(
        f"Night flow rose slowly to about {_n(rounded(m.measured_lph))} liters per hour over {m.nights} nights, "
        f"while {_n(rounded(m.expected_lph))} is normal for these conditions.",
        _occupancy_phrase(incident),
        "Weather and scheduled work do not explain the increase.",
        f"This pattern is consistent with a possible leak in {place}.",
        f"Estimated abnormal use: {_n(rounded(incident.abnormal_l_per_day))} liters per day.",
    )
    return f"Possible leak: night flow is rising in {place}", text, _leak_action(place)


def _continuous(incident: Incident, context: MeterContext, place: str) -> tuple[str, str, str]:
    m = incident.measurements
    nights = f"in each of {m.nights} nights" if m.nights > 1 else "for most of the night"
    text = _join(
        f"Water use stayed about {_n(rounded(m.flow_lph))} liters per hour above the normal night level {nights} "
        f"({_n(rounded(m.measured_lph))} measured, {_n(rounded(m.expected_lph))} expected).",
        _occupancy_phrase(incident),
        f"This pattern is consistent with a possible continuous-flow leak in {place}.",
        f"Estimated abnormal use: {_n(rounded(incident.abnormal_l_per_day))} liters per day.",
    )
    return f"Possible leak: continuous flow in {place}", text, _leak_action(place)


def _leak_action(place: str) -> str:
    return (
        f"Inspect toilets, risers and plant connections in {place} between 01:00 and 05:00, when normal flow is "
        "lowest. Close the zone valve briefly: if the meter keeps counting, the leak is between meter and valve."
    )


def _sudden(incident: Incident, context: MeterContext, place: str) -> tuple[str, str, str]:
    m = incident.measurements
    text = _join(
        f"From {_when(incident.start_time)}, use was about {_n(rounded(m.flow_lph))} liters per hour above the "
        f"expected level for {_span(incident.duration_h)} ({_n(rounded(m.measured_lph))} measured, "
        f"{_n(rounded(m.expected_lph))} expected).",
        _occupancy_phrase(incident),
        "This pattern is consistent with a burst pipe, an open valve or an unplanned discharge.",
        f"Estimated abnormal use so far: {_n(rounded(incident.abnormal_total_l))} liters."
        if incident.status == "active"
        else f"Estimated abnormal use in total: {_n(rounded(incident.abnormal_total_l))} liters.",
    )
    action = (
        f"Send someone to {place} now and close the zone valve if water is still running. Look for a burst pipe, "
        "an open hose or a failed tank float valve."
        if incident.status == "active"
        else f"Flow has returned to normal. Ask the {place} team what ran during this period and record the cause."
    )
    return f"Possible leak: sudden high flow in {place}", text, action


def _valve(incident: Incident, context: MeterContext, place: str) -> tuple[str, str, str]:
    m = incident.measurements
    text = _join(
        f"{place} kept flowing at about {_n(rounded(m.flow_lph))} liters per hour while no irrigation was "
        f"scheduled, for {_span(incident.duration_h)}.",
        "An idle irrigation line should read zero.",
        "This pattern is consistent with a valve that does not close fully or a leaking irrigation line.",
        f"Estimated abnormal use: {_n(rounded(incident.abnormal_l_per_day))} liters per day in "
        f"{m.hours_per_day:.0f} unscheduled hours.",
    )
    action = (
        f"Inspect the {place} valve and controller first. Close the isolation valve overnight and check that the "
        "meter stops."
    )
    return f"Possible leak: valve not closing in {place}", text, action


def _off_schedule(incident: Incident, context: MeterContext, place: str) -> tuple[str, str, str]:
    m = incident.measurements
    window = _hours_of_day(m.active_hours_of_day)
    midday = any(9 <= h <= 16 for h in m.active_hours_of_day)
    text = _join(
        f"{place} ran a full irrigation cycle at about {_n(rounded(m.flow_lph))} liters per hour from {window}, "
        "when nothing was scheduled.",
        "Around midday more water is lost to wind and evaporation, so this is also the least useful time."
        if midday
        else "",
        "The flow matches a normal cycle, so a wrong controller setting is more likely than a leak.",
        f"Estimated extra use: {_n(rounded(incident.abnormal_l_per_day))} liters per day.",
    )
    action = f"Check the program and the clock of the {place} controller and remove the extra cycle ({window})."
    return f"Irrigation outside the schedule in {place}", text, action


def _cycle_high(incident: Incident, context: MeterContext, place: str) -> tuple[str, str, str]:
    m = incident.measurements
    text = _join(
        f"During scheduled irrigation, {place} used {_n(rounded(m.measured_lph))} liters per hour instead of the "
        f"usual {_n(rounded(m.expected_lph))}.",
        "Flow outside the schedule was normal.",
        "A broken sprinkler head or a changed nozzle would look like this.",
    )
    action = f"Watch one irrigation cycle in {place} and look for broken heads or puddles."
    return f"High flow during irrigation in {place}", text, action


def _daytime(incident: Incident, context: MeterContext, place: str) -> tuple[str, str, str]:
    m = incident.measurements
    text = _join(
        f"Daytime use in {place} was repeatedly about {_n(rounded(m.flow_lph))} liters per hour above the "
        f"expected level over {_span(incident.duration_h)}.",
        _occupancy_phrase(incident),
        "Night flow stayed normal, so an unrecorded activity is more likely than a leak.",
    )
    action = f"Ask the {place} team about unplanned cleaning, filling or maintenance and add it to the schedule."
    return f"Unexplained daytime use in {place}", text, action


def _gap(incident: Incident, context: MeterContext, place: str) -> tuple[str, str, str]:
    state = "has sent no data" if incident.status == "active" else "sent no data"
    text = _join(
        f"The meter of {place} {state} since {_when(incident.start_time)} ({_span(incident.duration_h)})."
        if incident.status == "active"
        else f"The meter of {place} {state} for {_span(incident.duration_h)} from {_when(incident.start_time)}.",
        f"Expected use in this period is about {_n(rounded(incident.measurements.expected_lph))} liters per hour.",
        "This is a sensor or communication problem. It says nothing about water use, and a leak would stay "
        "unnoticed while data is missing.",
    )
    action = f"Check power, battery and signal of meter {context.meter_id}. Take a manual reading until data returns."
    return f"Sensor anomaly: no data from {place}", text, action


def _stuck(incident: Incident, context: MeterContext, place: str) -> tuple[str, str, str]:
    m = incident.measurements
    zero = incident.cause == ZERO_READING
    value = "zero" if zero else f"exactly {_n(m.frozen_value)} liters per hour"
    text = _join(
        f"The meter of {place} reported {value} for {_span(incident.duration_h)} in a row.",
        f"About {_n(rounded(m.expected_lph))} liters per hour are expected in this period, and real use changes "
        "from hour to hour.",
        "This pattern is consistent with a stuck register or a frozen data logger, not with a change in demand.",
    )
    action = (
        f"Open a tap in {place} and check whether meter {context.meter_id} moves. Replace the sensor if it does not."
    )
    title = "reads zero" if zero else "is stuck"
    return f"Sensor anomaly: meter {title} in {place}", text, action


def _crowd(incident: Incident, context: MeterContext, place: str) -> tuple[str, str, str]:
    m = incident.measurements
    share = 100 * (m.measured_lph / m.expected_lph - 1) if m.expected_lph > 0 else float("nan")
    more = 100 * (m.people / m.typical_people - 1) if m.typical_people > 0 else float("nan")
    building = BUILDING_BY_ID.get(incident.building_id)
    event = context.frame["event_flag"].to_numpy()[incident.first : incident.last + 1].any()
    text = _join(
        f"Use in {place} was {share:.0f} percent above the usual level for these hours."
        if math.isfinite(share)
        else f"Use in {place} was above the usual level.",
        f"At the same time {more:.0f} percent more people than usual were in the building "
        f"({_n(m.people)}, normally {_n(m.typical_people)})."
        if math.isfinite(more)
        else "",
        "An event was announced in the calendar." if event else "",
        "Use per person was normal, so this is higher demand and not a leak.",
    )
    owner = building.name if building else "the building"
    return (
        f"Explained: more people than usual in {place}",
        text,
        f"No repair needed. Plan flexible water use at {owner} outside the busy hours.",
    )


def _routine(incident: Incident, context: MeterContext, place: str) -> tuple[str, str, str]:
    start = context.index[incident.first]
    ramadan = calendar_features(context.index[[incident.first]])["is_ramadan"].iloc[0] == 1
    others = incident.measurements.peers
    text = _join(
        f"Use in {place} changed on {start.day} {start:%B}, when a new daily routine began"
        f"{' (Ramadan hours)' if ramadan else ''}.",
        "The model had not seen this routine before, so its expectation was wrong for the first days.",
        f"{others} other {'building' if others == 1 else 'buildings'} changed at the same time, which points to "
        "behavior and not to a leak."
        if others
        else "A leak that started on the same day cannot be ruled out yet.",
    )
    action = "No repair needed. Check again after one week, when the model has learned the new routine."
    return f"Explained: new daily routine in {place}", text, action


_WRITERS = {
    RISING_FLOW: _rising,
    CONTINUOUS_FLOW: _continuous,
    SUDDEN_FLOW: _sudden,
    VALVE_PASSING: _valve,
    OFF_SCHEDULE_CYCLE: _off_schedule,
    UNUSUAL_CYCLE: _cycle_high,
    UNUSUAL_DAYTIME: _daytime,
    DATA_GAP: _gap,
    STUCK_METER: _stuck,
    ZERO_READING: _stuck,
    HIGH_OCCUPANCY: _crowd,
    NEW_ROUTINE: _routine,
}


# --------------------------------------------------------------------------------------------------
# Evidence table
# --------------------------------------------------------------------------------------------------


def _evidence(incident: Incident, context: MeterContext) -> list[dict[str, str]]:
    """List the observations behind an alert, each with its normal value."""
    m = incident.measurements
    rows: list[dict[str, str]] = []

    def add(observation: str, value: str, normal: str) -> None:
        rows.append({"observation": observation, "value": value, "normal": normal})

    if incident.cause in (RISING_FLOW, CONTINUOUS_FLOW, NEW_ROUTINE):
        add("Night flow", f"{_n(m.measured_lph)} L/h", f"{_n(m.expected_lph)} L/h")
        add("Nights affected", f"{m.nights}", "0")
    elif incident.cause in (SUDDEN_FLOW, UNUSUAL_DAYTIME, UNUSUAL_CYCLE):
        add("Flow while flagged", f"{_n(m.measured_lph)} L/h", f"{_n(m.expected_lph)} L/h")
        add("Hours flagged", f"{m.abnormal_hours}", "0")
    elif incident.cause in (VALVE_PASSING, OFF_SCHEDULE_CYCLE):
        add("Flow outside the schedule", f"{_n(m.flow_lph)} L/h", "0 L/h")
        add("Unscheduled hours with flow", f"{m.abnormal_hours}", "0")
    elif incident.cause == HIGH_OCCUPANCY:
        add("Water use", f"{_n(m.measured_lph)} L/h", f"{_n(m.expected_lph)} L/h")
    else:
        add("Hours without valid data", f"{m.abnormal_hours}", "0")
    if math.isfinite(m.people) and math.isfinite(m.typical_people):
        add("People present", _n(m.people), _n(m.typical_people))
    if incident.leak_probability is not None:
        add(
            "Leak probability (estimate)",
            _percent(incident.leak_probability),
            _percent(LeakFilterConfig().base_rate),
        )
    names = [METHOD_LABELS[name] for name in incident.methods if name in METHOD_LABELS]
    if names and incident.methods != [d.EXPLAINED]:
        add("Methods that agree", ", ".join(names), "")
    return rows
