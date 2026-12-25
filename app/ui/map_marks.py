"""Turn zone results into marks for the site plan."""

from __future__ import annotations

from waterwise.anomaly_detection.incidents import CAUSE_LABELS, DATA_GAP, HIGH_OCCUPANCY, NEW_ROUTINE

from .components import CLASS_STYLE, RISK_COLORS, RISK_ICONS
from .data import NORMAL, RISK_LABELS, ZoneStatus
from .site_plan import ZoneMark
from .text import liters, m3, number, signed
from .theme import Palette

_SHORT_CAUSES = {DATA_GAP: "no data", HIGH_OCCUPANCY: "more people", NEW_ROUTINE: "new routine"}


def _value(status: ZoneStatus) -> str:
    incident = status.incident
    if incident is None:
        return ""
    if incident.abnormal_l_per_day:
        return f"+{liters(incident.abnormal_l_per_day)}/day"
    return _SHORT_CAUSES.get(incident.cause, "check meter")


def _details(status: ZoneStatus) -> tuple[tuple[str, str], ...]:
    rows = [("Last 24 hours", m3(status.day.use_l, 1)), ("Expected", m3(status.day.expected_l, 1))]
    if status.day.estimated_share > 0.005:
        rows.append(("Estimated part", f"{number(100 * status.day.estimated_share)}%"))
    rows.append(("Per square meter", f"{number(status.intensity, 1)} L/day"))
    return tuple(rows)


def risk_marks(status: dict[str, ZoneStatus]) -> dict[str, ZoneMark]:
    """Zones colored by risk level."""
    marks = {}
    for zone_id, s in status.items():
        cause = f": {CAUSE_LABELS[s.incident.cause]}" if s.incident else ""
        marks[zone_id] = ZoneMark(
            zone_id=zone_id,
            color=RISK_COLORS[s.risk],
            icon=CLASS_STYLE[s.incident.classification][1] if s.incident else RISK_ICONS[s.risk],
            value=_value(s),
            headline=f"{RISK_LABELS[s.risk]}{cause}",
            details=_details(s),
            strength=30 if s.risk == NORMAL else 42,
        )
    return marks


def intensity_marks(status: dict[str, ZoneStatus], p: Palette) -> dict[str, ZoneMark]:
    """Zones colored by daily use per square meter.

    The cooling plant is very small for its use, so it gets the full color without setting the scale for the others.
    """
    marks = {}
    top = max(s.intensity for z, s in status.items() if z != "MAL-CP")
    for zone_id, s in status.items():
        share = min(s.intensity / top, 1.0)
        change = signed(s.day.deviation_pct)
        marks[zone_id] = ZoneMark(
            zone_id=zone_id,
            color=p.blue,
            icon="drop",
            value=f"{number(s.intensity, 1)} L/m\u00b2",
            headline=f"{change}% compared with the expected use of the last 24 hours",
            details=_details(s),
            strength=round(10 + 80 * share),
        )
    return marks
