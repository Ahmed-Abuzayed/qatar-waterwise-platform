"""Static definition of the *Doha Mixed-Use District* scenario.

Everything in this module is fictional. Building names, sizes, populations, irrigation programs
and flow rates are engineering-style assumptions chosen to give plausible orders of magnitude. None
of them describes a real property in Qatar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import pandas as pd

from .calendar import calendar_features

DISTRICT_NAME = "Doha Mixed-Use District"

#: Shared district demand limit used in the scenario (simulated, m3 per hour).
DEFAULT_PEAK_LIMIT_M3H = 45.0


class EndUse(StrEnum):
    """Water end-use categories shown in the decomposition."""

    INDOOR = "indoor"
    RESTROOMS = "restrooms"
    KITCHENS = "kitchens"
    HOTEL_ROOMS = "hotel_rooms"
    IRRIGATION = "irrigation"
    CLEANING = "cleaning"
    COOLING = "cooling"
    UNKNOWN = "unknown"


END_USE_LABELS: dict[str, str] = {
    EndUse.INDOOR: "Indoor use",
    EndUse.RESTROOMS: "Restrooms",
    EndUse.KITCHENS: "Kitchens",
    EndUse.HOTEL_ROOMS: "Hotel rooms",
    EndUse.IRRIGATION: "Irrigation",
    EndUse.CLEANING: "Cleaning",
    EndUse.COOLING: "Cooling-related systems",
    EndUse.UNKNOWN: "Unknown or unmetered",
}

BUILDING_TYPE_LABELS: dict[str, str] = {
    "hotel": "Hotel",
    "residential": "Residential",
    "school": "School",
    "mall": "Shopping center",
    "office": "Office",
    "landscaping": "Landscaping operator",
    "other": "Other",
}


@dataclass(frozen=True)
class MapShape:
    """Box on the schematic site plan in arbitrary units. It does not show a real place.

    ``x`` grows to the right and ``y`` toward the viewer. A height of zero stands for a lawn.
    """

    x: float
    y: float
    width: float
    depth: float
    height: float = 0.0
    #: Height at which the box starts, for a tower on top of a podium.
    base: float = 0.0


@dataclass(frozen=True)
class Building:
    """A water user with one owner and one bill."""

    building_id: str
    name: str
    building_type: str
    floor_area_m2: float
    design_population: int
    description: str


@dataclass(frozen=True)
class Zone:
    """A metered part of a building or an irrigation area."""

    zone_id: str
    building_id: str
    name: str
    kind: str  # "indoor", "cooling" or "irrigation"
    area_m2: float
    meter_id: str
    meter_resolution_l: float
    meter_max_flow_lph: float
    #: End uses that physically exist in the zone.
    end_uses: tuple[EndUse, ...]
    #: Assumed split of the occupancy-driven use between end uses that share one driver.
    #: This cannot be identified from a single meter, so it is an input assumption.
    occupancy_split: dict[EndUse, float] = field(default_factory=dict)
    #: Flow while an irrigation cycle runs (irrigation zones only).
    design_flow_lph: float = 0.0
    shape: MapShape | None = None

    @property
    def is_irrigation(self) -> bool:
        """True for irrigation zones."""
        return self.kind == "irrigation"


BUILDINGS: tuple[Building, ...] = (
    Building(
        "HTL-01", "District Hotel", "hotel", 24_000, 520,
        "280-room hotel with restaurants, laundry and a pool deck.",
    ),
    Building(
        "RES-01", "Residential Tower A", "residential", 21_000, 380,
        "Residential tower with about 380 residents.",
    ),
    Building(
        "RES-02", "Residential Tower B", "residential", 14_500, 260,
        "Residential tower with about 260 residents.",
    ),
    Building(
        "SCH-01", "District School", "school", 9_500, 900,
        "Day school for about 900 students and staff.",
    ),
    Building(
        "MAL-01", "District Mall", "mall", 32_000, 1_650,
        "Shopping center with a food court and a central cooling plant.",
    ),
    Building(
        "LND-01", "Landscape Services", "landscaping", 0, 0,
        "Operator of the three district irrigation zones. Has no indoor demand.",
    ),
)  # fmt: skip

_RES_SPLIT = {EndUse.INDOOR: 0.50, EndUse.RESTROOMS: 0.28, EndUse.KITCHENS: 0.22}

ZONES: tuple[Zone, ...] = (
    Zone(
        "HTL-GR", "HTL-01", "Guest rooms", "indoor", 15_000, "MTR-HTL-GR", 10, 30_000,
        (EndUse.HOTEL_ROOMS, EndUse.CLEANING, EndUse.UNKNOWN),
        {EndUse.HOTEL_ROOMS: 1.0},
        shape=MapShape(1.0, 0.7, 1.9, 1.0, 2.7, 0.7),
    ),
    Zone(
        "HTL-PD", "HTL-01", "Podium (kitchens, laundry, public areas)", "indoor", 9_000, "MTR-HTL-PD",
        10, 25_000,
        (EndUse.KITCHENS, EndUse.RESTROOMS, EndUse.CLEANING, EndUse.COOLING, EndUse.UNKNOWN),
        {EndUse.KITCHENS: 0.62, EndUse.RESTROOMS: 0.38},
        shape=MapShape(0.6, 0.4, 2.9, 1.8, 0.7),
    ),
    Zone(
        "RSA-AP", "RES-01", "Tower A apartments", "indoor", 21_000, "MTR-RSA-AP", 10, 22_000,
        (EndUse.INDOOR, EndUse.RESTROOMS, EndUse.KITCHENS, EndUse.CLEANING, EndUse.UNKNOWN),
        _RES_SPLIT,
        shape=MapShape(5.5, 0.5, 1.5, 1.5, 4.2),
    ),
    Zone(
        "RSB-AP", "RES-02", "Tower B apartments", "indoor", 14_500, "MTR-RSB-AP", 10, 18_000,
        (EndUse.INDOOR, EndUse.RESTROOMS, EndUse.KITCHENS, EndUse.CLEANING, EndUse.UNKNOWN),
        _RES_SPLIT,
        shape=MapShape(8.1, 0.5, 1.5, 1.5, 3.3),
    ),
    Zone(
        "SCH-BL", "SCH-01", "School block", "indoor", 9_500, "MTR-SCH-BL", 10, 15_000,
        (EndUse.RESTROOMS, EndUse.KITCHENS, EndUse.CLEANING, EndUse.UNKNOWN),
        {EndUse.RESTROOMS: 0.78, EndUse.KITCHENS: 0.22},
        shape=MapShape(5.4, 5.7, 2.3, 1.6, 0.9),
    ),
    Zone(
        "MAL-RT", "MAL-01", "Retail and food court", "indoor", 30_000, "MTR-MAL-RT", 10, 25_000,
        (EndUse.RESTROOMS, EndUse.KITCHENS, EndUse.CLEANING, EndUse.UNKNOWN),
        {EndUse.RESTROOMS: 0.60, EndUse.KITCHENS: 0.40},
        shape=MapShape(0.5, 5.6, 2.5, 2.0, 1.1),
    ),
    Zone(
        "MAL-CP", "MAL-01", "Central cooling plant", "cooling", 2_000, "MTR-MAL-CP", 10, 15_000,
        (EndUse.COOLING, EndUse.UNKNOWN),
        shape=MapShape(3.15, 5.9, 0.85, 1.6, 0.8),
    ),
    Zone(
        "IRR-Z1", "LND-01", "Irrigation Zone 1 (hotel gardens)", "irrigation", 3_500, "MTR-IRR-Z1",
        10, 20_000,
        (EndUse.IRRIGATION, EndUse.UNKNOWN),
        design_flow_lph=7_900,
        shape=MapShape(0.5, 2.6, 3.4, 1.5),
    ),
    Zone(
        "IRR-Z2", "LND-01", "Irrigation Zone 2 (central park)", "irrigation", 8_000, "MTR-IRR-Z2",
        10, 35_000,
        (EndUse.IRRIGATION, EndUse.UNKNOWN),
        design_flow_lph=14_400,
        shape=MapShape(5.4, 2.4, 5.2, 1.8),
    ),
    Zone(
        "IRR-Z3", "LND-01", "Irrigation Zone 3 (school sports field)", "irrigation", 5_000, "MTR-IRR-Z3",
        10, 28_000,
        (EndUse.IRRIGATION, EndUse.UNKNOWN),
        design_flow_lph=11_250,
        shape=MapShape(8.2, 5.6, 2.5, 1.8),
    ),
)  # fmt: skip

BUILDING_BY_ID: dict[str, Building] = {b.building_id: b for b in BUILDINGS}
ZONE_BY_ID: dict[str, Zone] = {z.zone_id: z for z in ZONES}
ZONE_BY_METER: dict[str, Zone] = {z.meter_id: z for z in ZONES}
METER_IDS: tuple[str, ...] = tuple(z.meter_id for z in ZONES)
IRRIGATION_ZONE_IDS: tuple[str, ...] = tuple(z.zone_id for z in ZONES if z.is_irrigation)


@dataclass(frozen=True)
class IrrigationProgram:
    """One irrigation start time that applies during a season."""

    zone_id: str
    season: str
    start_hour: int
    duration_h: int

    @property
    def hours(self) -> tuple[int, ...]:
        """Hours of the day during which the program runs."""
        return tuple((self.start_hour + i) % 24 for i in range(self.duration_h))


#: Seasons as (month, day) start points; each season lasts until the next one starts.
_SEASON_STARTS: tuple[tuple[tuple[int, int], str], ...] = (
    ((3, 16), "shoulder"),
    ((5, 16), "summer"),
    ((10, 1), "shoulder"),
    ((11, 16), "winter"),
)

IRRIGATION_PROGRAMS: tuple[IrrigationProgram, ...] = (
    IrrigationProgram("IRR-Z1", "winter", 6, 1),
    IrrigationProgram("IRR-Z1", "winter", 17, 1),
    IrrigationProgram("IRR-Z1", "shoulder", 5, 2),
    IrrigationProgram("IRR-Z1", "shoulder", 18, 1),
    IrrigationProgram("IRR-Z1", "summer", 5, 2),
    IrrigationProgram("IRR-Z1", "summer", 18, 2),
    IrrigationProgram("IRR-Z2", "winter", 6, 2),
    IrrigationProgram("IRR-Z2", "shoulder", 6, 2),
    IrrigationProgram("IRR-Z2", "shoulder", 17, 1),
    IrrigationProgram("IRR-Z2", "summer", 6, 2),
    IrrigationProgram("IRR-Z2", "summer", 17, 3),
    IrrigationProgram("IRR-Z3", "winter", 16, 2),
    IrrigationProgram("IRR-Z3", "shoulder", 5, 1),
    IrrigationProgram("IRR-Z3", "shoulder", 16, 2),
    IrrigationProgram("IRR-Z3", "summer", 5, 2),
    IrrigationProgram("IRR-Z3", "summer", 16, 2),
)


@dataclass(frozen=True)
class CleaningProgram:
    """Recurring cleaning, laundry or washdown work in a zone."""

    zone_id: str
    name: str
    start_hour: int
    duration_h: int
    flow_lph: float
    #: "daily", "school_days" or weekday numbers (Monday is 0).
    days: str | tuple[int, ...] = "daily"

    @property
    def hours(self) -> tuple[int, ...]:
        """Hours of the day during which the program runs."""
        return tuple((self.start_hour + i) % 24 for i in range(self.duration_h))


CLEANING_PROGRAMS: tuple[CleaningProgram, ...] = (
    CleaningProgram("HTL-GR", "Housekeeping", 10, 4, 700),
    CleaningProgram("HTL-PD", "Laundry and washdown", 8, 8, 1_300),
    CleaningProgram("RSA-AP", "Common-area cleaning", 8, 2, 450, (6, 1, 3)),
    CleaningProgram("RSB-AP", "Common-area cleaning", 8, 2, 350, (6, 1, 3)),
    CleaningProgram("SCH-BL", "Classroom cleaning", 15, 2, 900, "school_days"),
    CleaningProgram("MAL-RT", "Pre-opening washdown", 6, 3, 1_500),
)


def season_of(timestamps: pd.DatetimeIndex) -> np.ndarray:
    """Return the irrigation season name for each timestamp."""
    key = np.asarray(timestamps.month) * 100 + np.asarray(timestamps.day)
    season = np.full(len(key), "winter", dtype=object)
    for (month, day), name in _SEASON_STARTS:
        season[key >= month * 100 + day] = name
    return season


def irrigation_schedule(zone_id: str, timestamps: pd.DatetimeIndex) -> np.ndarray:
    """Return 1 for every hour in which the zone's irrigation program is scheduled to run."""
    season = season_of(timestamps)
    hour = np.asarray(timestamps.hour)
    scheduled = np.zeros(len(timestamps), dtype=np.int8)
    for program in IRRIGATION_PROGRAMS:
        if program.zone_id == zone_id:
            scheduled[(season == program.season) & np.isin(hour, program.hours)] = 1
    return scheduled


def cleaning_schedule(zone_id: str, timestamps: pd.DatetimeIndex) -> np.ndarray:
    """Return 1 for every hour in which planned cleaning work runs in the zone."""
    hour = np.asarray(timestamps.hour)
    weekday = np.asarray(timestamps.day_of_week)
    scheduled = np.zeros(len(timestamps), dtype=np.int8)
    for program in CLEANING_PROGRAMS:
        if program.zone_id != zone_id:
            continue
        if program.days == "daily":
            day_ok = np.ones(len(timestamps), dtype=bool)
        elif program.days == "school_days":
            day_ok = calendar_features(timestamps)["is_school_day"].to_numpy(dtype=bool)
        else:
            day_ok = np.isin(weekday, program.days)
        scheduled[day_ok & np.isin(hour, program.hours)] = 1
    return scheduled


def zones_of(building_id: str) -> tuple[Zone, ...]:
    """Return the zones that belong to a building."""
    return tuple(z for z in ZONES if z.building_id == building_id)
