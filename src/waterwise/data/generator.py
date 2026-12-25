"""Reproducible synthetic data generator for the Doha Mixed-Use District.

The generator is deliberately richer than the models that analyze its output: it contains
temperature-dependent behavior, day-to-day randomness, autocorrelated noise, shifted Ramadan
routines and random gaps. The analytics therefore face model mismatch, as they would in reality.

Monthly mean air temperature follows published normals for Doha (WMO station 41170, as listed by the
Japan Meteorological Agency). All other values are synthetic assumptions.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .calendar import calendar_features
from .district import (
    BUILDING_BY_ID,
    BUILDINGS,
    CLEANING_PROGRAMS,
    ZONES,
    EndUse,
    Zone,
    cleaning_schedule,
    irrigation_schedule,
)
from .events import (
    GRADUAL_LEAK,
    IRRIGATION_WRONG_TIME,
    OCCUPANCY_SPIKE,
    SENSOR_DROPOUT,
    SENSOR_STUCK,
    EventSpec,
    RandomEventMix,
    events_to_frame,
    random_events,
    scripted_events,
)

logger = logging.getLogger(__name__)

DEFAULT_START = "2025-10-01"
DEFAULT_DAYS = 365
BURN_IN_DAYS = 56

#: Mean air temperature by month in Doha (published normals, degrees Celsius).
MONTHLY_MEAN_TEMPERATURE_C = (18.2, 19.3, 22.5, 27.4, 33.0, 35.7, 36.4, 35.9, 33.9, 30.6, 25.4, 20.5)
#: Half of the assumed mean daily temperature range by month (synthetic).
MONTHLY_HALF_RANGE_C = (3.9, 4.2, 4.7, 5.3, 5.9, 6.1, 5.6, 5.2, 5.2, 4.9, 4.2, 3.8)
#: Assumed mean relative humidity by month (synthetic).
MONTHLY_MEAN_HUMIDITY = (71, 69, 62, 52, 42, 40, 48, 55, 58, 60, 65, 71)

READING_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "building_id",
    "building_type",
    "zone_id",
    "meter_id",
    "consumption_l",
    "occupancy",
    "temperature_c",
    "humidity_pct",
    "irrigation_on",
    "cleaning_on",
    "event_flag",
    "meter_status",
    "simulated_anomaly",
)


@dataclass(frozen=True)
class SimulationConfig:
    """Inputs of one simulation run.

    The driver overrides (``temperature_offset_c`` and ``occupancy_multiplier``) reuse the same random
    numbers, which makes counterfactual comparisons possible: "the same year, but 3 degrees hotter".
    """

    start: str = DEFAULT_START
    days: int = DEFAULT_DAYS
    seed: int = 42
    #: "scripted" for the demonstration calendar, "random" for evaluation datasets, "none" for clean data.
    event_mode: str = "scripted"
    event_mix: RandomEventMix = field(default_factory=RandomEventMix)
    missing_rate: float = 0.002
    temperature_offset_c: float = 0.0
    occupancy_multiplier: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.days < 1:
            raise ValueError("days must be at least 1.")
        if self.event_mode not in ("scripted", "random", "none"):
            raise ValueError("event_mode must be 'scripted', 'random' or 'none'.")
        if not 0 <= self.missing_rate < 0.5:
            raise ValueError("missing_rate must be between 0 and 0.5.")


@dataclass(frozen=True)
class SimulatedDataset:
    """Everything the simulator produced.

    ``readings`` is what an operator would see. ``components`` and ``events`` are hidden ground truth
    that only evaluation code may use.
    """

    config: SimulationConfig
    readings: pd.DataFrame
    components: pd.DataFrame
    events: pd.DataFrame


# --------------------------------------------------------------------------------------------------
# Behavioral profiles (relative use by hour of day, normalized to a mean of 1)
# --------------------------------------------------------------------------------------------------


def _profile(values: tuple[float, ...]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array / array.mean()


_RES_INDOOR = _profile(
    (0.6, 0.4, 0.3, 0.3, 0.6, 1.6, 2.6, 2.4, 1.6, 1.1, 0.9, 0.9, 1.0, 1.1, 1.0, 0.9, 1.0, 1.3, 1.7, 2.0, 2.1,
     1.8, 1.3, 0.9)
)  # fmt: skip
_RESTROOM = _profile(
    (0.7, 0.5, 0.45, 0.45, 0.6, 1.2, 1.8, 1.6, 1.2, 1.0, 1.0, 1.0, 1.1, 1.1, 1.0, 1.0, 1.1, 1.2, 1.3, 1.4, 1.4,
     1.4, 1.2, 0.9)
)  # fmt: skip
_KITCHEN = _profile(
    (0.2, 0.1, 0.1, 0.1, 0.3, 0.8, 1.4, 1.5, 1.2, 1.0, 1.1, 1.6, 2.0, 1.6, 0.9, 0.7, 0.8, 1.2, 2.0, 2.4, 1.8,
     1.1, 0.6, 0.3)
)  # fmt: skip
_HOTEL_ROOM = _profile(
    (0.7, 0.4, 0.3, 0.3, 0.6, 1.5, 2.7, 3.0, 2.4, 1.6, 1.1, 0.9, 0.8, 0.8, 0.9, 1.0, 1.3, 1.6, 1.9, 2.0, 1.9,
     1.7, 1.4, 1.0)
)  # fmt: skip
_PUBLIC_RESTROOM = _profile(
    (0.6, 0.6, 0.6, 0.6, 0.6, 0.8, 0.9, 1.0, 1.0, 1.1, 1.1, 1.1, 1.2, 1.2, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1,
     1.1, 1.0, 0.8)
)  # fmt: skip

#: Average liters per person present per hour, by zone and end use (synthetic).
_USE_RATES: dict[str, dict[EndUse, tuple[float, np.ndarray]]] = {
    "HTL-GR": {EndUse.HOTEL_ROOMS: (13.0, _HOTEL_ROOM)},
    "HTL-PD": {EndUse.KITCHENS: (3.6, _KITCHEN), EndUse.RESTROOMS: (2.3, _PUBLIC_RESTROOM)},
    "RSA-AP": {
        EndUse.INDOOR: (6.6, _RES_INDOOR),
        EndUse.RESTROOMS: (3.7, _RESTROOM),
        EndUse.KITCHENS: (2.8, _KITCHEN),
    },
    "RSB-AP": {
        EndUse.INDOOR: (6.9, _RES_INDOOR),
        EndUse.RESTROOMS: (3.8, _RESTROOM),
        EndUse.KITCHENS: (3.0, _KITCHEN),
    },
    "SCH-BL": {EndUse.RESTROOMS: (2.6, _PUBLIC_RESTROOM), EndUse.KITCHENS: (0.7, _KITCHEN)},
    "MAL-RT": {EndUse.RESTROOMS: (2.3, _PUBLIC_RESTROOM), EndUse.KITCHENS: (1.5, _KITCHEN)},
}

#: Small constant background flow that no driver explains (liters per hour).
_BACKGROUND_LPH = {
    "HTL-GR": 60, "HTL-PD": 70, "RSA-AP": 55, "RSB-AP": 40, "SCH-BL": 30, "MAL-RT": 60, "MAL-CP": 40,
    "IRR-Z1": 0, "IRR-Z2": 0, "IRR-Z3": 0,
}  # fmt: skip

#: Standard deviation of the hourly multiplicative noise.
_NOISE_SIGMA = {"indoor": 0.09, "cooling": 0.07, "irrigation": 0.025}

_WORKDAY_PRESENCE = np.array(
    [0.97, 0.97, 0.97, 0.97, 0.96, 0.95, 0.85, 0.62, 0.48, 0.42, 0.40, 0.40, 0.42, 0.47, 0.52, 0.58, 0.66, 0.74,
     0.80, 0.85, 0.90, 0.93, 0.95, 0.96]
)  # fmt: skip
_WEEKEND_PRESENCE = np.array(
    [0.94, 0.95, 0.96, 0.96, 0.96, 0.96, 0.94, 0.91, 0.86, 0.80, 0.74, 0.70, 0.68, 0.70, 0.72, 0.72, 0.69, 0.66,
     0.64, 0.66, 0.72, 0.80, 0.87, 0.92]
)  # fmt: skip
_GUEST_PRESENCE = np.array(
    [0.94, 0.95, 0.96, 0.96, 0.96, 0.95, 0.92, 0.85, 0.72, 0.56, 0.46, 0.42, 0.43, 0.46, 0.49, 0.52, 0.56, 0.61,
     0.66, 0.70, 0.76, 0.82, 0.88, 0.92]
)  # fmt: skip
_HOTEL_STAFF = np.array(
    [18, 16, 16, 16, 20, 40, 75, 105, 120, 125, 125, 120, 115, 110, 105, 100, 95, 95, 95, 85, 70, 55, 35, 24]
)  # fmt: skip
_SCHOOL_PRESENCE = np.array(
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.16, 0.95, 1.0, 1.0, 1.0, 1.0, 1.0, 0.86, 0.36, 0.14, 0.07, 0.04, 0.02, 0.01,
     0.0, 0.0, 0.0, 0.0]
)  # fmt: skip
_MALL_VISITORS = np.array(
    [0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.10, 0.28, 0.40, 0.52, 0.56, 0.52, 0.54, 0.64, 0.78, 0.93,
     1.0, 1.0, 0.86, 0.45, 0.12]
)  # fmt: skip
_MALL_RAMADAN = np.array(
    [0.62, 0.22, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.06, 0.16, 0.22, 0.25, 0.26, 0.27, 0.27, 0.22, 0.16, 0.30,
     0.72, 1.0, 1.18, 1.15, 0.95]
)  # fmt: skip


# --------------------------------------------------------------------------------------------------
# Drivers
# --------------------------------------------------------------------------------------------------


def _ar1(rng: np.random.Generator, size: int, phi: float, sigma: float) -> np.ndarray:
    """Stationary AR(1) series with marginal standard deviation ``sigma``."""
    shocks = rng.normal(0.0, 1.0, size)
    series = np.empty(size)
    series[0] = shocks[0]
    scale = np.sqrt(1.0 - phi**2)
    for i in range(1, size):
        series[i] = phi * series[i - 1] + scale * shocks[i]
    return series * sigma


def _monthly_curve(index: pd.DatetimeIndex, monthly: tuple[float, ...]) -> np.ndarray:
    """Interpolate monthly values smoothly through the middle of each month."""
    day_of_year = np.asarray(index.day_of_year) + np.asarray(index.hour) / 24.0
    centers = np.array([15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258, 288.5, 319, 349.5])
    x = np.concatenate([centers - 365.0, centers, centers + 365.0])
    y = np.tile(np.asarray(monthly, dtype=float), 3)
    return np.interp(day_of_year, x, y)


def simulate_weather(
    index: pd.DatetimeIndex, rng: np.random.Generator, temperature_offset_c: float = 0.0
) -> pd.DataFrame:
    """Simulate hourly temperature and relative humidity."""
    n_days = len(index) // 24 + 2
    day_number = np.asarray((index - index[0]) / pd.Timedelta(days=1), dtype=float)
    daily_anomaly = _ar1(rng, n_days, 0.75, 1.3)
    slow = np.interp(day_number, np.arange(n_days), daily_anomaly)
    hour = np.asarray(index.hour)
    diurnal = np.cos(2 * np.pi * (hour - 14.5) / 24.0)
    temperature = (
        _monthly_curve(index, MONTHLY_MEAN_TEMPERATURE_C)
        + slow
        + _monthly_curve(index, MONTHLY_HALF_RANGE_C) * diurnal
        + _ar1(rng, len(index), 0.6, 0.35)
    )
    humidity = (
        _monthly_curve(index, MONTHLY_MEAN_HUMIDITY) - 14.0 * diurnal - 1.2 * slow + _ar1(rng, len(index), 0.9, 6.0)
    )
    return pd.DataFrame(
        {
            "temperature_c": np.round(temperature + temperature_offset_c, 1),
            "humidity_pct": np.round(np.clip(humidity, 8, 98), 0),
        },
        index=index,
    )


def _daily_factor(rng: np.random.Generator, n_hours: int, phi: float, sigma: float) -> np.ndarray:
    """Day-level random multiplier repeated over the hours of each day."""
    days = n_hours // 24 + 1
    return np.exp(np.repeat(_ar1(rng, days, phi, sigma), 24)[:n_hours])


def simulate_occupancy(
    index: pd.DatetimeIndex,
    rng: np.random.Generator,
    events: tuple[EventSpec, ...],
    multiplier: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Simulate the number of people present in each building, hour by hour."""
    multiplier = multiplier or {}
    calendar = calendar_features(index)
    hour = calendar["hour"].to_numpy()
    weekend = (calendar["is_weekend"] | calendar["is_holiday"]).to_numpy(dtype=bool)
    ramadan = calendar["is_ramadan"].to_numpy(dtype=bool)
    school_day = calendar["is_school_day"].to_numpy(dtype=bool)
    day_of_year = np.asarray(index.day_of_year)
    month = np.asarray(index.month)
    n = len(index)
    people: dict[str, np.ndarray] = {}

    # Hotel: guests in house, visitors and staff.
    share = 0.70 + 0.10 * np.cos(2 * np.pi * (day_of_year - 15) / 365.0)
    share = np.clip(share * _daily_factor(rng, n, 0.85, 0.08) * np.where(weekend, 1.05, 1.0), 0.3, 0.98)
    guests = 280 * 1.6 * share
    people["HTL-01"] = guests * _GUEST_PRESENCE[hour] + _HOTEL_STAFF[hour]

    # Residential towers: residents at home, with summer travel.
    away = np.where(np.isin(month, (7, 8)), 0.17, np.where(month == 12, 0.05, 0.0))
    presence = np.where(weekend, _WEEKEND_PRESENCE[hour], _WORKDAY_PRESENCE[hour])
    presence = np.where(ramadan, np.minimum(presence + 0.08, 0.98), presence)
    for building_id in ("RES-01", "RES-02"):
        residents = BUILDING_BY_ID[building_id].design_population
        people[building_id] = residents * (1 - away) * presence * _daily_factor(rng, n, 0.7, 0.03)

    # School: full on school days, a few staff otherwise.
    pupils = BUILDING_BY_ID["SCH-01"].design_population * _SCHOOL_PRESENCE[hour]
    caretaker = np.where((hour >= 7) & (hour <= 15), np.where(weekend, 3, 12), 1)
    people["SCH-01"] = np.where(school_day, pupils * _daily_factor(rng, n, 0.3, 0.03), 0) + caretaker

    # Mall: evening peak, busier at weekends, night-time pattern in Ramadan.
    visitors = np.where(ramadan, _MALL_RAMADAN[hour], _MALL_VISITORS[hour])
    dow = calendar["dow"].to_numpy()
    busy_day = np.where(np.isin(dow, (3, 4, 5)) | weekend, 1.32, 1.0)
    late = np.where(np.isin(dow, (3, 4, 5)) & (hour >= 22) & ~ramadan, 0.35, 0.0)
    friday_morning = np.where((dow == 4) & (hour < 13) & ~ramadan, 0.35, 1.0)
    staff = np.where((hour >= 8) & (hour <= 23), 130, 12)
    people["MAL-01"] = 1_050 * (visitors * friday_morning + late) * busy_day * _daily_factor(rng, n, 0.5, 0.07) + staff

    # Landscaping has no occupants: occupancy is not applicable.
    people["LND-01"] = np.full(n, np.nan)

    frame = pd.DataFrame(people, index=index)
    for building_id, factor in multiplier.items():
        if building_id in frame.columns:
            frame[building_id] = frame[building_id] * float(factor)
    for event in events:
        if event.event_type == OCCUPANCY_SPIKE:
            active = _event_mask(index, event)
            ramp = _spike_shape(hour, event.hours)
            frame[event.target] = frame[event.target].to_numpy() + active * ramp * event.magnitude
    noise = 1.0 + rng.normal(0.0, 0.02, frame.shape)
    return (frame * noise).clip(lower=0).round(0)


def _event_mask(index: pd.DatetimeIndex, event: EventSpec) -> np.ndarray:
    """Hours in which an event is active, honouring its hour-of-day window."""
    active = np.asarray((index >= event.start) & (index < event.end))
    if event.hours:
        active &= np.isin(np.asarray(index.hour), event.hours)
    return active


def _spike_shape(hour: np.ndarray, hours: tuple[int, ...]) -> np.ndarray:
    """Bell-shaped arrival curve over the opening hours of an event."""
    if not hours:
        return np.ones(len(hour))
    first, last = min(hours), max(hours)
    center = (first + last) / 2 + 0.15 * (last - first)
    width = max((last - first) / 2.6, 1.0)
    return np.exp(-0.5 * ((hour - center) / width) ** 2)


# --------------------------------------------------------------------------------------------------
# Water use
# --------------------------------------------------------------------------------------------------


def _shift_profile(profile: np.ndarray, hour: np.ndarray, day_type: np.ndarray) -> np.ndarray:
    """Look up the hourly profile, with later mornings at weekends and late nights in Ramadan."""
    base = profile[hour]
    weekend = 0.55 * profile[(hour - 2) % 24] + 0.45 * profile[hour]
    # Ramadan: quiet daytime, busy from sunset to the pre-dawn meal.
    night_boost = np.where((hour >= 18) | (hour <= 3), 1.45, np.where((hour >= 8) & (hour <= 16), 0.72, 1.0))
    ramadan = (0.5 * profile[hour] + 0.5 * profile[(hour - 5) % 24]) * night_boost
    return np.where(day_type == "ramadan", ramadan, np.where(day_type == "weekend", weekend, base))


def _cooling_use(zone_id: str, weather: pd.DataFrame, hour: np.ndarray) -> np.ndarray:
    """Cooling-tower make-up water (liters per hour) as a function of heat and operating hours."""
    temperature = weather["temperature_c"].to_numpy()
    humidity = weather["humidity_pct"].to_numpy()
    if zone_id == "HTL-PD":
        load = np.maximum(temperature - 20.0, 0.0) ** 1.08
        operating = np.where((hour >= 8) & (hour <= 22), 1.0, 0.62)
        return 38.0 * load * operating * (1.0 + 0.10 * (55 - humidity) / 55)
    if zone_id == "MAL-CP":
        load = np.maximum(temperature - 18.0, 0.0) ** 1.08
        operating = np.where((hour >= 9) & (hour <= 22), 1.0, 0.30)
        return 210.0 + 122.0 * load * operating * (1.0 + 0.14 * (55 - humidity) / 55)
    return np.zeros(len(weather))


def _leak_flow(index: pd.DatetimeIndex, event: EventSpec) -> np.ndarray:
    """Extra flow caused by a water event (liters per hour)."""
    active = _event_mask(index, event).astype(float)
    if event.event_type == GRADUAL_LEAK and event.ramp_h > 0:
        elapsed = np.asarray((index - event.start) / pd.Timedelta(hours=1), dtype=float)
        active *= np.clip(elapsed / event.ramp_h, 0.0, 1.0)
    return active * event.magnitude


def _simulate_zone(
    zone: Zone,
    index: pd.DatetimeIndex,
    calendar: pd.DataFrame,
    weather: pd.DataFrame,
    occupancy: np.ndarray,
    events: tuple[EventSpec, ...],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Simulate the true end-use components of one zone, before metering."""
    n = len(index)
    hour = calendar["hour"].to_numpy()
    day_type = calendar["day_type"].to_numpy()
    components = {use.value: np.zeros(n) for use in EndUse}
    noise = np.exp(_ar1(rng, n, 0.55, _NOISE_SIGMA[zone.kind]))
    day_noise = _daily_factor(rng, n, 0.6, 0.035 if zone.kind != "irrigation" else 0.015)
    jitter = noise * day_noise

    if zone.zone_id in _USE_RATES:
        # People use slightly more water on hot days (showers, drinking, laundry).
        warmth = 1.0 + 0.006 * (weather["temperature_c"].rolling(24, min_periods=1).mean().to_numpy() - 27.0)
        for end_use, (rate, profile) in _USE_RATES[zone.zone_id].items():
            shape = _shift_profile(profile, hour, day_type)
            components[end_use.value] = np.nan_to_num(occupancy) * rate * shape * warmth * jitter

    cleaning_on = cleaning_schedule(zone.zone_id, index).astype(float)
    if cleaning_on.any():
        flow = sum(p.flow_lph for p in CLEANING_PROGRAMS if p.zone_id == zone.zone_id)
        components[EndUse.CLEANING.value] = cleaning_on * flow * np.exp(rng.normal(0.0, 0.12, n))

    if EndUse.COOLING in zone.end_uses:
        components[EndUse.COOLING.value] = _cooling_use(zone.zone_id, weather, hour) * jitter

    if zone.is_irrigation:
        scheduled = irrigation_schedule(zone.zone_id, index).astype(float)
        components[EndUse.IRRIGATION.value] = scheduled * zone.design_flow_lph * jitter

    background = _BACKGROUND_LPH[zone.zone_id] * np.exp(rng.normal(0.0, 0.10, n))
    leak = np.zeros(n)
    for event in events:
        if event.target != zone.zone_id or event.event_type in (SENSOR_DROPOUT, SENSOR_STUCK):
            continue
        extra = _leak_flow(index, event)
        if event.event_type == IRRIGATION_WRONG_TIME:
            # An extra irrigation run: real irrigation water, delivered at the wrong time.
            running = components[EndUse.IRRIGATION.value] > 0
            leak += np.where(running, 0.0, extra * noise)
        else:
            if zone.is_irrigation:
                # A passing valve only leaks while the valve is meant to be closed.
                extra = np.where(irrigation_schedule(zone.zone_id, index) > 0, 0.0, extra)
            leak += extra * np.exp(rng.normal(0.0, 0.04, n))
    components[EndUse.UNKNOWN.value] = background + leak
    components["abnormal"] = leak
    return components


def _apply_sensor_faults(
    metered: np.ndarray,
    status: np.ndarray,
    zone: Zone,
    index: pd.DatetimeIndex,
    events: tuple[EventSpec, ...],
) -> None:
    """Blank or freeze readings in place while a sensor fault is active."""
    for event in events:
        if event.target != zone.zone_id:
            continue
        active = np.flatnonzero(_event_mask(index, event))
        if len(active) == 0:
            continue
        if event.event_type == SENSOR_DROPOUT:
            metered[active] = np.nan
            status[active] = "missing"
        elif event.event_type == SENSOR_STUCK:
            frozen = metered[max(active[0] - 1, 0)]
            metered[active] = frozen if np.isfinite(frozen) else 0.0


def generate_dataset(config: SimulationConfig | None = None) -> SimulatedDataset:
    """Run the simulator and return readings plus hidden ground truth.

    The same configuration always produces the same data. Independent random streams are used for
    weather, occupancy, events, each zone and random gaps, so changing one part of the scenario does
    not reshuffle the others.
    """
    config = config or SimulationConfig()
    index = pd.date_range(config.start, periods=config.days * 24, freq="h")
    streams = np.random.SeedSequence(config.seed).spawn(4 + len(ZONES))
    weather_rng, occupancy_rng, event_rng, gap_rng = (np.random.default_rng(s) for s in streams[:4])

    if config.event_mode == "scripted":
        events = tuple(e for e in scripted_events() if e.start <= index[-1] and e.end > index[0])
    elif config.event_mode == "random":
        if config.days <= BURN_IN_DAYS + 30:
            raise ValueError(f"Random events need more than {BURN_IN_DAYS + 30} simulated days.")
        window_start = index[0] + pd.Timedelta(days=BURN_IN_DAYS)
        events = random_events(event_rng, window_start, index[-1] - pd.Timedelta(days=2), config.event_mix)
    else:
        events = ()

    calendar = calendar_features(index)
    weather = simulate_weather(index, weather_rng, config.temperature_offset_c)
    occupancy = simulate_occupancy(index, occupancy_rng, events, config.occupancy_multiplier)

    announced = {b.building_id: np.zeros(len(index), dtype=np.int8) for b in BUILDINGS}
    for event in events:
        if event.event_type == OCCUPANCY_SPIKE and event.announced:
            announced[event.target][_event_mask(index, event)] = 1

    reading_frames: list[pd.DataFrame] = []
    component_frames: list[pd.DataFrame] = []
    for zone, stream in zip(ZONES, streams[4:], strict=True):
        rng = np.random.default_rng(stream)
        people = occupancy[zone.building_id].to_numpy()
        parts = _simulate_zone(zone, index, calendar, weather, people, events, rng)
        total = sum(parts[use.value] for use in EndUse)
        metered = np.round(total / zone.meter_resolution_l) * zone.meter_resolution_l
        status = np.full(len(index), "ok", dtype=object)
        _apply_sensor_faults(metered, status, zone, index, events)
        gaps = gap_rng.random(len(index)) < config.missing_rate
        metered[gaps] = np.nan
        status[gaps] = "missing"

        label = np.full(len(index), "none", dtype=object)
        for event in events:
            if event.target in (zone.zone_id, zone.building_id):
                label[_event_mask(index, event)] = event.event_type

        reading_frames.append(
            pd.DataFrame(
                {
                    "timestamp": index,
                    "building_id": zone.building_id,
                    "building_type": BUILDING_BY_ID[zone.building_id].building_type,
                    "zone_id": zone.zone_id,
                    "meter_id": zone.meter_id,
                    "consumption_l": metered,
                    "occupancy": people,
                    "temperature_c": weather["temperature_c"].to_numpy(),
                    "humidity_pct": weather["humidity_pct"].to_numpy(),
                    "irrigation_on": irrigation_schedule(zone.zone_id, index),
                    "cleaning_on": cleaning_schedule(zone.zone_id, index),
                    "event_flag": announced[zone.building_id],
                    "meter_status": status,
                    "simulated_anomaly": label,
                }
            )
        )
        component_frames.append(
            pd.DataFrame(
                {
                    "timestamp": index,
                    "meter_id": zone.meter_id,
                    **{use.value: np.round(parts[use.value], 1) for use in EndUse},
                    "abnormal": np.round(parts["abnormal"], 1),
                    "total": np.round(total, 1),
                }
            )
        )

    readings = pd.concat(reading_frames, ignore_index=True)[list(READING_COLUMNS)]
    components = pd.concat(component_frames, ignore_index=True)
    logger.info("Simulated %s readings and %d ground-truth events.", f"{len(readings):,}", len(events))
    return SimulatedDataset(config, readings, components, events_to_frame(events, index[-1]))
