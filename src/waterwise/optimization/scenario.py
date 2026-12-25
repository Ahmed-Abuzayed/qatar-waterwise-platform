"""Scenario engine: from "what if" inputs to an expected day in the district.

The engine combines the fitted demand models with typical drivers for the next day. A scenario changes the
drivers (heat, occupancy, visitors, irrigation times, leaks) and the models return the expected use per zone
and hour. The same day then becomes a :class:`~waterwise.optimization.problem.DistrictProblem`.

All flexibility parameters below are assumptions about a fictional district. They are inputs, not findings.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import EconomicAssumptions
from ..data.district import (
    BUILDING_BY_ID,
    BUILDINGS,
    DEFAULT_PEAK_LIMIT_M3H,
    ZONE_BY_ID,
    ZONES,
    cleaning_schedule,
    irrigation_schedule,
)
from ..explainability.demand_model import GROUP_LABELS, DemandModel, fit_demand_model
from .problem import HOURS, DistrictProblem, FlexibleTask

#: Share of sprinkler water lost to wind and evaporation. The day and night values are the averages that
#: Playan et al. (2005) measured for solid-set sprinklers near Zaragoza, Spain. No Qatar value was found, so
#: this is an assumption, and losses in Doha's summer may well be higher.
DAY_LOSS = 0.154
NIGHT_LOSS = 0.085

TANK = "tank"
IRRIGATION = "irrigation"
CLEANING = "cleaning"


def irrigation_efficiency() -> np.ndarray:
    """Share of irrigation water that reaches the ground, by hour of day."""
    hour = np.arange(HOURS)
    # Full day losses from 07:00 to 18:00, night losses from 20:00 to 05:00, linear in between.
    daytime = np.interp(hour + 0.5, [0, 5, 7, 18, 20, 24], [0, 0, 1, 1, 0, 0])
    return 1.0 - (NIGHT_LOSS + (DAY_LOSS - NIGHT_LOSS) * daytime)


@dataclass(frozen=True)
class Flexibility:
    """Assumed flexibility of one kind of task in one building type."""

    label: str
    allowed_hours: tuple[int, ...]
    moving_cost: float
    night_cost: float
    max_saving_share: float


_ALL_DAY = tuple(range(24))
_NO_MIDDAY = tuple(h for h in range(24) if h < 9 or h >= 17)
_MALL_CLOSED = (0, 1, 2, 3, 4, 5, 6, 7, 8, 23)

#: Assumed flexibility of cleaning work per zone: allowed hours, moving cost, night cost, saving share.
CLEANING_FLEXIBILITY: dict[str, Flexibility] = {
    "HTL-PD": Flexibility("Laundry and washdown", tuple(range(6, 24)), 0.50, 0.80, 0.15),
    "RSA-AP": Flexibility("Common-area cleaning", tuple(range(7, 21)), 0.60, 0.00, 0.10),
    "RSB-AP": Flexibility("Common-area cleaning", tuple(range(7, 21)), 0.60, 0.00, 0.10),
    "SCH-BL": Flexibility("Classroom cleaning", tuple(range(14, 21)), 0.60, 0.00, 0.10),
    "MAL-RT": Flexibility("Pre-opening washdown", _MALL_CLOSED, 0.40, 0.80, 0.15),
}

#: Share of daily indoor use that passes through a storage tank whose refill time can be chosen.
#: A tank that holds this volume can follow any refill plan that repeats every day (see docs/mathematical_model.md).
TANK_SHARE: dict[str, float] = {
    "hotel": 0.25,
    "residential": 0.30,
    "school": 0.35,
    "mall": 0.25,
    "office": 0.30,
}

#: Tasks below this many m3 per day are not worth moving and stay in the fixed load.
SMALLEST_TASK_M3 = 0.1

IRRIGATION_FLEXIBILITY = Flexibility("Irrigation", _NO_MIDDAY, 0.20, 0.05, 0.20)
TANK_FLEXIBILITY = Flexibility("Storage-tank refill", _ALL_DAY, 0.10, 0.00, 0.0)

#: Comfort cost of giving up useful water, in QAR per m3 on top of the water price.
SAVING_COST = {IRRIGATION: 7.4, CLEANING: 8.0}
SAVING_SLOPE = {IRRIGATION: 4.0, CLEANING: 4.0}
INDOOR_SAVING_SHARE = 0.05
INDOOR_SAVING_COST = 8.5
INDOOR_SAVING_SLOPE = 6.0

#: Network assumptions: stress charge at the limit and penalty for load above it.
STRESS_CHARGE = 1.0
OVERLOAD_PENALTY = 0.5

NIGHT_HOURS = (22, 23, 0, 1, 2, 3, 4, 5)

#: Arrival curve of event visitors over the day (share of the event size).
_VISITOR_CURVE = {
    "MAL-01": np.exp(-0.5 * ((np.arange(24) - 18.4) / 4.6) ** 2) * (np.arange(24) >= 10),
    "HTL-01": np.exp(-0.5 * ((np.arange(24) - 14.6) / 4.2) ** 2) * ((np.arange(24) >= 8) & (np.arange(24) < 20)),
    "SCH-01": np.exp(-0.5 * ((np.arange(24) - 13.6) / 3.0) ** 2) * ((np.arange(24) >= 9) & (np.arange(24) < 18)),
}
EVENT_BUILDINGS: tuple[str, ...] = tuple(_VISITOR_CURVE)


class ScenarioError(ValueError):
    """Raised for scenario inputs outside their valid range."""


@dataclass(frozen=True)
class Scenario:
    """User-controlled conditions of the planning day."""

    temperature_offset_c: float = 0.0
    occupancy_pct: float = 100.0
    visitors: int = 0
    event_building: str = "MAL-01"
    irrigation_shift_h: int = 0
    irrigation_amount_pct: float = 100.0
    leak_zone: str | None = None
    leak_lph: float = 0.0
    conservation_target_pct: float = 5.0
    peak_limit_m3h: float = DEFAULT_PEAK_LIMIT_M3H
    water_price: float | None = None
    energy_price: float | None = None

    def __post_init__(self) -> None:
        checks = {
            "temperature_offset_c": (self.temperature_offset_c, -10.0, 10.0),
            "occupancy_pct": (self.occupancy_pct, 0.0, 200.0),
            "visitors": (self.visitors, 0, 10_000),
            "irrigation_shift_h": (self.irrigation_shift_h, -12, 12),
            "irrigation_amount_pct": (self.irrigation_amount_pct, 0.0, 200.0),
            "leak_lph": (self.leak_lph, 0.0, 20_000.0),
            "conservation_target_pct": (self.conservation_target_pct, 0.0, 30.0),
            "peak_limit_m3h": (self.peak_limit_m3h, 5.0, 500.0),
        }
        for name, (value, low, high) in checks.items():
            if not math.isfinite(value) or not low <= value <= high:
                raise ScenarioError(f"{name} must be between {low:g} and {high:g}, got {value}.")
        for name in ("water_price", "energy_price"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or not 0 <= value <= 1_000):
                raise ScenarioError(f"{name} must be between 0 and 1000, got {value}.")
        if self.event_building not in EVENT_BUILDINGS:
            raise ScenarioError(f"event_building must be one of {', '.join(EVENT_BUILDINGS)}.")
        if self.leak_zone is not None and self.leak_zone not in ZONE_BY_ID:
            raise ScenarioError(f"Unknown leak zone {self.leak_zone!r}.")
        if self.leak_lph > 0 and self.leak_zone is None:
            raise ScenarioError("A leak needs a zone.")


@dataclass
class DistrictDay:
    """Expected use of one day, per zone, hour and driver group."""

    date: pd.Timestamp
    scenario: Scenario
    #: Zone id -> table (24 hours by driver group) in liters per hour, plus a ``leak`` column.
    zones: dict[str, pd.DataFrame]
    temperature: np.ndarray
    occupancy: dict[str, np.ndarray]

    @property
    def zone_loads(self) -> pd.DataFrame:
        """Expected use in m3 per hour, one column per zone."""
        return pd.DataFrame({z: t.sum(axis=1).to_numpy() / 1000.0 for z, t in self.zones.items()})

    @property
    def building_loads(self) -> pd.DataFrame:
        """Expected use in m3 per hour, one column per building."""
        loads = self.zone_loads
        owner = {z: ZONE_BY_ID[z].building_id for z in loads.columns}
        order = [b.building_id for b in BUILDINGS if b.building_id in set(owner.values())]
        return loads.T.groupby(owner).sum().T[order]

    @property
    def district_load(self) -> np.ndarray:
        """Expected district use in m3 per hour."""
        return self.zone_loads.sum(axis=1).to_numpy()


@dataclass
class DistrictModel:
    """Fitted demand models plus the usual drivers of the planning day."""

    models: dict[str, DemandModel]
    #: Zone id -> 48 hourly driver rows. The first 24 are the lead-in for slow temperature effects.
    drivers: dict[str, pd.DataFrame]
    date: pd.Timestamp
    #: Recent differences between measured and expected use as whole days, zone id -> (days, 24) in L/h.
    error_days: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def fit(cls, frames: dict[str, pd.DataFrame], flagged: dict[str, np.ndarray] | None = None) -> DistrictModel:
        """Fit all zones on the full history and prepare the day after the data ends.

        Args:
            frames: Hourly history per meter of the demonstration district.
            flagged: Hours that belong to alerts. They are not used for fitting.
        """
        flagged = flagged or {}
        zones = [z for z in ZONES if z.meter_id in frames]
        if not zones:
            raise ScenarioError("The scenario engine needs meters of the demonstration district.")
        last = max(frames[z.meter_id].index[-1] for z in zones)
        date = (last + pd.Timedelta(hours=1)).normalize()
        if last.hour != 23:
            date = date + pd.Timedelta(days=1)
        models, drivers, errors = {}, {}, {}
        for zone in zones:
            frame = frames[zone.meter_id]
            mask = flagged.get(zone.meter_id)
            models[zone.zone_id] = fit_demand_model(frame, zone.meter_id, exclude=mask)
            drivers[zone.zone_id] = usual_drivers(frame, zone.zone_id, date)
            errors[zone.zone_id] = _error_days(models[zone.zone_id], frame, mask)
        return cls(models, drivers, date, errors)

    def for_date(self, frames: dict[str, pd.DataFrame], date: pd.Timestamp) -> DistrictModel:
        """Same models with the usual drivers of another day (history before ``date`` only)."""
        drivers = {}
        for zone_id in self.models:
            frame = frames[ZONE_BY_ID[zone_id].meter_id]
            drivers[zone_id] = usual_drivers(frame[frame.index < date], zone_id, date)
        return DistrictModel(self.models, drivers, date, self.error_days)

    def sample_errors(self, count: int = 300, seed: int = 42, buildings: Iterable[str] | None = None) -> np.ndarray:
        """Random days of model errors in m3 per hour, summed over the district or some buildings.

        Each zone contributes one of its own recent normal days, drawn independently. The result has the shape
        (count, 24).
        """
        rng = np.random.default_rng(seed)
        total = np.zeros((count, HOURS))
        wanted = None if buildings is None else set(buildings)
        for zone_id, days in self.error_days.items():
            if len(days) and (wanted is None or ZONE_BY_ID[zone_id].building_id in wanted):
                total += days[rng.integers(0, len(days), size=count)] / 1000.0
        return total

    def simulate(self, scenario: Scenario | None = None) -> DistrictDay:
        """Return the expected day under a scenario."""
        scenario = scenario or Scenario()
        zones: dict[str, pd.DataFrame] = {}
        occupancy: dict[str, np.ndarray] = {}
        temperature = np.zeros(HOURS)
        for zone_id, model in self.models.items():
            zone = ZONE_BY_ID[zone_id]
            frame = _apply_scenario(self.drivers[zone_id], zone.building_id, scenario)
            parts = model.contributions(frame).iloc[-HOURS:].reset_index(drop=True)
            if scenario.irrigation_amount_pct != 100.0:
                parts["irrigation"] *= scenario.irrigation_amount_pct / 100.0
            leak = scenario.leak_lph if scenario.leak_zone == zone_id else 0.0
            if leak and zone.is_irrigation:
                # A passing valve only matters while the valve should be closed.
                parts["leak"] = np.where(frame["irrigation_on"].to_numpy()[-HOURS:] > 0, 0.0, leak)
            else:
                parts["leak"] = float(leak)
            zones[zone_id] = parts[[*GROUP_LABELS, "leak"]]
            people = frame["occupancy"].to_numpy()[-HOURS:]
            if np.isfinite(people).any():
                occupancy[zone.building_id] = people
            temperature = frame["temperature_c"].to_numpy()[-HOURS:]
        return DistrictDay(self.date, scenario, zones, temperature, occupancy)


def _error_days(model: DemandModel, frame: pd.DataFrame, flagged: np.ndarray | None, days: int = 120) -> np.ndarray:
    """Measured minus expected use on recent complete days without alerts, shape (days, 24)."""
    error = frame["consumption_l"].to_numpy(dtype=float) - model.expected(frame)
    if flagged is not None:
        error = np.where(flagged, np.nan, error)
    first = int(np.argmax(frame.index.hour == 0))
    usable = (len(error) - first) // HOURS * HOURS
    by_day = error[first : first + usable].reshape(-1, HOURS)[-days:]
    return by_day[np.isfinite(by_day).all(axis=1)]


def usual_drivers(history: pd.DataFrame, zone_id: str, date: pd.Timestamp) -> pd.DataFrame:
    """Expected drivers for the day before ``date`` and for ``date`` itself.

    Weather is the average of the last seven days. Occupancy is the median of the last four same weekdays.
    Schedules follow the programs of the district.
    """
    index = pd.date_range(date - pd.Timedelta(days=1), periods=2 * HOURS, freq="h")
    recent = history.iloc[-7 * HOURS :]
    by_hour = recent.groupby(recent.index.hour)[["temperature_c", "humidity_pct"]].mean()
    frame = pd.DataFrame(index=index)
    frame["temperature_c"] = by_hour["temperature_c"].reindex(index.hour).to_numpy()
    frame["humidity_pct"] = by_hour["humidity_pct"].reindex(index.hour).to_numpy()
    lagged = pd.concat(
        [history["occupancy"].reindex(index - pd.Timedelta(weeks=w)).reset_index(drop=True) for w in range(1, 5)],
        axis=1,
    )
    frame["occupancy"] = lagged.median(axis=1).to_numpy()
    frame["irrigation_on"] = irrigation_schedule(zone_id, index)
    frame["cleaning_on"] = cleaning_schedule(zone_id, index)
    frame["consumption_l"] = np.nan
    return frame


def _apply_scenario(drivers: pd.DataFrame, building_id: str, scenario: Scenario) -> pd.DataFrame:
    frame = drivers.copy()
    frame["temperature_c"] = frame["temperature_c"] + scenario.temperature_offset_c
    people = frame["occupancy"] * scenario.occupancy_pct / 100.0
    if scenario.visitors and building_id == scenario.event_building:
        people = people + scenario.visitors * np.tile(_VISITOR_CURVE[building_id], 2)
    frame["occupancy"] = people
    if scenario.irrigation_shift_h:
        shifted = np.roll(frame["irrigation_on"].to_numpy()[-HOURS:], scenario.irrigation_shift_h)
        frame["irrigation_on"] = np.concatenate([frame["irrigation_on"].to_numpy()[:HOURS], shifted])
    return frame


def build_problem(
    day: DistrictDay,
    economics: EconomicAssumptions | None = None,
    buildings: Iterable[str] | None = None,
) -> DistrictProblem:
    """Turn an expected day into a scheduling problem.

    Args:
        day: Output of :meth:`DistrictModel.simulate`.
        economics: Prices and energy factors. Scenario prices take precedence.
        buildings: Restrict the district to some buildings. The default is all of them.
    """
    economics = economics or EconomicAssumptions()
    scenario = day.scenario
    wanted = None if buildings is None else set(buildings)
    if wanted is not None:
        unknown = wanted - set(BUILDING_BY_ID)
        if unknown:
            raise ScenarioError(f"Unknown buildings: {', '.join(sorted(unknown))}.")
        if not wanted:
            raise ScenarioError("Select at least one building.")
    present = {ZONE_BY_ID[z].building_id for z in day.zones}
    players = tuple(
        b.building_id for b in BUILDINGS if b.building_id in present and (wanted is None or b.building_id in wanted)
    )
    if not players:
        raise ScenarioError("None of the selected buildings has meter data.")

    fixed = np.zeros((len(players), HOURS))
    indoor = np.zeros((len(players), HOURS))
    tasks: list[FlexibleTask] = []
    for zone_id, table in day.zones.items():
        zone = ZONE_BY_ID[zone_id]
        if zone.building_id not in players:
            continue
        row = players.index(zone.building_id)
        flow = table.to_numpy().sum(axis=1) / 1000.0
        people = (table["occupancy"] + table["warmth"]).to_numpy() / 1000.0
        if zone.is_irrigation:
            work = table["irrigation"].to_numpy() / 1000.0
            if work.sum() > SMALLEST_TASK_M3:
                tasks.append(_irrigation_task(zone_id, zone.building_id, zone.name, work))
                flow = flow - work
        elif zone_id in CLEANING_FLEXIBILITY:
            work = table["cleaning"].to_numpy() / 1000.0
            if work.sum() > SMALLEST_TASK_M3:
                tasks.append(_cleaning_task(zone_id, zone.building_id, work))
                flow = flow - work
        fixed[row] += flow
        indoor[row] += people

    for row, building_id in enumerate(players):
        share = TANK_SHARE.get(BUILDING_BY_ID[building_id].building_type, 0.0)
        through_tank = share * indoor[row]
        if through_tank.sum() > SMALLEST_TASK_M3:
            tasks.append(_tank_task(building_id, through_tank))
            fixed[row] -= through_tank

    energy_price = economics.energy_price_qar_per_kwh if scenario.energy_price is None else scenario.energy_price
    water_price = economics.water_price_qar_per_m3 if scenario.water_price is None else scenario.water_price
    hourly_energy = economics.energy_intensity_kwh_per_m3 * energy_price * np.array(economics.tou_multipliers)
    # Comfort costs are assumptions relative to the default prices. If water gets more expensive than the
    # comfort cost, saving becomes worthwhile without any coordination.
    return DistrictProblem(
        players=players,
        names=tuple(BUILDING_BY_ID[p].name for p in players),
        fixed=np.maximum(fixed, 0.0),
        tasks=tuple(tasks),
        indoor=indoor,
        max_indoor_saving_share=INDOOR_SAVING_SHARE,
        indoor_saving_cost=INDOOR_SAVING_COST,
        indoor_saving_slope=INDOOR_SAVING_SLOPE,
        price=water_price + hourly_energy,
        water_price=water_price,
        energy_kwh_per_m3=economics.energy_intensity_kwh_per_m3,
        peak_limit=scenario.peak_limit_m3h,
        stress_charge=STRESS_CHARGE,
        overload_penalty=OVERLOAD_PENALTY,
    )


def _hour_mask(hours: tuple[int, ...]) -> np.ndarray:
    return np.isin(np.arange(HOURS), hours).astype(float)


def _irrigation_task(zone_id: str, owner: str, name: str, work: np.ndarray) -> FlexibleTask:
    rule = IRRIGATION_FLEXIBILITY
    efficiency = irrigation_efficiency()
    peak = float(work.max())
    # The current hours stay allowed, even if they are outside the preferred window.
    capacity = np.where((_hour_mask(rule.allowed_hours) > 0) | (work > 0), peak, 0.0)
    return FlexibleTask(
        task_id=f"irrigation:{zone_id}",
        owner=owner,
        label=name,
        kind=IRRIGATION,
        current=work,
        capacity=capacity,
        efficiency=efficiency,
        moving_cost=rule.moving_cost,
        hour_cost=rule.night_cost * _hour_mask(NIGHT_HOURS),
        max_saving=rule.max_saving_share * float(efficiency @ work),
        saving_cost=SAVING_COST[IRRIGATION],
        saving_slope=SAVING_SLOPE[IRRIGATION],
    )


def _cleaning_task(zone_id: str, owner: str, work: np.ndarray) -> FlexibleTask:
    rule = CLEANING_FLEXIBILITY[zone_id]
    capacity = np.where((_hour_mask(rule.allowed_hours) > 0) | (work > 0), 2.0 * float(work.max()), 0.0)
    return FlexibleTask(
        task_id=f"cleaning:{zone_id}",
        owner=owner,
        label=rule.label,
        kind=CLEANING,
        current=work,
        capacity=capacity,
        efficiency=np.ones(HOURS),
        moving_cost=rule.moving_cost,
        hour_cost=rule.night_cost * _hour_mask(NIGHT_HOURS),
        max_saving=rule.max_saving_share * float(work.sum()),
        saving_cost=SAVING_COST[CLEANING],
        saving_slope=SAVING_SLOPE[CLEANING],
    )


def _tank_task(owner: str, through_tank: np.ndarray) -> FlexibleTask:
    rule = TANK_FLEXIBILITY
    return FlexibleTask(
        task_id=f"tank:{owner}",
        owner=owner,
        label=rule.label,
        kind=TANK,
        current=through_tank,
        # The refill valve is assumed to pass three times the average flow.
        capacity=np.full(HOURS, max(3.0 * float(through_tank.mean()), float(through_tank.max()))),
        efficiency=np.ones(HOURS),
        moving_cost=rule.moving_cost,
        hour_cost=np.zeros(HOURS),
        max_saving=0.0,
        saving_cost=0.0,
        saving_slope=0.0,
    )
