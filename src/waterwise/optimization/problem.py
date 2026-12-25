"""The district scheduling problem: who can move which water use, and what it costs.

Notation (one day, hourly steps ``t``):

* ``x[k, t]``   water drawn by flexible task ``k`` in cubic meters per hour
* ``s[k]``      useful water that task ``k`` gives up (less irrigation, fuller laundry loads)
* ``z[i]``      indoor saving of building ``i`` in cubic meters per day
* ``l[i, t]``   load of building ``i``: fixed load plus its tasks minus its indoor saving
* ``L[t]``      district load

Every task must deliver its useful volume: ``sum_t eff[k, t] * x[k, t] + s[k] = volume[k]`` with
``0 <= x <= capacity`` and ``0 <= s <= max_saving``. The efficiency is below one for irrigation, because part
of the water is lost to wind and evaporation.

Cost of building ``i`` per day:

    J_i = sum_t price[t] * l[i, t]                      water and energy
        + share[i] * gamma * sum_t L[t]^2               its share of the network cost
        + moving cost + night-work cost + comfort cost  disruption

Pumping and pressure losses grow faster than flow, so the network cost is quadratic in the district load. It is
passed on through a fixed network fee in proportion to normal use. A building that causes a peak therefore
pays only a small part of the cost it creates. This is the source of the coordination problem.

The district operator pays ``rho * sum_t max(L[t] - limit, 0)^2`` for load above the shared limit and values
each cubic meter saved with ``omega``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

HOURS = 24
OPERATOR = "OPERATOR"
OPERATOR_NAME = "District operator"


@dataclass(frozen=True)
class FlexibleTask:
    """Water use that can be moved within the day or partly given up."""

    task_id: str
    owner: str
    label: str
    kind: str  # "irrigation", "cleaning" or "tank"
    #: Current schedule in m3 per hour.
    current: np.ndarray
    #: Largest possible flow per hour. Zero means the hour is not allowed.
    capacity: np.ndarray
    #: Share of the water that is useful when used in each hour.
    efficiency: np.ndarray
    #: Cost of moving the whole task to other hours, in QAR per m3.
    moving_cost: float
    #: Extra cost of each hour in QAR per m3 (for example night work).
    hour_cost: np.ndarray
    #: Useful water that can be given up at most, in m3 per day.
    max_saving: float
    #: Comfort cost of the first m3 given up, and its increase until ``max_saving`` is reached.
    saving_cost: float
    saving_slope: float

    @property
    def volume(self) -> float:
        """Useful water delivered by the current schedule in m3 per day."""
        return float(np.sum(self.efficiency * self.current))

    @property
    def drawn(self) -> float:
        """Water drawn by the current schedule in m3 per day."""
        return float(np.sum(self.current))

    @property
    def curvature(self) -> float:
        """Second derivative of the moving cost.

        Moving the whole task from its current hours to equally many other hours costs ``moving_cost`` per m3.
        """
        square = float(self.current @ self.current)
        return self.moving_cost * self.drawn / square if square > 0 else 0.0

    @property
    def saving_curvature(self) -> float:
        """Second derivative of the comfort cost of giving up useful water."""
        return self.saving_slope / self.max_saving if self.max_saving > 0 else 0.0


@dataclass(frozen=True)
class DistrictProblem:
    """All inputs of the scheduling problem in array form."""

    players: tuple[str, ...]
    names: tuple[str, ...]
    #: Load that cannot be moved, in m3 per hour, shape (players, 24).
    fixed: np.ndarray
    tasks: tuple[FlexibleTask, ...]
    #: Indoor use that can be reduced by behavior or lower pressure, shape (players, 24).
    indoor: np.ndarray
    max_indoor_saving_share: float
    indoor_saving_cost: float
    indoor_saving_slope: float
    #: Water plus energy price per hour in QAR per m3.
    price: np.ndarray
    water_price: float
    energy_kwh_per_m3: float
    peak_limit: float
    #: Average network cost in QAR per m3 when the district runs at its limit.
    stress_charge: float
    #: Penalty for one hour at one m3 per hour above the limit (grows quadratically).
    overload_penalty: float
    #: Value of one m3 saved for the operator.
    conservation_value: float = 0.0
    #: Share of the network cost paid by each building. The default is its share of normal use.
    network_share: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.players:
            raise ValueError("The district needs at least one building.")
        if self.fixed.shape != (len(self.players), HOURS):
            raise ValueError("fixed must have one row per player and 24 columns.")
        if self.peak_limit <= 0:
            raise ValueError("The peak limit must be positive.")
        unknown = {t.owner for t in self.tasks} - set(self.players)
        if unknown:
            raise ValueError(f"Tasks belong to unknown buildings: {sorted(unknown)}.")
        if self.network_share is None:
            use = self.loads(self.current_schedule, np.zeros(len(self.players))).sum(axis=1)
            total = float(use.sum())
            share = use / total if total > 0 else np.full(len(use), 1.0 / len(use))
            object.__setattr__(self, "network_share", share)

    @property
    def gamma(self) -> float:
        """Network cost coefficient in QAR per m3 per (m3 per hour)."""
        return self.stress_charge / self.peak_limit

    @property
    def shares(self) -> np.ndarray:
        """Network cost shares as an array (never ``None``)."""
        assert self.network_share is not None
        return self.network_share

    @property
    def owner_index(self) -> np.ndarray:
        """Row of the owner of each task."""
        return np.array([self.players.index(t.owner) for t in self.tasks], dtype=int)

    def stack(self, name: str) -> np.ndarray:
        """Return one task attribute as an array over tasks."""
        return np.array([getattr(t, name) for t in self.tasks], dtype=float)

    @property
    def current_schedule(self) -> np.ndarray:
        """Current flows of all tasks, shape (tasks, 24)."""
        return self.stack("current").reshape(len(self.tasks), HOURS)

    @property
    def max_indoor_saving(self) -> np.ndarray:
        """Largest indoor saving per building in m3 per day."""
        return self.max_indoor_saving_share * self.indoor.sum(axis=1)

    @property
    def indoor_curvature(self) -> np.ndarray:
        """Second derivative of the comfort cost of indoor savings, per building."""
        limit = self.max_indoor_saving
        return np.divide(self.indoor_saving_slope, limit, out=np.zeros_like(limit), where=limit > 0)

    @property
    def indoor_shape(self) -> np.ndarray:
        """Hourly shape of the indoor saving. Each row sums to one, or to zero without indoor use."""
        total = self.indoor.sum(axis=1, keepdims=True)
        return np.divide(self.indoor, total, out=np.zeros_like(self.indoor), where=total > 0)

    @property
    def ownership(self) -> np.ndarray:
        """Matrix that adds task flows up to building loads, shape (players, tasks)."""
        matrix = np.zeros((len(self.players), len(self.tasks)))
        if self.tasks:
            matrix[self.owner_index, np.arange(len(self.tasks))] = 1.0
        return matrix

    def with_conservation_value(self, value: float) -> DistrictProblem:
        """Copy with another value of saved water."""
        return replace(self, conservation_value=float(value))

    def with_fixed_load(self, fixed: np.ndarray) -> DistrictProblem:
        """Copy with another fixed load. Tasks and network shares stay the same."""
        return replace(self, fixed=np.asarray(fixed, dtype=float))

    def loads(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Building loads for schedules ``x`` (..., tasks, 24) and indoor savings ``z`` (..., players)."""
        return self.fixed + self.ownership @ x - np.asarray(z)[..., None] * self.indoor_shape


@dataclass(frozen=True)
class Plan:
    """A schedule for all tasks plus savings."""

    x: np.ndarray
    s: np.ndarray
    z: np.ndarray


def current_plan(problem: DistrictProblem) -> Plan:
    """The schedule as it is run today."""
    return Plan(problem.current_schedule, np.zeros(len(problem.tasks)), np.zeros(len(problem.players)))


@dataclass(frozen=True)
class CostBreakdown:
    """Costs of one plan per building and for the operator, in QAR per day."""

    water: np.ndarray
    energy: np.ndarray
    network: np.ndarray
    disruption: np.ndarray
    comfort: np.ndarray
    overload: float
    conservation_credit: float
    loads: np.ndarray

    @property
    def building_costs(self) -> np.ndarray:
        """Total cost of each building."""
        return self.water + self.energy + self.network + self.disruption + self.comfort

    @property
    def operator_cost(self) -> float:
        """Overload penalty minus the value of saved water."""
        return self.overload - self.conservation_credit

    @property
    def social_cost(self) -> float:
        """Cost of all buildings plus the operator."""
        return float(self.building_costs.sum() + self.operator_cost)

    @property
    def district_load(self) -> np.ndarray:
        """District load per hour in m3 per hour."""
        return self.loads.sum(axis=0)


def evaluate(problem: DistrictProblem, plan: Plan) -> CostBreakdown:
    """Price a plan. Water savings are counted against the current schedule."""
    loads = problem.loads(plan.x, plan.z)
    district = loads.sum(axis=0)
    owner = problem.owner_index
    disruption = np.zeros(len(problem.players))
    comfort = np.zeros(len(problem.players))
    saved = float(plan.z.sum())
    for k, task in enumerate(problem.tasks):
        moved = plan.x[k] - task.current
        saved -= float(moved.sum())
        disruption[owner[k]] += 0.5 * task.curvature * float(moved @ moved) + float(task.hour_cost @ moved)
        comfort[owner[k]] += task.saving_cost * plan.s[k] + 0.5 * task.saving_curvature * plan.s[k] ** 2
    comfort += problem.indoor_saving_cost * plan.z + 0.5 * problem.indoor_curvature * plan.z**2
    return CostBreakdown(
        water=problem.water_price * loads.sum(axis=1),
        energy=loads @ (problem.price - problem.water_price),
        network=problem.shares * problem.gamma * float(district @ district),
        disruption=disruption,
        comfort=comfort,
        overload=problem.overload_penalty * float(np.sum(np.maximum(district - problem.peak_limit, 0.0) ** 2)),
        conservation_credit=problem.conservation_value * saved,
        loads=loads,
    )
