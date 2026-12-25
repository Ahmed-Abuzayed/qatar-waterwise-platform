"""Projected-gradient solver for batches of district scheduling problems.

All regimes (selfish equilibrium, coalitions, central optimum) lead to convex problems that differ only in
which costs the decision makers count. They are solved together as one batch with accelerated projected
gradient steps (FISTA with adaptive restart). The constraint set of each task is a box cut by one plane, so the
projection reduces to a one-dimensional equation.

What building ``i`` counts of the network cost is given by a weight ``w[i]``. Its marginal network cost in hour
``t`` is ``2 * gamma * w[i] * L[t]``:

* selfish: ``w[i]`` is the building's own share of the network fee
* coalition: ``w[i]`` is the sum of the shares of all members
* central plan: ``w[i]`` is one

The selfish game is a weighted potential game. Dividing the cost of each building by its share gives the
potential ``gamma * sum L^2 + sum_i own_cost_i / share_i``. It is strictly convex, so the equilibrium is unique
and equals the minimizer of the potential. A step along every building's own cost gradient is a projected
gradient step on this potential in a rescaled norm, so one solver covers all cases.

Every task has its own step size, because the curvature of a small task can be thousands of times larger than
that of a big one. The solver stops when the Frank-Wolfe gap shows that no building could lower the cost it
counts by more than the tolerance, so every result comes with a certificate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .problem import HOURS, DistrictProblem, Plan

#: Number of steps between two checks of the stopping rule.
CHECK_EVERY = 20


@dataclass(frozen=True)
class Regime:
    """What the decision makers of one batch entry take into account."""

    #: Part of the network cost that each building counts, shape (players,).
    network_weight: np.ndarray
    #: Whether the operator's costs (overload and conservation value) count.
    operator: bool
    #: Buildings that may change their schedule. The others stay at the start plan.
    active: np.ndarray
    #: Extra charge per hour in QAR per m3 (used for incentives).
    toll: np.ndarray | None = None
    #: Payment for each m3 saved.
    rebate: float = 0.0


def selfish(problem: DistrictProblem, toll: np.ndarray | None = None, rebate: float = 0.0) -> Regime:
    """Every building looks after itself. The solution is the Nash equilibrium."""
    return Regime(problem.shares, False, np.ones(len(problem.players), dtype=bool), toll, rebate)


def central(problem: DistrictProblem) -> Regime:
    """One planner minimizes the total cost of buildings and operator."""
    n = len(problem.players)
    return Regime(np.ones(n), True, np.ones(n, dtype=bool))


def coalition(problem: DistrictProblem, members: Sequence[int], operator: bool) -> Regime:
    """Members minimize their joint cost while all other buildings keep the start plan."""
    active = np.zeros(len(problem.players), dtype=bool)
    active[list(members)] = True
    return Regime(np.where(active, problem.shares[active].sum(), 0.0), operator, active)


@dataclass(frozen=True)
class SolverResult:
    """Solution of a batch."""

    x: np.ndarray
    s: np.ndarray
    z: np.ndarray
    iterations: int
    #: Largest amount any decision maker could still save, in QAR per day (upper bound).
    gap: float

    def plan(self, index: int) -> Plan:
        """Return one batch entry."""
        return Plan(self.x[index], self.s[index], self.z[index])


class SolverError(RuntimeError):
    """Raised when the solver does not converge."""


def project(
    y: np.ndarray,
    r: np.ndarray,
    efficiency: np.ndarray,
    capacity: np.ndarray,
    volume: np.ndarray,
    max_saving: np.ndarray,
    multiplier: np.ndarray,
    iterations: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project onto ``{0 <= x <= capacity, 0 <= s <= max_saving, efficiency @ x + s = volume}``.

    The solution is ``x = clip(y - m * efficiency)`` and ``s = clip(r - m)``. The multiplier ``m`` solves a
    monotone, piecewise linear equation, found by Newton steps inside a shrinking bracket.

    Args:
        y: Points to project, shape (batch, tasks, 24).
        r: Savings to project, shape (batch, tasks).
        efficiency: Shape (tasks, 24).
        capacity: Shape (tasks, 24).
        volume: Required useful volume, shape (tasks,).
        max_saving: Shape (tasks,).
        multiplier: Starting value, shape (batch, tasks).
        iterations: Upper bound for the number of Newton or bisection steps.
    """
    span = float(max(np.abs(y).max(initial=0.0), np.abs(r).max(initial=0.0), capacity.max(initial=0.0), 1.0))
    bound = 4.0 * span / max(float(efficiency.min(initial=1.0)), 0.05) + float(max_saving.max(initial=0.0))
    low = np.full_like(multiplier, -bound)
    high = np.full_like(multiplier, bound)
    m = np.clip(multiplier, low, high)
    tolerance = 1e-9 * np.maximum(volume, 1.0)
    squares = efficiency**2
    x, s = np.zeros_like(y), np.zeros_like(r)
    for _ in range(iterations):
        raw_x = y - m[..., None] * efficiency
        raw_s = r - m
        x = np.minimum(np.maximum(raw_x, 0.0), capacity)
        s = np.minimum(np.maximum(raw_s, 0.0), max_saving)
        gap = (x * efficiency).sum(axis=2) + s - volume
        done = np.abs(gap) <= tolerance
        if done.all():
            break
        low = np.where(gap > 0, m, low)
        high = np.where(gap < 0, m, high)
        free = (raw_x > 0) & (raw_x < capacity)
        slope = (free * squares).sum(axis=2) + ((raw_s > 0) & (raw_s < max_saving))
        step = m + np.divide(gap, slope, out=np.full_like(gap, np.inf), where=slope > 0)
        inside = (step > low) & (step < high)
        m = np.where(done, m, np.where(inside, step, 0.5 * (low + high)))
    return x, s, m


@dataclass(frozen=True)
class _Arrays:
    """Problem data in the shapes the solver needs."""

    owner: np.ndarray
    ownership: np.ndarray
    shape: np.ndarray
    fixed: np.ndarray
    price: np.ndarray
    network_weight: np.ndarray
    operator: np.ndarray
    toll: np.ndarray
    credit: np.ndarray

    @classmethod
    def build(cls, problems: Sequence[DistrictProblem], regimes: Sequence[Regime]) -> _Arrays:
        base = problems[0]
        operator = np.array([r.operator for r in regimes], dtype=float)
        omega = np.array([p.conservation_value for p in problems])
        return cls(
            owner=base.owner_index,
            ownership=base.ownership,
            shape=base.indoor_shape,
            fixed=np.stack([p.fixed for p in problems]),
            price=np.stack([p.price for p in problems])[:, None, :],
            network_weight=np.stack([r.network_weight for r in regimes])[:, :, None],
            operator=operator[:, None, None],
            toll=np.stack([np.zeros(HOURS) if r.toll is None else r.toll for r in regimes])[:, None, :],
            credit=(operator * omega + np.array([r.rebate for r in regimes]))[:, None, None],
        )

    def marginal(self, problem: DistrictProblem, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Marginal cost of one more m3 per batch entry, building and hour."""
        loads = self.fixed + self.ownership @ x - z[..., None] * self.shape
        district = loads.sum(axis=1, keepdims=True)
        overload = np.maximum(district - problem.peak_limit, 0.0)
        return (
            self.price
            + self.toll
            + self.credit
            + 2.0 * problem.gamma * self.network_weight * district
            + 2.0 * problem.overload_penalty * self.operator * overload
        )


@dataclass(frozen=True)
class _TaskArrays:
    """Task parameters as arrays."""

    current: np.ndarray
    capacity: np.ndarray
    efficiency: np.ndarray
    hour_cost: np.ndarray
    volume: np.ndarray
    max_saving: np.ndarray
    curvature: np.ndarray
    saving_cost: np.ndarray
    saving_curvature: np.ndarray
    max_indoor: np.ndarray
    indoor_curvature: np.ndarray

    @classmethod
    def build(cls, problem: DistrictProblem) -> _TaskArrays:
        n = len(problem.tasks)
        return cls(
            current=problem.current_schedule,
            capacity=problem.stack("capacity").reshape(n, HOURS),
            efficiency=problem.stack("efficiency").reshape(n, HOURS),
            hour_cost=problem.stack("hour_cost").reshape(n, HOURS),
            volume=problem.stack("volume"),
            max_saving=problem.stack("max_saving"),
            curvature=problem.stack("curvature"),
            saving_cost=problem.stack("saving_cost"),
            saving_curvature=problem.stack("saving_curvature"),
            max_indoor=problem.max_indoor_saving,
            indoor_curvature=problem.indoor_curvature,
        )

    def gradient(
        self, problem: DistrictProblem, arrays: _Arrays, x: np.ndarray, s: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Gradient of each decision maker's cost with respect to its own decisions."""
        marginal = arrays.marginal(problem, x, z)
        dx = marginal[:, arrays.owner, :] + self.hour_cost + self.curvature[:, None] * (x - self.current)
        ds = self.saving_cost + self.saving_curvature * s
        dz = problem.indoor_saving_cost + self.indoor_curvature * z - (marginal * arrays.shape).sum(axis=2)
        return dx, ds, dz

    def gap(self, problem: DistrictProblem, arrays: _Arrays, x: np.ndarray, s: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Frank-Wolfe gap of every building, shape (batch, players).

        Costs are convex, so the best improvement at constant marginal costs bounds the true improvement. For one
        task, the best response at constant costs fills the cheapest hours (per useful m3) first. Giving up water
        counts as one more hour.
        """
        dx, ds, dz = self.gradient(problem, arrays, x, s, z)
        result = np.maximum(dz * z - np.minimum(dz * self.max_indoor, 0.0), 0.0)
        if len(self.volume) == 0:
            return result
        unit_cost = np.concatenate([dx / self.efficiency, ds[..., None]], axis=2)
        useful = np.concatenate([self.efficiency * self.capacity, self.max_saving[:, None]], axis=1)
        order = np.argsort(unit_cost, axis=2)
        room = np.take_along_axis(np.broadcast_to(useful, unit_cost.shape), order, axis=2)
        before = np.cumsum(room, axis=2) - room
        filled = np.minimum(room, np.maximum(self.volume[:, None] - before, 0.0))
        cheapest = (np.take_along_axis(unit_cost, order, axis=2) * filled).sum(axis=2)
        per_task = np.maximum((dx * x).sum(axis=2) + ds * s - cheapest, 0.0)
        return result + per_task @ arrays.ownership.T


def solve(
    problem: DistrictProblem,
    regimes: Sequence[Regime],
    start: Plan,
    *,
    problems: Sequence[DistrictProblem] | None = None,
    max_iterations: int = 20_000,
    tolerance: float = 1e-4,
) -> SolverResult:
    """Solve one convex problem per regime.

    Args:
        problem: Shared inputs.
        regimes: One entry per batch member.
        start: Starting plan, also used for buildings that are not active.
        problems: Optional individual problems. Only the fixed load, the prices and the conservation
            value may differ from ``problem``.
        max_iterations: Upper bound for the number of steps.
        tolerance: Stop when no building could lower the cost it counts by more than this many QAR per day.

    Raises:
        SolverError: If the iterations run out before the tolerance is met.
    """
    members = list(problems) if problems is not None else [problem] * len(regimes)
    if len(members) != len(regimes):
        raise ValueError("problems must have one entry per regime.")
    n_batch, n_tasks, n_players = len(regimes), len(problem.tasks), len(problem.players)
    arrays, tasks = _Arrays.build(members, regimes), _TaskArrays.build(problem)
    active = np.stack([r.active for r in regimes])
    active_task = active[:, arrays.owner]

    x = np.broadcast_to(start.x, (n_batch, n_tasks, HOURS)).copy()
    s = np.broadcast_to(start.s, (n_batch, n_tasks)).copy()
    z = np.broadcast_to(start.z, (n_batch, n_players)).copy()
    frozen_x, frozen_s, frozen_z = x.copy(), s.copy(), z.copy()
    multiplier = np.zeros((n_batch, n_tasks))
    step_task, step_indoor = _step_sizes(problem, arrays, tasks)
    # Weights that turn the own-cost steps into a gradient step on the common objective.
    count = np.maximum(arrays.network_weight[..., 0], 1e-9)
    metric_task = active_task / (step_task * count[:, arrays.owner])
    metric_indoor = active / (step_indoor * count)

    vx, vs, vz = x, s, z
    momentum = np.ones(n_batch)
    gap = np.inf
    for iteration in range(1, max_iterations + 1):
        dx, ds, dz = tasks.gradient(problem, arrays, vx, vs, vz)
        new_x, new_s, multiplier = project(
            vx - step_task[..., None] * dx,
            vs - step_task * ds,
            tasks.efficiency,
            tasks.capacity,
            tasks.volume,
            tasks.max_saving,
            multiplier,
        )
        new_z = np.minimum(np.maximum(vz - step_indoor * dz, 0.0), tasks.max_indoor)
        new_x = np.where(active_task[..., None], new_x, frozen_x)
        new_s = np.where(active_task, new_s, frozen_s)
        new_z = np.where(active, new_z, frozen_z)
        move_x, move_s, move_z = new_x - x, new_s - s, new_z - z
        # Restart the momentum of an entry when it points uphill (O'Donoghue and Candes).
        slope = metric_task * (((vx - new_x) * move_x).sum(axis=2) + (vs - new_s) * move_s)
        uphill = slope.sum(axis=1) + (metric_indoor * (vz - new_z) * move_z).sum(axis=1) > 0
        following = np.where(uphill, 1.0, 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * momentum**2)))
        weight = np.where(uphill, 0.0, (momentum - 1.0) / following)
        vx = new_x + weight[:, None, None] * move_x
        vs = new_s + weight[:, None] * move_s
        vz = new_z + weight[:, None] * move_z
        x, s, z, momentum = new_x, new_s, new_z, following
        if iteration % CHECK_EVERY == 0:
            gap = float(np.max(tasks.gap(problem, arrays, x, s, z) * active, initial=0.0))
            if gap <= tolerance:
                return SolverResult(x, s, z, iteration, gap)
    raise SolverError(
        f"The schedule solver did not converge within {max_iterations} steps (remaining gap {gap:.3f} QAR per day)."
    )


def _step_sizes(problem: DistrictProblem, arrays: _Arrays, tasks: _TaskArrays) -> tuple[np.ndarray, np.ndarray]:
    """Largest safe step per task and per building, shapes (batch, tasks) and (batch, players).

    The curvature of the shared costs is bounded by the number of decisions that can meet in one hour.
    """
    sharing = float((tasks.capacity > 0).sum(axis=0).max(initial=0)) + float((tasks.max_indoor > 0).sum())
    shared = (
        2.0
        * max(sharing, 1.0)
        * (problem.gamma * arrays.network_weight[..., 0] + problem.overload_penalty * arrays.operator[..., 0])
    )
    own_task = np.maximum(tasks.curvature, tasks.saving_curvature)
    smallest = 1e-6
    return (
        1.0 / np.maximum(shared[:, arrays.owner] + own_task, smallest),
        1.0 / np.maximum(shared + tasks.indoor_curvature, smallest),
    )


def deviation_bound(problem: DistrictProblem, regime: Regime, plan: Plan) -> np.ndarray:
    """Upper bound on how much each building could still lower the counted cost, in QAR per day.

    For the selfish regime this certifies the Nash equilibrium: no building can gain more than this value by
    changing only its own schedule. For the central plan, the sum bounds the distance to the optimum.
    """
    arrays, tasks = _Arrays.build([problem], [regime]), _TaskArrays.build(problem)
    gap = tasks.gap(problem, arrays, plan.x[None], plan.s[None], plan.z[None])[0]
    return np.where(regime.active, gap, 0.0)
