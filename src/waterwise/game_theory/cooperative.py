"""Sharing the gain of cooperation: characteristic function, Shapley value, Nash bargaining, core.

The players are the buildings and the district operator. The value of a coalition is what its members gain
together, compared with independent decisions, when they coordinate and everybody else keeps the equilibrium
schedule (the delta characteristic function of Petrosjan and Zaccour, 2003).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import factorial

import numpy as np

from ..optimization.problem import OPERATOR, OPERATOR_NAME, DistrictProblem, Plan, evaluate
from ..optimization.solver import coalition, solve

PROPORTIONAL = "proportional"
BARGAINING = "nash_bargaining"
SHAPLEY = "shapley"

ALLOCATION_LABELS: dict[str, str] = {
    PROPORTIONAL: "Proportional to use",
    BARGAINING: "Nash bargaining",
    SHAPLEY: "Shapley value",
}

#: Gains smaller than this many QAR per day are treated as zero in stability checks.
TOLERANCE = 0.05


@dataclass(frozen=True)
class CooperativeGame:
    """A game in characteristic-function form with transferable utility.

    ``values[mask]`` is the value of the coalition whose members are the set bits of ``mask``.
    """

    players: tuple[str, ...]
    names: tuple[str, ...]
    values: np.ndarray

    def __post_init__(self) -> None:
        if len(self.values) != 2 ** len(self.players):
            raise ValueError("One value per coalition is required.")
        if abs(float(self.values[0])) > 1e-9:
            raise ValueError("The empty coalition must have value zero.")

    @classmethod
    def from_function(cls, players: tuple[str, ...], value: Callable[[frozenset[str]], float]) -> CooperativeGame:
        """Build a game from a set function (handy for textbook examples)."""
        values = np.array(
            [value(frozenset(p for i, p in enumerate(players) if mask >> i & 1)) for mask in range(2 ** len(players))]
        )
        return cls(players, players, values)

    @property
    def size(self) -> int:
        """Number of players."""
        return len(self.players)

    @property
    def total(self) -> float:
        """Value of the grand coalition."""
        return float(self.values[-1])

    def members(self, mask: int) -> tuple[str, ...]:
        """Player names of a coalition."""
        return tuple(self.names[i] for i in range(self.size) if mask >> i & 1)

    def superadditivity_gap(self) -> float:
        """Largest loss from merging two separate coalitions. Zero or less means the game is superadditive."""
        worst = -np.inf
        full = 2**self.size
        for mask in range(1, full):
            part = (mask - 1) & mask
            while part:
                worst = max(worst, float(self.values[part] + self.values[mask ^ part] - self.values[mask]))
                part = (part - 1) & mask
        return worst if np.isfinite(worst) else 0.0


def build_game(problem: DistrictProblem, equilibrium: Plan) -> CooperativeGame:
    """Compute the value of every coalition of buildings and operator."""
    n = len(problem.players)
    players = (*problem.players, OPERATOR)
    base = evaluate(problem, equilibrium)
    costs = np.append(base.building_costs, base.operator_cost)
    values = np.zeros(2 ** (n + 1))
    masks = [
        mask
        for mask in range(1, 2 ** (n + 1))
        # A single building already plays its best response, and the operator alone has no decisions.
        if (mask & (2**n - 1)) and (mask >> n & 1 or bin(mask).count("1") > 1)
    ]
    if masks:
        regimes = [
            coalition(problem, [i for i in range(n) if mask >> i & 1], operator=bool(mask >> n & 1)) for mask in masks
        ]
        result = solve(problem, regimes, equilibrium)
        for position, mask in enumerate(masks):
            cost = evaluate(problem, result.plan(position))
            joint = np.append(cost.building_costs, cost.operator_cost)
            inside = np.array([bool(mask >> i & 1) for i in range(n + 1)])
            values[mask] = max(float((costs - joint)[inside].sum()), 0.0)
    return CooperativeGame(players, (*problem.names, OPERATOR_NAME), values)


def shapley_value(game: CooperativeGame) -> np.ndarray:
    """Average contribution of each player over all orders in which the coalition can form."""
    n = game.size
    masks = np.arange(2**n)
    sizes = np.array([bin(m).count("1") for m in masks])
    weights = np.array([factorial(k) * factorial(n - k - 1) / factorial(n) if k < n else 0.0 for k in range(n + 1)])
    result = np.zeros(n)
    for i in range(n):
        without = masks[(masks >> i & 1) == 0]
        result[i] = float(np.sum(weights[sizes[without]] * (game.values[without | 1 << i] - game.values[without])))
    return result


def nash_bargaining(game: CooperativeGame, power: np.ndarray | None = None) -> np.ndarray:
    """Split that maximizes the product of gains over the disagreement point.

    With side payments in money, the solution gives every player its stand-alone value plus an equal share of
    the surplus (or a share in proportion to bargaining power).
    """
    alone = np.array([game.values[1 << i] for i in range(game.size)])
    weights = np.ones(game.size) if power is None else np.asarray(power, dtype=float)
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Bargaining power must be non-negative and not all zero.")
    return alone + (game.total - alone.sum()) * weights / weights.sum()


def proportional_split(game: CooperativeGame, weights: np.ndarray) -> np.ndarray:
    """Split in proportion to given weights, for example normal water use."""
    weights = np.asarray(weights, dtype=float)
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Weights must be non-negative and not all zero.")
    return game.total * weights / weights.sum()


@dataclass(frozen=True)
class CoreCheck:
    """Whether some group would do better on its own under an allocation."""

    #: Largest gain a group could make by leaving, in QAR per day. Zero or less means stable.
    excess: float
    #: The group with the largest gain.
    group: tuple[str, ...]

    @property
    def stable(self) -> bool:
        """True if no group gains by leaving (the allocation lies in the core)."""
        return self.excess <= TOLERANCE


def core_check(game: CooperativeGame, allocation: np.ndarray) -> CoreCheck:
    """Compare what each coalition gets with what it could reach alone."""
    n = game.size
    masks = np.arange(1, 2**n - 1)
    if len(masks) == 0:
        return CoreCheck(0.0, ())
    inside = (masks[:, None] >> np.arange(n) & 1).astype(float)
    excess = game.values[masks] - inside @ np.asarray(allocation, dtype=float)
    worst = int(np.argmax(excess))
    return CoreCheck(float(excess[worst]), game.members(int(masks[worst])))


def jain_index(values: np.ndarray) -> float:
    """Jain's fairness index: 1 when all values are equal, 1/n when one player gets everything.

    Negative values count as zero, because the index is only defined for non-negative values.
    """
    v = np.maximum(np.asarray(values, dtype=float), 0.0)
    square = float(np.sum(v**2))
    return float(np.sum(v)) ** 2 / (len(v) * square) if square > 0 else 1.0


def gini(values: np.ndarray) -> float:
    """Gini coefficient: 0 when all values are equal. Negative values count as zero."""
    v = np.sort(np.maximum(np.asarray(values, dtype=float), 0.0))
    total = float(v.sum())
    if total <= 0:
        return 0.0
    n = len(v)
    return float(2.0 * np.sum(np.arange(1, n + 1) * v) / (n * total) - (n + 1) / n)
