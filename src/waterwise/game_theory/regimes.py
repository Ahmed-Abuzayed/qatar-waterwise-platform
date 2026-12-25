"""The four ways of running the district that the project compares, plus the schedule used today.

1. ``current``       the schedule as it is run today (reference)
2. ``independent``   every building minimizes its own cost, which gives the Nash equilibrium
3. ``centralized``   one planner minimizes the total cost of all buildings and the operator
4. ``cooperative``   the centralized schedule plus side payments that share the gain
5. ``incentive``     the operator publishes one hourly network charge and a saving bonus, and every building
   still decides for itself

All results are outcomes of a simulation. They depend on assumed prices, comfort costs and flexibility.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..optimization.problem import (
    HOURS,
    CostBreakdown,
    DistrictProblem,
    Plan,
    current_plan,
    evaluate,
)
from ..optimization.solver import central, deviation_bound, selfish, solve

CURRENT = "current"
INDEPENDENT = "independent"
CENTRALIZED = "centralized"
COOPERATIVE = "cooperative"
INCENTIVE = "incentive"

REGIMES: tuple[str, ...] = (CURRENT, INDEPENDENT, CENTRALIZED, COOPERATIVE, INCENTIVE)

REGIME_LABELS: dict[str, str] = {
    CURRENT: "Current schedule",
    INDEPENDENT: "Independent decisions",
    CENTRALIZED: "Centralized optimization",
    COOPERATIVE: "Cooperative allocation",
    INCENTIVE: "Incentive-based coordination",
}

#: Strengths tried for the hourly charge, relative to the external cost at the central optimum.
TOLL_STRENGTHS: tuple[float, ...] = (0.0, 0.5, 0.75, 1.0, 1.25)
#: Saving bonuses tried, relative to the operator's value of saved water.
REBATE_STRENGTHS: tuple[float, ...] = (0.0, 0.5, 0.75, 1.0)

#: Largest value of saved water that the operator may assign, in QAR per m3.
MAX_CONSERVATION_VALUE = 40.0


@dataclass(frozen=True)
class RegimeOutcome:
    """Result of one regime for one day."""

    key: str
    plan: Plan
    cost: CostBreakdown
    #: Money received by each building (positive) or paid (negative) on top of its own cost, QAR per day.
    payments: np.ndarray
    #: Money received by the operator.
    operator_payment: float
    peak_limit: float
    energy_kwh_per_m3: float

    @property
    def label(self) -> str:
        """Readable name of the regime."""
        return REGIME_LABELS[self.key]

    @property
    def load(self) -> np.ndarray:
        """District load per hour in m3."""
        return self.cost.district_load

    @property
    def water(self) -> float:
        """Water drawn in m3 per day."""
        return float(self.load.sum())

    @property
    def peak(self) -> float:
        """Highest hourly load in m3."""
        return float(self.load.max())

    @property
    def peak_hour(self) -> int:
        """Hour of the highest load."""
        return int(self.load.argmax())

    @property
    def overload_hours(self) -> int:
        """Hours above the shared limit."""
        return int(np.sum(self.load > self.peak_limit + 1e-6))

    @property
    def energy(self) -> float:
        """Energy proxy in kWh per day (supply and pumping, from an assumed energy intensity)."""
        return self.water * self.energy_kwh_per_m3

    @property
    def energy_cost(self) -> float:
        """Energy cost in QAR per day at the simulated hourly prices."""
        return float(self.cost.energy.sum())

    @property
    def disruption(self) -> float:
        """Cost of moved work and reduced comfort in QAR per day."""
        return float(self.cost.disruption.sum() + self.cost.comfort.sum())

    @property
    def building_costs(self) -> np.ndarray:
        """Cost of each building after payments."""
        return self.cost.building_costs - self.payments

    @property
    def operator_cost(self) -> float:
        """Cost of the operator after payments."""
        return self.cost.operator_cost - self.operator_payment

    @property
    def social_cost(self) -> float:
        """Total cost. Payments cancel out."""
        return self.cost.social_cost


@dataclass(frozen=True)
class ConservationTarget:
    """How the conservation target was translated into a value of saved water."""

    target_pct: float
    #: Saving of the central plan in percent of current use.
    reached_pct: float
    #: Largest saving that the flexibility allows, in percent of current use.
    possible_pct: float
    #: Value of one saved m3 that makes the central plan reach the target.
    value: float

    @property
    def feasible(self) -> bool:
        """True if the target can be reached with the available flexibility."""
        return self.reached_pct >= self.target_pct - 0.05


@dataclass
class CoordinationResult:
    """All regimes for one day."""

    problem: DistrictProblem
    outcomes: dict[str, RegimeOutcome]
    target: ConservationTarget
    #: Largest amount any building could still gain by changing only its own schedule at the equilibrium
    #: (upper bound in QAR per day). Close to zero certifies the Nash equilibrium.
    equilibrium_bound: float
    #: Upper bound on the distance of the central plan to the optimum in QAR per day.
    optimality_bound: float
    toll: np.ndarray = field(default_factory=lambda: np.zeros(HOURS))
    rebate: float = 0.0

    def __getitem__(self, key: str) -> RegimeOutcome:
        return self.outcomes[key]

    @property
    def cooperative_gain(self) -> float:
        """Gain of full cooperation over independent decisions in QAR per day."""
        return self[INDEPENDENT].social_cost - self[CENTRALIZED].social_cost

    @property
    def price_of_anarchy(self) -> float:
        """Total cost of independent decisions divided by the lowest possible total cost."""
        best = self[CENTRALIZED].social_cost
        return self[INDEPENDENT].social_cost / best if best > 0 else float("nan")

    def achieved_share(self, key: str) -> float:
        """Share of the possible improvement over the current schedule that a regime reaches."""
        possible = self[CURRENT].social_cost - self[CENTRALIZED].social_cost
        if possible <= 1e-6:
            return 1.0
        return (self[CURRENT].social_cost - self[key].social_cost) / possible

    def building_gain(self, key: str) -> np.ndarray:
        """Change of each building against today in QAR per day. Positive means better off."""
        return self[CURRENT].building_costs - self[key].building_costs

    def operator_gain(self, key: str) -> float:
        """Change of the operator against today in QAR per day."""
        return self[CURRENT].operator_cost - self[key].operator_cost


def water_saved_pct(problem: DistrictProblem, plan: Plan) -> float:
    """Saving of a plan in percent of current use."""
    now = float(problem.loads(problem.current_schedule, np.zeros(len(problem.players))).sum())
    return 100.0 * (now - float(problem.loads(plan.x, plan.z).sum())) / now if now > 0 else 0.0


def calibrate_conservation_value(
    problem: DistrictProblem, target_pct: float, start: Plan
) -> tuple[DistrictProblem, ConservationTarget, Plan]:
    """Find the smallest value of saved water that makes the central plan reach the target.

    The saving grows with the value, so a grid search with shrinking intervals is enough. If the target is out
    of reach, the value that gives almost the largest possible saving is used and the result says so.
    """
    regime = central(problem)

    def savings(values: Sequence[float]) -> tuple[np.ndarray, list[Plan]]:
        members = [problem.with_conservation_value(v) for v in values]
        result = solve(problem, [regime] * len(members), start, problems=members)
        plans = [result.plan(i) for i in range(len(members))]
        return np.array([water_saved_pct(problem, p) for p in plans]), plans

    grid = np.array([0.0, 1.0, 2.0, 3.0, 4.5, 6.5, 10.0, 16.0, MAX_CONSERVATION_VALUE])
    saved, plans = savings(grid)
    possible = float(saved.max())
    wanted = min(target_pct, 0.98 * possible) if possible > 0 else 0.0
    if saved[0] >= wanted:
        choice = 0
    else:
        for _ in range(2):
            choice = int(np.argmax(saved >= wanted))
            grid = np.linspace(grid[choice - 1], grid[choice], 8)
            saved, plans = savings(grid)
        choice = int(np.argmax(saved >= wanted))
    value = float(grid[choice])
    target = ConservationTarget(target_pct, float(saved[choice]), possible, value)
    return problem.with_conservation_value(value), target, plans[choice]


def compare_regimes(problem: DistrictProblem, target_pct: float = 0.0) -> CoordinationResult:
    """Run all regimes for one day.

    The cooperative outcome starts with the centralized schedule and no payments. Payments are added by
    :func:`waterwise.game_theory.analysis.analyze_district`, which knows the fair shares.
    """
    today = current_plan(problem)
    problem, target, best = calibrate_conservation_value(problem, target_pct, today)
    selfish_regime = selfish(problem)
    equilibrium = solve(problem, [selfish_regime], today).plan(0)

    def outcome(key: str, plan: Plan, payments: np.ndarray | None = None, operator: float = 0.0) -> RegimeOutcome:
        return RegimeOutcome(
            key=key,
            plan=plan,
            cost=evaluate(problem, plan),
            payments=np.zeros(len(problem.players)) if payments is None else payments,
            operator_payment=operator,
            peak_limit=problem.peak_limit,
            energy_kwh_per_m3=problem.energy_kwh_per_m3,
        )

    outcomes = {
        CURRENT: outcome(CURRENT, today),
        INDEPENDENT: outcome(INDEPENDENT, equilibrium),
        CENTRALIZED: outcome(CENTRALIZED, best),
        COOPERATIVE: outcome(COOPERATIVE, best),
    }
    toll, rebate, plan = design_incentive(problem, best, equilibrium)
    payments, operator = incentive_payments(problem, plan, toll, rebate)
    outcomes[INCENTIVE] = outcome(INCENTIVE, plan, payments, operator)
    return CoordinationResult(
        problem=problem,
        outcomes=outcomes,
        target=target,
        equilibrium_bound=float(deviation_bound(problem, selfish_regime, equilibrium).max()),
        optimality_bound=float(deviation_bound(problem, central(problem), best).sum()),
        toll=toll,
        rebate=rebate,
    )


def external_cost(problem: DistrictProblem, plan: Plan) -> np.ndarray:
    """Cost that one more m3 in each hour causes for others, in QAR per m3.

    A building pays its share of the network cost already. The charge covers the average remainder.
    """
    district = problem.loads(plan.x, plan.z).sum(axis=0)
    average_share = float(problem.shares @ problem.shares)
    overload = np.maximum(district - problem.peak_limit, 0.0)
    return 2.0 * problem.gamma * (1.0 - average_share) * district + 2.0 * problem.overload_penalty * overload


def design_incentive(problem: DistrictProblem, best: Plan, start: Plan) -> tuple[np.ndarray, float, Plan]:
    """Choose one hourly charge for everybody and one saving bonus.

    The operator tries a small grid of strengths, predicts the equilibrium for each and keeps the one with the
    lowest total cost.
    """
    full_toll = external_cost(problem, best)
    options = [(t, r) for t in TOLL_STRENGTHS for r in REBATE_STRENGTHS]
    regimes = [selfish(problem, toll=t * full_toll, rebate=r * problem.conservation_value) for t, r in options]
    result = solve(problem, regimes, start)
    totals = [evaluate(problem, result.plan(i)).social_cost for i in range(len(options))]
    choice = int(np.argmin(totals))
    toll_strength, rebate_strength = options[choice]
    return (
        toll_strength * full_toll,
        rebate_strength * problem.conservation_value,
        result.plan(choice),
    )


def incentive_payments(
    problem: DistrictProblem, plan: Plan, toll: np.ndarray, rebate: float
) -> tuple[np.ndarray, float]:
    """Payments of the incentive regime: the charge is refunded by normal use, the bonus comes from the operator."""
    loads = problem.loads(plan.x, plan.z)
    normal = problem.loads(problem.current_schedule, np.zeros(len(problem.players)))
    charges = loads @ toll
    bonus = rebate * (normal.sum(axis=1) - loads.sum(axis=1))
    payments = problem.shares * float(charges.sum()) - charges + bonus
    return payments, -float(bonus.sum())
