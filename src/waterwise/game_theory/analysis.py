"""Complete coordination analysis of one day: regimes, fair shares, uncertainty and plain-language findings."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..config import EconomicAssumptions
from ..optimization.problem import HOURS, OPERATOR, Plan, evaluate
from ..optimization.scenario import DistrictDay, DistrictModel, Scenario, build_problem
from ..optimization.solver import central, solve
from .cooperative import (
    ALLOCATION_LABELS,
    BARGAINING,
    PROPORTIONAL,
    SHAPLEY,
    CooperativeGame,
    CoreCheck,
    build_game,
    core_check,
    jain_index,
    nash_bargaining,
    proportional_split,
    shapley_value,
)
from .regimes import (
    CENTRALIZED,
    COOPERATIVE,
    CURRENT,
    INCENTIVE,
    INDEPENDENT,
    REGIMES,
    CoordinationResult,
    compare_regimes,
)
from .regret import RegretTable

#: Gains below this many QAR per day are described as zero.
SMALL_QAR = 0.5


@dataclass(frozen=True)
class Allocation:
    """One way of sharing the cooperative gain."""

    method: str
    #: Gain of each player over independent decisions in QAR per day (buildings, then the operator).
    gains: np.ndarray
    #: Side payment that leads to this gain. Positive means the player receives money.
    transfers: np.ndarray
    core: CoreCheck
    fairness: float

    @property
    def label(self) -> str:
        """Readable name."""
        return ALLOCATION_LABELS[self.method]


@dataclass(frozen=True)
class PlanRisk:
    """Peak load of a plan when demand differs from the forecast as it did in the recent past."""

    peak_low: float
    peak_median: float
    peak_high: float
    #: Share of the sampled days on which the load stays within the shared limit.
    limit_kept: float


@dataclass
class DistrictAnalysis:
    """Everything the dashboard and the API show about one scenario."""

    day: DistrictDay
    result: CoordinationResult
    game: CooperativeGame
    allocations: dict[str, Allocation]
    #: Allocation used for the cooperative outcome.
    chosen: str
    risk: dict[str, PlanRisk]
    regret: RegretTable
    findings: list[str]

    @property
    def scenario(self) -> Scenario:
        """Inputs of the analysis."""
        return self.day.scenario

    @property
    def plan_confidence(self) -> str:
        """Confidence that the central plan keeps the peak limit."""
        kept = self.risk[CENTRALIZED].limit_kept
        return "high" if kept >= 0.95 else "medium" if kept >= 0.75 else "low"

    def schedule(self, key: str = CENTRALIZED) -> pd.DataFrame:
        """Current and proposed flow of every flexible task, one row per task and hour (m3 per hour)."""
        problem, plan = self.result.problem, self.result[key].plan
        rows = [
            {
                "task_id": task.task_id,
                "building_id": task.owner,
                "task": task.label,
                "kind": task.kind,
                "hour": hour,
                "current_m3h": float(task.current[hour]),
                "proposed_m3h": float(plan.x[k, hour]),
            }
            for k, task in enumerate(problem.tasks)
            for hour in range(HOURS)
        ]
        columns = ["task_id", "building_id", "task", "kind", "hour", "current_m3h", "proposed_m3h"]
        return pd.DataFrame(rows, columns=columns)

    def regime_table(self) -> pd.DataFrame:
        """District-level results, one row per regime."""
        reference = self.result[CURRENT]
        rows = []
        for key in REGIMES:
            o = self.result[key]
            rows.append(
                {
                    "regime": key,
                    "label": o.label,
                    "water_m3": o.water,
                    "water_saved_m3": reference.water - o.water,
                    "water_saved_pct": 100.0 * (reference.water - o.water) / max(reference.water, 1e-9),
                    "peak_m3h": o.peak,
                    "peak_reduction_pct": 100.0 * (reference.peak - o.peak) / max(reference.peak, 1e-9),
                    "peak_hour": o.peak_hour,
                    "hours_over_limit": o.overload_hours,
                    "energy_kwh": o.energy,
                    "energy_cost_qar": o.energy_cost,
                    "disruption_qar": o.disruption,
                    "total_cost_qar": o.social_cost,
                    "improvement_share": self.result.achieved_share(key),
                    "limit_kept_share": self.risk[key].limit_kept,
                    "fairness": self.fairness(key),
                }
            )
        return pd.DataFrame(rows)

    def gains(self, key: str) -> np.ndarray:
        """Gain against today for every building and the operator in QAR per day."""
        return np.append(self.result.building_gain(key), self.result.operator_gain(key))

    def fairness(self, key: str) -> float:
        """Jain's index of the buildings' gains against today, each relative to its own cost today.

        NaN for the current schedule, because there is no gain to share.
        """
        if key == CURRENT:
            return float("nan")
        costs = np.maximum(self.result[CURRENT].building_costs, 1e-9)
        return jain_index(self.result.building_gain(key) / costs)

    def utility_table(self) -> pd.DataFrame:
        """Cost and gain of every player under every regime."""
        rows = []
        for key in REGIMES:
            o = self.result[key]
            costs = np.append(o.building_costs, o.operator_cost)
            for i, (player, name) in enumerate(zip(self.game.players, self.game.names, strict=True)):
                rows.append(
                    {
                        "regime": key,
                        "label": o.label,
                        "player_id": player,
                        "player": name,
                        "cost_qar": float(costs[i]),
                        "gain_qar": float(self.gains(key)[i]),
                    }
                )
        return pd.DataFrame(rows)

    def allocation_table(self) -> pd.DataFrame:
        """Gain and side payment of every player under every sharing rule."""
        rows = [
            {
                "method": a.method,
                "label": a.label,
                "player_id": player,
                "player": name,
                "gain_qar": float(a.gains[i]),
                "transfer_qar": float(a.transfers[i]),
                "stable": a.core.stable,
            }
            for a in self.allocations.values()
            for i, (player, name) in enumerate(zip(self.game.players, self.game.names, strict=True))
        ]
        return pd.DataFrame(rows)


def analyze_district(
    model: DistrictModel,
    scenario: Scenario | None = None,
    economics: EconomicAssumptions | None = None,
    buildings: list[str] | None = None,
) -> DistrictAnalysis:
    """Simulate a day, compare all regimes, share the gain and test the plan against uncertainty."""
    day = model.simulate(scenario or Scenario())
    problem = build_problem(day, economics, buildings)
    result = compare_regimes(problem, day.scenario.conservation_target_pct)
    game = build_game(result.problem, result[INDEPENDENT].plan)
    allocations = allocate(result, game)
    # Prefer a rule that no group wants to leave.
    chosen = next((m for m in (SHAPLEY, BARGAINING, PROPORTIONAL) if allocations[m].core.stable), SHAPLEY)
    transfers = allocations[chosen].transfers
    result.outcomes[COOPERATIVE] = replace(
        result.outcomes[COOPERATIVE], payments=transfers[:-1], operator_payment=float(transfers[-1])
    )
    errors = model.sample_errors(buildings=problem.players)
    analysis = DistrictAnalysis(
        day=day,
        result=result,
        game=game,
        allocations=allocations,
        chosen=chosen,
        risk={key: plan_risk(result, key, errors) for key in REGIMES},
        regret=planning_regret(model, day, result, economics, buildings),
        findings=[],
    )
    analysis.findings = describe(analysis)
    return analysis


def allocate(result: CoordinationResult, game: CooperativeGame) -> dict[str, Allocation]:
    """Share the cooperative gain with three rules and work out the side payments."""
    independent, central_outcome = result[INDEPENDENT].cost, result[CENTRALIZED].cost
    own_gain = np.append(
        independent.building_costs - central_outcome.building_costs,
        independent.operator_cost - central_outcome.operator_cost,
    )
    # Under the proportional rule the operator only recovers its own costs.
    use = np.append(result.problem.shares, 0.0)
    shares = {
        PROPORTIONAL: proportional_split(game, use),
        BARGAINING: nash_bargaining(game),
        SHAPLEY: shapley_value(game),
    }
    # The value of the grand coalition and the solved gain agree up to solver accuracy. Spread the tiny rest.
    result_shares = {k: v + (own_gain.sum() - v.sum()) / len(v) for k, v in shares.items()}
    return {
        method: Allocation(method, gains, gains - own_gain, core_check(game, gains), jain_index(gains))
        for method, gains in result_shares.items()
    }


def plan_risk(result: CoordinationResult, key: str, errors: np.ndarray) -> PlanRisk:
    """Peak load of a regime under resampled differences between forecast and measurement."""
    loads = np.maximum(result[key].load + errors, 0.0)
    peaks = loads.max(axis=1)
    low, median, high = np.percentile(peaks, [10, 50, 90])
    return PlanRisk(float(low), float(median), float(high), float(np.mean(peaks <= result.problem.peak_limit)))


def regret_scenarios(base: Scenario) -> dict[str, Scenario]:
    """Days that could happen instead of the expected one."""
    return {
        "As expected": base,
        "Hot day (+5 °C)": replace(base, temperature_offset_c=min(base.temperature_offset_c + 5.0, 10.0)),
        "Mall event (+1,500 visitors)": replace(
            base, visitors=min(base.visitors + 1_500, 10_000), event_building="MAL-01"
        ),
        "Quiet day (-20% people)": replace(base, occupancy_pct=0.8 * base.occupancy_pct),
    }


def planning_regret(
    model: DistrictModel,
    day: DistrictDay,
    result: CoordinationResult,
    economics: EconomicAssumptions | None,
    buildings: list[str] | None,
) -> RegretTable:
    """Which assumption about tomorrow is the safest basis for the plan?

    The schedule has to be fixed before the day is known. The volumes of the flexible tasks stay the same, so
    every plan can be run on every day. Only the rest of the demand changes.
    """
    base = result.problem
    flexible = base.ownership @ base.current_schedule
    members = []
    scenarios = regret_scenarios(day.scenario)
    for scenario in scenarios.values():
        loads = build_problem(model.simulate(scenario), economics, buildings)
        total = loads.loads(loads.current_schedule, np.zeros(len(loads.players)))
        members.append(base.with_fixed_load(np.maximum(total - flexible, 0.0)))
    solved = solve(base, [central(base)] * len(members), result[CENTRALIZED].plan, problems=members)
    plans: dict[str, Plan] = {"Keep the current schedule": result[CURRENT].plan}
    plans |= {f'Plan for "{name}"': solved.plan(i) for i, name in enumerate(scenarios)}
    costs = np.array([[evaluate(m, plan).social_cost for m in members] for plan in plans.values()])
    return RegretTable(tuple(plans), tuple(scenarios), costs)


def _qar(value: float) -> str:
    return f"{value:,.0f} QAR"


def _names(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _percent(share: float) -> str:
    """Share as text. A value just below 100% is not rounded up to it."""
    value = 100 * share
    return f"{value:.0f}%" if value < 99.5 or value >= 99.995 else f"{min(value, 99.99):.2f}%"


def describe(analysis: DistrictAnalysis) -> list[str]:
    """Explain the result in plain language. Every number comes from the analysis."""
    result = analysis.result
    now, alone, best = result[CURRENT], result[INDEPENDENT], result[CENTRALIZED]
    limit = result.problem.peak_limit
    lines = [
        f"Today's schedule peaks at {now.peak:.1f} m3 per hour at {now.peak_hour:02d}:00"
        + (
            f" and is above the shared limit of {limit:g} m3 per hour for {_hours(now.overload_hours)}."
            if now.overload_hours
            else f", within the shared limit of {limit:g} m3 per hour."
        )
    ]
    share = result.achieved_share(INDEPENDENT)
    if now.social_cost - best.social_cost <= SMALL_QAR:
        lines.append("The current schedule is already close to the best one, so there is little to coordinate.")
        return lines
    lines.append(
        f"If every building optimizes for itself, the peak falls to {alone.peak:.1f} m3 per hour and the "
        f"district reaches {_percent(share)} of the possible improvement."
    )
    gain = result.cooperative_gain
    if gain <= SMALL_QAR:
        lines.append("Coordination adds almost nothing here, because the buildings do not get in each other's way.")
        return lines
    lines.append(
        f"Working together saves another {_qar(gain)} per day. Alone, each building pays only its own share of "
        f"the network cost and gets nothing for water that it saves for others."
    )
    target = result.target
    if target.target_pct > 0 and not target.feasible:
        lines.append(
            f"The conservation target of {target.target_pct:g}% is out of reach. The flexible uses allow at most "
            f"about {target.possible_pct:.1f}%. More would need repairs or new fixtures."
        )
    elif target.target_pct > 0:
        lines.append(
            f"To reach the {target.target_pct:g}% conservation target, the operator has to value saved water at "
            f"{target.value:.2f} QAR per m3."
        )
    if best.overload_hours:
        lines.append(
            f"Even the best plan stays above the limit for {_hours(best.overload_hours)}. Moving water use is not "
            f"enough here. Demand has to fall or the limit has to rise."
        )
    own = alone.cost.building_costs - best.cost.building_costs
    losers = [name for name, g in zip(result.problem.names, own, strict=True) if g < -SMALL_QAR]
    if losers:
        who = "every building" if len(losers) == len(own) else _names(losers)
        lines.append(
            f"Without side payments, {who} would pay more under the central plan than alone. "
            f"That is why the savings have to be shared."
        )
    chosen = analysis.allocations[analysis.chosen]
    unstable = [a.label for a in analysis.allocations.values() if not a.core.stable]
    if chosen.core.stable:
        text = f"The {_method_name(chosen.method)} is stable: no group of players does better on its own."
        if unstable:
            others = _names(
                [f"the {_method_name(a.method)}" for a in analysis.allocations.values() if not a.core.stable]
            )
            text += f" {others[0].upper()}{others[1:]} would give at least one group a reason to leave."
        lines.append(text)
    else:
        lines.append("None of the three sharing rules is fully stable here, so an agreement would need more talks.")
    incentive = result.achieved_share(INCENTIVE)
    lines.append(
        f"One published hourly charge with a saving bonus reaches {_percent(incentive)} of the possible "
        f"improvement without anybody controlling the buildings."
    )
    worse = [
        name for name, g in zip(result.problem.names, result.building_gain(INCENTIVE), strict=True) if g < -SMALL_QAR
    ]
    if worse:
        lines.append(f"With that charge, {_names(worse)} would pay more than today.")
    return lines


def _hours(count: int) -> str:
    return "1 hour" if count == 1 else f"{count} hours"


def _method_name(method: str) -> str:
    return {
        PROPORTIONAL: "split by water use",
        BARGAINING: "equal split of Nash bargaining",
        SHAPLEY: "Shapley split",
    }[method]


__all__ = [
    "OPERATOR",
    "Allocation",
    "DistrictAnalysis",
    "PlanRisk",
    "allocate",
    "analyze_district",
    "describe",
    "planning_regret",
]
