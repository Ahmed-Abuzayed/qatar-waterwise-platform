"""Plan a day ahead, then score the plan on what really happened that day in the simulation.

The planner sees only readings from before the day. The simulator provides the true demand of the day, split into
work that can be moved and everything else. The planned schedule is applied to the true amount of work, so forecast
errors show up as a worse result, as they would in practice.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..anomaly_detection import detect_anomalies
from ..data import SimulationConfig, generate_dataset, split_by_meter, validate_readings
from ..data.district import ZONES, EndUse
from ..explainability.demand_model import GROUP_LABELS
from ..game_theory.analysis import DistrictAnalysis, allocate, analyze_district
from ..game_theory.cooperative import build_game
from ..game_theory.regimes import (
    CENTRALIZED,
    COOPERATIVE,
    CURRENT,
    INCENTIVE,
    INDEPENDENT,
    REGIME_LABELS,
    compare_regimes,
)
from ..optimization.problem import HOURS, CostBreakdown, DistrictProblem, Plan, current_plan, evaluate
from ..optimization.scenario import TANK, DistrictDay, DistrictModel, Scenario, build_problem
from ..optimization.solver import central, solve

#: Central plan for a planner who knows the true demand of the day. Shows what forecast errors cost.
PERFECT = "perfect_forecast"
PLANNED: tuple[str, ...] = (INDEPENDENT, CENTRALIZED, COOPERATIVE, INCENTIVE)
APPROACHES: tuple[str, ...] = (*PLANNED, PERFECT)
APPROACH_LABELS: dict[str, str] = {**REGIME_LABELS, PERFECT: "Centralized with a perfect forecast"}

_PEOPLE = (EndUse.INDOOR, EndUse.RESTROOMS, EndUse.KITCHENS, EndUse.HOTEL_ROOMS)


@dataclass(frozen=True)
class CoordinationDays:
    """Results of all days of one simulated district."""

    seed: int
    #: One row per day and approach with the realized effect.
    effects: pd.DataFrame
    #: One row per day with the game-theory results of the planned day.
    games: pd.DataFrame
    #: One row per day and sharing rule.
    rules: pd.DataFrame


def study_days(seed: int, days: int, scenario: Scenario | None = None) -> CoordinationDays:
    """Plan and score evenly spaced days of one simulated year."""
    scenario = scenario or Scenario()
    dataset = generate_dataset(SimulationConfig(seed=seed, event_mode="random"))
    readings, _ = validate_readings(dataset.readings)
    frames = split_by_meter(readings)
    flagged = {meter: context.flagged for meter, context in detect_anomalies(frames).contexts.items()}
    index = next(iter(frames.values())).index
    # Start after the learning period of the detector and leave whole days only.
    first, last = index[0].normalize() + pd.Timedelta(days=70), index[-1].normalize()
    dates = pd.to_datetime(np.linspace(first.value, last.value, days)).normalize()
    effects, games, rules = [], [], []
    for date in dates:
        history = {meter: frame[frame.index < date] for meter, frame in frames.items()}
        known = {meter: mask[: len(history[meter])] for meter, mask in flagged.items()}
        planned = analyze_district(DistrictModel.fit(history, known), scenario)
        actual = build_problem(true_day(dataset.components, date, scenario))
        effects.append(realized_effects(planned, actual).assign(date=date))
        games.append({"date": date, **game_facts(planned)})
        rules.append(rule_facts(planned).assign(date=date))
    return CoordinationDays(
        seed,
        pd.concat(effects, ignore_index=True).assign(seed=seed),
        pd.DataFrame(games).assign(seed=seed),
        pd.concat(rules, ignore_index=True).assign(seed=seed),
    )


def true_day(components: pd.DataFrame, date: pd.Timestamp, scenario: Scenario) -> DistrictDay:
    """The simulated day with its hidden end uses, in the format of the scenario engine."""
    day = components[(components["timestamp"] >= date) & (components["timestamp"] < date + pd.Timedelta(days=1))]
    zones = {}
    for zone in ZONES:
        uses = day[day["meter_id"] == zone.meter_id].reset_index(drop=True)
        table = pd.DataFrame(0.0, index=range(HOURS), columns=[*GROUP_LABELS, "leak"])
        table["occupancy"] = uses[[use.value for use in _PEOPLE]].sum(axis=1)
        table["cooling"] = uses[EndUse.COOLING.value]
        table["irrigation"] = uses[EndUse.IRRIGATION.value]
        table["cleaning"] = uses[EndUse.CLEANING.value]
        table["base"] = uses[EndUse.UNKNOWN.value] - uses["abnormal"]
        table["leak"] = uses["abnormal"]
        zones[zone.zone_id] = table
    return DistrictDay(date, scenario, zones, np.zeros(HOURS), {})


def transfer_plan(plan: Plan, planned: DistrictProblem, actual: DistrictProblem) -> Plan:
    """Apply a planned schedule to the true amount of work of the day."""
    x, s = actual.current_schedule.copy(), np.zeros(len(actual.tasks))
    position = {task.task_id: k for k, task in enumerate(planned.tasks)}
    for k, task in enumerate(actual.tasks):
        source = position.get(task.task_id)
        if source is None:
            continue
        scale = task.volume / max(planned.tasks[source].volume, 1e-9)
        x[k] = plan.x[source] * scale
        s[k] = plan.s[source] * scale
    planned_indoor, actual_indoor = planned.indoor.sum(axis=1), actual.indoor.sum(axis=1)
    return Plan(x, s, plan.z * actual_indoor / np.maximum(planned_indoor, 1e-9))


def realized_effects(planned: DistrictAnalysis, actual: DistrictProblem) -> pd.DataFrame:
    """Effect of every approach on the true day, compared with the true day without any change."""
    result = planned.result
    actual = actual.with_conservation_value(result.target.value)
    now = evaluate(actual, current_plan(actual))
    plans = {key: transfer_plan(result[key].plan, result.problem, actual) for key in PLANNED}
    plans[PERFECT] = solve(actual, [central(actual)], plans[CENTRALIZED]).plan(0)
    limit = actual.peak_limit
    rows = []
    for key, plan in plans.items():
        cost = evaluate(actual, plan)
        rows.append(
            {
                "approach": key,
                "water_before_m3": float(now.district_load.sum()),
                "water_after_m3": float(cost.district_load.sum()),
                "peak_before_m3h": float(now.district_load.max()),
                "peak_after_m3h": float(cost.district_load.max()),
                "hours_over_limit_before": int((now.district_load > limit).sum()),
                "hours_over_limit_after": int((cost.district_load > limit).sum()),
                "energy_cost_before_qar": float(now.energy.sum()),
                "energy_cost_after_qar": float(cost.energy.sum()),
                "bill_before_qar": _bill(now),
                "bill_after_qar": _bill(cost),
                "disruption_qar": float(cost.disruption.sum() + cost.comfort.sum()),
                "total_cost_before_qar": now.social_cost,
                "total_cost_after_qar": cost.social_cost,
                "fairness": planned.fairness(key) if key in PLANNED else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _bill(cost: CostBreakdown) -> float:
    """Water, energy and network cost of all buildings."""
    return float(cost.water.sum() + cost.energy.sum() + cost.network.sum())


def game_facts(analysis: DistrictAnalysis) -> dict[str, float]:
    """Headline numbers of the game for one planned day."""
    result = analysis.result
    now = result[CURRENT].social_cost
    return {
        "price_of_anarchy": result.price_of_anarchy,
        "cooperative_gain_qar": result.cooperative_gain,
        "cooperative_gain_pct_of_cost": 100.0 * result.cooperative_gain / now,
        "independent_share": result.achieved_share(INDEPENDENT),
        "incentive_share": result.achieved_share(INCENTIVE),
        "target_reached_pct": result.target.reached_pct,
        "value_of_saved_water": result.target.value,
        "equilibrium_bound_qar": result.equilibrium_bound,
        "optimality_bound_qar": result.optimality_bound,
    }


def rule_facts(analysis: DistrictAnalysis) -> pd.DataFrame:
    """Stability and evenness of the three sharing rules for one planned day."""
    return pd.DataFrame(
        {
            "rule": a.method,
            "label": a.label,
            "stable": a.core.stable,
            "excess_qar": a.core.excess,
            "jain_index": a.fairness,
        }
        for a in analysis.allocations.values()
    )


@dataclass(frozen=True)
class CoordinationStudy:
    """Averages over all days."""

    days: int
    seeds: tuple[int, ...]
    effects: pd.DataFrame
    games: pd.DataFrame
    rules: pd.DataFrame
    by_day: pd.DataFrame


def combine(results: list[CoordinationDays]) -> CoordinationStudy:
    """Pool the days of all districts."""
    effects = pd.concat([r.effects for r in results], ignore_index=True)
    games = pd.concat([r.games for r in results], ignore_index=True)
    rules = pd.concat([r.rules for r in results], ignore_index=True)
    effects = effects.assign(
        water_reduction_pct=_reduction(effects, "water", "m3"),
        peak_reduction_pct=_reduction(effects, "peak", "m3h"),
        energy_cost_reduction_pct=_reduction(effects, "energy_cost", "qar"),
        bill_reduction_pct=_reduction(effects, "bill", "qar"),
        total_cost_reduction_pct=_reduction(effects, "total_cost", "qar"),
    )
    measures = [c for c in effects.columns if c.endswith("_reduction_pct")]
    rows = []
    for key in APPROACHES:
        part = effects[effects["approach"] == key]
        row: dict[str, object] = {"approach": key, "label": APPROACH_LABELS[key], "days": len(part)}
        for name in measures:
            low, high = bootstrap_mean(part[name].to_numpy())
            row |= {name: float(part[name].mean()), f"{name}_low": low, f"{name}_high": high}
        row["disruption_qar"] = float(part["disruption_qar"].mean())
        row["fairness"] = float(part["fairness"].mean())
        row["hours_over_limit_before"] = int(part["hours_over_limit_before"].sum())
        row["hours_over_limit_after"] = int(part["hours_over_limit_after"].sum())
        rows.append(row)
    grouped = rules.groupby(["rule", "label"], sort=False)
    return CoordinationStudy(
        days=len(games),
        seeds=tuple(r.seed for r in results),
        effects=pd.DataFrame(rows),
        games=games.drop(columns=["date", "seed"]).describe(percentiles=[0.5]).T.reset_index(names="measure"),
        rules=grouped.agg(
            days=("stable", "size"),
            stable_pct=("stable", lambda x: 100.0 * float(x.mean())),
            largest_excess_qar=("excess_qar", "max"),
            mean_jain_index=("jain_index", "mean"),
        ).reset_index(),
        by_day=effects.merge(games, on=["date", "seed"]),
    )


def _reduction(table: pd.DataFrame, name: str, unit: str) -> pd.Series:
    before = table[f"{name}_before_{unit}"]
    return 100.0 * (before - table[f"{name}_after_{unit}"]) / before.abs()


def bootstrap_mean(values: np.ndarray, draws: int = 2_000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval of the mean."""
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


# --------------------------------------------------------------------------------------------------
# How much do the conclusions depend on the assumptions?
# --------------------------------------------------------------------------------------------------


def _scaled_tasks(problem: DistrictProblem, factor: float) -> DistrictProblem:
    """Same problem with cheaper or more expensive moving of work."""
    tasks = tuple(replace(task, moving_cost=factor * task.moving_cost) for task in problem.tasks)
    return replace(problem, tasks=tasks)


def _without_tanks(problem: DistrictProblem) -> DistrictProblem:
    """Same problem if no building could choose the refill time of its storage tank."""
    fixed = problem.fixed.copy()
    for task, row in zip(problem.tasks, problem.owner_index, strict=True):
        if task.kind == TANK:
            fixed[row] += task.current
    return replace(problem, fixed=fixed, tasks=tuple(t for t in problem.tasks if t.kind != TANK))


def _with_limit(problem: DistrictProblem, limit: float) -> DistrictProblem:
    """Same problem with another shared limit. The network cost of a given load stays the same."""
    return replace(problem, peak_limit=limit, stress_charge=problem.stress_charge * limit / problem.peak_limit)


ASSUMPTION_CHANGES: dict[str, Callable[[DistrictProblem], DistrictProblem]] = {
    "As assumed": lambda p: p,
    "Network cost halved": lambda p: replace(p, stress_charge=0.5 * p.stress_charge),
    "Network cost doubled": lambda p: replace(p, stress_charge=2.0 * p.stress_charge),
    "Network cost five times higher": lambda p: replace(p, stress_charge=5.0 * p.stress_charge),
    "Moving work costs twice as much": lambda p: _scaled_tasks(p, 2.0),
    "No flexible storage tanks": _without_tanks,
    "Shared limit of 30 m3 per hour": lambda p: _with_limit(p, 30.0),
    "Shared limit of 25 m3 per hour": lambda p: _with_limit(p, 25.0),
}


def study_assumptions(problem: DistrictProblem, target_pct: float) -> pd.DataFrame:
    """Repeat the game for one day under other assumptions about costs, limits and flexibility."""
    rows = [_sensitivity_row(name, change(problem), target_pct) for name, change in ASSUMPTION_CHANGES.items()]
    rows.append(_sensitivity_row("No conservation target", problem, 0.0))
    return pd.DataFrame(rows)


def _sensitivity_row(name: str, problem: DistrictProblem, target_pct: float) -> dict[str, object]:
    result = compare_regimes(problem, target_pct)
    allocations = allocate(result, build_game(result.problem, result[INDEPENDENT].plan))
    now = result[CURRENT]

    def peak_reduction(key: str) -> float:
        return 100.0 * (now.peak - result[key].peak) / now.peak

    return {
        "assumption": name,
        "price_of_anarchy": result.price_of_anarchy,
        "cooperative_gain_qar": result.cooperative_gain,
        "independent_share_pct": 100.0 * result.achieved_share(INDEPENDENT),
        "incentive_share_pct": 100.0 * result.achieved_share(INCENTIVE),
        "independent_peak_reduction_pct": peak_reduction(INDEPENDENT),
        "central_peak_reduction_pct": peak_reduction(CENTRALIZED),
        **{f"{method}_stable": allocation.core.stable for method, allocation in allocations.items()},
    }
