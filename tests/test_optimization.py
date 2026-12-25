"""The solver is checked against SciPy, against the constraints and against its own optimality certificate."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import LinearConstraint, minimize

from tests.helpers import make_problem, make_task
from waterwise.optimization.irrigation_need import extraterrestrial_radiation, hargreaves_et0, turf_need_mm
from waterwise.optimization.problem import HOURS, DistrictProblem, Plan, current_plan, evaluate
from waterwise.optimization.scenario import (
    CLEANING_FLEXIBILITY,
    DistrictModel,
    Scenario,
    ScenarioError,
    build_problem,
    irrigation_efficiency,
)
from waterwise.optimization.solver import SolverError, central, coalition, deviation_bound, project, selfish, solve


def pack(plan: Plan) -> np.ndarray:
    return np.concatenate([plan.x.ravel(), plan.s, plan.z])


def unpack(problem: DistrictProblem, v: np.ndarray) -> Plan:
    n, m = len(problem.tasks), len(problem.players)
    return Plan(v[: n * HOURS].reshape(n, HOURS), v[n * HOURS : n * HOURS + n], v[-m:])


def scipy_minimum(problem: DistrictProblem, objective, free: np.ndarray | None = None) -> float:
    """Reference solution with a general-purpose solver."""
    n, m = len(problem.tasks), len(problem.players)
    start = pack(current_plan(problem))
    upper = np.concatenate(
        [np.concatenate([t.capacity for t in problem.tasks]), [t.max_saving for t in problem.tasks],
         problem.max_indoor_saving]
    )  # fmt: skip
    lower = np.zeros_like(upper)
    if free is not None:
        lower, upper = np.where(free, lower, start), np.where(free, upper, start)
    matrix = np.zeros((n, len(start)))
    for k, task in enumerate(problem.tasks):
        matrix[k, k * HOURS : (k + 1) * HOURS] = task.efficiency
        matrix[k, n * HOURS + k] = 1.0
    volume = np.array([t.volume for t in problem.tasks])
    result = minimize(
        lambda v: objective(unpack(problem, v)),
        start,
        method="SLSQP",
        bounds=list(zip(lower, upper, strict=True)),
        constraints=[LinearConstraint(matrix, volume, volume)],
        options={"maxiter": 500, "ftol": 1e-10},
    )
    assert result.success, result.message
    assert m == len(problem.players)
    return float(result.fun)


def assert_feasible(problem: DistrictProblem, plan: Plan) -> None:
    for k, task in enumerate(problem.tasks):
        assert (plan.x[k] >= -1e-9).all()
        assert (plan.x[k] <= task.capacity + 1e-9).all()
        assert -1e-9 <= plan.s[k] <= task.max_saving + 1e-9
        assert task.efficiency @ plan.x[k] + plan.s[k] == pytest.approx(task.volume, abs=1e-6)
    assert (plan.z >= -1e-9).all()
    assert (plan.z <= problem.max_indoor_saving + 1e-9).all()


# ----- solver ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value_of_water", [0.0, 3.0])
def test_central_plan_matches_scipy(value_of_water: float) -> None:
    problem = make_problem().with_conservation_value(value_of_water)
    plan = solve(problem, [central(problem)], current_plan(problem)).plan(0)
    assert_feasible(problem, plan)
    own = evaluate(problem, plan).social_cost
    reference = scipy_minimum(problem, lambda p: evaluate(problem, p).social_cost)
    assert own == pytest.approx(reference, abs=0.01)
    assert own <= evaluate(problem, current_plan(problem)).social_cost


def test_no_building_gains_by_leaving_the_equilibrium() -> None:
    """Definition of the Nash equilibrium, checked with an independent solver for each building."""
    problem = make_problem()
    plan = solve(problem, [selfish(problem)], current_plan(problem)).plan(0)
    cost = evaluate(problem, plan).building_costs
    n = len(problem.tasks)
    for i in range(len(problem.players)):
        free = np.zeros(n * HOURS + n + len(problem.players), dtype=bool)
        for k, owner in enumerate(problem.owner_index):
            free[k * HOURS : (k + 1) * HOURS] = owner == i
            free[n * HOURS + k] = owner == i
        free[n * HOURS + n + i] = True

        def own_cost(candidate: Plan, player: int = i, free: np.ndarray = free) -> float:
            mixed = unpack(problem, np.where(free, pack(candidate), pack(plan)))
            return float(evaluate(problem, mixed).building_costs[player])

        assert scipy_minimum(problem, own_cost) >= cost[i] - 0.01


def test_certificates_are_close_to_zero_at_the_solution() -> None:
    problem = make_problem().with_conservation_value(2.0)
    start = current_plan(problem)
    for regime in (selfish(problem), central(problem)):
        plan = solve(problem, [regime], start).plan(0)
        assert deviation_bound(problem, regime, plan).max() < 0.01
        assert deviation_bound(problem, regime, start).max() > 0.1


def test_projection_returns_the_closest_feasible_point() -> None:
    rng = np.random.default_rng(3)
    y, r = rng.normal(1.0, 2.0, (1, 1, HOURS)), np.array([[0.3]])
    efficiency = rng.uniform(0.8, 1.0, (1, HOURS))
    capacity, volume, saving = np.full((1, HOURS), 3.0), np.array([20.0]), np.array([2.0])
    x, s, _ = project(y, r, efficiency, capacity, volume, saving, np.zeros((1, 1)))
    assert (efficiency @ x[0, 0])[0] + s[0, 0] == pytest.approx(20.0, abs=1e-6)
    distance = np.sum((x - y) ** 2) + np.sum((s - r) ** 2)
    for _ in range(200):  # no random feasible point is closer
        other = np.clip(x[0, 0] + rng.normal(0, 0.3, HOURS), 0, 3)
        rest = 20.0 - efficiency[0] @ other
        if 0 <= rest <= 2.0:
            assert np.sum((other - y[0, 0]) ** 2) + (rest - r[0, 0]) ** 2 >= distance - 1e-9


def test_tiny_tasks_do_not_slow_down_the_rest() -> None:
    """A closed school leaves a task of a few liters with a huge curvature. It once stopped the solver early."""
    tiny = make_task("B", 12, 1, 0.002, moving_cost=50.0)
    problem = make_problem(tasks=[make_task("A", 6, 3, 6.0), make_task("B", 6, 2, 8.0), tiny])
    result = solve(problem, [selfish(problem), central(problem)], current_plan(problem))
    assert result.iterations < 2_000
    assert deviation_bound(problem, selfish(problem), result.plan(0)).max() < 0.001


def test_solver_reports_missing_convergence() -> None:
    problem = make_problem()
    with pytest.raises(SolverError, match="did not converge"):
        solve(problem, [central(problem)], current_plan(problem), max_iterations=1)


def test_coalition_leaves_outsiders_alone() -> None:
    problem = make_problem()
    start = solve(problem, [selfish(problem)], current_plan(problem)).plan(0)
    plan = solve(problem, [coalition(problem, [0], operator=True)], start).plan(0)
    np.testing.assert_array_equal(plan.x[1], start.x[1])
    assert not np.array_equal(plan.x[0], start.x[0])


def test_limit_that_cannot_be_kept_still_gives_a_plan() -> None:
    problem = make_problem(peak_limit=2.0)
    plan = solve(problem, [central(problem)], current_plan(problem)).plan(0)
    assert_feasible(problem, plan)
    assert evaluate(problem, plan).district_load.max() > 2.0


def test_conflicting_goals_are_traded_off_and_not_ignored() -> None:
    """Saving water hurts comfort. A higher value of water has to buy more savings and more discomfort."""
    problem = make_problem()
    start = current_plan(problem)
    results = [
        evaluate(p, solve(p, [central(p)], start).plan(0))
        for p in (problem.with_conservation_value(v) for v in (0.0, 4.0, 12.0))
    ]
    water = [r.loads.sum() for r in results]
    comfort = [r.comfort.sum() for r in results]
    assert water[0] > water[1] > water[2]
    assert comfort[0] < comfort[1] < comfort[2]


def test_district_without_flexibility_keeps_its_load() -> None:
    problem = make_problem(tasks=[], max_indoor_saving_share=0.0)
    plan = solve(problem, [selfish(problem), central(problem)], current_plan(problem)).plan(1)
    np.testing.assert_allclose(evaluate(problem, plan).loads, problem.fixed)


def test_current_plan_has_no_disruption_cost() -> None:
    problem = make_problem()
    cost = evaluate(problem, current_plan(problem))
    assert cost.disruption.sum() == pytest.approx(0.0)
    assert cost.comfort.sum() == pytest.approx(0.0)
    assert cost.conservation_credit == pytest.approx(0.0)


@pytest.mark.parametrize(
    "change",
    [
        {"players": ()},
        {"peak_limit": 0.0},
        {"fixed": np.zeros((3, HOURS))},
        {"tasks": (make_task("C", 1, 1, 1.0),)},
    ],
)
def test_malformed_problems_are_rejected(change: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        replace(make_problem(), **change)


# ----- scenarios ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def model(service) -> DistrictModel:
    return service.district


def test_heat_raises_cooling_use(model: DistrictModel) -> None:
    normal, hot = model.simulate(), model.simulate(Scenario(temperature_offset_c=6))
    assert hot.zones["MAL-CP"]["cooling"].sum() > normal.zones["MAL-CP"]["cooling"].sum()
    assert hot.district_load.sum() > normal.district_load.sum()


def test_occupancy_and_visitors_raise_use_in_the_right_places(model: DistrictModel) -> None:
    normal = model.simulate().building_loads.sum()
    empty = model.simulate(Scenario(occupancy_pct=50)).building_loads.sum()
    event = model.simulate(Scenario(visitors=2_000, event_building="MAL-01")).building_loads.sum()
    assert (empty.drop("LND-01") < normal.drop("LND-01")).all()
    assert event["MAL-01"] > normal["MAL-01"]
    assert event["HTL-01"] == pytest.approx(normal["HTL-01"])


def test_irrigation_inputs_change_time_and_amount(model: DistrictModel) -> None:
    normal = model.simulate().zones["IRR-Z1"]["irrigation"].to_numpy()
    shifted = model.simulate(Scenario(irrigation_shift_h=3)).zones["IRR-Z1"]["irrigation"].to_numpy()
    half = model.simulate(Scenario(irrigation_amount_pct=50)).zones["IRR-Z1"]["irrigation"].to_numpy()
    np.testing.assert_allclose(shifted, np.roll(normal, 3))
    np.testing.assert_allclose(half, 0.5 * normal)


def test_leak_adds_constant_flow(model: DistrictModel) -> None:
    normal, leaking = model.simulate(), model.simulate(Scenario(leak_zone="HTL-GR", leak_lph=500))
    np.testing.assert_allclose(leaking.district_load - normal.district_load, 0.5)


@pytest.mark.parametrize(
    "inputs",
    [
        {"temperature_offset_c": 40},
        {"occupancy_pct": -1},
        {"peak_limit_m3h": 0},
        {"conservation_target_pct": float("nan")},
        {"leak_zone": "NOWHERE", "leak_lph": 10},
        {"leak_lph": 10},
        {"event_building": "RES-01"},
        {"water_price": -2},
    ],
)
def test_invalid_scenarios_are_rejected(inputs: dict[str, object]) -> None:
    with pytest.raises(ScenarioError):
        Scenario(**inputs)


def test_problem_contains_the_whole_district_load(model: DistrictModel) -> None:
    """Splitting the load into fixed and flexible parts must not lose or invent water."""
    day = model.simulate()
    problem = build_problem(day)
    load = problem.loads(problem.current_schedule, np.zeros(len(problem.players))).sum(axis=0)
    np.testing.assert_allclose(load, day.district_load, atol=1e-6)


def test_one_building_district_works(model: DistrictModel) -> None:
    problem = build_problem(model.simulate(), buildings=["SCH-01"])
    assert problem.players == ("SCH-01",)
    plan = solve(problem, [central(problem)], current_plan(problem)).plan(0)
    assert_feasible(problem, plan)


def test_unknown_or_empty_selection_is_rejected(model: DistrictModel) -> None:
    day = model.simulate()
    with pytest.raises(ScenarioError, match="Unknown"):
        build_problem(day, buildings=["XXX"])
    with pytest.raises(ScenarioError):
        build_problem(day, buildings=[])


def test_cleaning_stays_within_the_allowed_hours(model: DistrictModel) -> None:
    problem = build_problem(model.simulate())
    plan = solve(problem, [central(problem)], current_plan(problem)).plan(0)
    for k, task in enumerate(problem.tasks):
        if task.kind == "cleaning":
            allowed = set(CLEANING_FLEXIBILITY[task.task_id.split(":")[1]].allowed_hours)
            allowed |= set(np.flatnonzero(task.current))
            assert set(np.flatnonzero(plan.x[k] > 1e-6)) <= allowed


# ----- plant water need --------------------------------------------------------------------------------------


def test_radiation_matches_the_published_example() -> None:
    """FAO-56, example 8: 3 September at 20 degrees south gives 32.2 MJ per m2 and day."""
    assert extraterrestrial_radiation(246, latitude=-20.0) == pytest.approx(32.2, abs=0.05)


def test_plants_need_more_water_in_summer(clean_frames) -> None:
    temperature = clean_frames["MTR-IRR-Z1"]["temperature_c"]
    april, july = hargreaves_et0(temperature.loc["2026-04"]).mean(), hargreaves_et0(temperature.loc["2026-07"]).mean()
    assert 3.0 < april < july < 12.0


def test_night_irrigation_loses_less_water() -> None:
    efficiency = irrigation_efficiency()
    assert efficiency[2] > efficiency[13]
    assert ((efficiency > 0) & (efficiency < 1)).all()


def test_plant_need_without_data_is_unknown(clean_frames) -> None:
    assert np.isnan(turf_need_mm(clean_frames["MTR-IRR-Z1"]["temperature_c"].iloc[:3], 0.9))
