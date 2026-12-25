"""Textbook games with known solutions, then the properties of the district game."""

from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import make_problem, make_task
from waterwise.game_theory import CENTRALIZED, COOPERATIVE, CURRENT, INCENTIVE, INDEPENDENT, REGIMES
from waterwise.game_theory.analysis import _percent
from waterwise.game_theory.cooperative import (
    CooperativeGame,
    build_game,
    core_check,
    gini,
    jain_index,
    nash_bargaining,
    proportional_split,
    shapley_value,
)
from waterwise.game_theory.regimes import compare_regimes
from waterwise.game_theory.regret import RegretTable
from waterwise.optimization.scenario import Scenario

# ----- textbook examples -------------------------------------------------------------------------------------


def glove_game() -> CooperativeGame:
    """Two players own a left glove, one owns a right glove. Only a pair is worth something."""

    def value(group: frozenset[str]) -> float:
        return float(min(len(group & {"L1", "L2"}), len(group & {"R"})))

    return CooperativeGame.from_function(("L1", "L2", "R"), value)


def test_shapley_value_of_the_glove_game() -> None:
    np.testing.assert_allclose(shapley_value(glove_game()), [1 / 6, 1 / 6, 4 / 6])


def test_shapley_value_of_the_airport_game() -> None:
    """Runway costs 1, 2 and 3 for three planes: each length is shared by the planes that need it."""
    need = {"small": 1.0, "medium": 2.0, "large": 3.0}
    game = CooperativeGame.from_function(tuple(need), lambda group: -max((need[p] for p in group), default=0.0))
    np.testing.assert_allclose(shapley_value(game), [-1 / 3, -1 / 3 - 1 / 2, -1 / 3 - 1 / 2 - 1])


def test_shapley_axioms_on_random_games() -> None:
    rng = np.random.default_rng(5)
    values = rng.random((2, 16))
    values[:, 0] = 0.0
    first, second = (CooperativeGame(tuple("ABCD"), tuple("ABCD"), v) for v in values)
    both = CooperativeGame(tuple("ABCD"), tuple("ABCD"), values.sum(axis=0))
    assert shapley_value(first).sum() == pytest.approx(first.total), "Efficiency"
    np.testing.assert_allclose(shapley_value(first) + shapley_value(second), shapley_value(both))  # additivity


def test_player_without_contribution_gets_nothing() -> None:
    game = CooperativeGame.from_function(("A", "B", "Null"), lambda group: 10.0 if {"A", "B"} <= group else 0.0)
    np.testing.assert_allclose(shapley_value(game), [5.0, 5.0, 0.0])


def test_nash_bargaining_splits_the_surplus_equally() -> None:
    worth = {frozenset(): 0.0, frozenset("A"): 4.0, frozenset("B"): 0.0, frozenset("AB"): 10.0}
    game = CooperativeGame.from_function(("A", "B"), worth.__getitem__)
    np.testing.assert_allclose(nash_bargaining(game), [7.0, 3.0])
    np.testing.assert_allclose(nash_bargaining(game, np.array([2.0, 1.0])), [8.0, 2.0])


def test_core_check_finds_the_unhappy_group() -> None:
    game = glove_game()
    assert core_check(game, np.array([0.0, 0.0, 1.0])).stable
    check = core_check(game, np.array([1 / 3, 1 / 3, 1 / 3]))
    assert not check.stable
    assert check.excess == pytest.approx(1 / 3)
    assert "R" in check.group and len(check.group) == 2


def test_fairness_indices() -> None:
    assert jain_index(np.ones(5)) == pytest.approx(1.0)
    assert jain_index(np.array([1.0, 0, 0, 0])) == pytest.approx(0.25)
    assert gini(np.ones(5)) == pytest.approx(0.0)
    assert gini(np.array([0.0, 0, 0, 1])) == pytest.approx(0.75)


def test_minimax_regret_choice() -> None:
    costs = np.array([[10.0, 50.0], [20.0, 30.0], [40.0, 20.0]])
    table = RegretTable(("bold", "middle", "careful"), ("calm", "storm"), costs)
    np.testing.assert_allclose(table.regrets, [[0, 30], [10, 10], [30, 0]])
    assert table.plans[table.choice] == "middle"


def test_malformed_inputs_are_rejected() -> None:
    with pytest.raises(ValueError):
        CooperativeGame(("A", "B"), ("A", "B"), np.zeros(3))
    with pytest.raises(ValueError):
        CooperativeGame(("A",), ("A",), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        RegretTable(("p",), ("s",), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        nash_bargaining(glove_game(), np.array([-1.0, 1.0, 1.0]))
    with pytest.raises(ValueError):
        proportional_split(glove_game(), np.zeros(3))


# ----- the district game -------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def analysis(service):
    return service.analyze()


def test_central_plan_is_the_cheapest(analysis) -> None:
    result = analysis.result
    best = result[CENTRALIZED].social_cost
    for key in REGIMES:
        assert result[key].social_cost >= best - 0.05, key
    assert result.price_of_anarchy >= 1.0 - 1e-6


def test_equilibrium_is_certified(analysis) -> None:
    assert analysis.result.equilibrium_bound < 0.001
    assert analysis.result.optimality_bound < 0.01


def test_coordination_lowers_the_peak(analysis) -> None:
    result = analysis.result
    assert result[CENTRALIZED].peak < result[CURRENT].peak
    assert result[CENTRALIZED].water <= result[CURRENT].water


def test_allocations_share_exactly_the_cooperative_gain(analysis) -> None:
    for allocation in analysis.allocations.values():
        assert allocation.gains.sum() == pytest.approx(analysis.result.cooperative_gain, abs=1e-6)
        assert allocation.transfers.sum() == pytest.approx(0.0, abs=1e-6), "Payments only move money."


def test_nobody_loses_against_independent_decisions(analysis) -> None:
    assert (analysis.allocations[analysis.chosen].gains >= -0.05).all()


def test_larger_groups_never_do_worse(analysis) -> None:
    assert analysis.game.superadditivity_gap() < 0.05


def test_payments_do_not_change_the_total_cost(analysis) -> None:
    result = analysis.result
    for key in (COOPERATIVE, INCENTIVE):
        outcome = result[key]
        paid = outcome.building_costs.sum() + outcome.operator_cost
        assert paid == pytest.approx(outcome.social_cost, abs=1e-6)
    assert result[COOPERATIVE].social_cost == pytest.approx(result[CENTRALIZED].social_cost)


def test_optimized_plan_has_less_regret_than_doing_nothing(analysis) -> None:
    regret = analysis.regret
    assert regret.plans[0] == "Keep the current schedule"
    assert regret.worst_regret[regret.choice] < regret.worst_regret[0]


def test_findings_are_written_in_words(analysis) -> None:
    assert len(analysis.findings) >= 3
    assert all(line.endswith(".") for line in analysis.findings)


def test_almost_everything_is_not_written_as_everything() -> None:
    assert [_percent(x) for x in (0.834, 0.9949, 0.9996, 0.99994, 1.0)] == ["83%", "99%", "99.96%", "99.99%", "100%"]


def test_unreachable_target_is_reported(service) -> None:
    analysis = service.analyze(Scenario(conservation_target_pct=30))
    assert not analysis.result.target.feasible
    assert any("out of reach" in line for line in analysis.findings)


def test_overloaded_district_is_reported(service) -> None:
    analysis = service.analyze(Scenario(peak_limit_m3h=8))
    assert analysis.result[CENTRALIZED].overload_hours > 0
    assert any("stays above the limit" in line for line in analysis.findings)


def test_single_building_still_gets_an_analysis(service) -> None:
    analysis = service.analyze(buildings=["RES-01"])
    assert analysis.game.size == 2, "One building and the operator."
    assert set(analysis.regime_table()["regime"]) == set(REGIMES)


def test_identical_buildings_are_treated_alike() -> None:
    base = np.linspace(2, 3, 24)
    problem = make_problem(
        tasks=[make_task("A", 6, 3, 6.0), make_task("B", 6, 3, 6.0)],
        fixed=np.vstack([base, base]),
        indoor=np.vstack([0.5 * base, 0.5 * base]),
    )
    result = compare_regimes(problem, 0.0)
    split = shapley_value(build_game(result.problem, result[INDEPENDENT].plan))
    assert split[0] == pytest.approx(split[1], abs=0.05)
