"""The learning environment has to follow its own rules, and learning has to help."""

from __future__ import annotations

import numpy as np
import pytest

from waterwise.reinforcement_learning.environment import (
    AMOUNTS,
    COMPONENTS,
    N_ACTIONS,
    N_STATES,
    SCHEDULES,
    DayTables,
    DistrictEnvironment,
    EnvironmentConfig,
    build_tables,
    draw_randomness,
    level_table,
    make_action,
    split_action,
)
from waterwise.reinforcement_learning.experiment import ExperimentResult, policy_table, run_experiment, run_policy
from waterwise.reinforcement_learning.policies import (
    FIXED,
    GREEDY,
    Q_LEARNING,
    TrainingConfig,
    fixed_schedule,
    greedy_water,
    rule_based,
)

CONFIG = EnvironmentConfig(days=30)


@pytest.fixture(scope="module")
def tables(service) -> DayTables:
    return build_tables(service.district)


@pytest.fixture(scope="module")
def experiment(tables: DayTables) -> ExperimentResult:
    return run_experiment(tables, CONFIG, TrainingConfig(steps=3_000, parallel=128, checks=5), episodes=100)


def draws(tables: DayTables, seed: int = 0, episodes: int = 50):
    return draw_randomness(CONFIG, tables, episodes, np.random.default_rng(seed))


def test_actions_can_be_split_and_combined() -> None:
    numbers = np.arange(N_ACTIONS)
    schedule, amount, inspect = split_action(numbers)
    np.testing.assert_array_equal(make_action(schedule, amount, inspect), numbers)
    assert schedule.max() == len(SCHEDULES) - 1
    assert amount.max() == len(AMOUNTS) - 1


def test_states_have_readable_names() -> None:
    assert len(level_table()) == N_STATES


def test_reward_is_the_sum_of_its_parts(tables: DayTables) -> None:
    env = DistrictEnvironment(tables, CONFIG)
    state = env.reset(draws(tables))
    result = env.step(rule_based(state, 0))
    assert result.components.shape == (50, len(COMPONENTS))
    np.testing.assert_allclose(result.reward, result.components.sum(axis=1))
    assert ((result.state >= 0) & (result.state < N_STATES)).all()


def test_same_random_inputs_give_the_same_result(tables: DayTables) -> None:
    first = run_policy(tables, CONFIG, rule_based, draws(tables))
    second = run_policy(tables, CONFIG, rule_based, draws(tables))
    np.testing.assert_array_equal(first.reward, second.reward)


def test_todays_schedule_without_leak_is_the_zero_point(tables: DayTables) -> None:
    """All effects are measured against the current schedule."""
    env = DistrictEnvironment(tables, CONFIG)
    state = env.reset(draws(tables))
    result = env.step(np.broadcast_to(make_action(0, 3, 0), state.shape))
    parts = dict(zip(COMPONENTS, result.components.T, strict=True))
    for name in ("water_saved", "peak_demand_penalty", "energy_cost", "operational_disruption"):
        np.testing.assert_allclose(parts[name], 0.0, atol=1e-9)


def test_without_irrigation_the_lawn_dries_out(tables: DayTables) -> None:
    dry = run_policy(tables, CONFIG, greedy_water, draws(tables))
    usual = run_policy(tables, CONFIG, fixed_schedule, draws(tables))
    assert dry.dry_days.mean() > 10
    assert usual.dry_days.mean() < dry.dry_days.mean()
    assert dry.water.mean() < usual.water.mean()


def test_inspections_shorten_leaks(tables: DayTables) -> None:
    def never(state: np.ndarray, day: int) -> np.ndarray:
        return np.broadcast_to(make_action(0, 3, 0), state.shape)

    def daily(state: np.ndarray, day: int) -> np.ndarray:
        return np.broadcast_to(make_action(0, 3, 1), state.shape)

    random = draws(tables)
    assert (
        run_policy(tables, CONFIG, daily, random).leak_days.mean()
        < run_policy(tables, CONFIG, never, random).leak_days.mean()
    )


def test_agent_learns_something_useful(experiment: ExperimentResult) -> None:
    reward = experiment.scores.set_index("policy")["reward_qar_per_day"]
    assert reward[Q_LEARNING] > reward[FIXED]
    assert reward[Q_LEARNING] > reward[GREEDY]
    curve = experiment.curve["reward_qar_per_day"]
    assert curve.iloc[-1] > curve.iloc[0]


def test_training_is_reproducible(tables: DayTables) -> None:
    training = TrainingConfig(steps=300, parallel=32, checks=2)
    first, second = (run_experiment(tables, CONFIG, training, episodes=20).actions for _ in range(2))
    np.testing.assert_array_equal(first, second)


def test_result_survives_saving(experiment: ExperimentResult, tmp_path) -> None:
    experiment.save(tmp_path)
    loaded = ExperimentResult.load(tmp_path)
    np.testing.assert_array_equal(loaded.actions, experiment.actions)
    assert loaded.scores["policy"].tolist() == experiment.scores["policy"].tolist()
    assert len(policy_table(loaded.actions)) == N_STATES
