"""Policies for the simulated district: the references and the learned one."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .environment import (
    N_ACTIONS,
    N_STATES,
    SCHEDULE_COORDINATED,
    SCHEDULE_NIGHT,
    SCHEDULE_TODAY,
    STATE_SHAPE,
    DayTables,
    DistrictEnvironment,
    EnvironmentConfig,
    draw_randomness,
    make_action,
)

#: A policy maps (states, day number) to actions.
Policy = Callable[[np.ndarray, int], np.ndarray]

FIXED = "fixed_schedule"
RULES = "rule_based"
COORDINATED_RULES = "coordinated_rules"
GREEDY = "greedy_water"
PLANNER = "centralized_planner"
Q_LEARNING = "q_learning"

POLICY_LABELS: dict[str, str] = {
    FIXED: "Fixed schedule",
    RULES: "Rule-based conservation",
    COORDINATED_RULES: "Rules with the coordinated plan",
    GREEDY: "Greedy water reduction",
    PLANNER: "Centralized optimization",
    Q_LEARNING: "Q-learning",
}


#: Irrigation amount of the rules for each soil level: 100% of the program up to 57.5% soil moisture, 80% up to 75%,
#: 60% up to 90%, then nothing.
RULE_AMOUNTS = np.array([3] * 7 + [2] * 4 + [1] * 2 + [0])


def fixed_schedule(state: np.ndarray, day: int) -> np.ndarray:
    """Today's program every day, with a routine inspection every 30 days."""
    return np.broadcast_to(make_action(SCHEDULE_TODAY, 3, int(day % 30 == 29)), state.shape)


def rule_based(state: np.ndarray, day: int) -> np.ndarray:
    """Common-sense rules: irrigate at night, less when the soil is moist, inspect when a leak is very likely."""
    moisture, _, suspicion, _ = np.unravel_index(state, STATE_SHAPE)
    return make_action(np.full_like(state, SCHEDULE_NIGHT), RULE_AMOUNTS[moisture], (suspicion == 3).astype(int))


def coordinated_rules(state: np.ndarray, day: int) -> np.ndarray:
    """The same amounts with the coordinated schedule, and an inspection as soon as a leak is more likely than not.

    This is the strongest reference. It shows how much of the reward comes from the coordinated schedule alone.
    """
    moisture, _, suspicion, _ = np.unravel_index(state, STATE_SHAPE)
    return make_action(np.full_like(state, SCHEDULE_COORDINATED), RULE_AMOUNTS[moisture], (suspicion >= 2).astype(int))


def greedy_water(state: np.ndarray, day: int) -> np.ndarray:
    """Always choose what saves the most water today: no irrigation, and inspect when a leak is likely."""
    _, _, suspicion, _ = np.unravel_index(state, STATE_SHAPE)
    return make_action(np.full_like(state, SCHEDULE_TODAY), 0, (suspicion >= 2).astype(int))


def table_policy(actions: np.ndarray) -> Policy:
    """Policy that looks up the action of each state in a table."""

    def act(state: np.ndarray, day: int) -> np.ndarray:
        return actions[state]

    return act


@dataclass(frozen=True)
class TrainingConfig:
    """Settings of the Q-learning agent."""

    steps: int = 24_000
    parallel: int = 256
    discount: float = 0.97
    #: Learning rate of the first updates and how fast it falls with the number of visits. Both were chosen on
    #: validation episodes, not on the test episodes.
    first_rate: float = 0.3
    rate_power: float = 0.9
    last_epsilon: float = 0.05
    #: Share of the training during which exploration falls from 1 to its last value.
    exploration_share: float = 0.6
    checks: int = 24
    seed: int = 7


@dataclass(frozen=True)
class TrainingResult:
    """Learned action values and the learning curve."""

    q: np.ndarray
    visits: np.ndarray
    #: Simulated days of experience at each check.
    curve_days: np.ndarray
    #: Average reward per day of the greedy policy on validation episodes.
    curve_reward: np.ndarray

    @property
    def actions(self) -> np.ndarray:
        """Best action of each state."""
        return self.q.argmax(axis=1)


def train_q_learning(
    tables: DayTables,
    environment: EnvironmentConfig | None = None,
    config: TrainingConfig | None = None,
) -> TrainingResult:
    """Tabular Q-learning with many parallel simulated districts.

    The agent only sees states and rewards. It has no access to the equations of the simulator.
    """
    environment, config = environment or EnvironmentConfig(), config or TrainingConfig()
    rng = np.random.default_rng(config.seed)
    env = DistrictEnvironment(tables, environment)
    q = np.zeros((N_STATES, N_ACTIONS))
    visits = np.zeros((N_STATES, N_ACTIONS))
    validation = draw_randomness(environment, tables, 128, np.random.default_rng(config.seed + 1))
    check_every = max(config.steps // config.checks, 1)
    days, rewards = [0], [average_reward(tables, environment, table_policy(q.argmax(axis=1)), validation)]
    state = env.reset(draw_randomness(environment, tables, config.parallel, rng))
    for step in range(1, config.steps + 1):
        progress = min(step / (config.exploration_share * config.steps), 1.0)
        epsilon = 1.0 + progress * (config.last_epsilon - 1.0)
        explore = rng.random(config.parallel) < epsilon
        action = np.where(explore, rng.integers(0, N_ACTIONS, config.parallel), q[state].argmax(axis=1))
        result = env.step(action)
        target = result.reward + config.discount * q[result.state].max(axis=1)
        cells = state * N_ACTIONS + action
        # Several districts can be in the same state, so average their updates.
        count = np.bincount(cells, minlength=q.size).reshape(q.shape)
        total = np.bincount(cells, weights=target - q[state, action], minlength=q.size).reshape(q.shape)
        visits += count
        rate = config.first_rate / np.maximum(visits / config.parallel, 1.0) ** config.rate_power
        q += rate * np.divide(total, count, out=np.zeros_like(q), where=count > 0)
        state = result.state
        if env.day >= environment.days:
            state = env.reset(draw_randomness(environment, tables, config.parallel, rng))
        if step % check_every == 0:
            days.append(step * config.parallel)
            rewards.append(average_reward(tables, environment, table_policy(q.argmax(axis=1)), validation))
    return TrainingResult(q, visits, np.array(days), np.array(rewards))


def average_reward(tables: DayTables, environment: EnvironmentConfig, policy: Policy, random) -> float:
    """Average reward per day of a policy on given random inputs."""
    env = DistrictEnvironment(tables, environment)
    state = env.reset(random)
    total = 0.0
    for day in range(environment.days):
        result = env.step(policy(state, day))
        total += float(result.reward.mean())
        state = result.state
    return total / environment.days


def plan_with_model(
    tables: DayTables,
    environment: EnvironmentConfig | None = None,
    *,
    discount: float = 0.95,
    episodes: int = 6_000,
    seed: int = 99,
) -> np.ndarray:
    """Best action per state for a planner that may use the simulator itself.

    The transition probabilities and average rewards of the rough states are estimated from a large number of
    simulated days with random actions. Value iteration then solves the resulting decision problem. This is
    the reference for what a central planner with perfect knowledge of the model can reach.
    """
    environment = environment or EnvironmentConfig()
    rng = np.random.default_rng(seed)
    env = DistrictEnvironment(tables, environment)
    counts = np.zeros((N_STATES * N_ACTIONS, N_STATES))
    rewards = np.zeros(N_STATES * N_ACTIONS)
    state = env.reset(draw_randomness(environment, tables, episodes, rng))
    # Keep each random action for a few days, so that dry and wet soils are both visited.
    habit = rng.integers(0, 4, episodes)
    for _ in range(environment.days):
        amount = np.where(rng.random(episodes) < 0.5, habit, rng.integers(0, 4, episodes))
        action = make_action(rng.integers(0, 3, episodes), amount, (rng.random(episodes) < 0.3).astype(int))
        result = env.step(action)
        cells = state * N_ACTIONS + action
        np.add.at(counts, (cells, result.state), 1.0)
        np.add.at(rewards, cells, result.reward)
        state = result.state
    total = counts.sum(axis=1)
    known = total > 0
    transition = np.divide(counts, total[:, None], out=np.zeros_like(counts), where=known[:, None])
    reward = np.where(known, rewards / np.maximum(total, 1.0), -1e6)
    value = np.zeros(N_STATES)
    for _ in range(1_000):
        q = (reward + discount * transition @ value).reshape(N_STATES, N_ACTIONS)
        updated = q.max(axis=1)
        if np.abs(updated - value).max() < 1e-3:
            value = updated
            break
        value = updated
    q = (reward + discount * transition @ value).reshape(N_STATES, N_ACTIONS)
    return q.argmax(axis=1)


__all__ = [
    "POLICY_LABELS",
    "SCHEDULE_COORDINATED",
    "Policy",
    "TrainingConfig",
    "TrainingResult",
    "average_reward",
    "fixed_schedule",
    "greedy_water",
    "plan_with_model",
    "rule_based",
    "table_policy",
    "train_q_learning",
]
