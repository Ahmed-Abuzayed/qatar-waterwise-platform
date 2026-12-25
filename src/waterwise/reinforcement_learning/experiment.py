"""Train the agent and compare all policies on the same unseen episodes."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .environment import (
    AMOUNTS,
    COMPONENTS,
    MOISTURE_LABELS,
    N_STATES,
    SCHEDULES,
    STATE_SHAPE,
    SUSPICION_LABELS,
    WEATHER_LABELS,
    DayTables,
    DistrictEnvironment,
    EnvironmentConfig,
    Randomness,
    draw_randomness,
    split_action,
)
from .policies import (
    COORDINATED_RULES,
    FIXED,
    GREEDY,
    PLANNER,
    POLICY_LABELS,
    Q_LEARNING,
    RULES,
    Policy,
    TrainingConfig,
    coordinated_rules,
    fixed_schedule,
    greedy_water,
    plan_with_model,
    rule_based,
    table_policy,
    train_q_learning,
)


@dataclass
class ExperimentResult:
    """Scores of all policies plus everything needed to explain the learned one."""

    #: One row per policy: average reward per day, confidence interval, components and physical results.
    scores: pd.DataFrame
    curve: pd.DataFrame
    #: Learned action of every state.
    actions: np.ndarray
    settings: dict[str, object]

    def save(self, folder: Path) -> None:
        """Write the result as CSV and JSON files."""
        folder.mkdir(parents=True, exist_ok=True)
        self.scores.to_csv(folder / "rl_scores.csv", index=False)
        self.curve.to_csv(folder / "rl_learning_curve.csv", index=False)
        (folder / "rl_policy.json").write_text(
            json.dumps({"actions": self.actions.tolist(), "settings": self.settings}, indent=1) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, folder: Path) -> ExperimentResult:
        """Read a saved result."""
        policy = json.loads((folder / "rl_policy.json").read_text(encoding="utf-8"))
        return cls(
            scores=pd.read_csv(folder / "rl_scores.csv"),
            curve=pd.read_csv(folder / "rl_learning_curve.csv"),
            actions=np.array(policy["actions"], dtype=int),
            settings=policy["settings"],
        )


@dataclass(frozen=True)
class EpisodeTotals:
    """Daily averages per episode for one policy."""

    reward: np.ndarray
    components: np.ndarray
    water: np.ndarray
    peak: np.ndarray
    dry_days: np.ndarray
    leak_days: np.ndarray
    inspections: np.ndarray
    #: Share of the days in each state.
    state_share: np.ndarray


def run_policy(tables: DayTables, environment: EnvironmentConfig, policy: Policy, random: Randomness) -> EpisodeTotals:
    """Simulate a policy on given random inputs."""
    env = DistrictEnvironment(tables, environment)
    state = env.reset(random)
    n, days = len(state), environment.days
    reward, water, peak = np.zeros(n), np.zeros(n), np.zeros(n)
    dry, leaking, visits = np.zeros(n), np.zeros(n), np.zeros(n)
    components = np.zeros((n, len(COMPONENTS)))
    visited = np.zeros(N_STATES)
    for day in range(days):
        visited += np.bincount(state, minlength=N_STATES)
        action = policy(state, day)
        leaking += env.leak > 0
        visits += split_action(action)[2]
        result = env.step(action)
        reward += result.reward
        components += result.components
        water += result.water_m3
        peak = np.maximum(peak, result.peak_m3h)
        dry += env.moisture < environment.stress_threshold * environment.soil_capacity_mm
        state = result.state
    share = visited / visited.sum()
    return EpisodeTotals(reward / days, components / days, water / days, peak, dry, leaking, visits, share)


def _interval(values: np.ndarray, seed: int = 0, draws: int = 2_000) -> tuple[float, float]:
    """95% bootstrap interval of the mean."""
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def run_experiment(
    tables: DayTables,
    environment: EnvironmentConfig | None = None,
    training: TrainingConfig | None = None,
    *,
    episodes: int = 400,
    seed: int = 2_024,
    repeats: int = 1,
) -> ExperimentResult:
    """Train on simulated days, then test every policy on the same unseen episodes.

    Args:
        tables: Daily effects from the district model.
        environment: Assumptions of the simulation.
        training: Settings of the agent.
        episodes: Number of test episodes.
        seed: Seed of the test episodes. It differs from all training seeds.
        repeats: Number of independent training runs. The first one is reported, the others show how much the
            result depends on chance.
    """
    environment, training = environment or EnvironmentConfig(), training or TrainingConfig()
    runs = [
        train_q_learning(tables, environment, replace(training, seed=training.seed + 10 * i))
        for i in range(max(repeats, 1))
    ]
    learned = runs[0]
    planned = plan_with_model(tables, environment)
    policies: dict[str, Policy] = {
        FIXED: fixed_schedule,
        RULES: rule_based,
        COORDINATED_RULES: coordinated_rules,
        GREEDY: greedy_water,
        PLANNER: table_policy(planned),
        Q_LEARNING: table_policy(learned.actions),
    }
    random = draw_randomness(environment, tables, episodes, np.random.default_rng(seed))
    totals = {name: run_policy(tables, environment, policy, random) for name, policy in policies.items()}
    repeated = [float(run_policy(tables, environment, table_policy(run.actions), random).reward.mean()) for run in runs]
    reference = totals[FIXED]
    rows = []
    for name, t in totals.items():
        low, high = _interval(t.reward)
        gain_low, gain_high = _interval(t.reward - reference.reward)
        rows.append(
            {
                "policy": name,
                "label": POLICY_LABELS[name],
                "reward_qar_per_day": float(t.reward.mean()),
                "reward_low": low,
                "reward_high": high,
                "gain_vs_fixed": float((t.reward - reference.reward).mean()),
                "gain_low": gain_low,
                "gain_high": gain_high,
                **{c: float(t.components[:, i].mean()) for i, c in enumerate(COMPONENTS)},
                "water_m3_per_day": float(t.water.mean()),
                "peak_m3h": float(t.peak.mean()),
                "dry_days_per_episode": float(t.dry_days.mean()),
                "leak_days_per_episode": float(t.leak_days.mean()),
                "inspections_per_episode": float(t.inspections.mean()),
            }
        )
    return ExperimentResult(
        scores=pd.DataFrame(rows),
        curve=pd.DataFrame({"simulated_days": learned.curve_days, "reward_qar_per_day": learned.curve_reward}),
        actions=learned.actions,
        settings={
            "environment": asdict(environment),
            "training": asdict(training),
            "test_episodes": episodes,
            "test_seed": seed,
            "reward_of_each_training_run": repeated,
            "states": N_STATES,
            "states_visited": int((learned.visits.sum(axis=1) > 0).sum()),
            "state_share_of_agent": [round(float(x), 6) for x in totals[Q_LEARNING].state_share],
        },
    )


def policy_table(actions: np.ndarray) -> pd.DataFrame:
    """What the learned policy does in every state, in words."""
    moisture, weather, suspicion, event = np.unravel_index(np.arange(N_STATES), STATE_SHAPE)
    schedule, amount, inspect = split_action(np.asarray(actions))
    return pd.DataFrame(
        {
            "soil": np.array(MOISTURE_LABELS)[moisture],
            "weather": np.array(WEATHER_LABELS)[weather],
            "leak_suspicion": np.array(SUSPICION_LABELS)[suspicion],
            "demand": np.where(event == 1, "event", "normal"),
            "irrigation_pct": 100.0 * np.array(AMOUNTS)[amount],
            "schedule": np.array(SCHEDULES)[schedule],
            "inspect": inspect.astype(bool),
        }
    )
