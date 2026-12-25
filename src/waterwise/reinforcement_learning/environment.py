"""A simulated district for reinforcement learning. Nothing here can control real equipment.

One step is one day and one episode is 60 days. Every morning an agent sees four rough facts and chooses three
things for the day.

What the agent sees:

* soil moisture of the lawns (14 levels, finer around the point where lawns start to suffer)
* expected plant water use today (3 levels)
* leak suspicion from the night flow (4 levels, from the same Bayesian filter that the detector uses)
* expected demand: normal day or event day

What it decides:

* irrigation amount: 0, 60, 80 or 100% of the current program
* schedule: as today, all irrigation at 01:00, or the coordinated plan for irrigation, cleaning and tank refills
* whether to recommend an inspection

The reward is the value of saved water minus costs, all in QAR per day and relative to the current schedule:

    reward = water_saved - peak_demand_penalty - energy_cost - operational_disruption
             - comfort_penalty - missed_anomaly_penalty
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np
import pandas as pd

from ..anomaly_detection.probability import LeakFilterConfig, log_bayes_factor
from ..data.district import ZONE_BY_ID
from ..optimization.irrigation_need import TURF_COEFFICIENT, UNIFORMITY_ALLOWANCE, hargreaves_et0
from ..optimization.problem import HOURS, DistrictProblem, current_plan
from ..optimization.scenario import DistrictModel, Scenario, build_problem, irrigation_efficiency
from ..optimization.solver import central, solve

AMOUNTS: tuple[float, ...] = (0.0, 0.6, 0.8, 1.0)
SCHEDULE_TODAY, SCHEDULE_NIGHT, SCHEDULE_COORDINATED = 0, 1, 2
SCHEDULES: tuple[str, ...] = ("As today", "Irrigation at 01:00", "Coordinated plan")
N_ACTIONS = len(AMOUNTS) * len(SCHEDULES) * 2

#: Limits of the soil-moisture levels as a share of the capacity. With only eight levels, the agent could not tell a
#: safe soil from one that is close to 50% and learned to water too much.
MOISTURE_EDGES: tuple[float, ...] = (0.40, 0.45, 0.475, 0.50, 0.525, 0.55, 0.575, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90)
SUSPICION_EDGES: tuple[float, ...] = (0.20, 0.50, 0.80)
MOISTURE_LABELS: tuple[str, ...] = (
    "below 40%",
    *(f"{100 * low:g}-{100 * high:g}%" for low, high in pairwise(MOISTURE_EDGES)),
    "above 90%",
)
SUSPICION_LABELS: tuple[str, ...] = ("low", "raised", "high", "very high")
WEATHER_LABELS: tuple[str, ...] = ("cool", "usual", "hot")
STATE_SHAPE: tuple[int, int, int, int] = (len(MOISTURE_LABELS), 3, len(SUSPICION_LABELS), 2)
N_STATES = int(np.prod(STATE_SHAPE))

COMPONENTS: tuple[str, ...] = (
    "water_saved",
    "peak_demand_penalty",
    "energy_cost",
    "operational_disruption",
    "comfort_penalty",
    "missed_anomaly_penalty",
)


@dataclass(frozen=True)
class EnvironmentConfig:
    """Assumptions of the simulated environment."""

    days: int = 60
    #: Water the root zone can store for the plants, in mm.
    soil_capacity_mm: float = 40.0
    #: Below this share of the capacity the lawn suffers and uses less water.
    stress_threshold: float = 0.50
    #: Cost of lawn damage per day at fully dry soil, in QAR: a linear and a quadratic part. With the quadratic
    #: part alone, the first agent learned to keep the lawn slightly too dry all the time, because that was
    #: cheaper than watering it.
    stress_cost_linear_qar: float = 1_500.0
    stress_cost_quadratic_qar: float = 2_000.0
    #: New leaks per day in the whole district (ten meters, one leak per meter in 250 days).
    leak_rate: float = 10.0 / 250.0
    #: Median and spread of the leak size in m3 per hour (log-normal).
    leak_median_m3h: float = 0.45
    leak_spread: float = 0.6
    #: Scatter of the measured night flow in m3 per hour.
    night_noise_m3h: float = 0.15
    inspection_cost_qar: float = 350.0
    repair_success: float = 0.9
    #: Risk of damage per day while a leak runs and nobody looks for it.
    missed_leak_penalty_qar: float = 100.0
    event_rate: float = 0.12
    #: Day-to-day persistence of the weather.
    weather_memory: float = 0.6


@dataclass(frozen=True)
class DayTables:
    """Daily effects of every choice, computed with the district model."""

    #: District load without leak, shape (demand types, schedules, amounts, 24), in m3 per hour.
    load: np.ndarray
    #: Water that reaches the soil in mm per day, shape (schedules, amounts).
    depth_mm: np.ndarray
    #: Cost of moved work, shape (schedules, amounts), in QAR per day.
    disruption: np.ndarray
    price_water: float
    price_energy: np.ndarray
    gamma: float
    overload_penalty: float
    peak_limit: float
    et_mean: float
    et_std: float
    #: Random differences between expected and actual load, shape (days, 24).
    errors: np.ndarray


def build_tables(model: DistrictModel, scenario: Scenario | None = None) -> DayTables:
    """Derive the daily tables from the fitted district model and the coordinated plan."""
    scenario = scenario or Scenario()
    problem = build_problem(model.simulate(scenario))
    today = current_plan(problem)
    best = solve(problem, [central(problem)], today).plan(0)
    irrigation = np.array([t.kind == "irrigation" for t in problem.tasks])
    efficiency = irrigation_efficiency()
    area = sum(ZONE_BY_ID[z].area_m2 for z in model.models if ZONE_BY_ID[z].is_irrigation)

    night = today.x.copy()
    for k in np.flatnonzero(irrigation):
        task = problem.tasks[k]
        full_hours, rest = divmod(task.drawn / float(task.capacity.max()), 1.0)
        night[k] = 0.0
        night[k, 1 : 1 + int(full_hours)] = task.capacity.max()
        night[k, 1 + int(full_hours)] += rest * task.capacity.max()
    schedules = [today.x, night, best.x]

    days = [scenario, replace(scenario, visitors=scenario.visitors + 1_500, event_building="MAL-01")]
    fixed = []
    flexible = problem.ownership @ problem.current_schedule
    for day in days:
        demand = build_problem(model.simulate(day))
        total = demand.loads(demand.current_schedule, np.zeros(len(demand.players)))
        fixed.append((total - flexible).sum(axis=0))

    load = np.zeros((len(days), len(schedules), len(AMOUNTS), HOURS))
    depth = np.zeros((len(schedules), len(AMOUNTS)))
    disruption = np.zeros_like(depth)
    for c, x in enumerate(schedules):
        for a, amount in enumerate(AMOUNTS):
            flows = np.where(irrigation[:, None], amount * x, x)
            load[:, c, a] = np.stack(fixed) + flows.sum(axis=0)
            useful = float((flows[irrigation] @ efficiency).sum())
            depth[c, a] = 1000.0 * useful / max(area, 1.0) / UNIFORMITY_ALLOWANCE
            disruption[c, a] = _moving_cost(problem, x)
    recent = next(iter(model.drivers.values()))["temperature_c"]
    et_mean = float(hargreaves_et0(recent).mean()) * TURF_COEFFICIENT
    return DayTables(
        load=load,
        depth_mm=depth,
        disruption=disruption,
        price_water=problem.water_price,
        price_energy=problem.price - problem.water_price,
        gamma=problem.gamma,
        overload_penalty=problem.overload_penalty,
        peak_limit=problem.peak_limit,
        et_mean=et_mean,
        et_std=0.18 * et_mean,
        errors=model.sample_errors(200),
    )


def _moving_cost(problem: DistrictProblem, x: np.ndarray) -> float:
    total = 0.0
    for k, task in enumerate(problem.tasks):
        moved = x[k] - task.current
        total += 0.5 * task.curvature * float(moved @ moved) + float(task.hour_cost @ moved)
    return max(total, 0.0)


@dataclass(frozen=True)
class Randomness:
    """All random inputs of a batch of episodes. Every policy can be tested on the same draws."""

    weather: np.ndarray
    forecast_noise: np.ndarray
    event: np.ndarray
    leak_draw: np.ndarray
    leak_size: np.ndarray
    night_noise: np.ndarray
    repair_draw: np.ndarray
    error_day: np.ndarray
    first_moisture: np.ndarray


def draw_randomness(
    config: EnvironmentConfig, tables: DayTables, episodes: int, rng: np.random.Generator
) -> Randomness:
    """Draw the random inputs for ``episodes`` episodes."""
    shape = (config.days + 1, episodes)
    shocks = rng.standard_normal(shape)
    weather = np.zeros(shape)
    weather[0] = shocks[0]
    for t in range(1, shape[0]):
        weather[t] = config.weather_memory * weather[t - 1] + np.sqrt(1 - config.weather_memory**2) * shocks[t]
    return Randomness(
        weather=weather,
        forecast_noise=0.35 * rng.standard_normal(shape),
        event=rng.random(shape) < config.event_rate,
        leak_draw=rng.random(shape),
        leak_size=config.leak_median_m3h * np.exp(config.leak_spread * rng.standard_normal(shape)),
        night_noise=config.night_noise_m3h * rng.standard_normal(shape),
        repair_draw=rng.random(shape),
        error_day=rng.integers(0, len(tables.errors), size=shape),
        first_moisture=rng.uniform(0.4, 0.95, size=episodes),
    )


@dataclass(frozen=True)
class StepResult:
    """Outcome of one simulated day for a batch of episodes."""

    state: np.ndarray
    reward: np.ndarray
    components: np.ndarray
    water_m3: np.ndarray
    peak_m3h: np.ndarray


def encode(moisture: np.ndarray, weather: np.ndarray, suspicion: np.ndarray, event: np.ndarray) -> np.ndarray:
    """Turn levels into one state number."""
    return np.ravel_multi_index((moisture, weather, suspicion, event), STATE_SHAPE)


def split_action(action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return schedule, amount index and inspection flag of an action number."""
    schedule, amount, inspect = np.unravel_index(action, (len(SCHEDULES), len(AMOUNTS), 2))
    return schedule, amount, inspect


def make_action(schedule: np.ndarray | int, amount: np.ndarray | int, inspect: np.ndarray | int) -> np.ndarray:
    """Combine three choices into one action number."""
    return np.ravel_multi_index(np.broadcast_arrays(schedule, amount, inspect), (len(SCHEDULES), len(AMOUNTS), 2))


class DistrictEnvironment:
    """Vectorized simulation of many independent episodes."""

    def __init__(self, tables: DayTables, config: EnvironmentConfig | None = None) -> None:
        self.tables = tables
        self.config = config or EnvironmentConfig()
        self._filter = LeakFilterConfig()
        self.day = 0
        self.random: Randomness | None = None

    def reset(self, random: Randomness) -> np.ndarray:
        """Start a batch of episodes and return the first states."""
        self.random, self.day = random, 0
        self.moisture = random.first_moisture * self.config.soil_capacity_mm
        self.leak = np.zeros(len(self.moisture))
        self.suspicion = np.full(len(self.moisture), self._prior())
        return self._observe()

    def _prior(self) -> float:
        return self.config.leak_rate

    def _observe(self) -> np.ndarray:
        assert self.random is not None
        t = self.day
        forecast = self.random.weather[t] + self.random.forecast_noise[t]
        return encode(
            np.digitize(self.moisture / self.config.soil_capacity_mm, MOISTURE_EDGES),
            np.digitize(forecast, (-0.5, 0.5)),
            np.digitize(self.suspicion, SUSPICION_EDGES),
            self.random.event[t].astype(int),
        )

    def step(self, action: np.ndarray) -> StepResult:
        """Simulate one day with the chosen actions and return the reward and the next state."""
        assert self.random is not None, "Call reset first."
        r, t, cfg, tab = self.random, self.day, self.config, self.tables
        schedule, amount, inspect = split_action(action)
        event = r.event[t].astype(int)

        load = tab.load[event, schedule, amount] + tab.errors[r.error_day[t]] + self.leak[:, None]
        usual = tab.load[event, SCHEDULE_TODAY, -1] + tab.errors[r.error_day[t]]
        load, usual = np.maximum(load, 0.0), np.maximum(usual, 0.0)

        # Soil water balance. Dry plants use less water.
        level = self.moisture / cfg.soil_capacity_mm
        use = np.maximum(tab.et_mean + tab.et_std * r.weather[t], 0.0) * np.minimum(level / cfg.stress_threshold, 1.0)
        self.moisture = np.clip(self.moisture + tab.depth_mm[schedule, amount] - use, 0.0, cfg.soil_capacity_mm)
        deficit = np.maximum(1.0 - self.moisture / cfg.soil_capacity_mm / cfg.stress_threshold, 0.0)

        leaking = self.leak > 0
        components = np.stack(
            [
                (usual.sum(axis=1) - load.sum(axis=1)) * tab.price_water,
                -(self._peak_cost(load) - self._peak_cost(usual)),
                -((load - usual) @ tab.price_energy),
                -(tab.disruption[schedule, amount] + cfg.inspection_cost_qar * inspect),
                -(cfg.stress_cost_linear_qar * deficit + cfg.stress_cost_quadratic_qar * deficit**2),
                -(cfg.missed_leak_penalty_qar * (leaking & (inspect == 0))),
            ],
            axis=1,
        )

        # Leaks end after a successful repair and start at random.
        repaired = leaking & (inspect == 1) & (r.repair_draw[t] < cfg.repair_success)
        inspected = inspect == 1
        self.leak = np.where(repaired, 0.0, self.leak)
        starts = (self.leak == 0) & (r.leak_draw[t] < cfg.leak_rate)
        self.leak = np.where(starts, r.leak_size[t], self.leak)
        self._update_suspicion(inspected, r.night_noise[t])
        self.day += 1
        return StepResult(self._observe(), components.sum(axis=1), components, load.sum(axis=1), load.max(axis=1))

    def _peak_cost(self, load: np.ndarray) -> np.ndarray:
        overload = np.maximum(load - self.tables.peak_limit, 0.0)
        return self.tables.gamma * (load**2).sum(axis=1) + self.tables.overload_penalty * (overload**2).sum(axis=1)

    def _update_suspicion(self, inspected: np.ndarray, noise: np.ndarray) -> None:
        """One night of evidence for the leak filter. A visit resets the suspicion to a low value."""
        rate = self.config.leak_rate
        before = np.where(inspected, self.suspicion * (1.0 - self.config.repair_success), self.suspicion)
        prior = before + (1.0 - before) * rate
        excess = 1000.0 * (self.leak + noise)
        scatter = np.full_like(excess, 1000.0 * self.config.night_noise_m3h)
        evidence = log_bayes_factor(excess, scatter, self._filter.leak_scale_lph)
        ratio = np.exp(np.clip(evidence, self._filter.min_evidence, self._filter.max_evidence))
        self.suspicion = prior * ratio / (prior * ratio + 1.0 - prior)


def level_table() -> pd.DataFrame:
    """Readable description of every state."""
    moisture, weather, suspicion, event = np.unravel_index(np.arange(N_STATES), STATE_SHAPE)
    return pd.DataFrame(
        {
            "moisture": np.array(MOISTURE_LABELS)[moisture],
            "weather": np.array(WEATHER_LABELS)[weather],
            "suspicion": np.array(SUSPICION_LABELS)[suspicion],
            "demand": np.array(("normal", "event"))[event],
        }
    )
