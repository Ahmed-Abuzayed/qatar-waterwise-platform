"""Run all evaluation studies and write their results to files.

Every number in the evaluation report, the README and the portfolio texts comes from the files written here.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import platform
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from ..forecasting.features import HORIZONS
from ..forecasting.models import SEASONAL_NAIVE
from ..game_theory.regimes import CENTRALIZED, INDEPENDENT, REGIMES
from ..optimization.scenario import Scenario, build_problem
from ..reinforcement_learning.environment import DayTables, build_tables
from ..reinforcement_learning.experiment import ExperimentResult, run_experiment
from ..reinforcement_learning.policies import COORDINATED_RULES, FIXED, PLANNER, Q_LEARNING, RULES, TrainingConfig
from ..service import WaterWise
from . import coordination_study, detection_study, forecast_study, structure_study
from .detection_study import HELD_OUT_SEEDS
from .saved import SUMMARY_FILE

logger = logging.getLogger(__name__)

DEMO = "Demonstration year"

Table = pd.DataFrame
JobKey = tuple[str, object]
Job = tuple[Callable[..., object], object]


@dataclass(frozen=True)
class EvaluationPlan:
    """How much is simulated. The full plan takes about five minutes on four cores."""

    demo_folds: int = 36
    other_folds: int = 30
    forecast_seeds: tuple[int, ...] = HELD_OUT_SEEDS[:3]
    detection_seeds: tuple[int, ...] = HELD_OUT_SEEDS
    structure_seeds: tuple[int, ...] = HELD_OUT_SEEDS[:4]
    coordination_seeds: tuple[int, ...] = HELD_OUT_SEEDS[:2]
    days_per_seed: int = 12
    training: TrainingConfig = field(default_factory=TrainingConfig)
    training_runs: int = 5
    test_episodes: int = 400


#: A short run for checking the pipeline. Its numbers are too noisy to be published.
QUICK_PLAN = EvaluationPlan(
    demo_folds=7,
    other_folds=6,
    forecast_seeds=HELD_OUT_SEEDS[:1],
    detection_seeds=HELD_OUT_SEEDS[:2],
    structure_seeds=HELD_OUT_SEEDS[:1],
    coordination_seeds=HELD_OUT_SEEDS[:1],
    days_per_seed=3,
    training=TrainingConfig(steps=3_000, parallel=128),
    training_runs=1,
    test_episodes=100,
)


@dataclass
class Results:
    """All tables plus the headline numbers."""

    tables: dict[str, Table]
    summary: dict[str, object]
    learning: ExperimentResult

    def save(self, folder: Path) -> None:
        """Write one CSV file per table, the learning experiment and ``summary.json``."""
        folder.mkdir(parents=True, exist_ok=True)
        for name, table in self.tables.items():
            table.to_csv(folder / f"{name}.csv", index=False, float_format="%.6g")
        self.learning.save(folder)
        text = json.dumps(self.summary, indent=2, allow_nan=False) + "\n"
        (folder / SUMMARY_FILE).write_text(text, encoding="utf-8")


def _forecast_other(job: tuple[int, str, int]) -> pd.DataFrame:
    seed, horizon, folds = job
    return forecast_study.backtest_horizon((forecast_study.simulated_frames(seed), horizon, folds))


def _coordination(job: tuple[int, int]) -> coordination_study.CoordinationDays:
    return coordination_study.study_days(*job)


def _learning(job: tuple[DayTables, TrainingConfig, int, int]) -> ExperimentResult:
    tables, training, runs, episodes = job
    return run_experiment(tables, training=training, repeats=runs, episodes=episodes)


def _run_jobs(pool: ProcessPoolExecutor, jobs: dict[JobKey, Job]) -> dict[JobKey, object]:
    futures: dict[Future, JobKey] = {pool.submit(run, job): key for key, (run, job) in jobs.items()}
    done = {}
    for count, future in enumerate(as_completed(futures), start=1):
        key = futures[future]
        done[key] = future.result()
        logger.info("Finished %d of %d jobs (%s %s)", count, len(futures), *key)
    return done


def run_evaluation(service: WaterWise, plan: EvaluationPlan | None = None, workers: int = 4) -> Results:
    """Run all studies in parallel processes and collect their results."""
    plan = plan or EvaluationPlan()
    service.require_ready()
    frames = service.frames
    started = datetime.now(UTC)
    jobs: dict[JobKey, Job] = {}
    for horizon in HORIZONS:
        jobs["demo forecast", horizon] = (forecast_study.backtest_horizon, (frames, horizon, plan.demo_folds))
    jobs["learning", 0] = (
        _learning,
        (build_tables(service.district), plan.training, plan.training_runs, plan.test_episodes),
    )
    for seed in plan.forecast_seeds:
        for horizon in HORIZONS:
            jobs["forecast", (seed, horizon)] = (_forecast_other, (seed, horizon, plan.other_folds))
    for seed in plan.coordination_seeds:
        jobs["coordination", seed] = (_coordination, (seed, plan.days_per_seed))
    for seed in plan.detection_seeds:
        jobs["detection", seed] = (detection_study.study_seed, seed)
    for seed in plan.structure_seeds:
        jobs["structure", seed] = (structure_study.study_structure, seed)

    # New processes instead of copies of this one: copying a program with several threads can hang.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(workers, 1), mp_context=context) as pool:
        done = _run_jobs(pool, jobs)
        logger.info("Replaying the weekly forecasts")
        backtests = {DEMO: [done["demo forecast", h] for h in HORIZONS]}
        for seed in plan.forecast_seeds:
            backtests[f"Held-out year {seed}"] = [done["forecast", (seed, h)] for h in HORIZONS]
        owners = {meter: str(frame["building_id"].iloc[0]) for meter, frame in frames.items()}
        studies = list(pool.map(forecast_study.summarize_backtest, backtests.values(), [owners] * len(backtests)))

    demo = studies[0]
    robustness = [
        row
        for name, study in zip(backtests, studies, strict=True)
        for row in forecast_study.robustness_rows(name, study)
    ]
    detection = detection_study.combine([done["detection", s] for s in plan.detection_seeds])
    structure = structure_study.combine([done["structure", s] for s in plan.structure_seeds], plan.structure_seeds)
    coordination = coordination_study.combine([done["coordination", s] for s in plan.coordination_seeds])
    learning = done["learning", 0]
    assert isinstance(learning, ExperimentResult)

    scenario = Scenario()
    analysis = service.analyze(scenario)
    problem = build_problem(service.district.simulate(scenario), service.settings.economics)
    tables = {
        "forecast_meters": demo.pooled,
        "forecast_district": demo.district,
        "forecast_buildings": demo.building,
        "forecast_by_meter": demo.meter,
        "forecast_by_week": demo.by_week,
        "forecast_choices": demo.choices,
        "forecast_coverage": demo.coverage,
        "forecast_example": demo.example,
        "forecast_other_years": pd.DataFrame(robustness),
        "detection_by_year": detection.by_seed,
        "detection_by_event": detection.by_event,
        "detection_by_size": detection.by_size,
        "detection_approaches": detection.approaches,
        "detection_calibration": detection.calibration,
        "detection_events": detection.events,
        "detection_alerts": detection.alerts,
        "decomposition": structure.by_use,
        "what_if": structure.what_if,
        "coordination_effects": coordination.effects,
        "coordination_games": coordination.games,
        "coordination_rules": coordination.rules,
        "coordination_days": coordination.by_day,
        "assumptions": coordination_study.study_assumptions(problem, scenario.conservation_target_pct),
        "example_day_load": pd.DataFrame({"hour": range(24), **{key: analysis.result[key].load for key in REGIMES}}),
        "example_day_regimes": analysis.regime_table(),
        "example_day_utilities": analysis.utility_table(),
        "example_day_sharing": analysis.allocation_table(),
    }
    summary = {
        "created_utc": started.isoformat(timespec="seconds"),
        "minutes": round((datetime.now(UTC) - started).total_seconds() / 60.0, 1),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "scipy")},
        "plan": json.loads(json.dumps(asdict(plan))),
        "dataset": {k: v for k, v in service.info.items() if k in ("label", "seed", "rows")},
        "example_day": str(analysis.day.date.date()),
        "plan_limit_m3h": scenario.peak_limit_m3h,
        "forecasting": _forecast_summary(demo, robustness),
        "detection": _detection_summary(detection),
        "explanations": {
            "years": len(structure.seeds),
            "mean_abs_error_pp": structure.mean_abs_error_pp,
            "max_abs_error_pp": structure.max_abs_error_pp,
            "what_if_mean_abs_error_pp": float(structure.what_if["mean_abs_error_pp"].mean()),
        },
        "coordination": _coordination_summary(coordination),
        "learning": _learning_summary(learning),
    }
    return Results(tables, _plain(summary), learning)


def _forecast_summary(study: forecast_study.ForecastStudy, robustness: list[dict[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {
        "test_weeks": study.test_weeks,
        "test_start": str(study.test_start.date()),
        "test_end": str(study.test_end.date()),
    }
    for level, table in (("district", study.district), ("meters", study.pooled)):
        rows = table.set_index(["horizon", "model"])
        for horizon in HORIZONS:
            app, naive = rows.loc[(horizon, forecast_study.APP_CHOICE)], rows.loc[(horizon, SEASONAL_NAIVE)]
            result[f"{level}_{horizon}"] = {
                **app.to_dict(),
                "naive_wape": naive["wape"],
                "improvement_pct": 100.0 * (1.0 - app["wape"] / naive["wape"]),
            }
    others = pd.DataFrame(robustness)
    others = others[(others["dataset"] != DEMO) & (others["level"] == "district")]
    result["other_years"] = {
        h: {
            "years": int(part["dataset"].nunique()),
            "app_wape": part["app_wape"].mean(),
            "naive_wape": part["naive_wape"].mean(),
            "smallest_improvement_pct": part["improvement_pct"].min(),
        }
        for h, part in others.groupby("horizon", sort=False)
    }
    coverage = study.coverage.set_index(["scope", "horizon"])["coverage_pct"]
    result["coverage_pct"] = {f"{scope}_{horizon}": coverage[scope, horizon] for scope, horizon in coverage.index}
    return result


def _detection_summary(study: detection_study.DetectionStudy) -> dict[str, object]:
    return {
        "years": len(study.seeds),
        "seeds": list(study.seeds),
        **study.headline,
        "brier": study.brier,
        "brier_reference": study.brier_reference,
        "f1_lowest_year": study.by_seed["f1"].min(),
        "f1_highest_year": study.by_seed["f1"].max(),
    }


def _coordination_summary(study: coordination_study.CoordinationStudy) -> dict[str, object]:
    effects = study.effects.set_index("approach")
    games = study.games.set_index("measure")
    rules = study.rules.set_index("rule")
    return {
        "days": study.days,
        "years": len(study.seeds),
        "effects": {key: effects.loc[key].drop("label").to_dict() for key in effects.index},
        "price_of_anarchy_mean": games.loc["price_of_anarchy", "mean"],
        "price_of_anarchy_max": games.loc["price_of_anarchy", "max"],
        "cooperative_gain_mean_qar": games.loc["cooperative_gain_qar", "mean"],
        "cooperative_gain_pct_of_cost": games.loc["cooperative_gain_pct_of_cost", "mean"],
        "independent_share_mean": games.loc["independent_share", "mean"],
        "incentive_share_mean": games.loc["incentive_share", "mean"],
        "largest_equilibrium_bound_qar": games.loc["equilibrium_bound_qar", "max"],
        "stable_pct": rules["stable_pct"].to_dict(),
        "mean_jain_index": rules["mean_jain_index"].to_dict(),
        "extra_peak_reduction_from_coordination_pp": (
            effects.loc[CENTRALIZED, "peak_reduction_pct"] - effects.loc[INDEPENDENT, "peak_reduction_pct"]
        ),
    }


def _learning_summary(result: ExperimentResult) -> dict[str, object]:
    scores = result.scores.set_index("policy")
    runs = result.settings["reward_of_each_training_run"]
    assert isinstance(runs, list)
    return {
        "test_episodes": result.settings["test_episodes"],
        "training_runs": len(runs),
        "reward_qar_per_day": scores["reward_qar_per_day"].to_dict(),
        "reward_low": scores["reward_low"].to_dict(),
        "reward_high": scores["reward_high"].to_dict(),
        "worst_training_run": min(runs),
        "best_training_run": max(runs),
        "gain_over_rules": scores.loc[Q_LEARNING, "reward_qar_per_day"] - scores.loc[RULES, "reward_qar_per_day"],
        "gain_over_coordinated_rules": scores.loc[Q_LEARNING, "reward_qar_per_day"]
        - scores.loc[COORDINATED_RULES, "reward_qar_per_day"],
        "gain_over_planner": scores.loc[Q_LEARNING, "reward_qar_per_day"] - scores.loc[PLANNER, "reward_qar_per_day"],
        "water_saved_vs_fixed_pct": 100.0
        * (1.0 - scores.loc[Q_LEARNING, "water_m3_per_day"] / scores.loc[FIXED, "water_m3_per_day"]),
    }


def _plain(value: object) -> object:
    """Convert NumPy numbers to plain ones and undefined numbers to ``None``."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return float(value) if np.isfinite(value) else None
    return value


def database_rows(summary: dict[str, object]) -> list[dict[str, object]]:
    """Flatten the headline numbers for the ``evaluation_runs`` table."""
    rows = []

    def walk(component: str, path: list[str], value: object) -> None:
        if isinstance(value, dict):
            for key, inner in value.items():
                walk(component, [*path, key], inner)
        elif isinstance(value, int | float) and not isinstance(value, bool):
            subject = "/".join(path[:-1]) or "headline"
            rows.append({"component": component, "subject": subject, "metric": path[-1], "value": float(value)})

    for component in ("forecasting", "detection", "explanations", "coordination", "learning"):
        walk(component, [], summary[component])
    return rows
