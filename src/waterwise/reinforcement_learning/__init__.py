"""Simulated reinforcement-learning extension. It never controls real equipment."""

from .environment import COMPONENTS, DayTables, DistrictEnvironment, EnvironmentConfig, build_tables
from .experiment import ExperimentResult, policy_table, run_experiment
from .policies import POLICY_LABELS, TrainingConfig, TrainingResult, train_q_learning

__all__ = [
    "COMPONENTS",
    "POLICY_LABELS",
    "DayTables",
    "DistrictEnvironment",
    "EnvironmentConfig",
    "ExperimentResult",
    "TrainingConfig",
    "TrainingResult",
    "build_tables",
    "policy_table",
    "run_experiment",
    "train_q_learning",
]
