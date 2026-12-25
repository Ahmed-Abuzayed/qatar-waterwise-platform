"""Game theory: equilibrium, coordination, fair sharing and decisions under uncertainty."""

from .cooperative import (
    ALLOCATION_LABELS,
    CooperativeGame,
    CoreCheck,
    core_check,
    gini,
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
    REGIME_LABELS,
    REGIMES,
    CoordinationResult,
    RegimeOutcome,
    compare_regimes,
)
from .regret import RegretTable

from .analysis import Allocation, DistrictAnalysis, PlanRisk, analyze_district  # isort: skip

__all__ = [
    "ALLOCATION_LABELS",
    "CENTRALIZED",
    "COOPERATIVE",
    "CURRENT",
    "INCENTIVE",
    "INDEPENDENT",
    "REGIMES",
    "REGIME_LABELS",
    "Allocation",
    "CooperativeGame",
    "CoordinationResult",
    "CoreCheck",
    "DistrictAnalysis",
    "PlanRisk",
    "RegimeOutcome",
    "RegretTable",
    "analyze_district",
    "compare_regimes",
    "core_check",
    "gini",
    "jain_index",
    "nash_bargaining",
    "proportional_split",
    "shapley_value",
]
