"""Demand model of a meter: what is normal, where the water goes and why the use changed."""

from .demand_model import (
    ChangeExplanation,
    DemandModel,
    InsufficientDataError,
    decompose,
    explain_change,
    fit_demand_model,
)

__all__ = [
    "ChangeExplanation",
    "DemandModel",
    "InsufficientDataError",
    "decompose",
    "explain_change",
    "fit_demand_model",
]
