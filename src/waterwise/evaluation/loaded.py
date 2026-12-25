"""Quick evaluation of the dataset that is loaded in the database.

The numbers are computed from the stored backtest, the current alerts and the default optimization. The complete
evaluation with unseen simulated districts is run by ``scripts/run_evaluation.py``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..database import queries
from ..forecasting.backtest import score
from ..game_theory.regimes import CURRENT, REGIMES
from ..service import WaterWise
from .detection import match, summarize

FORECASTING = "forecasting"
ANOMALIES = "anomaly_detection"
OPTIMIZATION = "optimization"
GAME_THEORY = "game_theory"

Row = dict[str, object]


def _rows(component: str, subject: str, metrics: dict[str, float]) -> list[Row]:
    return [
        {
            "component": component,
            "subject": subject,
            "metric": name,
            "value": float(value) if np.isfinite(value) else None,
        }
        for name, value in metrics.items()
    ]


def evaluate_forecasting(service: WaterWise) -> list[Row]:
    """District and meter errors of all models in the rolling-origin backtest stored with the models."""
    forecaster = service.forecaster
    tables = score(forecaster.validation, forecaster.meter_to_building)
    rows: list[Row] = []
    for level in ("pooled", "district"):
        for record in tables[level].to_dict("records"):
            subject = f"{level}/{record.pop('horizon')}/{record.pop('model')}"
            rows += _rows(FORECASTING, subject, record)
    return rows


def evaluate_anomalies(service: WaterWise) -> list[Row]:
    """Alerts against the simulator's ground truth. Only possible for simulated data."""
    events = queries.load_simulated_events(service.engine)
    if events.empty:
        return []
    index = {meter: context.index for meter, context in service.detection.contexts.items()}
    result = match(service.detection.incidents, events, index)
    return _rows(ANOMALIES, "all detectors", summarize([result]))


def evaluate_optimization(service: WaterWise) -> list[Row]:
    """Simulated effect of every regime on the coming day."""
    table = service.analyze().regime_table()
    rows: list[Row] = []
    current = table.set_index("regime").loc[CURRENT]
    for record in table.to_dict("records"):
        if record["regime"] == CURRENT:
            continue
        rows += _rows(
            OPTIMIZATION,
            str(record["regime"]),
            {
                "water_reduction_pct": record["water_saved_pct"],
                "peak_reduction_pct": record["peak_reduction_pct"],
                "energy_reduction_pct": 100.0 * (1.0 - record["energy_kwh"] / current["energy_kwh"]),
                "cost_reduction_pct": 100.0 * (1.0 - record["total_cost_qar"] / current["total_cost_qar"]),
                "disruption_qar": record["disruption_qar"],
                "fairness": record["fairness"],
            },
        )
    return rows


def evaluate_game(service: WaterWise) -> list[Row]:
    """Price of anarchy, cooperative gain and stability of the sharing rules."""
    analysis = service.analyze()
    result = analysis.result
    rows = _rows(
        GAME_THEORY,
        "district",
        {
            "price_of_anarchy": result.price_of_anarchy,
            "cooperative_gain_qar": result.cooperative_gain,
            "equilibrium_deviation_bound_qar": result.equilibrium_bound,
            **{f"improvement_share_{key}": result.achieved_share(key) for key in REGIMES},
        },
    )
    for allocation in analysis.allocations.values():
        rows += _rows(
            GAME_THEORY,
            allocation.method,
            {
                "stable": float(allocation.core.stable),
                "largest_group_gain_from_leaving_qar": allocation.core.excess,
                "fairness": allocation.fairness,
            },
        )
    return rows


COMPONENTS: dict[str, Callable[[WaterWise], list[Row]]] = {
    FORECASTING: evaluate_forecasting,
    ANOMALIES: evaluate_anomalies,
    OPTIMIZATION: evaluate_optimization,
    GAME_THEORY: evaluate_game,
}


def evaluate_loaded(service: WaterWise, components: list[str] | None = None) -> list[Row]:
    """Evaluate the chosen components (default: all)."""
    chosen = list(COMPONENTS) if components is None else components
    unknown = set(chosen) - set(COMPONENTS)
    if unknown:
        raise ValueError(f"Unknown components: {', '.join(sorted(unknown))}.")
    return [row for name in chosen for row in COMPONENTS[name](service)]
