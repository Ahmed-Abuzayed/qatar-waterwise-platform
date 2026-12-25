"""Small hand-made scheduling problems for the optimization and game-theory tests."""

from __future__ import annotations

import numpy as np

from waterwise.optimization.problem import HOURS, DistrictProblem, FlexibleTask


def make_task(owner: str, start: int, hours: int, flow: float, *, saving: float = 0.2, **changes) -> FlexibleTask:
    """A task that runs for some hours and may move to any hour."""
    current = np.zeros(HOURS)
    current[start : start + hours] = flow
    values = {
        "task_id": f"task:{owner}:{start}",
        "owner": owner,
        "label": f"Task of {owner}",
        "kind": "cleaning",
        "current": current,
        "capacity": np.full(HOURS, 1.5 * flow),
        "efficiency": np.ones(HOURS),
        "moving_cost": 0.3,
        "hour_cost": np.zeros(HOURS),
        "max_saving": saving * flow * hours,
        "saving_cost": 8.0,
        "saving_slope": 4.0,
    }
    return FlexibleTask(**{**values, **changes})


def make_problem(tasks: list[FlexibleTask] | None = None, **changes) -> DistrictProblem:
    """Two buildings whose tasks both start at 06:00, when the price is high."""
    players = ("A", "B")
    if tasks is None:
        tasks = [make_task("A", 6, 3, 6.0), make_task("B", 6, 2, 8.0)]
    hour = np.arange(HOURS)
    base = 3.0 + 2.0 * np.exp(-0.5 * ((hour - 7) / 2.0) ** 2)
    price = 6.0 + 0.6 * np.where((hour >= 6) & (hour < 22), 1.2, 0.7)
    values = {
        "players": players,
        "names": ("Building A", "Building B"),
        "fixed": np.vstack([base, 0.7 * base]),
        "tasks": tuple(tasks),
        "indoor": np.vstack([0.6 * base, 0.4 * base]),
        "max_indoor_saving_share": 0.05,
        "indoor_saving_cost": 8.5,
        "indoor_saving_slope": 6.0,
        "price": price,
        "water_price": 6.0,
        "energy_kwh_per_m3": 4.0,
        "peak_limit": 15.0,
        "stress_charge": 1.0,
        "overload_penalty": 0.5,
    }
    return DistrictProblem(**{**values, **changes})
