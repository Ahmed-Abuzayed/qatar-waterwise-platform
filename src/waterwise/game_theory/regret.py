"""Choosing a plan under uncertainty with minimax regret (Savage's criterion)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RegretTable:
    """Costs and regrets of plans (rows) across scenarios (columns)."""

    plans: tuple[str, ...]
    scenarios: tuple[str, ...]
    costs: np.ndarray

    def __post_init__(self) -> None:
        if self.costs.shape != (len(self.plans), len(self.scenarios)):
            raise ValueError("costs must have one row per plan and one column per scenario.")

    @property
    def regrets(self) -> np.ndarray:
        """Cost of each plan minus the cost of the best plan in the same scenario."""
        return self.costs - self.costs.min(axis=0, keepdims=True)

    @property
    def worst_regret(self) -> np.ndarray:
        """Largest regret of each plan."""
        return self.regrets.max(axis=1)

    @property
    def choice(self) -> int:
        """Row of the plan with the smallest worst regret."""
        return int(np.argmin(self.worst_regret))
