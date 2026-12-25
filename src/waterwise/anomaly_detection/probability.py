"""Leak probability from a two-state Bayesian filter.

Each meter is either in state "no hidden flow" or "hidden flow". Every hour the filter compares how
well the measured excess fits the two states and updates the probability with Bayes' rule.

* No hidden flow: the excess is normal with mean 0 and the usual scatter ``s``.
* Hidden flow: the excess is ``L`` plus the same scatter, with an unknown size ``L`` that follows a
  half-normal prior with scale ``tau``. Integrating over ``L`` has a closed form.

Two safeguards keep the result honest. Hourly residuals are correlated, so the evidence of each hour
counts only partly (``evidence_weight``). Single hours cannot dominate, because their evidence is
capped. How well the probabilities match reality is measured in the evaluation report.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr


@dataclass(frozen=True)
class LeakFilterConfig:
    """Prior assumptions of the filter (assumed values, not estimates for real buildings)."""

    #: Average days between the start of two leaks on one meter.
    mean_days_between_leaks: float = 250.0
    #: Average days until a leak is repaired or ends.
    mean_leak_days: float = 14.0
    #: Scale of the half-normal prior for the leak size in liters per hour.
    leak_scale_lph: float = 600.0
    evidence_weight: float = 0.30
    max_evidence: float = 3.0
    min_evidence: float = -3.0

    @property
    def start_rate(self) -> float:
        """Probability per hour that a leak starts."""
        return 1.0 / (24.0 * self.mean_days_between_leaks)

    @property
    def end_rate(self) -> float:
        """Probability per hour that an existing leak ends."""
        return 1.0 / (24.0 * self.mean_leak_days)

    @property
    def base_rate(self) -> float:
        """Share of time with a leak if nothing is measured."""
        return self.start_rate / (self.start_rate + self.end_rate)


def log_bayes_factor(excess: np.ndarray, scatter: np.ndarray, leak_scale: float) -> np.ndarray:
    """Log evidence for a hidden flow against no hidden flow, for each hour.

    Args:
        excess: Measured use minus expected use in liters per hour.
        scatter: Standard deviation of the excess without a leak.
        leak_scale: Scale of the half-normal prior for the leak size.
    """
    excess = np.asarray(excess, dtype=float)
    variance = np.asarray(scatter, dtype=float) ** 2
    prior = leak_scale**2
    total = variance + prior
    return (
        np.log(2.0)
        + 0.5 * np.log(variance / total)
        + excess**2 * prior / (2.0 * variance * total)
        + log_ndtr(excess * leak_scale / np.sqrt(variance * total))
    )


def filter_probability(
    excess: np.ndarray,
    scatter: np.ndarray,
    config: LeakFilterConfig | None = None,
    initial: float | None = None,
) -> np.ndarray:
    """Return the probability of a hidden flow after each hour. Missing hours carry no evidence."""
    config = config or LeakFilterConfig()
    evidence = log_bayes_factor(excess, scatter, config.leak_scale_lph)
    evidence = np.clip(evidence, config.min_evidence, config.max_evidence) * config.evidence_weight
    ratio = np.exp(np.nan_to_num(evidence, nan=0.0))
    result = np.empty(len(ratio))
    probability = config.base_rate if initial is None else float(initial)
    start, end = config.start_rate, config.end_rate
    for i, r in enumerate(ratio):
        prior = probability * (1.0 - end) + (1.0 - probability) * start
        probability = prior * r / (prior * r + 1.0 - prior)
        result[i] = probability
    return result
