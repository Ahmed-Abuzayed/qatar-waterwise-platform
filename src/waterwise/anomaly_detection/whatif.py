"""How quickly would a leak of a given size become visible on a meter?

The check adds an artificial constant flow to real nights without alerts and runs the normal Bayesian filter on
them. Nothing is assumed about the result: large leaks stand out in one night, small ones need many nights or stay
hidden in the normal scatter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .context import MeterContext
from .probability import LeakFilterConfig, filter_probability

HOURS = 24


@dataclass(frozen=True)
class LeakVisibility:
    """Leak probability after each night with an added flow."""

    leak_lph: float
    #: Average posterior probability after 1, 2, ... nights.
    by_night: np.ndarray
    #: First night after which the average probability exceeds 80%, or ``None``.
    nights_until_likely: int | None

    @property
    def after_first_night(self) -> float:
        """Average leak probability after one night."""
        return float(self.by_night[0])

    @property
    def after_last_night(self) -> float:
        """Average leak probability at the end of the test."""
        return float(self.by_night[-1])


def leak_visibility(
    context: MeterContext,
    leak_lph: float,
    *,
    nights: int = 14,
    samples: int = 60,
    seed: int = 42,
    config: LeakFilterConfig | None = None,
) -> LeakVisibility:
    """Estimate the leak probability after 1 to ``nights`` nights for a constant extra flow.

    Args:
        context: Finished detection context of the meter.
        leak_lph: Size of the added flow in liters per hour. Zero shows the false-alarm level.
        nights: Length of the test in days.
        samples: Number of random sequences of past normal days.
        seed: Seed for the random choice of days.
        config: Filter settings.
    """
    excess = context.excess - context.usual_excess
    scatter = context.sigma * np.sqrt(1.0 + context.night_scatter**2)
    informative = np.where(context.quiet & ~context.flagged & ~context.unseen_routine, excess, np.nan)
    first = int(np.argmax(context.hour == 0))
    usable = (len(excess) - first) // HOURS * HOURS
    window = slice(first, first + usable)
    by_day = informative[window].reshape(-1, HOURS)
    scatter_by_day = scatter[window].reshape(-1, HOURS)
    learned = np.arange(len(by_day)) * HOURS + first >= context.commissioning_hours
    good = np.flatnonzero(learned & (np.isfinite(by_day).sum(axis=1) >= 2))[-120:]
    if len(good) == 0:
        return LeakVisibility(leak_lph, np.full(nights, np.nan), None)
    rng = np.random.default_rng(seed)
    total = np.zeros(nights)
    for _ in range(samples):
        days = rng.choice(good, size=nights)
        posterior = filter_probability((by_day[days] + leak_lph).ravel(), scatter_by_day[days].ravel(), config)
        total += posterior.reshape(nights, HOURS)[:, 6]
    average = total / samples
    likely = np.flatnonzero(average > 0.8)
    return LeakVisibility(leak_lph, average, int(likely[0]) + 1 if len(likely) else None)
