"""Statistical detectors: a residual control chart and a CUSUM chart on night flow.

The control chart reacts to large, sudden deviations. The CUSUM chart (Page, 1954) adds up small daily
deviations, so it finds slow leaks long before any single night looks unusual.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .context import MeterContext


def spike_mask(context: MeterContext, start: int, stop: int) -> np.ndarray:
    """Hours in which use is far above the expectation, given all known drivers."""
    config = context.config
    z = np.nan_to_num(context.z[start:stop], nan=-np.inf)
    excess = np.nan_to_num(context.excess[start:stop], nan=-np.inf)
    limit = np.maximum(config.spike_min_excess_lph, config.spike_relative_excess * context.expected[start:stop])
    return (z > config.spike_sigmas) & (excess > limit)


@dataclass
class NightMonitor:
    """CUSUM chart on the mean night excess of one meter.

    Nights are compared in units of the model's scatter, because busy periods (such as Ramadan nights) have
    both a higher level and a higher scatter.
    """

    context: MeterContext
    #: Standardized excess of past nights that were not part of an alert.
    normal_nights: list[float] = field(default_factory=list)
    cusum: float = 0.0
    onset: int | None = None
    calm_nights: int = 0

    def usual(self) -> tuple[float, float]:
        """Return the median and the robust scatter of recent normal nights, in units of sigma."""
        # The latest week is left out, so a slowly growing leak cannot hide in its own baseline.
        history = np.asarray(self.normal_nights[:-7][-42:] or self.normal_nights[-42:])
        if len(history) < 5:
            return 0.0, 1.0
        median = float(np.median(history))
        scatter = 1.4826 * float(np.median(np.abs(history - median)))
        return median, max(scatter, 0.3)

    @property
    def relevant_shift(self) -> float:
        """Half of the smallest leak worth finding, in liters per hour (the usual CUSUM allowance)."""
        config = self.context.config
        smallest = max(config.smallest_leak_lph, config.smallest_leak_share * self.context.model.mean_use_lph)
        return smallest / 2.0

    def update(self, night_excess: float, night_sigma: float, first_hour: int) -> bool:
        """Add one night to the chart and return True while it signals.

        Args:
            night_excess: Mean excess over the quiet hours of the night in liters per hour.
            night_sigma: Model scatter in the same hours.
            first_hour: Row number of the first quiet hour.
        """
        config = self.context.config
        median, scatter = self.usual()
        unit = max(scatter * night_sigma, 20.0)
        shift = night_excess - median * night_sigma
        allowance = max(config.cusum_slack, self.relevant_shift / unit)
        previous = self.cusum
        self.cusum = max(0.0, self.cusum + float(np.clip(shift / unit, -3.0, 4.0)) - allowance)
        self.calm_nights = self.calm_nights + 1 if shift < self.relevant_shift else 0
        if previous > config.cusum_threshold and self.calm_nights >= 2:
            # Flow is back to normal: end the alert at once instead of waiting for the sum to decay.
            self.cusum = 0.0
        if self.cusum > 0 and previous == 0:
            self.onset = first_hour
        self.cusum = min(self.cusum, 2 * config.cusum_threshold)
        return self.cusum > config.cusum_threshold
