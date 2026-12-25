"""Machine-learning detector: Isolation Forest (Liu, Ting and Zhou, 2008).

The forest isolates points by random splits. Unusual points need fewer splits, so they get a higher
anomaly score. It needs no labels. One forest is shared by all meters, on scale-free features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .context import MeterContext

FEATURE_NAMES = (
    "standardised_excess",
    "excess_mean_6h",
    "excess_mean_24h",
    "lowest_recent_excess",
    "log_ratio_to_expected",
    "change_of_excess",
    "off_schedule_flow",
)


def forest_features(context: MeterContext) -> np.ndarray:
    """Scale-free features per hour, using current and past values only."""
    z = pd.Series(np.clip(context.z, -8, 12))
    mean_use = max(context.model.mean_use_lph, 1.0)
    excess = pd.Series(context.excess / mean_use)
    use = context.use
    softening = 0.05 * mean_use
    ratio = np.log((use + softening) / (context.expected + softening))
    off_schedule = np.zeros(len(use))
    if context.is_irrigation and context.zone is not None:
        idle = context.frame["irrigation_on"].to_numpy() == 0
        off_schedule = np.where(idle, use / max(context.zone.design_flow_lph, 1.0), 0.0)
    columns = [
        z,
        z.rolling(6, min_periods=3).mean(),
        z.rolling(24, min_periods=12).mean(),
        excess.rolling(4, min_periods=3).min(),
        pd.Series(np.clip(ratio, -3, 3)),
        z.diff(),
        pd.Series(off_schedule),
    ]
    return np.column_stack([np.asarray(c, dtype=float) for c in columns])


def forest_masks(contexts: dict[str, MeterContext], block_hours: int = 28 * 24) -> dict[str, np.ndarray]:
    """Score every meter with a forest that is refitted every four weeks on past, unflagged hours."""
    config = next(iter(contexts.values())).config
    features = {m: forest_features(c) for m, c in contexts.items()}
    masks = {m: np.zeros(len(c.use), dtype=bool) for m, c in contexts.items()}
    longest = max(len(c.use) for c in contexts.values())
    first = max(c.commissioning_hours for c in contexts.values())
    for start in range(first, longest, block_hours):
        training = []
        for meter_id, context in contexts.items():
            rows = features[meter_id][:start]
            keep = np.isfinite(rows).all(axis=1) & ~context.flagged[: len(rows)]
            training.append(rows[keep])
        sample = np.vstack(training)
        if len(sample) < 500:
            continue
        forest = IsolationForest(n_estimators=config.forest_trees, max_samples=512, random_state=0).fit(sample)
        rng = np.random.default_rng(0)
        reference = sample if len(sample) <= 20_000 else sample[rng.choice(len(sample), 20_000, replace=False)]
        limit = np.quantile(-forest.score_samples(reference), config.forest_quantile)
        for meter_id, context in contexts.items():
            block = features[meter_id][start : start + block_hours]
            usable = np.isfinite(block).all(axis=1)
            if not usable.any():
                continue
            scores = np.full(len(block), -np.inf)
            scores[usable] = -forest.score_samples(block[usable])
            above_expected = np.nan_to_num(context.excess[start : start + block_hours], nan=-1.0) > 0
            masks[meter_id][start : start + block_hours] = (scores > limit) & above_expected
    return masks
