"""Check the demand model against the simulator: where the water goes and what happens under other conditions.

Both checks need hidden information that no real building offers: the true end uses and the same year with other
weather or occupancy. They show whether the explanations can be trusted, at least for simulated data.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..anomaly_detection import detect_anomalies
from ..data import SimulationConfig, generate_dataset, split_by_meter, validate_readings
from ..data.district import BUILDINGS, END_USE_LABELS, ZONE_BY_METER, EndUse
from ..explainability.demand_model import DemandModel, decompose, fit_demand_model

#: Days at the end of the year on which both checks are scored.
WINDOW_DAYS = 90

#: Uses that follow the number of people. One meter cannot separate them, so the product splits them with assumed
#: shares. Scoring that split would only compare two of our own assumptions, so it is not evaluated.
PEOPLE = "people"
PEOPLE_USES: tuple[EndUse, ...] = (EndUse.INDOOR, EndUse.RESTROOMS, EndUse.KITCHENS, EndUse.HOTEL_ROOMS)

USE_LABELS: dict[str, str] = {
    PEOPLE: "Use by people (indoor, restrooms, kitchens, hotel rooms)",
    **{use.value: END_USE_LABELS[use] for use in EndUse if use not in PEOPLE_USES},
}


@dataclass(frozen=True)
class Change:
    """Conditions of a second simulation that shares all random numbers with the first one."""

    label: str
    temperature_offset_c: float = 0.0
    occupancy_multiplier: Mapping[str, float] = field(default_factory=dict)


CHANGES: tuple[Change, ...] = (
    Change("3 °C hotter", temperature_offset_c=3.0),
    Change("5 °C hotter", temperature_offset_c=5.0),
    Change("Hotel with 30% more people", occupancy_multiplier={"HTL-01": 1.3}),
    Change("20% fewer people everywhere", occupancy_multiplier={b.building_id: 0.8 for b in BUILDINGS}),
)


@dataclass(frozen=True)
class StructureResult:
    """Results of one simulated district."""

    decomposition: pd.DataFrame
    what_if: pd.DataFrame


def study_structure(seed: int) -> StructureResult:
    """Fit the demand models on one district and compare them with the hidden truth."""
    base = generate_dataset(SimulationConfig(seed=seed, event_mode="random"))
    readings, _ = validate_readings(base.readings)
    frames = split_by_meter(readings)
    contexts = detect_anomalies(frames).contexts
    models = {
        meter: fit_demand_model(frame, meter, exclude=contexts[meter].flagged if meter in contexts else None)
        for meter, frame in frames.items()
    }
    return StructureResult(
        decomposition=_score_decomposition(models, frames, base.components).assign(seed=seed),
        what_if=_score_what_if(models, frames, base.components, seed).assign(seed=seed),
    )


def _window(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.iloc[-24 * WINDOW_DAYS :]


def _true_uses(components: pd.DataFrame, meter: str, index: pd.DatetimeIndex, *, leaks: bool) -> pd.DataFrame:
    """True use per end use and hour. Leaked water counts as unknown use if ``leaks`` is set."""
    table = components[components["meter_id"] == meter].set_index("timestamp").reindex(index)
    uses = _merge_people(table)
    if not leaks:
        uses[EndUse.UNKNOWN.value] -= table["abnormal"]
    return uses


def _merge_people(uses: pd.DataFrame) -> pd.DataFrame:
    """Add up all uses that follow the number of people."""
    result = uses[[name for name in USE_LABELS if name != PEOPLE]].copy()
    result.insert(0, PEOPLE, uses[[use.value for use in PEOPLE_USES]].sum(axis=1))
    return result


def _score_decomposition(
    models: dict[str, DemandModel], frames: dict[str, pd.DataFrame], components: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for meter, model in models.items():
        window = _window(frames[meter])
        expected_uses = {PEOPLE if use in PEOPLE_USES else use.value for use in ZONE_BY_METER[meter].end_uses}
        expected_uses.add(EndUse.UNKNOWN.value)
        estimated = _merge_people(decompose(model, window).to_frame().T).iloc[0]
        # The estimate covers all metered water, so the truth has to include leaks and skip missing hours.
        measured = window["consumption_l"].notna().to_numpy()
        true = _true_uses(components, meter, window.index, leaks=True)[measured].sum()
        for use, label in USE_LABELS.items():
            if use not in expected_uses:
                continue
            share = 100.0 * float(estimated[use]) / float(estimated.sum())
            true_share = 100.0 * float(true[use]) / float(true.sum())
            rows.append(
                {
                    "meter_id": meter,
                    "zone": ZONE_BY_METER[meter].name,
                    "end_use": use,
                    "label": label,
                    "estimated_pct": share,
                    "true_pct": true_share,
                    "difference_pp": share - true_share,
                }
            )
    return pd.DataFrame(rows)


def _score_what_if(
    models: dict[str, DemandModel], frames: dict[str, pd.DataFrame], components: pd.DataFrame, seed: int
) -> pd.DataFrame:
    """Predicted against true change of total use when only the weather or the occupancy is different."""
    meters = list(models)
    windows = {meter: _window(frames[meter]) for meter in meters}
    normal = {m: _true_uses(components, m, windows[m].index, leaks=False).to_numpy().sum() for m in meters}
    expected = {meter: float(models[meter].expected(windows[meter]).sum()) for meter in meters}
    rows = []
    for change in CHANGES:
        other = generate_dataset(
            SimulationConfig(
                seed=seed,
                event_mode="random",
                temperature_offset_c=change.temperature_offset_c,
                occupancy_multiplier=change.occupancy_multiplier,
            )
        )
        other_frames = split_by_meter(other.readings)
        true_change = predicted_change = 0.0
        for meter in meters:
            window = windows[meter]
            changed = window.copy()
            drivers = other_frames[meter].reindex(window.index)
            for column in ("temperature_c", "occupancy"):
                changed[column] = drivers[column].to_numpy()
            after = _true_uses(other.components, meter, window.index, leaks=False).to_numpy().sum()
            true_change += after - normal[meter]
            predicted_change += float(models[meter].expected(changed).sum()) - expected[meter]
        total = sum(normal.values())
        rows.append(
            {
                "change": change.label,
                "true_change_pct": 100.0 * true_change / total,
                "predicted_change_pct": 100.0 * predicted_change / sum(expected.values()),
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class StructureStudy:
    """Pooled results."""

    seeds: tuple[int, ...]
    by_use: pd.DataFrame
    what_if: pd.DataFrame
    mean_abs_error_pp: float
    max_abs_error_pp: float


def combine(results: list[StructureResult], seeds: tuple[int, ...]) -> StructureStudy:
    """Average over districts."""
    uses = pd.concat([r.decomposition for r in results], ignore_index=True)
    grouped = uses.groupby(["meter_id", "zone", "end_use", "label"], sort=False)
    by_use = grouped[["estimated_pct", "true_pct", "difference_pp"]].mean()
    by_use["largest_error_pp"] = grouped["difference_pp"].apply(lambda x: float(np.abs(x).max()))
    changes = pd.concat([r.what_if for r in results], ignore_index=True)
    what_if = changes.groupby("change", sort=False)[["true_change_pct", "predicted_change_pct"]].mean()
    error = (changes["predicted_change_pct"] - changes["true_change_pct"]).abs()
    what_if["mean_abs_error_pp"] = error.groupby(changes["change"]).mean()
    return StructureStudy(
        seeds=seeds,
        by_use=by_use.reset_index(),
        what_if=what_if.reset_index(),
        mean_abs_error_pp=float(uses["difference_pp"].abs().mean()),
        max_abs_error_pp=float(uses["difference_pp"].abs().max()),
    )
