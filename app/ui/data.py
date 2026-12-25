"""Access to the analyses, with the calculations that several pages share."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from waterwise.anomaly_detection import Incident
from waterwise.anomaly_detection.incidents import (
    CONTINUOUS_FLOW,
    EXPLAINABLE,
    OFF_SCHEDULE_CYCLE,
    OPERATIONAL_FAULT,
    RISING_FLOW,
    SENSOR_ANOMALY,
    VALVE_PASSING,
)
from waterwise.config import PROJECT_ROOT, get_settings
from waterwise.data.district import BUILDING_BY_ID, ZONE_BY_ID, ZONE_BY_METER, ZONES, EndUse
from waterwise.evaluation.saved import SavedResults
from waterwise.explainability.demand_model import DemandModel, decompose, explain_change
from waterwise.forecasting.features import HORIZONS, meter_features
from waterwise.forecasting.service import extend_frame
from waterwise.service import WaterWise

HOURS_PER_DAY = 24


@st.cache_resource(show_spinner="Loading the district ...")
def service() -> WaterWise:
    """The analysis service. All sessions share one instance."""
    found = WaterWise(get_settings())
    found.require_ready()
    _ = found.frames, found.artifacts
    return found


@st.cache_resource(show_spinner="Loading the published results ...")
def published_results() -> SavedResults:
    """Results of the last full evaluation. Stops the page with a hint if there are none."""
    try:
        return SavedResults.load(PROJECT_ROOT / "evaluation" / "results")
    except FileNotFoundError:
        st.info("There are no published results yet. Create them with `python scripts/run_evaluation.py`.")
        st.stop()


def forget_service() -> None:
    """Load everything again, for example after the database was created."""
    service.clear()
    st.cache_data.clear()


@dataclass(frozen=True)
class Hourly:
    """Hourly liters per meter."""

    measured: pd.DataFrame
    expected: pd.DataFrame

    @property
    def filled(self) -> pd.DataFrame:
        """Measured use, with the expected use in hours without data."""
        return self.measured.fillna(self.expected)


@st.cache_data(show_spinner=False)
def hourly() -> Hourly:
    """Measured and expected use of all meters."""
    w = service()
    contexts = w.detection.contexts
    index = next(iter(w.frames.values())).index
    return Hourly(
        measured=pd.DataFrame({m: f["consumption_l"] for m, f in w.frames.items()}, index=index).astype(float),
        expected=pd.DataFrame({m: contexts[m].expected for m in w.frames}, index=index),
    )


@dataclass(frozen=True)
class DayStatus:
    """Key figures of the last 24 hours."""

    use_l: float
    expected_l: float
    #: Share of the use that was estimated because meters sent no data.
    estimated_share: float
    peak_lph: float
    peak_time: pd.Timestamp

    @property
    def deviation_pct(self) -> float:
        """Difference between actual and expected use."""
        return 100.0 * (self.use_l / self.expected_l - 1.0)


def last_day(meters: list[str] | None = None) -> DayStatus:
    """Status of the district or of some meters in the last 24 hours."""
    h = hourly()
    meters = meters or list(h.measured.columns)
    filled = h.filled[meters].iloc[-HOURS_PER_DAY:]
    known = h.measured[meters].iloc[-HOURS_PER_DAY:]
    load = filled.sum(axis=1)
    total = float(load.sum())
    return DayStatus(
        use_l=total,
        expected_l=float(h.expected[meters].iloc[-HOURS_PER_DAY:].sum().sum()),
        estimated_share=1.0 - float(np.nansum(known.to_numpy())) / total if total else 0.0,
        peak_lph=float(load.max()),
        peak_time=load.idxmax(),
    )


def needs_action(incidents: list[Incident]) -> list[Incident]:
    """Active alerts that ask for a repair or a check, largest loss first."""
    found = [x for x in incidents if x.is_actionable and x.status == "active"]
    return sorted(found, key=lambda x: -x.abnormal_l_per_day)


#: Problems that can stay unnoticed for weeks. Sudden breaks are left out, because somebody would have seen them.
_SLOW_LOSSES = {RISING_FLOW, CONTINUOUS_FLOW, VALVE_PASSING, OFF_SCHEDULE_CYCLE}
#: An ended loss is assumed to have gone on for at most this long without a repair.
MAX_AVOIDED_DAYS = 30


def saved_by_repairs(incidents: list[Incident], days: int) -> tuple[float, int]:
    """Estimated liters that were not lost, because slow losses ended in the last ``days`` days, and their number.

    The daily loss of each ended problem is counted from its end to the end of the data, for at most
    ``MAX_AVOIDED_DAYS`` days. This assumes that the loss would have continued.
    """
    end = service().period[1] + pd.Timedelta(hours=1)
    ended = [
        x
        for x in incidents
        if x.cause in _SLOW_LOSSES
        and x.is_actionable
        and x.status != "active"
        and x.end_time >= end - pd.Timedelta(days=days)
    ]
    total = sum(
        x.abnormal_l_per_day * min((end - x.end_time).total_seconds() / 86_400, MAX_AVOIDED_DAYS) for x in ended
    )
    return total, len(ended)


# --------------------------------------------------------------------------------------------------
# Why did use change?
# --------------------------------------------------------------------------------------------------

DRIVER_LABELS: dict[str, str] = {
    "occupancy": "People and routines",
    "weather": "Hotter or cooler weather",
    "irrigation": "Irrigation schedule",
    "cleaning": "Cleaning schedule",
    "alerts": "Leaks and faults (alerts)",
    "unexplained": "Not explained",
}


@dataclass(frozen=True)
class Change:
    """Change of the average daily use between two periods of the same length."""

    before_l: float
    after_l: float
    drivers: dict[str, float]

    @property
    def change_l(self) -> float:
        """Total change in liters per day."""
        return self.after_l - self.before_l

    @property
    def change_pct(self) -> float:
        """Total change in percent."""
        return 100.0 * self.change_l / self.before_l if self.before_l else 0.0

    @property
    def main(self) -> str:
        """Driver that contributed most in the direction of the change."""
        sign = 1.0 if self.change_l >= 0 else -1.0
        return max(self.drivers, key=lambda name: sign * self.drivers[name])


def _model_of(meter: str) -> DemandModel:
    return service().district.models[ZONE_BY_METER[meter].zone_id]


@st.cache_data(show_spinner=False)
def change(days: int, meters: tuple[str, ...] | None = None) -> Change:
    """Compare the last days with the same number of days before and split the difference by driver."""
    w = service()
    steps = days * HOURS_PER_DAY
    total = dict.fromkeys(DRIVER_LABELS, 0.0)
    before = after = 0.0
    for meter in meters or tuple(w.frames):
        frame, model, flagged = w.frames[meter], _model_of(meter), w.detection.contexts[meter].flagged
        reference, current = frame.iloc[-2 * steps : -steps], frame.iloc[-steps:]
        found = explain_change(model, reference, current)
        before += found.reference_l_per_day
        after += found.current_l_per_day
        parts = found.drivers

        def excess(rows: pd.DataFrame, marks: np.ndarray, model=model) -> float:
            use = rows["consumption_l"].to_numpy(dtype=float) - model.expected(rows)
            return float(np.nansum(np.where(marks, use, 0.0))) / days

        alerts = excess(current, flagged[-steps:]) - excess(reference, flagged[-2 * steps : -steps])
        total["occupancy"] += parts["occupancy"]
        total["weather"] += parts["warmth"] + parts["cooling"]
        total["irrigation"] += parts["irrigation"]
        total["cleaning"] += parts["cleaning"]
        total["alerts"] += alerts
        total["unexplained"] += parts["unexplained"] - alerts
    return Change(before, after, total)


def coming_days(horizon: str, meters: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    """Hourly frame per meter for the forecast period, with the inputs that the forecast assumes.

    Weather and people are not known in advance. The models replace them by averages of comparable recent hours.
    ``consumption_l`` is the forecast of the meter.
    """
    w = service()
    steps = HORIZONS[horizon]
    result = {}
    for meter in meters:
        extended = extend_frame(w.frames[meter], steps)
        inputs = meter_features(extended, steps).iloc[-steps:]
        future = extended.iloc[-steps:].copy()
        future["temperature_c"] = inputs["expected_temperature"].to_numpy()
        future["humidity_pct"] = inputs["expected_humidity"].to_numpy()
        future["occupancy"] = inputs["expected_occupancy"].to_numpy()
        predicted = w.forecaster.forecast(w.frames, horizon, scope="meter", scope_id=meter)
        future["consumption_l"] = predicted["predicted_l"].to_numpy()
        result[meter] = future
    return result


@st.cache_data(show_spinner=False)
def forecast_change(horizon: str, meters: tuple[str, ...]) -> Change:
    """Compare the forecast with the average of the last seven days and split the difference by driver."""
    w = service()
    total = dict.fromkeys(DRIVER_LABELS, 0.0)
    before = after = 0.0
    for meter, future in coming_days(horizon, meters).items():
        found = explain_change(_model_of(meter), w.frames[meter].iloc[-7 * HOURS_PER_DAY :], future)
        before += found.reference_l_per_day
        after += found.current_l_per_day
        parts = found.drivers
        total["occupancy"] += parts["occupancy"]
        total["weather"] += parts["warmth"] + parts["cooling"]
        total["irrigation"] += parts["irrigation"]
        total["cleaning"] += parts["cleaning"]
        total["unexplained"] += parts["unexplained"]
    return Change(before, after, total)


@st.cache_data(show_spinner=False)
def driver_series(horizon: str, meters: tuple[str, ...], past_hours: int) -> pd.DataFrame:
    """Temperature, people and running irrigation zones: measured in the past, assumed for the forecast period."""
    w = service()
    future = coming_days(horizon, meters)
    joined = {m: pd.concat([w.frames[m].iloc[-past_hours:], future[m]]) for m in meters}
    first = next(iter(joined.values()))
    table = pd.DataFrame({"temperature": first["temperature_c"].astype(float)}, index=first.index)
    buildings = {ZONE_BY_METER[m].building_id: m for m in meters if not ZONE_BY_METER[m].is_irrigation}
    if buildings:
        table["occupancy"] = sum(joined[m]["occupancy"].astype(float) for m in buildings.values())
    irrigated = [m for m in meters if ZONE_BY_METER[m].is_irrigation]
    if irrigated:
        table["irrigation"] = sum(joined[m]["irrigation_on"].astype(float) for m in irrigated)
    table["known"] = np.arange(len(table)) < past_hours
    return table


# --------------------------------------------------------------------------------------------------
# Where does the water go?
# --------------------------------------------------------------------------------------------------

MEASURED, ESTIMATED, ASSUMED = "measured", "estimated", "assumed"
EVIDENCE_LABELS: dict[str, str] = {
    MEASURED: "Measured",
    ESTIMATED: "Estimated",
    ASSUMED: "Estimated, assumed split",
}
_PEOPLE_USES = {EndUse.INDOOR.value, EndUse.RESTROOMS.value, EndUse.KITCHENS.value, EndUse.HOTEL_ROOMS.value}


@st.cache_data(show_spinner=False)
def end_uses(days: int, meters: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Average liters per day by end use and by the quality of the evidence."""
    w = service()
    rows = []
    for meter in meters or tuple(w.frames):
        frame, model = w.frames[meter].iloc[-days * HOURS_PER_DAY :], _model_of(meter)
        measured_hours = int(frame["consumption_l"].notna().sum())
        if not measured_hours:
            continue
        for use, amount in decompose(model, frame).items():
            if amount <= 0:
                continue
            if model.spec.kind in ("irrigation", "cooling"):
                evidence = MEASURED
            elif use in _PEOPLE_USES and len(model.end_use_split) > 1:
                evidence = ASSUMED
            else:
                evidence = ESTIMATED
            rows.append({"use": use, "evidence": evidence, "l_per_day": amount / measured_hours * HOURS_PER_DAY})
    return pd.DataFrame(rows).groupby(["use", "evidence"], as_index=False)["l_per_day"].sum()


# --------------------------------------------------------------------------------------------------
# Status of the zones
# --------------------------------------------------------------------------------------------------

NORMAL, UNUSUAL, INEFFICIENT, RISK = "normal", "unusual", "inefficient", "risk"
RISK_LABELS: dict[str, str] = {
    NORMAL: "Normal",
    UNUSUAL: "Unusual",
    INEFFICIENT: "Inefficient",
    RISK: "Possible leak",
}
RISK_HELP: dict[str, str] = {
    NORMAL: "Use fits the weather, the people and the schedules.",
    UNUSUAL: "Higher use with a known reason, or a meter without data.",
    INEFFICIENT: "Water runs at the wrong time or in the wrong amount.",
    RISK: "Abnormal flow that fits a leak. Only an inspection can confirm it.",
}


@dataclass(frozen=True)
class ZoneStatus:
    """What the map and the zone details show."""

    zone_id: str
    risk: str
    incident: Incident | None
    day: DayStatus
    #: Average liters per square meter and day in the last seven days.
    intensity: float

    @property
    def name(self) -> str:
        """Name of the zone."""
        return ZONE_BY_ID[self.zone_id].name

    @property
    def building(self) -> str:
        """Name of the building or operator."""
        return BUILDING_BY_ID[ZONE_BY_ID[self.zone_id].building_id].name


def _risk_of(incident: Incident) -> str:
    if incident.classification in (SENSOR_ANOMALY, EXPLAINABLE):
        return UNUSUAL
    return INEFFICIENT if incident.classification == OPERATIONAL_FAULT else RISK


def zone_status(incidents: list[Incident]) -> dict[str, ZoneStatus]:
    """Status of every zone from its active findings."""
    order = [NORMAL, UNUSUAL, INEFFICIENT, RISK]
    filled = hourly().filled
    result = {}
    for zone in ZONES:
        here = [x for x in incidents if x.zone_id == zone.zone_id and x.status == "active"]
        worst = max(here, key=lambda x: order.index(_risk_of(x)), default=None)
        week = float(filled[zone.meter_id].iloc[-7 * HOURS_PER_DAY :].sum()) / 7.0
        result[zone.zone_id] = ZoneStatus(
            zone_id=zone.zone_id,
            risk=_risk_of(worst) if worst else NORMAL,
            incident=worst,
            day=last_day([zone.meter_id]),
            intensity=week / zone.area_m2,
        )
    return result
