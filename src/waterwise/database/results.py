"""Writing analysis results to the database."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from sqlalchemy import delete, insert, select
from sqlalchemy.orm import Session

from ..anomaly_detection.incidents import CONFIRMED_LEAK, POSSIBLE_LEAK, Incident
from ..game_theory.analysis import DistrictAnalysis
from ..game_theory.regimes import CENTRALIZED, CURRENT, REGIMES
from ..optimization.recommendations import Recommendation
from .models import (
    Anomaly,
    BuildingUtility,
    ConservationRecommendation,
    EvaluationRun,
    Forecast,
    GameTheoryResult,
    Inspection,
    OptimizationRun,
    SavingsAllocation,
)
from .seed import records

LEAK_CONFIRMED = "leak_confirmed"
NO_LEAK_FOUND = "no_leak_found"


def _number(value: float | None) -> float | None:
    return None if value is None or not np.isfinite(value) else float(value)


def store_anomalies(session: Session, incidents: Iterable[Incident]) -> int:
    """Replace all stored alerts and return their number."""
    session.execute(delete(Anomaly))
    rows = [
        Anomaly(
            anomaly_id=x.anomaly_id,
            meter_id=x.meter_id,
            zone_id=x.zone_id,
            building_id=x.building_id,
            classification=x.classification,
            cause=x.cause,
            severity=x.severity,
            status=x.status,
            start_time=x.start_time.to_pydatetime(),
            detected_at=x.detected_at.to_pydatetime(),
            end_time=x.end_time.to_pydatetime(),
            duration_h=float(x.duration_h),
            abnormal_flow_lph=_number(x.abnormal_flow_lph) or 0.0,
            abnormal_l_per_day=_number(x.abnormal_l_per_day) or 0.0,
            abnormal_total_l=_number(x.abnormal_total_l) or 0.0,
            leak_probability=_number(x.leak_probability),
            confidence=x.confidence,
            methods=list(x.methods),
            title=x.title,
            explanation=x.explanation,
            evidence=list(x.evidence),
            recommended_action=x.recommended_action,
        )
        for x in incidents
    ]
    session.add_all(rows)
    session.flush()
    return len(rows)


def record_inspection(
    session: Session,
    anomaly_id: str,
    outcome: str,
    *,
    inspected_at: datetime,
    inspector: str = "",
    note: str = "",
    is_simulated: bool = False,
) -> Anomaly:
    """Store the result of an on-site check and update the alert.

    This is the only way in which a possible leak becomes a confirmed one. If no leak was found, the alert is
    closed and keeps its class, so that the false alarm stays visible.

    Raises:
        LookupError: If the alert does not exist.
        ValueError: If the outcome is unknown or the alert is not about a leak.
    """
    anomaly = session.get(Anomaly, anomaly_id)
    if anomaly is None:
        raise LookupError(f"Alert {anomaly_id!r} does not exist.")
    if outcome not in (LEAK_CONFIRMED, NO_LEAK_FOUND):
        raise ValueError(f"outcome must be {LEAK_CONFIRMED!r} or {NO_LEAK_FOUND!r}.")
    if anomaly.classification not in (POSSIBLE_LEAK, CONFIRMED_LEAK):
        raise ValueError("Only possible leaks can be confirmed or ruled out by an inspection.")
    session.add(
        Inspection(
            anomaly_id=anomaly_id,
            outcome=outcome,
            inspected_at=inspected_at,
            inspector=inspector,
            note=note,
            is_simulated=is_simulated,
        )
    )
    if outcome == LEAK_CONFIRMED:
        anomaly.classification = CONFIRMED_LEAK
        anomaly.title = anomaly.title.replace("Possible leak", "Confirmed leak", 1)
        anomaly.leak_probability = 1.0
        anomaly.confidence = "high"
    else:
        anomaly.classification = POSSIBLE_LEAK
        anomaly.title = anomaly.title.replace("Confirmed leak", "Possible leak", 1)
        anomaly.status = "resolved"
    session.flush()
    return anomaly


#: Fields of an alert that an inspection can change.
_INSPECTED_FIELDS = ("classification", "status", "title", "leak_probability", "confidence")


def remove_inspections(session: Session, incident: Incident) -> None:
    """Delete all inspections of an alert and restore the result of the detector.

    Args:
        session: Open session.
        incident: The alert as the detector reported it.
    """
    anomaly = session.get(Anomaly, incident.anomaly_id)
    if anomaly is None:
        raise LookupError(f"Alert {incident.anomaly_id!r} does not exist.")
    session.execute(delete(Inspection).where(Inspection.anomaly_id == incident.anomaly_id))
    for name in _INSPECTED_FIELDS:
        setattr(anomaly, name, getattr(incident, name))
    session.flush()


@dataclass(frozen=True)
class InspectionRecord:
    """Result of one on-site check."""

    outcome: str
    inspected_at: datetime
    inspector: str
    note: str
    is_simulated: bool


def latest_inspections(session: Session) -> dict[str, InspectionRecord]:
    """Most recent inspection of every inspected alert."""
    rows = session.scalars(select(Inspection).order_by(Inspection.id))
    return {
        row.anomaly_id: InspectionRecord(row.outcome, row.inspected_at, row.inspector, row.note, row.is_simulated)
        for row in rows
    }


def inspected_alerts(session: Session) -> dict[str, dict[str, object]]:
    """Current class, status, title, probability and confidence of every alert that has been inspected."""
    rows = session.scalars(select(Anomaly).join(Inspection, Inspection.anomaly_id == Anomaly.anomaly_id).distinct())
    return {row.anomaly_id: {name: getattr(row, name) for name in _INSPECTED_FIELDS} for row in rows}


def store_forecast(
    session: Session,
    table: pd.DataFrame,
    *,
    scope: str,
    scope_id: str,
    horizon: str,
    model: str,
    origin: pd.Timestamp,
    level: float,
) -> None:
    """Insert one forecast. ``table`` has ``target_time``, ``predicted_l``, ``lower_l`` and ``upper_l``."""
    frame = table[["target_time", "predicted_l", "lower_l", "upper_l"]].assign(
        scope=scope, scope_id=scope_id, horizon=horizon, model=model, interval_level=level
    )
    rows = records(frame)
    for row in rows:
        row["origin_time"] = origin.to_pydatetime()
    session.execute(insert(Forecast), rows)


def store_recommendations(session: Session, items: Iterable[Recommendation]) -> int:
    """Replace all stored recommendations and return their number."""
    session.execute(delete(ConservationRecommendation))
    rows = [
        ConservationRecommendation(
            priority=r.priority,
            action=r.action,
            title=r.title,
            building_id=r.building_id,
            zone_id=r.zone_id,
            anomaly_id=r.anomaly_id,
            water_saving_l_per_day=r.water_saving_l_per_day,
            cost_saving_qar_per_day=r.cost_saving_qar_per_day,
            peak_reduction_lph=r.peak_reduction_lph,
            implementation_cost_qar=r.implementation_cost_qar,
            payback_days=_number(r.payback_days),
            disruption=r.disruption,
            confidence=r.confidence,
            reason=r.reason,
            downside=r.downside,
            estimate_basis=r.estimate_basis,
        )
        for r in items
    ]
    session.add_all(rows)
    session.flush()
    return len(rows)


def store_analysis(session: Session, analysis: DistrictAnalysis, run_id: str, label: str = "") -> None:
    """Store one optimization run with all regimes, utilities and allocations."""
    from dataclasses import asdict

    result = analysis.result
    now, best = result[CURRENT], result[CENTRALIZED]
    regimes = analysis.regime_table().set_index("regime")
    session.execute(delete(OptimizationRun).where(OptimizationRun.run_id == run_id))
    run = OptimizationRun(
        run_id=run_id,
        label=label,
        scenario=asdict(analysis.scenario),
        peak_limit_m3h=result.problem.peak_limit,
        conservation_target_pct=analysis.scenario.conservation_target_pct,
        water_saved_pct=float(regimes.loc[CENTRALIZED, "water_saved_pct"]),
        price_of_anarchy=result.price_of_anarchy,
        current_peak_m3h=now.peak,
        optimized_peak_m3h=best.peak,
        water_saved_m3=now.water - best.water,
        energy_saved_kwh=now.energy - best.energy,
        cost_saved_qar=now.social_cost - best.social_cost,
        schedule={
            task.task_id: [round(float(v), 4) for v in best.plan.x[k]] for k, task in enumerate(result.problem.tasks)
        },
    )
    for key in REGIMES:
        row = regimes.loc[key]
        run.results.append(
            GameTheoryResult(
                regime=key,
                total_water_m3=float(row["water_m3"]),
                peak_m3h=float(row["peak_m3h"]),
                hours_over_limit=int(row["hours_over_limit"]),
                social_cost_qar=float(row["total_cost_qar"]),
                disruption_qar=float(row["disruption_qar"]),
                improvement_share=float(row["improvement_share"]),
                fairness=None if pd.isna(row["fairness"]) else float(row["fairness"]),
            )
        )
    for row in analysis.utility_table().itertuples():
        run.utilities.append(
            BuildingUtility(
                regime=row.regime,
                party_id=row.player_id,
                cost_qar=row.cost_qar,
                utility_change_qar=row.gain_qar,
            )
        )
    for row in analysis.allocation_table().itertuples():
        run.allocations.append(
            SavingsAllocation(
                method=row.method,
                party_id=row.player_id,
                benefit_qar=row.gain_qar,
                transfer_qar=row.transfer_qar,
                is_stable=bool(row.stable),
            )
        )
    session.add(run)
    session.flush()


def store_evaluation(session: Session, run_id: str, rows: Iterable[dict[str, object]]) -> int:
    """Store evaluation metrics. Each row has ``component``, ``subject``, ``metric`` and ``value``."""
    session.execute(delete(EvaluationRun).where(EvaluationRun.run_id == run_id))
    items = [
        EvaluationRun(
            run_id=run_id,
            component=str(row["component"]),
            subject=str(row["subject"]),
            metric=str(row["metric"]),
            value=_number(float(row["value"])) if row["value"] is not None else None,
        )
        for row in rows
    ]
    session.add_all(items)
    session.flush()
    return len(items)
