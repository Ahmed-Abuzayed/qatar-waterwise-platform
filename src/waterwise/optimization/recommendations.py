"""Ranked conservation actions with savings, costs, trade-offs and reasons.

Savings come from three sources, and every recommendation says which one applies:

* measured flow above the expected use (alerts)
* the simulated district plan (schedule changes)
* published reference values combined with assumptions (evaporation, plant needs, fixtures)

Implementation costs are assumptions in QAR for a fictional district. They only serve to rank the actions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..anomaly_detection import incidents as inc
from ..anomaly_detection.incidents import Incident
from ..data.district import BUILDING_BY_ID, ZONE_BY_ID
from ..explainability.demand_model import decompose
from ..game_theory.analysis import DistrictAnalysis
from ..game_theory.regimes import CENTRALIZED, CURRENT
from .irrigation_need import turf_need_mm
from .problem import HOURS, OPERATOR_NAME
from .scenario import DistrictModel, irrigation_efficiency

INSPECT_VALVE = "inspect_valve"
REPAIR_LEAK = "repair_leak"
FIX_CONTROLLER = "fix_controller"
CHECK_SPRINKLERS = "check_sprinklers"
RESTORE_SENSOR = "restore_sensor"
CHECK_USE = "check_use"
SHIFT_IRRIGATION = "shift_irrigation"
REDUCE_IRRIGATION = "reduce_irrigation"
SHIFT_CLEANING = "shift_cleaning"
SHIFT_FLEXIBLE_USE = "shift_flexible_use"
REPLACE_FIXTURES = "replace_fixtures"
COORDINATE = "coordinate_district"

ACTION_LABELS: dict[str, str] = {
    INSPECT_VALVE: "Inspect valve",
    REPAIR_LEAK: "Find and repair leak",
    FIX_CONTROLLER: "Fix irrigation controller",
    CHECK_SPRINKLERS: "Check sprinklers",
    RESTORE_SENSOR: "Restore sensor",
    CHECK_USE: "Check unexplained use",
    SHIFT_IRRIGATION: "Change irrigation schedule",
    REDUCE_IRRIGATION: "Shorten irrigation",
    SHIFT_CLEANING: "Move cleaning hours",
    SHIFT_FLEXIBLE_USE: "Shift use off-peak",
    REPLACE_FIXTURES: "Replace high-flow fixtures",
    COORDINATE: "Coordinate buildings",
}

#: Assumed one-off costs in QAR (illustrative, not quotes).
ASSUMED_COST_QAR: dict[str, float] = {
    INSPECT_VALVE: 350.0,
    REPAIR_LEAK: 1_500.0,
    FIX_CONTROLLER: 200.0,
    CHECK_SPRINKLERS: 400.0,
    RESTORE_SENSOR: 400.0,
    CHECK_USE: 150.0,
    SHIFT_IRRIGATION: 150.0,
    REDUCE_IRRIGATION: 600.0,
    SHIFT_CLEANING: 100.0,
    SHIFT_FLEXIBLE_USE: 300.0,
    COORDINATE: 2_000.0,
}
FIXTURE_COST_QAR = 150.0
FIXTURES_PER_PERSON = 0.5

#: Assumed share of indoor use that runs through faucets and showers.
FIXTURE_SHARE = 0.35
#: Flow reduction from the US federal limit (2.2 gpm) to the WaterSense level (1.5 gpm).
FIXTURE_FLOW_CUT = 0.32

#: Largest cut of irrigation time that is recommended before the soil has been checked.
MAX_IRRIGATION_CUT = 0.20

CONFIDENCE_FACTOR = {"high": 0.9, "medium": 0.65, "low": 0.4}
DISRUPTION_FACTOR = {"none": 1.0, "low": 0.95, "medium": 0.8, "high": 0.6}

_FIXTURE_USES = ("indoor", "restrooms", "kitchens", "hotel_rooms")
_RECENT_DAYS = 28

#: Days over which one-off costs are spread for the ranking.
_PLANNING_DAYS = 365.0


@dataclass
class Recommendation:
    """One action with its estimated effect and trade-offs."""

    action: str
    title: str
    building_id: str
    zone_id: str | None
    water_saving_l_per_day: float
    cost_saving_qar_per_day: float
    peak_reduction_lph: float
    implementation_cost_qar: float
    disruption: str
    confidence: str
    reason: str
    downside: str
    estimate_basis: str
    anomaly_id: str | None = None
    priority: int = 0
    #: Findings that lose water right now come before improvements of normal operation.
    urgent: bool = False
    #: Other actions whose savings overlap with this one.
    overlaps: list[str] = field(default_factory=list)

    @property
    def action_label(self) -> str:
        """Readable name of the action."""
        return ACTION_LABELS[self.action]

    @property
    def payback_days(self) -> float | None:
        """Days until the assumed cost is recovered, or ``None`` without a saving."""
        if self.cost_saving_qar_per_day <= 0.01:
            return None
        return self.implementation_cost_qar / self.cost_saving_qar_per_day

    @property
    def score(self) -> float:
        """Expected net benefit in QAR per day, reduced for uncertainty and disruption."""
        expected = self.cost_saving_qar_per_day * CONFIDENCE_FACTOR[self.confidence]
        return expected * DISRUPTION_FACTOR[self.disruption] - self.implementation_cost_qar / _PLANNING_DAYS


@dataclass(frozen=True)
class _Inputs:
    """Shared facts for all recommendation builders."""

    model: DistrictModel
    analysis: DistrictAnalysis
    frames: dict[str, pd.DataFrame]

    @property
    def price(self) -> np.ndarray:
        """Water plus energy price per hour in QAR per m3."""
        return self.analysis.result.problem.price

    @property
    def load(self) -> np.ndarray:
        """Expected district load in m3 per hour with the current schedule."""
        return self.analysis.result[CURRENT].load

    def peak_reduction(self, change: np.ndarray) -> float:
        """Reduction of the district peak in liters per hour for a change of the load in m3 per hour."""
        return max(float(self.load.max() - (self.load + change).max()) * 1000.0, 0.0)


def recommend(
    incidents: list[Incident],
    model: DistrictModel,
    analysis: DistrictAnalysis,
    frames: dict[str, pd.DataFrame],
) -> list[Recommendation]:
    """Create, rank and explain all actions that make sense right now.

    Args:
        incidents: Alerts that are still active.
        model: Demand models of the district.
        analysis: Coordination analysis of the coming day. A leak in its scenario leads to its own action.
        frames: Hourly history per meter (for the recent weather and end uses).
    """
    inputs = _Inputs(model, analysis, frames)
    found = [_from_incident(x, inputs) for x in incidents if x.is_actionable and x.status == "active"]
    builders: tuple[Callable[[_Inputs], list[Recommendation]], ...] = (
        _simulated_leak,
        _shift_irrigation,
        _reduce_irrigation,
        _shift_cleaning,
        _shift_tanks,
        _replace_fixtures,
        _coordinate,
    )
    for builder in builders:
        found += builder(inputs)
    return rank(found)


def rank(items: list[Recommendation]) -> list[Recommendation]:
    """Sort by urgency and expected net benefit, then explain why the first action comes first."""
    ordered = sorted(items, key=lambda r: (not r.urgent, -r.score, r.title))
    for position, item in enumerate(ordered, start=1):
        item.priority = position
    if ordered:
        ordered[0].reason = f"{_why_first(ordered)} {ordered[0].reason}"
    return ordered


def _why_first(ordered: list[Recommendation]) -> str:
    """State only those advantages that the numbers support."""
    first, rest = ordered[0], ordered[1:]
    urgent = [r for r in rest if r.urgent]
    advantages = []
    if first.urgent and all(first.water_saving_l_per_day >= r.water_saving_l_per_day for r in urgent):
        advantages.append("it has the highest estimated water loss of all open findings")
    elif not rest or first.score >= max(r.score for r in rest):
        advantages.append("it has the best expected net benefit")
    if first.implementation_cost_qar <= 500:
        advantages.append("the assumed cost is low")
    if first.disruption == "none":
        advantages.append("occupants are not affected")
    if not advantages:
        return "Start here."
    listed = advantages[0] if len(advantages) == 1 else ", ".join(advantages[:-1]) + " and " + advantages[-1]
    return f"Do this first, because {listed}."


# --------------------------------------------------------------------------------------------------
# Actions from alerts
# --------------------------------------------------------------------------------------------------


def _from_incident(incident: Incident, inputs: _Inputs) -> Recommendation:
    zone = ZONE_BY_ID[incident.zone_id]
    liters = incident.abnormal_l_per_day
    saving = liters / 1000.0 * float(inputs.price.mean())
    common = {
        "building_id": incident.building_id,
        "zone_id": incident.zone_id,
        "anomaly_id": incident.anomaly_id,
        "confidence": incident.confidence,
        "urgent": True,
    }
    measured = "Measured flow minus expected flow of the alert. The saving is only real if the finding is right."
    if incident.classification == inc.SENSOR_ANOMALY:
        return Recommendation(
            action=RESTORE_SENSOR,
            title=f"Restore the meter of {zone.name}",
            water_saving_l_per_day=0.0,
            cost_saving_qar_per_day=0.0,
            peak_reduction_lph=0.0,
            implementation_cost_qar=ASSUMED_COST_QAR[RESTORE_SENSOR],
            disruption="none",
            reason="It saves no water by itself, but a leak in this zone would stay unnoticed until the meter works.",
            downside="A site visit may show that only the communication failed.",
            estimate_basis="No saving is claimed.",
            **common,
        )
    if incident.cause == inc.VALVE_PASSING:
        return Recommendation(
            action=INSPECT_VALVE,
            title=f"Inspect the valve of {zone.name}",
            water_saving_l_per_day=liters,
            cost_saving_qar_per_day=saving,
            peak_reduction_lph=incident.abnormal_flow_lph,
            implementation_cost_qar=ASSUMED_COST_QAR[INSPECT_VALVE],
            disruption="none",
            reason=f"The line loses about {_liters(liters)} per day while no irrigation is scheduled.",
            downside="The zone has to be switched off for a short time. A new valve would cost more than the visit.",
            estimate_basis=measured,
            **common,
        )
    if incident.cause == inc.OFF_SCHEDULE_CYCLE:
        return Recommendation(
            action=FIX_CONTROLLER,
            title=f"Correct the irrigation controller of {zone.name}",
            water_saving_l_per_day=liters,
            cost_saving_qar_per_day=saving,
            peak_reduction_lph=0.0,
            implementation_cost_qar=ASSUMED_COST_QAR[FIX_CONTROLLER],
            disruption="none",
            reason=f"Unscheduled cycles use about {_liters(liters)} on each day they occur.",
            downside="If somebody irrigated on purpose, for example for new plants, the plants may need another plan.",
            estimate_basis=measured,
            **common,
        )
    if incident.cause == inc.UNUSUAL_CYCLE:
        return Recommendation(
            action=CHECK_SPRINKLERS,
            title=f"Check the sprinklers of {zone.name}",
            water_saving_l_per_day=liters,
            cost_saving_qar_per_day=saving,
            peak_reduction_lph=0.0,
            implementation_cost_qar=ASSUMED_COST_QAR[CHECK_SPRINKLERS],
            disruption="none",
            reason=f"The flow during irrigation is higher than usual, about {_liters(liters)} more per day.",
            downside="The check has to happen while the zone is running.",
            estimate_basis=measured,
            **common,
        )
    if incident.classification in (inc.POSSIBLE_LEAK, inc.CONFIRMED_LEAK):
        confirmed = incident.classification == inc.CONFIRMED_LEAK
        return Recommendation(
            action=REPAIR_LEAK,
            title=f"{'Repair the leak' if confirmed else 'Find and repair a possible leak'} in {zone.name}",
            water_saving_l_per_day=liters,
            cost_saving_qar_per_day=saving,
            peak_reduction_lph=incident.abnormal_flow_lph,
            implementation_cost_qar=ASSUMED_COST_QAR[REPAIR_LEAK],
            disruption="low",
            reason=f"The extra flow adds up to about {_liters(liters)} per day and does not stop at night.",
            downside="Water may have to be shut off for a few hours. An inspection can also find a harmless cause.",
            estimate_basis=measured,
            **common,
        )
    return Recommendation(
        action=CHECK_USE,
        title=f"Check the unexplained use in {zone.name}",
        water_saving_l_per_day=liters,
        cost_saving_qar_per_day=saving,
        peak_reduction_lph=0.0,
        implementation_cost_qar=ASSUMED_COST_QAR[CHECK_USE],
        disruption="none",
        reason=f"About {_liters(liters)} per day are not explained by people, weather or scheduled work.",
        downside="The use may be legitimate, so ask the building team before anything is changed.",
        estimate_basis=measured,
        **common,
    )


def _simulated_leak(inputs: _Inputs) -> list[Recommendation]:
    """Repair the leak that the scenario assumes."""
    scenario = inputs.analysis.scenario
    if scenario.leak_zone is None or scenario.leak_lph <= 0:
        return []
    zone = ZONE_BY_ID[scenario.leak_zone]
    if zone.building_id not in inputs.analysis.result.problem.players:
        return []
    flow = inputs.analysis.day.zones[zone.zone_id]["leak"].to_numpy() / 1000.0
    liters = 1000.0 * float(flow.sum())
    action = INSPECT_VALVE if zone.is_irrigation else REPAIR_LEAK
    return [
        Recommendation(
            action=action,
            title=f"Repair the simulated leak in {zone.name}",
            building_id=zone.building_id,
            zone_id=zone.zone_id,
            water_saving_l_per_day=liters,
            cost_saving_qar_per_day=float(flow @ inputs.price),
            peak_reduction_lph=inputs.peak_reduction(-flow),
            implementation_cost_qar=ASSUMED_COST_QAR[action],
            disruption="none" if zone.is_irrigation else "low",
            confidence="high",
            reason=(
                f"The scenario assumes a leak of {_liters(scenario.leak_lph)} per hour. It wastes about "
                f"{_liters(liters)} per day, and a better schedule cannot stop it."
            ),
            downside="Water may have to be shut off for a few hours.",
            estimate_basis="Scenario input. This leak is not part of the readings.",
            urgent=True,
        )
    ]


# --------------------------------------------------------------------------------------------------
# Improvements of normal operation
# --------------------------------------------------------------------------------------------------


def _irrigation_tables(inputs: _Inputs) -> dict[str, np.ndarray]:
    """Scheduled irrigation per zone in m3 per hour."""
    flows = {
        zone_id: table["irrigation"].to_numpy() / 1000.0
        for zone_id, table in inputs.analysis.day.zones.items()
        if ZONE_BY_ID[zone_id].is_irrigation
    }
    return {zone_id: flow for zone_id, flow in flows.items() if flow.sum() > 0}


def _shift_irrigation(inputs: _Inputs) -> list[Recommendation]:
    """Move irrigation to the night, when less water is lost to wind and evaporation."""
    efficiency = irrigation_efficiency()
    best = float(efficiency.max())
    result = []
    for zone_id, flow in _irrigation_tables(inputs).items():
        drawn = float(flow.sum())
        average = float(efficiency @ flow) / drawn
        saved = drawn * (1.0 - average / best)
        if saved * 1000.0 < 100.0:
            continue
        # Same program, moved to start at 01:00.
        hours = int(np.ceil(drawn / flow.max() - 1e-9))
        target = np.zeros(HOURS)
        target[1 : 1 + hours] = (drawn - saved) / hours
        change = target - flow
        peak_reduction = inputs.peak_reduction(change)
        zone = ZONE_BY_ID[zone_id]
        now = hour_ranges(np.flatnonzero(flow > 0))
        result.append(
            Recommendation(
                action=SHIFT_IRRIGATION,
                title=f"Run {zone.name} at night",
                building_id=zone.building_id,
                zone_id=zone_id,
                water_saving_l_per_day=1000.0 * saved,
                cost_saving_qar_per_day=float(-(change @ inputs.price)),
                peak_reduction_lph=peak_reduction,
                implementation_cost_qar=ASSUMED_COST_QAR[SHIFT_IRRIGATION],
                disruption="low",
                confidence="medium",
                reason=(
                    f"The zone runs at {now}. Starting at 01:00 lowers the loss to wind and evaporation from "
                    f"about {100 * (1 - average):.0f}% to {100 * (1 - best):.0f}%"
                    + (" and lowers the district peak." if peak_reduction > 0 else ".")
                ),
                downside="Broken sprinklers are harder to notice at night, and long wet leaves can favor disease.",
                estimate_basis=(
                    "Loss rates measured near Zaragoza, Spain (Playan et al., 2005). They are an assumption for Doha."
                ),
                overlaps=[COORDINATE],
            )
        )
    return result


def _reduce_irrigation(inputs: _Inputs) -> list[Recommendation]:
    """Shorten irrigation where more water is applied than the lawn is likely to need."""
    efficiency = irrigation_efficiency()
    result = []
    for zone_id, flow in _irrigation_tables(inputs).items():
        zone = ZONE_BY_ID[zone_id]
        drawn = float(flow.sum())
        applied = drawn * 1000.0 / zone.area_m2
        recent = inputs.frames[zone.meter_id]["temperature_c"].iloc[-7 * HOURS :]
        need = turf_need_mm(recent, float(efficiency @ flow) / drawn)
        if not np.isfinite(need) or need >= 0.95 * applied:
            continue
        cut = min(1.0 - need / applied, MAX_IRRIGATION_CUT)
        change = -cut * flow
        result.append(
            Recommendation(
                action=REDUCE_IRRIGATION,
                title=f"Shorten irrigation of {zone.name} by {100 * cut:.0f}%",
                building_id=zone.building_id,
                zone_id=zone_id,
                water_saving_l_per_day=1000.0 * cut * drawn,
                cost_saving_qar_per_day=float(-(change @ inputs.price)),
                peak_reduction_lph=inputs.peak_reduction(change),
                implementation_cost_qar=ASSUMED_COST_QAR[REDUCE_IRRIGATION],
                disruption="low",
                confidence="low",
                reason=(
                    f"The program applies {applied:.1f} mm per day. The weather of the last seven days suggests "
                    f"a need of about {need:.1f} mm."
                ),
                downside="Too little water damages the lawn. Cut in small steps and check the soil moisture.",
                estimate_basis=(
                    "Hargreaves evapotranspiration (FAO-56) with an assumed crop coefficient of 0.8 and 20% extra for "
                    "uneven coverage. The cost includes a soil-moisture probe."
                ),
                overlaps=[SHIFT_IRRIGATION, COORDINATE],
            )
        )
    return result


def _shift_cleaning(inputs: _Inputs) -> list[Recommendation]:
    """Move washdown work out of the hours in which the district peaks."""
    problem = inputs.analysis.result.problem
    busy = inputs.load >= 0.85 * inputs.load.max()
    result = []
    for task in problem.tasks:
        if task.kind != "cleaning" or not (busy & (task.current > 0)).any():
            continue
        # Same work in the allowed hours with the lowest district load.
        others = inputs.load - task.current
        allowed = np.flatnonzero((task.capacity > 0) & ~busy)
        n_hours = int((task.current > 0).sum())
        if len(allowed) < n_hours:
            continue
        chosen = _quietest_block(others, allowed, n_hours)
        target = np.zeros(HOURS)
        target[chosen] = task.drawn / n_hours
        change = target - task.current
        reduction = inputs.peak_reduction(change)
        if reduction < 200.0:
            continue
        zone_id = task.task_id.split(":", 1)[1]
        zone = ZONE_BY_ID[zone_id]
        result.append(
            Recommendation(
                action=SHIFT_CLEANING,
                title=f"Move the {task.label.lower()} in {zone.name} to {hour_ranges(chosen)}",
                building_id=task.owner,
                zone_id=zone_id,
                water_saving_l_per_day=0.0,
                cost_saving_qar_per_day=max(float(-(change @ inputs.price)), 0.0),
                peak_reduction_lph=reduction,
                implementation_cost_qar=ASSUMED_COST_QAR[SHIFT_CLEANING],
                disruption="medium",
                confidence="medium",
                reason=(
                    f"The work now runs at {hour_ranges(np.flatnonzero(task.current > 0))}, when the district is "
                    f"close to its peak. It saves no water, but it lowers the peak."
                ),
                downside="Staff have to work at other hours, which may cost extra.",
                estimate_basis="Simulated with the expected load of the coming day.",
                overlaps=[COORDINATE],
            )
        )
    return result


def _shift_tanks(inputs: _Inputs) -> list[Recommendation]:
    """Refill storage tanks in cheap hours with little demand."""
    problem = inputs.analysis.result.problem
    tanks = [t for t in problem.tasks if t.kind == "tank"]
    if not tanks:
        return []
    largest = max(tanks, key=lambda t: t.drawn)
    plan = inputs.analysis.result[CENTRALIZED].plan
    row = problem.tasks.index(largest)
    change = plan.x[row] - largest.current
    main = hour_ranges(np.flatnonzero(plan.x[row] > 1.5 * largest.drawn / HOURS))
    building = BUILDING_BY_ID[largest.owner]
    return [
        Recommendation(
            action=SHIFT_FLEXIBLE_USE,
            title=f"Refill the storage tank of {building.name} off-peak",
            building_id=building.building_id,
            zone_id=None,
            water_saving_l_per_day=0.0,
            cost_saving_qar_per_day=max(float(-(change @ inputs.price)), 0.0),
            peak_reduction_lph=inputs.peak_reduction(change),
            implementation_cost_qar=ASSUMED_COST_QAR[SHIFT_FLEXIBLE_USE],
            disruption="none",
            confidence="medium",
            reason=(
                f"This is the largest flexible tank volume in the district (about {largest.drawn:.0f} m3 per day). "
                f"The best refill hours in the simulation are {main}." if main else
                f"This is the largest flexible tank volume in the district (about {largest.drawn:.0f} m3 per day)."
            ),
            downside="It saves no water. The tank must never run low, and stored water has to stay fresh.",
            estimate_basis="Simulated district plan with an assumed tank size and simulated hourly energy prices.",
            overlaps=[COORDINATE],
        )
    ]  # fmt: skip


def _replace_fixtures(inputs: _Inputs) -> list[Recommendation]:
    """Replace faucets and showers where indoor use is highest."""
    best: tuple[float, str] | None = None
    for zone_id, model in inputs.model.models.items():
        zone = ZONE_BY_ID[zone_id]
        if zone.is_irrigation:
            continue
        uses = decompose(model, inputs.frames[zone.meter_id].iloc[-_RECENT_DAYS * HOURS :])
        indoor = float(uses[[u for u in _FIXTURE_USES if u in uses]].sum()) / _RECENT_DAYS
        if best is None or indoor > best[0]:
            best = (indoor, zone_id)
    if best is None or best[0] <= 0:
        return []
    indoor_l_per_day, zone_id = best
    zone, building = ZONE_BY_ID[zone_id], BUILDING_BY_ID[ZONE_BY_ID[zone_id].building_id]
    liters = indoor_l_per_day * FIXTURE_SHARE * FIXTURE_FLOW_CUT
    fixtures = building.design_population * FIXTURES_PER_PERSON
    shape = inputs.analysis.day.zones[zone_id]["occupancy"].to_numpy()
    change = -liters / 1000.0 * shape / max(float(shape.sum()), 1e-9)
    return [
        Recommendation(
            action=REPLACE_FIXTURES,
            title=f"Replace high-flow faucets and showers in {zone.name}",
            building_id=building.building_id,
            zone_id=zone_id,
            water_saving_l_per_day=liters,
            cost_saving_qar_per_day=liters / 1000.0 * float(inputs.price.mean()),
            peak_reduction_lph=inputs.peak_reduction(change),
            implementation_cost_qar=fixtures * FIXTURE_COST_QAR,
            disruption="medium",
            confidence="low",
            reason=(
                f"The zone has the highest estimated indoor use in the district (about {indoor_l_per_day / 1000:.0f} "
                f"m3 per day), so better fixtures pay back fastest here."
            ),
            downside="High upfront cost, and rooms are out of use during the work.",
            estimate_basis=(
                f"Assumes that {100 * FIXTURE_SHARE:.0f}% of indoor use runs through these fixtures and that the flow "
                f"falls by {100 * FIXTURE_FLOW_CUT:.0f}% (2.2 to 1.5 gallons per minute, US federal limit and "
                f"WaterSense level)."
            ),
        )
    ]


def _coordinate(inputs: _Inputs) -> list[Recommendation]:
    """Adopt the coordinated plan for the whole district."""
    result = inputs.analysis.result
    now, plan = result[CURRENT], result[CENTRALIZED]
    paid = lambda o: float(o.cost.water.sum() + o.cost.energy.sum())  # noqa: E731
    saved_water = max(now.water - plan.water, 0.0)
    saved_cost = max(paid(now) - paid(plan), 0.0)
    lead = max(result.problem.tasks, key=lambda t: t.drawn, default=None)
    if lead is None or (saved_water < 0.1 and now.peak - plan.peak < 0.1):
        return []
    return [
        Recommendation(
            action=COORDINATE,
            title="Run the coordinated schedule for all buildings",
            building_id=lead.owner,
            zone_id=None,
            water_saving_l_per_day=1000.0 * saved_water,
            cost_saving_qar_per_day=saved_cost,
            peak_reduction_lph=1000.0 * max(now.peak - plan.peak, 0.0),
            implementation_cost_qar=ASSUMED_COST_QAR[COORDINATE],
            disruption="medium",
            confidence="medium",
            reason=(
                f"Moving irrigation, cleaning and tank refills together lowers the simulated district peak from "
                f"{now.peak:.0f} to {plan.peak:.0f} m3 per hour and saves about {100 * saved_water / now.water:.1f}% "
                f"of the water."
            ),
            downside=(
                f"All owners have to agree, and some need a side payment. The {OPERATOR_NAME.lower()} pays part of it."
            ),
            estimate_basis=(
                "Simulated district plan. It includes the schedule changes listed separately, so their savings must "
                "not be added."
            ),
            overlaps=[SHIFT_IRRIGATION, REDUCE_IRRIGATION, SHIFT_CLEANING, SHIFT_FLEXIBLE_USE],
        )
    ]


# --------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------


def _liters(value: float) -> str:
    digits = 0 if value < 100 else -1 if value < 1_000 else -2
    return f"{round(value, digits):,.0f} liters"


def _quietest_block(load: np.ndarray, allowed: np.ndarray, length: int) -> np.ndarray:
    """Consecutive allowed hours with the lowest total load (falls back to the lowest single hours)."""
    allowed_set = set(allowed.tolist())
    options = [
        [(start + i) % HOURS for i in range(length)]
        for start in range(HOURS)
        if all((start + i) % HOURS in allowed_set for i in range(length))
    ]
    if options:
        return np.array(min(options, key=lambda hours: float(load[hours].sum())))
    return np.sort(allowed[np.argsort(load[allowed])[:length]])


def hour_ranges(hours: np.ndarray) -> str:
    """Format hours of the day as clock ranges, for example ``05:00-07:00 and 18:00-19:00``."""
    values = sorted({int(h) for h in hours})
    if not values:
        return ""
    if len(values) == HOURS:
        return "all day"
    # Start after a gap, so that ranges over midnight stay together.
    start = next(h for h in values if (h - 1) % HOURS not in values)
    ordered = sorted(values, key=lambda h: (h - start) % HOURS)
    groups: list[list[int]] = [[ordered[0]]]
    for hour in ordered[1:]:
        if (hour - groups[-1][-1]) % HOURS == 1:
            groups[-1].append(hour)
        else:
            groups.append([hour])
    text = [f"{g[0]:02d}:00-{(g[-1] + 1) % HOURS:02d}:00" for g in groups]
    return text[0] if len(text) == 1 else ", ".join(text[:-1]) + " and " + text[-1]
