"""Request and response models of the API."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, model_validator

from ..data.district import DEFAULT_PEAK_LIMIT_M3H
from ..optimization.scenario import Scenario

BuildingId = Literal["HTL-01", "RES-01", "RES-02", "SCH-01", "MAL-01", "LND-01"]
Classification = Literal["confirmed_leak", "possible_leak", "operational_fault", "sensor_anomaly", "explainable_usage"]


def _readable(value: float) -> float:
    """Six significant digits are plenty for estimates. Rounding noise such as -7e-15 becomes zero."""
    return float(f"{round(value, 6):.6g}") + 0.0


Number = Annotated[float, PlainSerializer(_readable, return_type=float)]


class Health(BaseModel):
    """State of the service."""

    status: Literal["ok", "database_missing"]
    version: str
    dataset: str | None = None
    first_reading: datetime | None = None
    last_reading: datetime | None = None
    notice: str


class ErrorBody(BaseModel):
    """Machine-readable code and readable message."""

    code: str
    message: str


class ErrorResponse(BaseModel):
    """Error format of all endpoints except for malformed requests (status 422)."""

    error: ErrorBody


class BuildingOut(BaseModel):
    """A building of the simulated district."""

    building_id: str
    name: str
    building_type: str
    floor_area_m2: float
    design_population: int
    description: str
    zones: int
    is_synthetic: bool


class MeterOut(BaseModel):
    """A water meter with its zone and building."""

    meter_id: str
    zone_id: str
    zone_name: str
    zone_kind: str
    building_id: str
    building_name: str
    building_type: str
    resolution_l: float
    max_flow_lph: float


class ReadingOut(BaseModel):
    """One hourly reading. Missing measurements are ``null``."""

    timestamp: datetime
    building_id: str
    zone_id: str
    meter_id: str
    consumption_l: float | None
    occupancy: float | None
    temperature_c: float | None
    humidity_pct: float | None
    irrigation_on: int
    cleaning_on: int
    event_flag: int
    meter_status: str


class ReadingsPage(BaseModel):
    """A page of readings."""

    count: int
    limit: int
    offset: int
    readings: list[ReadingOut]


class ForecastRequest(BaseModel):
    """What to forecast. The forecast starts right after the last reading."""

    model_config = ConfigDict(extra="forbid")

    horizon: Literal["hour", "day", "week"] = "day"
    scope: Literal["district", "building", "meter"] = "district"
    scope_id: str | None = Field(None, description="Building or meter id. Not needed for the district.")
    level: float = Field(0.9, ge=0.5, le=0.99, description="Target coverage of the prediction interval.")

    @model_validator(mode="after")
    def _needs_id(self) -> ForecastRequest:
        if self.scope != "district" and not self.scope_id:
            raise ValueError(f"scope_id is required for scope {self.scope!r}.")
        return self


class ForecastPoint(BaseModel):
    """Forecast for one hour in liters."""

    target_time: datetime
    predicted_l: Number
    lower_l: Number
    upper_l: Number


class ForecastResponse(BaseModel):
    """Forecast with prediction interval."""

    horizon: str
    scope: str
    scope_id: str | None
    model: str
    origin_time: datetime
    interval_level: Number
    total_predicted_m3: Number
    points: list[ForecastPoint]


class ReadingIn(BaseModel):
    """One hourly reading supplied by the caller."""

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    consumption_l: float | None = Field(None, description="Liters in this hour, or null if missing.")
    meter_id: str = Field("CUSTOM-METER", min_length=1, max_length=32)
    occupancy: float | None = Field(None, ge=0)
    temperature_c: float | None = Field(None, ge=-40, le=65)
    humidity_pct: float | None = Field(None, ge=0, le=100)
    irrigation_on: Literal[0, 1] = 0
    cleaning_on: Literal[0, 1] = 0


class DetectRequest(BaseModel):
    """Filters for stored alerts, or own readings to analyze."""

    model_config = ConfigDict(extra="forbid")

    active_only: bool = Field(False, description="Only alerts that are still running at the end of the data.")
    building_id: str | None = None
    meter_id: str | None = None
    classifications: list[Classification] | None = None
    start: datetime | None = Field(None, description="Only alerts that end after this time.")
    end: datetime | None = Field(None, description="Only alerts that start before this time.")
    readings: Annotated[list[ReadingIn], Field(min_length=1, max_length=100_000)] | None = Field(
        None, description="Own hourly readings, at least 14 days. The stored data is not used then."
    )

    @model_validator(mode="after")
    def _ordered(self) -> DetectRequest:
        if self.start and self.end and self.start > self.end:
            raise ValueError("start must not be after end.")
        return self


class EvidenceRow(BaseModel):
    """One observation behind an alert."""

    observation: str
    value: str
    normal: str


class AnomalyOut(BaseModel):
    """An explained alert."""

    anomaly_id: str
    building_id: str
    zone_id: str
    meter_id: str
    classification: Classification
    classification_label: str
    cause: str
    severity: str
    status: str
    start_time: datetime
    detected_at: datetime
    end_time: datetime
    duration_h: Number
    abnormal_l_per_day: Number
    leak_probability: Number | None = Field(description="Only for leaks. Estimated by a Bayesian filter.")
    confidence: str
    methods: list[str]
    title: str
    explanation: str
    evidence: list[EvidenceRow]
    recommended_action: str


class DetectResponse(BaseModel):
    """Alerts, newest first."""

    count: int
    skipped_meters: dict[str, str] = Field(description="Meters that could not be analyzed, with the reason.")
    anomalies: list[AnomalyOut]


class ScenarioIn(BaseModel):
    """Conditions of the simulated planning day."""

    model_config = ConfigDict(extra="forbid")

    temperature_offset_c: float = Field(0.0, ge=-10, le=10)
    occupancy_pct: float = Field(100.0, ge=0, le=200)
    visitors: int = Field(0, ge=0, le=10_000, description="Extra event visitors.")
    event_building: Literal["MAL-01", "HTL-01", "SCH-01"] = "MAL-01"
    irrigation_shift_h: int = Field(0, ge=-12, le=12)
    irrigation_amount_pct: float = Field(100.0, ge=0, le=200)
    leak_zone: str | None = Field(None, description="Zone with an artificial leak, for example HTL-GR.")
    leak_lph: float = Field(0.0, ge=0, le=20_000)
    conservation_target_pct: float = Field(5.0, ge=0, le=30)
    peak_limit_m3h: float = Field(DEFAULT_PEAK_LIMIT_M3H, ge=5, le=500)
    water_price: float | None = Field(None, ge=0, le=1_000, description="QAR per m3 (simulated).")
    energy_price: float | None = Field(None, ge=0, le=1_000, description="QAR per kWh (simulated).")

    def to_scenario(self) -> Scenario:
        """Convert to the domain object."""
        return Scenario(**self.model_dump())


class RecommendationRequest(BaseModel):
    """Scenario for the schedule-related actions and the number of results."""

    model_config = ConfigDict(extra="forbid")

    scenario: ScenarioIn = Field(default_factory=ScenarioIn)
    limit: int = Field(20, ge=1, le=100)


class RecommendationOut(BaseModel):
    """A ranked action. Costs and savings are estimates for a simulated district."""

    priority: int
    action: str
    title: str
    building_id: str
    zone_id: str | None
    anomaly_id: str | None
    water_saving_l_per_day: Number
    cost_saving_qar_per_day: Number
    peak_reduction_lph: Number
    implementation_cost_qar: Number
    payback_days: Number | None
    disruption: str
    confidence: str
    reason: str
    downside: str
    estimate_basis: str


class OptimizeRequest(BaseModel):
    """Scenario and the buildings that take part."""

    model_config = ConfigDict(extra="forbid")

    scenario: ScenarioIn = Field(default_factory=ScenarioIn)
    buildings: Annotated[list[BuildingId], Field(min_length=1)] | None = Field(
        None, description="Default: all buildings."
    )


class RegimeOut(BaseModel):
    """District result of one way of running the district."""

    regime: str
    label: str
    water_m3: Number
    water_saved_pct: Number
    peak_m3h: Number
    peak_reduction_pct: Number
    peak_hour: int
    hours_over_limit: int
    energy_kwh: Number
    energy_cost_qar: Number
    disruption_qar: Number
    total_cost_qar: Number
    improvement_share: Number = Field(description="Part of the possible improvement over the current schedule.")
    limit_kept_share: Number = Field(description="Share of sampled days on which the load stays within the limit.")
    fairness: Number | None = Field(
        description="Jain's index of the buildings' relative gains (1 = equal). Null for the current schedule."
    )


class TaskSchedule(BaseModel):
    """Hourly flow of one flexible task in m3 per hour."""

    task_id: str
    building_id: str
    task: str
    current_m3h: list[Number]
    proposed_m3h: list[Number]


class OptimizeResponse(BaseModel):
    """Before and after of the optimized district day."""

    date: datetime
    before: RegimeOut
    after: RegimeOut
    target_pct: Number
    target_reached: bool
    largest_possible_saving_pct: Number
    confidence: str
    load_before_m3h: list[Number]
    load_after_m3h: list[Number]
    schedule: list[TaskSchedule]
    findings: list[str]
    notice: str


class UtilityOut(BaseModel):
    """Cost and gain of one party under one regime in QAR per day."""

    regime: str
    player_id: str
    player: str
    cost_qar: Number
    gain_qar: Number


class AllocationOut(BaseModel):
    """One way of sharing the cooperative gain."""

    method: str
    label: str
    stable: bool
    largest_group_gain_from_leaving_qar: Number
    gains_qar: dict[str, Number]
    transfers_qar: dict[str, Number]


class RegretOut(BaseModel):
    """Regret of a plan in every scenario in QAR per day."""

    plan: str
    regret_qar: dict[str, Number]
    worst_regret_qar: Number
    chosen: bool


class GameResponse(BaseModel):
    """Game-theory analysis of one simulated day."""

    date: datetime
    price_of_anarchy: Number
    cooperative_gain_qar: Number
    equilibrium_deviation_bound_qar: Number = Field(
        description="No building can gain more than this by changing only its own schedule."
    )
    superadditive: bool
    chosen_allocation: str
    regimes: list[RegimeOut]
    utilities: list[UtilityOut]
    allocations: list[AllocationOut]
    regret: list[RegretOut]
    findings: list[str]
    notice: str


class EvaluateRequest(BaseModel):
    """Parts of the system to evaluate on the loaded dataset."""

    model_config = ConfigDict(extra="forbid")

    components: (
        Annotated[
            list[Literal["forecasting", "anomaly_detection", "optimization", "game_theory"]],
            Field(min_length=1),
        ]
        | None
    ) = None


class MetricOut(BaseModel):
    """One evaluation metric."""

    component: str
    subject: str
    metric: str
    value: Number | None


class EvaluateResponse(BaseModel):
    """Metrics computed from the loaded dataset."""

    dataset: str
    metrics: list[MetricOut]
    notice: str
