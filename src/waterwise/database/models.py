"""SQLAlchemy models.

The schema has three groups of tables:

* reference data: ``buildings``, ``zones``, ``meters``, ``irrigation_schedules``
* time series: ``water_readings``, ``weather_readings``, ``occupancy_readings``
* analysis results: anomalies, inspections, forecasts, recommendations, optimization, game theory
  and evaluation runs

``simulated_events`` stores the simulator's ground truth. It exists for scoring and demonstration
only and is never read by the detection code.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

BUILDING_TYPES = ("hotel", "residential", "school", "mall", "office", "landscaping", "other")
CLASSIFICATIONS = (
    "confirmed_leak",
    "possible_leak",
    "operational_fault",
    "sensor_anomaly",
    "explainable_usage",
)
SEVERITIES = ("low", "medium", "high", "critical")
REGIMES = ("current", "independent", "centralized", "cooperative", "incentive")
ALLOCATION_METHODS = ("shapley", "nash_bargaining", "proportional")


def _in(column: str, values: tuple[str, ...]) -> str:
    quoted = ", ".join(f"'{value}'" for value in values)
    return f"{column} IN ({quoted})"


class Base(DeclarativeBase):
    """Declarative base with JSON support."""

    type_annotation_map = {dict[str, Any]: JSON, list[Any]: JSON}  # noqa: RUF012


class Building(Base):
    """A water user with one owner and one bill."""

    __tablename__ = "buildings"
    __table_args__ = (
        CheckConstraint(_in("building_type", BUILDING_TYPES), name="ck_building_type"),
        CheckConstraint("floor_area_m2 >= 0", name="ck_building_area"),
        CheckConstraint("design_population >= 0", name="ck_building_population"),
    )

    building_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    building_type: Mapped[str] = mapped_column(String(24))
    floor_area_m2: Mapped[float] = mapped_column(Float, default=0.0)
    design_population: Mapped[int] = mapped_column(Integer, default=0)
    description: Mapped[str] = mapped_column(Text, default="")
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=True)

    zones: Mapped[list[Zone]] = relationship(back_populates="building", cascade="all, delete-orphan")


class Zone(Base):
    """A metered part of a building, or an irrigation area."""

    __tablename__ = "zones"
    __table_args__ = (
        CheckConstraint(_in("kind", ("indoor", "cooling", "irrigation")), name="ck_zone_kind"),
        CheckConstraint("area_m2 >= 0", name="ck_zone_area"),
        Index("ix_zones_building", "building_id"),
    )

    zone_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    building_id: Mapped[str] = mapped_column(ForeignKey("buildings.building_id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(120))
    kind: Mapped[str] = mapped_column(String(16))
    area_m2: Mapped[float] = mapped_column(Float, default=0.0)
    design_flow_lph: Mapped[float] = mapped_column(Float, default=0.0)

    building: Mapped[Building] = relationship(back_populates="zones")
    meters: Mapped[list[Meter]] = relationship(back_populates="zone", cascade="all, delete-orphan")


class Meter(Base):
    """A water meter. In the demonstration data every meter is simulated."""

    __tablename__ = "meters"
    __table_args__ = (
        CheckConstraint("resolution_l > 0", name="ck_meter_resolution"),
        CheckConstraint("max_flow_lph > 0", name="ck_meter_max_flow"),
        Index("ix_meters_zone", "zone_id"),
    )

    meter_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    zone_id: Mapped[str] = mapped_column(ForeignKey("zones.zone_id", ondelete="CASCADE"))
    resolution_l: Mapped[float] = mapped_column(Float, default=10.0)
    max_flow_lph: Mapped[float] = mapped_column(Float, default=30_000.0)

    zone: Mapped[Zone] = relationship(back_populates="meters")


class WaterReading(Base):
    """Hourly water consumption of one meter. A missing reading has a null consumption."""

    __tablename__ = "water_readings"
    __table_args__ = (
        UniqueConstraint("meter_id", "timestamp", name="uq_water_meter_time"),
        CheckConstraint("consumption_l IS NULL OR consumption_l >= 0", name="ck_water_non_negative"),
        CheckConstraint(_in("meter_status", ("ok", "missing", "invalid")), name="ck_water_status"),
        CheckConstraint("irrigation_on IN (0, 1) AND cleaning_on IN (0, 1)", name="ck_water_flags"),
        Index("ix_water_time", "timestamp"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    meter_id: Mapped[str] = mapped_column(ForeignKey("meters.meter_id", ondelete="CASCADE"))
    timestamp: Mapped[datetime] = mapped_column(DateTime)
    consumption_l: Mapped[float | None] = mapped_column(Float)
    meter_status: Mapped[str] = mapped_column(String(12), default="ok")
    irrigation_on: Mapped[int] = mapped_column(Integer, default=0)
    cleaning_on: Mapped[int] = mapped_column(Integer, default=0)


class WeatherReading(Base):
    """Hourly district weather."""

    __tablename__ = "weather_readings"
    __table_args__ = (
        CheckConstraint("humidity_pct IS NULL OR (humidity_pct BETWEEN 0 AND 100)", name="ck_weather_humidity"),
        CheckConstraint("temperature_c IS NULL OR (temperature_c BETWEEN -30 AND 65)", name="ck_weather_temp"),
    )

    timestamp: Mapped[datetime] = mapped_column(DateTime, primary_key=True)
    temperature_c: Mapped[float | None] = mapped_column(Float)
    humidity_pct: Mapped[float | None] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(40), default="synthetic")


class OccupancyReading(Base):
    """Hourly number of people present in a building."""

    __tablename__ = "occupancy_readings"
    __table_args__ = (
        UniqueConstraint("building_id", "timestamp", name="uq_occupancy_building_time"),
        CheckConstraint("people IS NULL OR people >= 0", name="ck_occupancy_non_negative"),
        Index("ix_occupancy_time", "timestamp"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    building_id: Mapped[str] = mapped_column(ForeignKey("buildings.building_id", ondelete="CASCADE"))
    timestamp: Mapped[datetime] = mapped_column(DateTime)
    people: Mapped[float | None] = mapped_column(Float)
    event_flag: Mapped[int] = mapped_column(Integer, default=0)


class IrrigationSchedule(Base):
    """An irrigation start time that applies during one season."""

    __tablename__ = "irrigation_schedules"
    __table_args__ = (
        UniqueConstraint("zone_id", "season", "start_hour", name="uq_irrigation_program"),
        CheckConstraint("start_hour BETWEEN 0 AND 23", name="ck_irrigation_start"),
        CheckConstraint("duration_h BETWEEN 1 AND 24", name="ck_irrigation_duration"),
        CheckConstraint(_in("season", ("winter", "shoulder", "summer")), name="ck_irrigation_season"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    zone_id: Mapped[str] = mapped_column(ForeignKey("zones.zone_id", ondelete="CASCADE"))
    season: Mapped[str] = mapped_column(String(12))
    start_hour: Mapped[int] = mapped_column(Integer)
    duration_h: Mapped[int] = mapped_column(Integer)


class SimulatedEvent(Base):
    """Ground truth from the simulator. Used for scoring only."""

    __tablename__ = "simulated_events"
    __table_args__ = (CheckConstraint("end_time > start_time", name="ck_event_order"),)

    event_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    event_type: Mapped[str] = mapped_column(String(32))
    building_id: Mapped[str] = mapped_column(ForeignKey("buildings.building_id", ondelete="CASCADE"))
    zone_id: Mapped[str | None] = mapped_column(ForeignKey("zones.zone_id", ondelete="CASCADE"))
    meter_id: Mapped[str | None] = mapped_column(ForeignKey("meters.meter_id", ondelete="CASCADE"))
    start_time: Mapped[datetime] = mapped_column(DateTime)
    end_time: Mapped[datetime] = mapped_column(DateTime)
    ongoing_at_end: Mapped[bool] = mapped_column(Boolean, default=False)
    magnitude: Mapped[float] = mapped_column(Float, default=0.0)


class Anomaly(Base):
    """An alert raised by the detection pipeline, with its explanation."""

    __tablename__ = "anomalies"
    __table_args__ = (
        CheckConstraint(_in("classification", CLASSIFICATIONS), name="ck_anomaly_class"),
        CheckConstraint(_in("severity", SEVERITIES), name="ck_anomaly_severity"),
        CheckConstraint(_in("status", ("active", "resolved")), name="ck_anomaly_status"),
        CheckConstraint("leak_probability IS NULL OR leak_probability BETWEEN 0 AND 1", name="ck_anomaly_probability"),
        CheckConstraint("detected_at >= start_time", name="ck_anomaly_order"),
        Index("ix_anomalies_meter_time", "meter_id", "detected_at"),
        Index("ix_anomalies_status", "status", "classification"),
    )

    anomaly_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    meter_id: Mapped[str] = mapped_column(ForeignKey("meters.meter_id", ondelete="CASCADE"))
    zone_id: Mapped[str] = mapped_column(ForeignKey("zones.zone_id", ondelete="CASCADE"))
    building_id: Mapped[str] = mapped_column(ForeignKey("buildings.building_id", ondelete="CASCADE"))
    classification: Mapped[str] = mapped_column(String(24))
    cause: Mapped[str] = mapped_column(String(40))
    severity: Mapped[str] = mapped_column(String(12))
    status: Mapped[str] = mapped_column(String(12), default="active")
    start_time: Mapped[datetime] = mapped_column(DateTime)
    detected_at: Mapped[datetime] = mapped_column(DateTime)
    end_time: Mapped[datetime] = mapped_column(DateTime)
    duration_h: Mapped[float] = mapped_column(Float)
    abnormal_flow_lph: Mapped[float] = mapped_column(Float, default=0.0)
    abnormal_l_per_day: Mapped[float] = mapped_column(Float, default=0.0)
    abnormal_total_l: Mapped[float] = mapped_column(Float, default=0.0)
    #: Only set for possible and confirmed leaks.
    leak_probability: Mapped[float | None] = mapped_column(Float)
    confidence: Mapped[str] = mapped_column(String(12), default="medium")
    methods: Mapped[list[Any]] = mapped_column(JSON, default=list)
    title: Mapped[str] = mapped_column(String(200))
    explanation: Mapped[str] = mapped_column(Text)
    evidence: Mapped[list[Any]] = mapped_column(JSON, default=list)
    recommended_action: Mapped[str] = mapped_column(Text, default="")

    inspections: Mapped[list[Inspection]] = relationship(back_populates="anomaly", cascade="all, delete-orphan")


class Inspection(Base):
    """Result of an on-site check. Only this table can turn a possible leak into a confirmed one."""

    __tablename__ = "inspections"
    __table_args__ = (
        CheckConstraint(_in("outcome", ("leak_confirmed", "no_leak_found")), name="ck_inspection_outcome"),
        Index("ix_inspections_anomaly", "anomaly_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    anomaly_id: Mapped[str] = mapped_column(ForeignKey("anomalies.anomaly_id", ondelete="CASCADE"))
    outcome: Mapped[str] = mapped_column(String(20))
    inspected_at: Mapped[datetime] = mapped_column(DateTime)
    inspector: Mapped[str] = mapped_column(String(80), default="")
    note: Mapped[str] = mapped_column(Text, default="")
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False)

    anomaly: Mapped[Anomaly] = relationship(back_populates="inspections")


class Forecast(Base):
    """One forecast value with its prediction interval."""

    __tablename__ = "forecasts"
    __table_args__ = (
        CheckConstraint(_in("horizon", ("hour", "day", "week")), name="ck_forecast_horizon"),
        CheckConstraint(_in("scope", ("meter", "building", "district")), name="ck_forecast_scope"),
        CheckConstraint("lower_l <= predicted_l AND predicted_l <= upper_l", name="ck_forecast_interval"),
        CheckConstraint("target_time > origin_time", name="ck_forecast_order"),
        UniqueConstraint("scope", "scope_id", "horizon", "origin_time", "target_time", "model", name="uq_forecast"),
        Index("ix_forecasts_target", "scope", "scope_id", "target_time"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    scope: Mapped[str] = mapped_column(String(12))
    scope_id: Mapped[str] = mapped_column(String(32))
    horizon: Mapped[str] = mapped_column(String(8))
    model: Mapped[str] = mapped_column(String(40))
    origin_time: Mapped[datetime] = mapped_column(DateTime)
    target_time: Mapped[datetime] = mapped_column(DateTime)
    predicted_l: Mapped[float] = mapped_column(Float)
    lower_l: Mapped[float] = mapped_column(Float)
    upper_l: Mapped[float] = mapped_column(Float)
    interval_level: Mapped[float] = mapped_column(Float, default=0.9)


class ConservationRecommendation(Base):
    """A practical action with its estimated effect and trade-offs."""

    __tablename__ = "conservation_recommendations"
    __table_args__ = (
        CheckConstraint("water_saving_l_per_day >= 0", name="ck_recommendation_saving"),
        CheckConstraint("implementation_cost_qar >= 0", name="ck_recommendation_cost"),
        CheckConstraint(_in("disruption", ("none", "low", "medium", "high")), name="ck_recommendation_disruption"),
        CheckConstraint(_in("confidence", ("low", "medium", "high")), name="ck_recommendation_confidence"),
        Index("ix_recommendations_building", "building_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    priority: Mapped[int] = mapped_column(Integer)
    action: Mapped[str] = mapped_column(String(40))
    title: Mapped[str] = mapped_column(String(200))
    building_id: Mapped[str] = mapped_column(ForeignKey("buildings.building_id", ondelete="CASCADE"))
    zone_id: Mapped[str | None] = mapped_column(ForeignKey("zones.zone_id", ondelete="CASCADE"))
    anomaly_id: Mapped[str | None] = mapped_column(ForeignKey("anomalies.anomaly_id", ondelete="SET NULL"))
    water_saving_l_per_day: Mapped[float] = mapped_column(Float)
    cost_saving_qar_per_day: Mapped[float] = mapped_column(Float)
    peak_reduction_lph: Mapped[float] = mapped_column(Float, default=0.0)
    implementation_cost_qar: Mapped[float] = mapped_column(Float)
    payback_days: Mapped[float | None] = mapped_column(Float)
    disruption: Mapped[str] = mapped_column(String(12))
    confidence: Mapped[str] = mapped_column(String(12))
    reason: Mapped[str] = mapped_column(Text)
    downside: Mapped[str] = mapped_column(Text)
    estimate_basis: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class OptimizationRun(Base):
    """Inputs and headline outputs of one district optimization."""

    __tablename__ = "optimization_runs"

    run_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    label: Mapped[str] = mapped_column(String(120), default="")
    scenario: Mapped[dict[str, Any]] = mapped_column(JSON)
    peak_limit_m3h: Mapped[float] = mapped_column(Float)
    conservation_target_pct: Mapped[float] = mapped_column(Float, default=0.0)
    water_saved_pct: Mapped[float] = mapped_column(Float, default=0.0)
    price_of_anarchy: Mapped[float] = mapped_column(Float)
    current_peak_m3h: Mapped[float] = mapped_column(Float)
    optimized_peak_m3h: Mapped[float] = mapped_column(Float)
    water_saved_m3: Mapped[float] = mapped_column(Float)
    energy_saved_kwh: Mapped[float] = mapped_column(Float)
    cost_saved_qar: Mapped[float] = mapped_column(Float)
    schedule: Mapped[dict[str, Any]] = mapped_column(JSON)

    results: Mapped[list[GameTheoryResult]] = relationship(back_populates="run", cascade="all, delete-orphan")
    utilities: Mapped[list[BuildingUtility]] = relationship(back_populates="run", cascade="all, delete-orphan")
    allocations: Mapped[list[SavingsAllocation]] = relationship(back_populates="run", cascade="all, delete-orphan")


class GameTheoryResult(Base):
    """District-level outcome of one way of running the district."""

    __tablename__ = "game_theory_results"
    __table_args__ = (
        CheckConstraint(_in("regime", REGIMES), name="ck_game_regime"),
        UniqueConstraint("run_id", "regime", name="uq_game_run_regime"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("optimization_runs.run_id", ondelete="CASCADE"))
    regime: Mapped[str] = mapped_column(String(20))
    total_water_m3: Mapped[float] = mapped_column(Float)
    peak_m3h: Mapped[float] = mapped_column(Float)
    hours_over_limit: Mapped[int] = mapped_column(Integer)
    social_cost_qar: Mapped[float] = mapped_column(Float)
    disruption_qar: Mapped[float] = mapped_column(Float)
    #: Part of the possible improvement over the current schedule that the regime reaches.
    improvement_share: Mapped[float] = mapped_column(Float)
    fairness: Mapped[float | None] = mapped_column(Float)

    run: Mapped[OptimizationRun] = relationship(back_populates="results")


class BuildingUtility(Base):
    """Cost and utility of one party under one regime."""

    __tablename__ = "building_utilities"
    __table_args__ = (
        CheckConstraint(_in("regime", REGIMES), name="ck_utility_regime"),
        UniqueConstraint("run_id", "regime", "party_id", name="uq_utility_run_regime_party"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("optimization_runs.run_id", ondelete="CASCADE"))
    regime: Mapped[str] = mapped_column(String(20))
    #: A building id, or "OPERATOR" for the district operator.
    party_id: Mapped[str] = mapped_column(String(32))
    cost_qar: Mapped[float] = mapped_column(Float)
    utility_change_qar: Mapped[float] = mapped_column(Float)

    run: Mapped[OptimizationRun] = relationship(back_populates="utilities")


class SavingsAllocation(Base):
    """Share of the cooperative gain given to one party by one method."""

    __tablename__ = "savings_allocations"
    __table_args__ = (
        CheckConstraint(_in("method", ALLOCATION_METHODS), name="ck_allocation_method"),
        UniqueConstraint("run_id", "method", "party_id", name="uq_allocation_run_method_party"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("optimization_runs.run_id", ondelete="CASCADE"))
    method: Mapped[str] = mapped_column(String(24))
    party_id: Mapped[str] = mapped_column(String(32))
    benefit_qar: Mapped[float] = mapped_column(Float)
    transfer_qar: Mapped[float] = mapped_column(Float)
    is_stable: Mapped[bool] = mapped_column(Boolean)

    run: Mapped[OptimizationRun] = relationship(back_populates="allocations")


class EvaluationRun(Base):
    """One metric from one evaluation run."""

    __tablename__ = "evaluation_runs"
    __table_args__ = (
        Index("ix_evaluation_component", "component", "metric"),
        UniqueConstraint("run_id", "component", "subject", "metric", name="uq_evaluation_metric"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(40))
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    component: Mapped[str] = mapped_column(String(32))
    subject: Mapped[str] = mapped_column(String(80))
    metric: Mapped[str] = mapped_column(String(48))
    value: Mapped[float | None] = mapped_column(Float)


class DatasetInfo(Base):
    """Key-value facts about the loaded dataset, such as its label and seed."""

    __tablename__ = "dataset_info"

    key: Mapped[str] = mapped_column(String(40), primary_key=True)
    value: Mapped[str] = mapped_column(Text)
