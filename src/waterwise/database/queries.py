"""Read queries used by the API, the dashboard and the documentation examples."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from sqlalchemy import Engine, Select, case, func, select

from ..data.validation import STANDARD_COLUMNS
from .models import (
    Anomaly,
    Building,
    DatasetInfo,
    Inspection,
    IrrigationSchedule,
    Meter,
    OccupancyReading,
    SimulatedEvent,
    WaterReading,
    WeatherReading,
    Zone,
)


def _read(engine: Engine, statement: Select, parse_dates: list[str] | None = None) -> pd.DataFrame:
    with engine.connect() as connection:
        return pd.read_sql(statement, connection, parse_dates=parse_dates)


def _time_window(statement: Select, column, start: datetime | None, end: datetime | None) -> Select:
    if start is not None:
        statement = statement.where(column >= pd.Timestamp(start).to_pydatetime())
    if end is not None:
        statement = statement.where(column <= pd.Timestamp(end).to_pydatetime())
    return statement


def load_readings(
    engine: Engine,
    *,
    meter_id: str | None = None,
    building_id: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> pd.DataFrame:
    """Return readings joined with weather, occupancy and location, one row per meter and hour."""
    statement = (
        select(
            WaterReading.timestamp,
            Building.building_id,
            Building.building_type,
            Zone.zone_id,
            WaterReading.meter_id,
            WaterReading.consumption_l,
            OccupancyReading.people.label("occupancy"),
            WeatherReading.temperature_c,
            WeatherReading.humidity_pct,
            WaterReading.irrigation_on,
            WaterReading.cleaning_on,
            func.coalesce(OccupancyReading.event_flag, 0).label("event_flag"),
            WaterReading.meter_status,
        )
        .join(Meter, Meter.meter_id == WaterReading.meter_id)
        .join(Zone, Zone.zone_id == Meter.zone_id)
        .join(Building, Building.building_id == Zone.building_id)
        .outerjoin(WeatherReading, WeatherReading.timestamp == WaterReading.timestamp)
        .outerjoin(
            OccupancyReading,
            (OccupancyReading.building_id == Building.building_id)
            & (OccupancyReading.timestamp == WaterReading.timestamp),
        )
        .order_by(WaterReading.meter_id, WaterReading.timestamp)
    )
    if meter_id is not None:
        statement = statement.where(WaterReading.meter_id == meter_id)
    if building_id is not None:
        statement = statement.where(Building.building_id == building_id)
    statement = _time_window(statement, WaterReading.timestamp, start, end)
    if limit is not None:
        statement = statement.limit(limit).offset(offset)
    frame = _read(engine, statement, ["timestamp"])
    return frame[list(STANDARD_COLUMNS)]


def list_buildings(engine: Engine) -> pd.DataFrame:
    """Return buildings with their number of zones."""
    statement = (
        select(
            Building.building_id,
            Building.name,
            Building.building_type,
            Building.floor_area_m2,
            Building.design_population,
            Building.description,
            Building.is_synthetic,
            func.count(Zone.zone_id).label("zones"),
        )
        .outerjoin(Zone, Zone.building_id == Building.building_id)
        .group_by(Building.building_id)
        .order_by(Building.building_id)
    )
    return _read(engine, statement)


def list_meters(engine: Engine, building_id: str | None = None) -> pd.DataFrame:
    """Return meters with their zone and building."""
    statement = (
        select(
            Meter.meter_id,
            Zone.zone_id,
            Zone.name.label("zone_name"),
            Zone.kind.label("zone_kind"),
            Zone.area_m2,
            Zone.design_flow_lph,
            Building.building_id,
            Building.name.label("building_name"),
            Building.building_type,
            Meter.resolution_l,
            Meter.max_flow_lph,
        )
        .join(Zone, Zone.zone_id == Meter.zone_id)
        .join(Building, Building.building_id == Zone.building_id)
        .order_by(Meter.meter_id)
    )
    if building_id is not None:
        statement = statement.where(Building.building_id == building_id)
    return _read(engine, statement)


def dataset_info(engine: Engine) -> dict[str, str]:
    """Return the key-value facts stored about the dataset."""
    frame = _read(engine, select(DatasetInfo.key, DatasetInfo.value))
    return dict(zip(frame["key"], frame["value"], strict=True))


def reading_period(engine: Engine) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the first and last reading time."""
    with engine.connect() as connection:
        first, last = connection.execute(
            select(func.min(WaterReading.timestamp), func.max(WaterReading.timestamp))
        ).one()
    return pd.Timestamp(first), pd.Timestamp(last)


def load_anomalies(
    engine: Engine,
    *,
    status: str | None = None,
    classification: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> pd.DataFrame:
    """Return alerts, most recent first, with zone and building names and the latest inspection."""
    latest = (
        select(Inspection.anomaly_id, func.max(Inspection.id).label("inspection_row"))
        .group_by(Inspection.anomaly_id)
        .subquery()
    )
    statement = (
        select(
            *Anomaly.__table__.columns,
            Zone.name.label("zone_name"),
            Zone.kind.label("zone_kind"),
            Building.name.label("building_name"),
            Inspection.outcome.label("inspection_outcome"),
            Inspection.inspected_at,
            Inspection.inspector,
            Inspection.note.label("inspection_note"),
            Inspection.is_simulated.label("inspection_simulated"),
        )
        .join(Zone, Zone.zone_id == Anomaly.zone_id)
        .join(Building, Building.building_id == Anomaly.building_id)
        .outerjoin(latest, latest.c.anomaly_id == Anomaly.anomaly_id)
        .outerjoin(Inspection, Inspection.id == latest.c.inspection_row)
        .order_by(Anomaly.detected_at.desc())
    )
    if status is not None:
        statement = statement.where(Anomaly.status == status)
    if classification is not None:
        statement = statement.where(Anomaly.classification == classification)
    if start is not None:
        statement = statement.where(Anomaly.end_time >= pd.Timestamp(start).to_pydatetime())
    if end is not None:
        statement = statement.where(Anomaly.detected_at <= pd.Timestamp(end).to_pydatetime())
    return _read(engine, statement, ["start_time", "detected_at", "end_time", "inspected_at"])


def load_simulated_events(engine: Engine) -> pd.DataFrame:
    """Return the ground-truth events (for scoring and demonstration only)."""
    return _read(engine, select(SimulatedEvent).order_by(SimulatedEvent.start_time), ["start_time", "end_time"])


def load_irrigation_schedules(engine: Engine) -> pd.DataFrame:
    """Return the irrigation programs of every zone."""
    statement = select(IrrigationSchedule).order_by(
        IrrigationSchedule.zone_id, IrrigationSchedule.season, IrrigationSchedule.start_hour
    )
    return _read(engine, statement)


# --------------------------------------------------------------------------------------------------
# Example analytical queries (also shown in docs/data_dictionary.md)
# --------------------------------------------------------------------------------------------------


def daily_use_by_building(engine: Engine, start: datetime, end: datetime) -> pd.DataFrame:
    """Total water use per building and day, in m3."""
    day = func.date(WaterReading.timestamp).label("day")
    statement = (
        select(day, Building.name, (func.sum(WaterReading.consumption_l) / 1000.0).label("water_m3"))
        .join(Meter, Meter.meter_id == WaterReading.meter_id)
        .join(Zone, Zone.zone_id == Meter.zone_id)
        .join(Building, Building.building_id == Zone.building_id)
        .group_by(day, Building.name)
        .order_by(day, Building.name)
    )
    return _read(engine, _time_window(statement, WaterReading.timestamp, start, end))


def night_flow_by_meter(engine: Engine, start: datetime, end: datetime) -> pd.DataFrame:
    """Average flow between 02:00 and 04:59 per meter: a simple first look for leaks."""
    hour = func.strftime("%H", WaterReading.timestamp)
    is_night = hour.in_(["02", "03", "04"])
    statement = (
        select(
            WaterReading.meter_id,
            func.avg(case((is_night, WaterReading.consumption_l))).label("night_flow_lph"),
            func.avg(WaterReading.consumption_l).label("mean_flow_lph"),
        )
        .group_by(WaterReading.meter_id)
        .order_by(func.avg(case((is_night, WaterReading.consumption_l))).desc())
    )
    return _read(engine, _time_window(statement, WaterReading.timestamp, start, end))


def missing_share_by_meter(engine: Engine, start: datetime, end: datetime) -> pd.DataFrame:
    """Share of missing readings per meter."""
    statement = select(
        WaterReading.meter_id,
        func.avg(case((WaterReading.consumption_l.is_(None), 1.0), else_=0.0)).label("missing_share"),
    ).group_by(WaterReading.meter_id)
    return _read(engine, _time_window(statement, WaterReading.timestamp, start, end))


def open_alerts_by_class(engine: Engine) -> pd.DataFrame:
    """Number of active alerts and their estimated abnormal use, per classification."""
    statement = (
        select(
            Anomaly.classification,
            func.count().label("alerts"),
            func.sum(Anomaly.abnormal_l_per_day).label("abnormal_l_per_day"),
        )
        .where(Anomaly.status == "active")
        .group_by(Anomaly.classification)
        .order_by(func.count().desc())
    )
    return _read(engine, statement)
