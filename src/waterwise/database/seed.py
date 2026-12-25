"""Writing reference data, readings and results to the database."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sqlalchemy import Engine, delete, insert
from sqlalchemy.orm import Session

from ..data.district import BUILDINGS, IRRIGATION_PROGRAMS, ZONES
from .models import (
    Building,
    DatasetInfo,
    IrrigationSchedule,
    Meter,
    OccupancyReading,
    SimulatedEvent,
    WaterReading,
    WeatherReading,
    Zone,
)
from .session import session_scope

logger = logging.getLogger(__name__)


def records(frame: pd.DataFrame) -> list[dict[str, object]]:
    """Convert a frame to insertable dictionaries, mapping every missing value to ``None``."""
    columns: dict[str, list[object]] = {}
    for name in frame.columns:
        series = frame[name]
        if pd.api.types.is_datetime64_any_dtype(series):
            values = [None if pd.isna(v) else v.to_pydatetime() for v in series]
        elif pd.api.types.is_float_dtype(series):
            values = [None if np.isnan(v) else v for v in series.to_numpy(dtype=float).tolist()]
        else:
            values = [None if v is None or v is pd.NA or v != v else v for v in series.tolist()]
        columns[str(name)] = values
    names = list(columns)
    return [dict(zip(names, row, strict=True)) for row in zip(*columns.values(), strict=True)]


def seed_reference_data(session: Session) -> None:
    """Insert the buildings, zones, meters and irrigation programs of the demo district."""
    session.add_all(
        Building(
            building_id=b.building_id,
            name=b.name,
            building_type=b.building_type,
            floor_area_m2=b.floor_area_m2,
            design_population=b.design_population,
            description=b.description,
            is_synthetic=True,
        )
        for b in BUILDINGS
    )
    session.flush()
    session.add_all(
        Zone(
            zone_id=z.zone_id,
            building_id=z.building_id,
            name=z.name,
            kind=z.kind,
            area_m2=z.area_m2,
            design_flow_lph=z.design_flow_lph,
        )
        for z in ZONES
    )
    session.flush()
    session.add_all(
        Meter(
            meter_id=z.meter_id,
            zone_id=z.zone_id,
            resolution_l=z.meter_resolution_l,
            max_flow_lph=z.meter_max_flow_lph,
        )
        for z in ZONES
    )
    session.add_all(
        IrrigationSchedule(zone_id=p.zone_id, season=p.season, start_hour=p.start_hour, duration_h=p.duration_h)
        for p in IRRIGATION_PROGRAMS
    )


def seed_readings(engine: Engine, readings: pd.DataFrame) -> None:
    """Insert validated readings, weather and occupancy."""
    water = readings[["meter_id", "timestamp", "consumption_l", "meter_status", "irrigation_on", "cleaning_on"]]
    weather = (
        readings[["timestamp", "temperature_c", "humidity_pct"]].drop_duplicates("timestamp").assign(source="synthetic")
    )
    occupancy = (
        readings.loc[readings["occupancy"].notna(), ["building_id", "timestamp", "occupancy", "event_flag"]]
        .drop_duplicates(["building_id", "timestamp"])
        .rename(columns={"occupancy": "people"})
    )
    with session_scope(engine) as session:
        for model, frame in ((WaterReading, water), (WeatherReading, weather), (OccupancyReading, occupancy)):
            session.execute(insert(model), records(frame))
            logger.info("Inserted %s rows into %s.", f"{len(frame):,}", model.__tablename__)


def seed_events(session: Session, events: pd.DataFrame) -> None:
    """Insert the simulator's ground-truth events."""
    columns = [
        "event_id", "event_type", "building_id", "zone_id", "meter_id", "start_time", "end_time",
        "ongoing_at_end", "magnitude",
    ]  # fmt: skip
    if len(events):
        session.execute(insert(SimulatedEvent), records(events[columns]))


def set_dataset_info(session: Session, **values: str) -> None:
    """Insert or replace facts about the dataset."""
    for key, value in values.items():
        session.execute(delete(DatasetInfo).where(DatasetInfo.key == key))
        session.add(DatasetInfo(key=key, value=str(value)))
