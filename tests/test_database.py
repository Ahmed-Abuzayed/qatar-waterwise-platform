"""Schema rules, stored results and queries."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from waterwise.data.validation import STANDARD_COLUMNS
from waterwise.database import create_schema, is_ready, queries, results, seed
from waterwise.database.models import (
    Anomaly,
    Base,
    Building,
    BuildingUtility,
    ConservationRecommendation,
    Forecast,
    GameTheoryResult,
    Meter,
    OptimizationRun,
    SavingsAllocation,
    WaterReading,
    Zone,
)

REQUIRED_TABLES = {
    "buildings", "zones", "meters", "water_readings", "weather_readings", "occupancy_readings",
    "irrigation_schedules", "anomalies", "forecasts", "conservation_recommendations", "optimization_runs",
    "game_theory_results", "building_utilities", "savings_allocations", "evaluation_runs",
}  # fmt: skip


@pytest.fixture
def session() -> Session:
    """Empty in-memory database with reference data and enforced foreign keys."""
    engine = create_engine("sqlite://")
    event.listen(engine, "connect", lambda connection, _: connection.execute("PRAGMA foreign_keys=ON"))
    create_schema(engine)
    with Session(engine) as session:
        seed.seed_reference_data(session)
        session.commit()
        yield session


def _anomaly(**changes: object) -> Anomaly:
    values: dict[str, object] = {
        "anomaly_id": "ANM-1",
        "meter_id": "MTR-HTL-GR",
        "zone_id": "HTL-GR",
        "building_id": "HTL-01",
        "classification": "possible_leak",
        "cause": "continuous_flow",
        "severity": "high",
        "status": "active",
        "start_time": datetime(2026, 1, 1, 1),
        "detected_at": datetime(2026, 1, 1, 4),
        "end_time": datetime(2026, 1, 2),
        "duration_h": 23.0,
        "leak_probability": 0.9,
        "title": "Possible leak: continuous flow in Guest rooms",
        "explanation": "Test",
    }
    return Anomaly(**{**values, **changes})


def test_all_required_tables_exist() -> None:
    assert set(Base.metadata.tables) >= REQUIRED_TABLES


def test_reference_data_is_complete(session: Session) -> None:
    assert session.scalar(select(func.count()).select_from(Building)) == 6
    assert session.scalar(select(func.count()).select_from(Zone)) == 10
    assert session.scalar(select(func.count()).select_from(Meter)) == 10


def test_foreign_keys_are_enforced(session: Session) -> None:
    session.add(WaterReading(meter_id="UNKNOWN", timestamp=datetime(2026, 1, 1), consumption_l=1.0))
    with pytest.raises(IntegrityError):
        session.flush()


def test_duplicate_reading_is_rejected(session: Session) -> None:
    for _ in range(2):
        session.add(WaterReading(meter_id="MTR-HTL-GR", timestamp=datetime(2026, 1, 1), consumption_l=1.0))
    with pytest.raises(IntegrityError):
        session.flush()


def test_negative_consumption_is_rejected(session: Session) -> None:
    session.add(WaterReading(meter_id="MTR-HTL-GR", timestamp=datetime(2026, 1, 1), consumption_l=-1.0))
    with pytest.raises(IntegrityError):
        session.flush()


@pytest.mark.parametrize(
    "change", [{"classification": "sure_leak"}, {"leak_probability": 1.4}, {"severity": "extreme"}]
)
def test_invalid_alerts_are_rejected(session: Session, change: dict[str, object]) -> None:
    session.add(_anomaly(**change))
    with pytest.raises(IntegrityError):
        session.flush()


def test_only_an_inspection_confirms_a_leak(session: Session) -> None:
    session.add(_anomaly())
    session.flush()
    alert = results.record_inspection(
        session, "ANM-1", results.LEAK_CONFIRMED, inspected_at=datetime(2026, 1, 3), inspector="Tester"
    )
    assert alert.classification == "confirmed_leak"
    assert alert.title.startswith("Confirmed leak")
    found = results.inspected_alerts(session)["ANM-1"]
    assert (found["classification"], found["status"], found["leak_probability"]) == ("confirmed_leak", "active", 1.0)


def test_inspection_without_finding_closes_the_alert(session: Session) -> None:
    session.add(_anomaly())
    session.flush()
    alert = results.record_inspection(session, "ANM-1", results.NO_LEAK_FOUND, inspected_at=datetime(2026, 1, 3))
    assert (alert.classification, alert.status) == ("possible_leak", "resolved")


def test_inspection_errors_are_clear(session: Session) -> None:
    session.add(_anomaly(classification="sensor_anomaly", cause="data_gap", leak_probability=None))
    session.flush()
    moment = datetime(2026, 1, 3)
    with pytest.raises(LookupError, match="does not exist"):
        results.record_inspection(session, "NOPE", results.LEAK_CONFIRMED, inspected_at=moment)
    with pytest.raises(ValueError, match="Only possible leaks"):
        results.record_inspection(session, "ANM-1", results.LEAK_CONFIRMED, inspected_at=moment)
    with pytest.raises(ValueError, match="outcome"):
        results.record_inspection(session, "ANM-1", "maybe", inspected_at=moment)


def test_empty_database_is_not_ready() -> None:
    assert not is_ready(create_engine("sqlite://"))


def test_readings_survive_the_round_trip(service, frames) -> None:
    stored = queries.load_readings(service.engine, meter_id="MTR-MAL-RT")
    assert list(stored.columns) == list(STANDARD_COLUMNS)
    expected = frames["MTR-MAL-RT"]
    pd.testing.assert_series_equal(
        stored["consumption_l"], expected["consumption_l"].reset_index(drop=True), check_names=False
    )


def test_reading_filters_and_paging(service) -> None:
    start, end = datetime(2026, 5, 1), datetime(2026, 5, 1, 23)
    day = queries.load_readings(service.engine, building_id="HTL-01", start=start, end=end)
    assert len(day) == 2 * 24
    page = queries.load_readings(service.engine, building_id="HTL-01", start=start, end=end, limit=10, offset=40)
    pd.testing.assert_frame_equal(page.reset_index(drop=True), day.iloc[40:48].reset_index(drop=True))


def test_initialization_fills_every_result_table(service) -> None:
    with Session(service.engine) as session:
        for model in (
            Anomaly, Forecast, ConservationRecommendation, OptimizationRun, GameTheoryResult, BuildingUtility,
            SavingsAllocation,
        ):  # fmt: skip
            assert session.scalar(select(func.count()).select_from(model)) > 0, model.__tablename__


def test_example_queries_return_data(service) -> None:
    start, end = service.period
    assert len(queries.daily_use_by_building(service.engine, start, start + pd.Timedelta(days=2))) > 0
    night = queries.night_flow_by_meter(service.engine, start, end)
    assert len(night) == 10
    assert set(queries.missing_share_by_meter(service.engine, start, end).columns) == {"meter_id", "missing_share"}
    assert "alerts" in queries.open_alerts_by_class(service.engine)
