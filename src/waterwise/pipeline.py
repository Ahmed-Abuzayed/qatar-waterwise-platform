"""End-to-end initialization: from generated CSV files to a populated database with trained models."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable

import pandas as pd

from .anomaly_detection.incidents import POSSIBLE_LEAK, Incident
from .config import Settings, get_settings
from .data import (
    SimulationConfig,
    generate_dataset,
    load_events_csv,
    load_readings_csv,
    save_dataset,
    validate_readings,
)
from .data.io import EVENTS_FILE, READINGS_FILE, simulation_seed, split_by_meter
from .database import create_schema, get_engine, results, seed, session_scope
from .forecasting.features import HORIZONS
from .forecasting.intervals import DEFAULT_LEVEL
from .forecasting.service import DISTRICT, ForecastService
from .service import ARTIFACT_FILE, Artifacts, WaterWise

logger = logging.getLogger(__name__)

DATASET_LABEL = "Doha Mixed-Use District (synthetic)"
Progress = Callable[[str, float], None]


def initialize_database(
    settings: Settings | None = None,
    *,
    simulation: SimulationConfig | None = None,
    progress: Progress | None = None,
) -> WaterWise:
    """Create the schema, load the demonstration data, train the models and store all results.

    Generates the dataset first if the raw files do not exist.

    Args:
        settings: Paths, database address and seed.
        simulation: Settings of the generator if the raw files do not exist yet. The default is one year with
            the scripted events and the seed from ``settings``.
        progress: Called with a message and the finished share (0 to 1) before each step.

    Returns:
        A service that is ready to use.
    """
    settings = settings or get_settings()

    def step(message: str, share: float) -> None:
        logger.info(message)
        if progress is not None:
            progress(message, share)

    readings_path = settings.raw_dir / READINGS_FILE
    if not readings_path.is_file():
        step("Generating the synthetic dataset", 0.02)
        save_dataset(generate_dataset(simulation or SimulationConfig(seed=settings.seed)), settings.raw_dir)

    step("Loading and validating readings", 0.05)
    readings, report = validate_readings(load_readings_csv(readings_path))
    events = load_events_csv(settings.raw_dir / EVENTS_FILE)

    step("Creating the database", 0.10)
    engine = get_engine(settings.database_url)
    dataset_id = uuid.uuid4().hex
    create_schema(engine, reset=True)
    with session_scope(engine) as session:
        seed.seed_reference_data(session)
    seed.seed_readings(engine, readings)
    with session_scope(engine) as session:
        seed.seed_events(session, events)
        seed.set_dataset_info(
            session,
            label=DATASET_LABEL,
            dataset_id=dataset_id,
            seed=simulation_seed(settings.raw_dir),
            rows=str(report.rows_out),
            status="loading",
        )

    step("Looking for leaks and training the models (up to a minute)", 0.30)
    frames = split_by_meter(readings)
    artifacts = Artifacts.build(dataset_id, frames)
    artifacts.save(settings.processed_dir / ARTIFACT_FILE)

    step("Storing alerts and forecasts", 0.80)
    with session_scope(engine) as session:
        results.store_anomalies(session, artifacts.detection.incidents)
        _add_demo_inspection(session, artifacts.detection.incidents)
        store_forecasts(session, artifacts.forecaster, frames)
        seed.set_dataset_info(session, status="ready")

    step("Optimizing the district and ranking actions", 0.90)
    service = WaterWise(settings)
    service.frames = frames
    service.artifacts = artifacts
    analysis = service.analyze()
    with session_scope(engine) as session:
        results.store_analysis(session, analysis, run_id="default", label="Default scenario")
        results.store_recommendations(session, service.recommendations())
    step("Database ready", 1.0)
    return service


def _add_demo_inspection(session, incidents: list[Incident]) -> None:
    """Confirm the largest past leak alert, so that the demonstration shows a confirmed leak.

    The entry is marked as simulated. No real inspection took place.
    """
    past = [x for x in incidents if x.classification == POSSIBLE_LEAK and x.status == "resolved"]
    if not past:
        return
    largest = max(past, key=lambda x: x.abnormal_total_l)
    results.record_inspection(
        session,
        largest.anomaly_id,
        results.LEAK_CONFIRMED,
        inspected_at=(largest.end_time - pd.Timedelta(hours=1)).to_pydatetime(),
        inspector="Demo inspector (simulated)",
        note="Simulated inspection. It shows how a site visit turns a possible leak into a confirmed one.",
        is_simulated=True,
    )


def store_forecasts(session, forecaster: ForecastService, frames: dict[str, pd.DataFrame]) -> None:
    """Store the current forecasts for the district and every building and meter."""
    origin = max(frame.index[-1] for frame in frames.values())
    scopes = [("district", DISTRICT)]
    scopes += [("building", b) for b in sorted(set(forecaster.meter_to_building.values()))]
    scopes += [("meter", m) for m in sorted(forecaster.meter_to_building)]
    for horizon in HORIZONS:
        for scope, scope_id in scopes:
            table = forecaster.forecast(
                frames, horizon, scope=scope, scope_id=None if scope == "district" else scope_id
            )
            results.store_forecast(
                session,
                table,
                scope=scope,
                scope_id=scope_id,
                horizon=horizon,
                model=forecaster.champions[horizon],
                origin=origin,
                level=DEFAULT_LEVEL,
            )
