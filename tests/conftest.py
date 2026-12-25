"""Shared fixtures. Everything uses small synthetic datasets with fixed seeds."""

from __future__ import annotations

import os
from collections.abc import Iterator

# Small matrices are faster on one thread.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from waterwise.api.app import create_app
from waterwise.config import Settings
from waterwise.data import SimulatedDataset, SimulationConfig, generate_dataset, split_by_meter, validate_readings
from waterwise.data.events import RandomEventMix
from waterwise.pipeline import initialize_database
from waterwise.service import WaterWise

# The tests use the default settings, even if the shell or a .env file sets others. An empty value means "default".
for _name in ("DATA_DIR", "DATABASE_URL", "SEED", "LOG_LEVEL", "WATER_PRICE", "ENERGY_PRICE"):
    os.environ[f"WATERWISE_{_name}"] = ""

SMALL_MIX = RandomEventMix(
    gradual_leak=2,
    sudden_pipe_event=2,
    irrigation_wrong_time=1,
    valve_passing=1,
    sensor_dropout=1,
    sensor_stuck=1,
    occupancy_spike=2,
)
SMALL_CONFIG = SimulationConfig(start="2026-04-01", days=150, seed=11, event_mode="random", event_mix=SMALL_MIX)


@pytest.fixture(autouse=True)
def settings_stay_the_same() -> Iterator[None]:
    """A setting that one test leaves behind would change the results of the next tests."""

    def current() -> dict[str, str]:
        return {name: value for name, value in os.environ.items() if name.startswith("WATERWISE_")}

    before = current()
    yield
    assert current() == before


@pytest.fixture(scope="session")
def dataset() -> SimulatedDataset:
    """150 days with a few known events."""
    return generate_dataset(SMALL_CONFIG)


@pytest.fixture(scope="session")
def clean_dataset() -> SimulatedDataset:
    """150 days without any event or missing reading."""
    return generate_dataset(
        SimulationConfig(start="2026-04-01", days=150, seed=12, event_mode="none", missing_rate=0.0)
    )


@pytest.fixture(scope="session")
def frames(dataset: SimulatedDataset) -> dict[str, pd.DataFrame]:
    """Validated readings per meter."""
    readings, _ = validate_readings(dataset.readings)
    return split_by_meter(readings)


@pytest.fixture(scope="session")
def clean_frames(clean_dataset: SimulatedDataset) -> dict[str, pd.DataFrame]:
    """Validated readings per meter without events."""
    readings, _ = validate_readings(clean_dataset.readings)
    return split_by_meter(readings)


@pytest.fixture(scope="session")
def service(tmp_path_factory: pytest.TempPathFactory) -> WaterWise:
    """A complete, initialized installation in a temporary folder."""
    folder = tmp_path_factory.mktemp("installation")
    settings = Settings(data_dir=folder, database_url=f"sqlite:///{folder / 'test.db'}", seed=11)
    return initialize_database(settings, simulation=SMALL_CONFIG)


@pytest.fixture(scope="session")
def client(service: WaterWise) -> TestClient:
    """API client connected to the temporary installation."""
    return TestClient(create_app(service), raise_server_exceptions=False)


@pytest.fixture
def hourly_index() -> pd.DatetimeIndex:
    """Ten days of hourly timestamps."""
    return pd.date_range("2026-01-05", periods=240, freq="h")


@pytest.fixture
def raw_readings(hourly_index: pd.DatetimeIndex) -> pd.DataFrame:
    """A minimal valid upload with one meter."""
    hour = hourly_index.hour.to_numpy()
    return pd.DataFrame({"timestamp": hourly_index, "consumption_l": 500 + 300 * np.sin(hour / 24 * 2 * np.pi)})
