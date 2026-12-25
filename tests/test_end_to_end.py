"""The complete path from raw files to an inspected leak, using the same service as the dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scripts import generate_demo_data
from scripts import initialize_database as script

from tests.conftest import SMALL_CONFIG
from waterwise.anomaly_detection import CONFIRMED_LEAK, POSSIBLE_LEAK
from waterwise.config import PROJECT_ROOT, Settings
from waterwise.database import DatabaseNotReadyError, queries, results
from waterwise.optimization.scenario import Scenario
from waterwise.pipeline import initialize_database
from waterwise.service import WaterWise


def test_saved_models_are_reused(service: WaterWise, monkeypatch) -> None:
    """A second start must read the models from disk instead of training again."""
    from waterwise import service as module

    def fail(*_: object, **__: object) -> None:
        raise AssertionError("The models were trained again.")

    monkeypatch.setattr(module.Artifacts, "build", fail)
    again = WaterWise(service.settings)
    assert again.artifacts.dataset_id == service.artifacts.dataset_id
    first, second = service.analyze(), again.analyze()
    assert first.result.price_of_anarchy == pytest.approx(second.result.price_of_anarchy)


def test_command_can_keep_an_existing_database(service: WaterWise, tmp_path, monkeypatch) -> None:
    """The containers use this option, so that a restart does not delete recorded inspections."""
    built: list[Settings] = []
    monkeypatch.setattr(script, "initialize_database", built.append)
    monkeypatch.setattr(script, "get_settings", lambda: service.settings)
    script.main(["--if-missing"])
    assert not built
    script.main([])
    assert built == [service.settings]

    empty = Settings(data_dir=tmp_path, database_url=f"sqlite:///{tmp_path / 'new.db'}")
    monkeypatch.setattr(script, "get_settings", lambda: empty)
    script.main(["--if-missing"])
    assert built == [service.settings, empty]


def test_another_seed_does_not_change_the_example_files(tmp_path, monkeypatch) -> None:
    """The examples for the upload page are part of the repository and come from the default dataset."""
    monkeypatch.setattr(generate_demo_data, "get_settings", lambda: Settings(data_dir=tmp_path))
    generate_demo_data.main(["--seed", "7"])
    assert (tmp_path / "raw" / "readings.csv").is_file()
    assert not (tmp_path / "sample").exists()

    generate_demo_data.main([])
    new, committed = (
        pd.read_csv(folder / "upload_example.csv") for folder in (tmp_path / "sample", PROJECT_ROOT / "data" / "sample")
    )
    # Other processors may round a few readings to the next 10 liters.
    pd.testing.assert_frame_equal(new, committed, rtol=0, atol=10)


def test_missing_database_gives_instructions(tmp_path) -> None:
    empty = WaterWise(Settings(data_dir=tmp_path, database_url=f"sqlite:///{tmp_path / 'none.db'}"))
    assert not empty.ready()
    with pytest.raises(DatabaseNotReadyError, match=r"initialize_database\.py"):
        _ = empty.frames


def test_whole_story_on_a_fresh_installation(tmp_path) -> None:
    """Data, detection, inspection, recommendation and optimization on one new database."""
    settings = Settings(data_dir=tmp_path, database_url=f"sqlite:///{tmp_path / 'story.db'}", seed=5)
    messages: list[str] = []
    service = initialize_database(settings, simulation=SMALL_CONFIG, progress=lambda text, _: messages.append(text))
    assert messages[-1] == "Database ready"
    assert service.info["seed"] == str(SMALL_CONFIG.seed) != str(settings.seed)

    # Alerts are stored exactly as they were detected, apart from the one simulated inspection.
    stored = queries.load_anomalies(service.engine)
    assert len(stored) == len(service.detection.incidents)

    # A person inspects a possible leak and confirms it.
    leak = next(x for x in service.incidents() if x.classification == POSSIBLE_LEAK)
    service.record_inspection(leak.anomaly_id, results.LEAK_CONFIRMED, inspector="Test team", note="Broken pipe")
    updated = next(x for x in service.incidents() if x.anomaly_id == leak.anomaly_id)
    assert updated.classification == CONFIRMED_LEAK
    assert updated.title.startswith("Confirmed leak")
    record = service.inspections()[leak.anomaly_id]
    assert (record.outcome, record.inspector, record.note) == (results.LEAK_CONFIRMED, "Test team", "Broken pipe")

    # A wrong entry can be taken back, and a visit without a finding closes the alert.
    service.undo_inspection(leak.anomaly_id)
    assert leak.anomaly_id not in service.inspections()
    assert next(x for x in service.incidents() if x.anomaly_id == leak.anomaly_id) == leak
    service.record_inspection(leak.anomaly_id, results.NO_LEAK_FOUND)
    closed = next(x for x in service.incidents() if x.anomaly_id == leak.anomaly_id)
    assert (closed.classification, closed.status) == (POSSIBLE_LEAK, "resolved")
    with pytest.raises(LookupError, match="does not exist"):
        service.undo_inspection("NOPE")

    # The scenario simulator reacts to its inputs, and the optimizer improves every scenario.
    for scenario in (Scenario(), Scenario(temperature_offset_c=5, visitors=1_500, peak_limit_m3h=36)):
        analysis = service.analyze(scenario)
        assert analysis.result["centralized"].social_cost < analysis.result["current"].social_cost
        assert service.recommendations(scenario)


def test_results_are_cached(service: WaterWise) -> None:
    assert service.analyze(Scenario(visitors=77)) is service.analyze(Scenario(visitors=77))


def test_leak_check_for_the_simulator(service: WaterWise) -> None:
    check = service.leak_check("RSA-AP", 2_000.0)
    assert len(check.by_night) == 14
    assert np.all((check.by_night >= 0) & (check.by_night <= 1))


def test_period_matches_the_simulation(service: WaterWise) -> None:
    first, last = service.period
    assert first == pd.Timestamp(SMALL_CONFIG.start)
    assert last - first == pd.Timedelta(hours=24 * SMALL_CONFIG.days - 1)
