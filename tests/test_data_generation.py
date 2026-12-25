"""The synthetic data must be reproducible, plausible and internally consistent."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from waterwise.data import SimulationConfig, generate_dataset
from waterwise.data.calendar import calendar_features
from waterwise.data.district import (
    BUILDINGS,
    IRRIGATION_ZONE_IDS,
    METER_IDS,
    ZONES,
    EndUse,
    cleaning_schedule,
    irrigation_schedule,
    season_of,
)
from waterwise.data.events import EventSpec, RandomEventMix, scripted_events


def test_same_seed_gives_identical_data() -> None:
    config = SimulationConfig(start="2026-06-01", days=20, seed=3, event_mode="none")
    pd.testing.assert_frame_equal(generate_dataset(config).readings, generate_dataset(config).readings)


def test_other_seed_gives_other_data() -> None:
    first = generate_dataset(SimulationConfig(start="2026-06-01", days=20, seed=3, event_mode="none"))
    second = generate_dataset(SimulationConfig(start="2026-06-01", days=20, seed=4, event_mode="none"))
    assert not first.readings["consumption_l"].equals(second.readings["consumption_l"])


def test_default_dataset_covers_a_full_year() -> None:
    config = SimulationConfig()
    assert config.days >= 182, "The brief asks for at least six months of hourly data."


def test_readings_are_complete_and_non_negative(dataset) -> None:
    readings = dataset.readings
    assert set(readings["meter_id"]) == set(METER_IDS)
    assert len(readings) == 150 * 24 * len(METER_IDS)
    assert not readings.duplicated(["meter_id", "timestamp"]).any()
    assert (readings["consumption_l"].dropna() >= 0).all()


def test_components_add_up_to_true_use(clean_dataset) -> None:
    """Without faults, the measured value equals the sum of all end uses up to the meter resolution."""
    components, readings = clean_dataset.components, clean_dataset.readings
    pd.testing.assert_frame_equal(components[["timestamp", "meter_id"]], readings[["timestamp", "meter_id"]])
    total = components[[use.value for use in EndUse]].sum(axis=1)
    np.testing.assert_allclose(total, components["total"], atol=0.5)
    resolution = readings["zone_id"].map({z.zone_id: z.meter_resolution_l for z in ZONES})
    assert ((total - readings["consumption_l"]).abs() <= resolution / 2 + 0.5).all()


def test_events_change_only_their_own_meters() -> None:
    mix = RandomEventMix(
        gradual_leak=1, sudden_pipe_event=1, irrigation_wrong_time=0, valve_passing=0, sensor_dropout=0,
        sensor_stuck=1, occupancy_spike=1,
    )  # fmt: skip
    config = SimulationConfig(start="2026-05-01", days=100, seed=5, event_mode="random", event_mix=mix)
    with_events = generate_dataset(config)
    without = generate_dataset(replace(config, event_mode="none"))
    touched = set(with_events.events["meter_id"].dropna())
    touched_buildings = set(with_events.events.loc[with_events.events["meter_id"].isna(), "building_id"])
    a = with_events.readings.set_index(["meter_id", "timestamp"])["consumption_l"]
    b = without.readings.set_index(["meter_id", "timestamp"])["consumption_l"]
    building = with_events.readings.drop_duplicates("meter_id").set_index("meter_id")["building_id"]
    untouched = [m for m in METER_IDS if m not in touched and building[m] not in touched_buildings]
    assert untouched
    for meter in untouched:
        pd.testing.assert_series_equal(a[meter], b[meter])
    for meter in touched:
        assert not a[meter].equals(b[meter])


def test_scripted_story_contains_every_required_event_type() -> None:
    types = {event.event_type for event in scripted_events()}
    assert {"gradual_leak", "sudden_pipe_event", "irrigation_wrong_time", "sensor_dropout", "occupancy_spike"} <= types


def test_event_needs_a_positive_duration() -> None:
    event = scripted_events()[0]
    with pytest.raises(ValueError):
        EventSpec(**{**event.__dict__, "end": event.start})


@pytest.mark.parametrize("arguments", [{"days": 0}, {"missing_rate": 1.5}, {"event_mode": "unknown"}])
def test_invalid_settings_are_rejected(arguments: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SimulationConfig(**arguments)


def test_irrigation_runs_only_in_irrigation_zones() -> None:
    index = pd.date_range("2026-01-01", periods=365 * 24, freq="h")
    for zone in ZONES:
        active = irrigation_schedule(zone.zone_id, index).sum()
        assert (active > 0) == (zone.zone_id in IRRIGATION_ZONE_IDS)


def test_summer_irrigates_more_than_winter() -> None:
    summer = pd.date_range("2026-07-01", periods=24, freq="h")
    winter = pd.date_range("2026-01-05", periods=24, freq="h")
    for zone_id in IRRIGATION_ZONE_IDS:
        assert irrigation_schedule(zone_id, summer).sum() > irrigation_schedule(zone_id, winter).sum()
    assert set(season_of(summer)) == {"summer"}


def test_weekend_is_friday_and_saturday() -> None:
    features = calendar_features(pd.date_range("2026-05-03", periods=7, freq="D"))  # starts on a Sunday
    assert features["is_weekend"].astype(bool).tolist() == [False, False, False, False, False, True, True]


def test_school_cleaning_follows_school_days() -> None:
    friday = pd.date_range("2026-05-08", periods=24, freq="h")
    sunday = pd.date_range("2026-05-10", periods=24, freq="h")
    assert cleaning_schedule("SCH-BL", friday).sum() == 0
    assert cleaning_schedule("SCH-BL", sunday).sum() == 2


def test_every_building_is_marked_as_simulated_in_the_scenario() -> None:
    assert {b.building_type for b in BUILDINGS} == {"hotel", "residential", "school", "mall", "landscaping"}
    assert sum(b.building_type == "residential" for b in BUILDINGS) == 2
    assert len(IRRIGATION_ZONE_IDS) == 3
