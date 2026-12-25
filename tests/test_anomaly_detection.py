"""Known faults are added to clean simulated data. The detector has to find them, name them and explain them."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from waterwise.anomaly_detection import (
    CLASS_LABELS,
    CONFIRMED_LEAK,
    EXPLAINABLE,
    OPERATIONAL_FAULT,
    POSSIBLE_LEAK,
    SENSOR_ANOMALY,
    DetectionConfig,
    Incident,
    detect_anomalies,
    filter_probability,
)
from waterwise.anomaly_detection.whatif import leak_visibility
from waterwise.evaluation.detection import match, summarize

HOTEL, TOWER, MALL, SCHOOL, LAWN = "MTR-HTL-GR", "MTR-RSA-AP", "MTR-MAL-RT", "MTR-SCH-BL", "MTR-IRR-Z1"
START = pd.Timestamp("2026-07-20 02:00")

Frames = dict[str, pd.DataFrame]


def changed(frames: Frames, meter: str, start: pd.Timestamp, hours: int, change) -> pd.DataFrame:
    """Copy of one meter with ``change`` applied to the use in a time window."""
    frame = frames[meter].copy()
    window = (frame.index >= start) & (frame.index < start + pd.Timedelta(hours=hours))
    frame.loc[window, "consumption_l"] = change(frame.loc[window, "consumption_l"])
    return frame


def alerts_near(incidents: list[Incident], start: pd.Timestamp, hours: int) -> list[Incident]:
    """Alerts that ask for action and overlap the window."""
    end = start + pd.Timedelta(hours=hours)
    return [x for x in incidents if x.is_actionable and x.start_time < end and x.end_time > start]


def run(frame: pd.DataFrame, meter: str) -> list[Incident]:
    return detect_anomalies({meter: frame}).incidents


# ----- every required kind of problem ------------------------------------------------------------------------


def test_continuous_night_flow_is_a_possible_leak(clean_frames: Frames) -> None:
    frame = changed(clean_frames, HOTEL, START, 24 * 8, lambda use: use + 900.0)
    found = alerts_near(run(frame, HOTEL), START, 24 * 8)
    assert found, "The leak was missed."
    alert = found[0]
    assert alert.classification == POSSIBLE_LEAK
    assert alert.leak_probability is not None and alert.leak_probability > 0.8
    assert alert.abnormal_flow_lph == pytest.approx(900.0, rel=0.35)
    assert alert.detected_at - START <= pd.Timedelta(hours=48)


def test_sudden_spike_is_found_within_hours(clean_frames: Frames) -> None:
    frame = changed(clean_frames, TOWER, START, 20, lambda use: use + 6_000.0)
    found = alerts_near(run(frame, TOWER), START, 20)
    assert found and found[0].classification == POSSIBLE_LEAK
    assert found[0].detected_at - START <= pd.Timedelta(hours=6)


def test_slowly_rising_flow_is_found(clean_frames: Frames) -> None:
    hours = 24 * 25
    frame = changed(clean_frames, TOWER, START, hours, lambda use: use + np.linspace(0, 1_200, len(use)))
    found = alerts_near(run(frame, TOWER), START, hours)
    assert found and found[0].classification == POSSIBLE_LEAK


def test_irrigation_outside_the_schedule_is_an_operational_issue(clean_frames: Frames) -> None:
    frame = clean_frames[LAWN].copy()
    noon = (frame.index >= "2026-07-20") & (frame.index < "2026-07-24") & np.isin(frame.index.hour, (12, 13))
    frame.loc[noon, "consumption_l"] = 14_000.0
    found = alerts_near(run(frame, LAWN), pd.Timestamp("2026-07-20 12:00"), 96)
    assert found and found[0].classification == OPERATIONAL_FAULT
    assert "schedule" in found[0].explanation


def test_passing_irrigation_valve_is_a_possible_leak(clean_frames: Frames) -> None:
    frame = clean_frames[LAWN].copy()
    closed = (frame.index >= START) & (frame.index < START + pd.Timedelta(days=5)) & (frame["irrigation_on"] == 0)
    frame.loc[closed, "consumption_l"] += 700.0
    found = alerts_near(run(frame, LAWN), START, 120)
    assert found and found[0].classification == POSSIBLE_LEAK
    assert "valve" in (found[0].explanation + found[0].recommended_action).lower()


def test_high_use_with_few_people_is_flagged(clean_frames: Frames) -> None:
    """School holiday: nobody is there, but water runs all day."""
    start = pd.Timestamp("2026-07-19 00:00")
    frame = changed(clean_frames, SCHOOL, start, 72, lambda use: use + 1_500.0)
    assert alerts_near(run(frame, SCHOOL), start, 72)


def test_missing_data_is_a_sensor_anomaly_and_not_a_leak(clean_frames: Frames) -> None:
    frame = changed(clean_frames, TOWER, START, 30, lambda use: use * np.nan)
    found = alerts_near(run(frame, TOWER), START, 30)
    assert [x.classification for x in found] == [SENSOR_ANOMALY]
    assert found[0].leak_probability is None


def test_stuck_meter_is_a_sensor_anomaly(clean_frames: Frames) -> None:
    frame = changed(clean_frames, MALL, START, 48, lambda use: use * 0 + 1_530.0)
    found = alerts_near(run(frame, MALL), START, 48)
    assert found and found[0].classification == SENSOR_ANOMALY


def test_meter_that_drops_to_zero_is_a_sensor_anomaly(clean_frames: Frames) -> None:
    frame = changed(clean_frames, HOTEL, START, 48, lambda use: use * 0)
    found = alerts_near(run(frame, HOTEL), START, 48)
    assert found and found[0].classification == SENSOR_ANOMALY
    assert "zero" in (found[0].title + found[0].explanation).lower()


def test_stronger_irrigation_than_usual_is_flagged(clean_frames: Frames) -> None:
    frame = clean_frames[LAWN].copy()
    cycle = (frame.index >= "2026-07-20") & (frame.index < "2026-07-26") & (frame["irrigation_on"] == 1)
    frame.loc[cycle, "consumption_l"] *= 1.6
    found = alerts_near(run(frame, LAWN), pd.Timestamp("2026-07-20"), 24 * 6)
    assert found and found[0].classification == OPERATIONAL_FAULT


def test_event_with_many_people_is_explained_and_not_escalated(clean_frames: Frames) -> None:
    """More visitors than usual use more water. That is demand, not a leak."""
    frame = clean_frames[MALL].copy()
    evening = (frame.index.normalize() == pd.Timestamp("2026-07-21")) & np.isin(frame.index.hour, range(15, 23))
    people = frame.loc[evening, "occupancy"]
    per_person = frame.loc[evening, "consumption_l"] / people
    frame.loc[evening, "occupancy"] = people * 2.2
    frame.loc[evening, "consumption_l"] = per_person * people * 2.2
    incidents = run(frame, MALL)
    start = pd.Timestamp("2026-07-21 15:00")
    assert not alerts_near(incidents, start, 8)
    same_day = [x for x in incidents if x.start_time < start + pd.Timedelta(hours=8) and x.end_time > start]
    assert [x.classification for x in same_day] == [EXPLAINABLE]


# ----- explanations ------------------------------------------------------------------------------------------


def test_every_alert_is_explained(service) -> None:
    incidents = service.detection.incidents
    assert incidents
    for item in incidents:
        assert item.classification in CLASS_LABELS
        assert item.title and item.explanation and item.recommended_action and item.methods
        assert item.evidence, item.title
        assert all({"observation", "value", "normal"} <= set(row) for row in item.evidence)
        assert item.start_time < item.end_time


def test_leak_explanation_states_flow_and_volume(clean_frames: Frames) -> None:
    frame = changed(clean_frames, HOTEL, START, 24 * 8, lambda use: use + 900.0)
    alert = alerts_near(run(frame, HOTEL), START, 24 * 8)[0]
    text = alert.explanation
    assert "liters per" in text
    assert "possible" in text.lower() or "consistent with" in text.lower()
    assert "confirmed" not in alert.title.lower()


def test_data_alone_never_confirms_a_leak(service) -> None:
    assert all(x.classification != CONFIRMED_LEAK for x in service.detection.incidents)
    confirmed = [x for x in service.incidents() if x.classification == CONFIRMED_LEAK]
    assert len(confirmed) <= 1, "Only the simulated demonstration inspection confirms a leak."


# ----- edge cases --------------------------------------------------------------------------------------------


def test_clean_data_gives_almost_no_alerts(clean_frames: Frames) -> None:
    result = detect_anomalies(clean_frames)
    months = 10 * 150 / 30.4
    actionable = [x for x in result.incidents if x.is_actionable]
    assert len(actionable) / months < 0.1, [x.title for x in actionable]


def test_simultaneous_leaks_are_reported_separately(clean_frames: Frames) -> None:
    frames = {m: clean_frames[m] for m in (HOTEL, TOWER, LAWN, MALL)}
    for meter in (HOTEL, TOWER, MALL):
        frames[meter] = changed(clean_frames, meter, START, 24 * 7, lambda use: use + 1_200.0)
    found = alerts_near(detect_anomalies(frames).incidents, START, 24 * 7)
    leaking = {x.meter_id for x in found if x.classification == POSSIBLE_LEAK}
    assert leaking == {HOTEL, TOWER, MALL}


def test_missing_occupancy_does_not_stop_the_detection(clean_frames: Frames) -> None:
    frame = changed(clean_frames, TOWER, START, 24 * 8, lambda use: use + 1_200.0).assign(occupancy=np.nan)
    assert alerts_near(run(frame, TOWER), START, 24 * 8)


def test_meter_that_only_reads_zero_does_not_crash(clean_frames: Frames) -> None:
    frame = clean_frames[TOWER].assign(consumption_l=0.0)
    result = detect_anomalies({TOWER: frame})
    assert all(x.classification == SENSOR_ANOMALY for x in result.incidents if x.is_actionable)


def test_extreme_reading_does_not_hide_a_later_leak(clean_frames: Frames) -> None:
    frame = changed(clean_frames, TOWER, START, 24 * 8, lambda use: use + 1_500.0)
    frame.iloc[1_000, frame.columns.get_loc("consumption_l")] = 60_000.0
    assert alerts_near(run(frame, TOWER), START, 24 * 8)


def test_short_history_is_skipped_with_a_reason(clean_frames: Frames) -> None:
    result = detect_anomalies({TOWER: clean_frames[TOWER].iloc[:100], MALL: clean_frames[MALL].iloc[: 24 * 40]})
    assert set(result.skipped) == {TOWER}
    assert "14 days" in result.skipped[TOWER]
    assert set(result.contexts) == {MALL}


def test_no_data_gives_no_alerts() -> None:
    assert detect_anomalies({}).incidents == []


def test_results_do_not_depend_on_the_future(clean_frames: Frames) -> None:
    """What was known at noon must not change when later data arrives.

    The learning period is fixed here, because it depends on the length of the history for short datasets.
    """
    config = DetectionConfig(commissioning_days=30)
    frame = changed(clean_frames, HOTEL, START, 24 * 8, lambda use: use + 900.0)
    cut = frame.index.get_loc(START) + 60
    full = detect_anomalies({HOTEL: frame}, config, use_forest=False)
    early = detect_anomalies({HOTEL: frame.iloc[:cut]}, config, use_forest=False)
    np.testing.assert_allclose(
        full.contexts[HOTEL].leak_probability[:cut], early.contexts[HOTEL].leak_probability, equal_nan=True
    )
    np.testing.assert_allclose(full.contexts[HOTEL].expected[:cut], early.contexts[HOTEL].expected)
    assert [x.detected_at for x in full.incidents if x.last < cut - 40] == [
        x.detected_at for x in early.incidents if x.last < cut - 40
    ]


# ----- probability filter ------------------------------------------------------------------------------------


def test_probability_rises_with_evidence_and_stays_a_probability() -> None:
    nights, scatter = 200, np.full(200, 100.0)
    quiet = filter_probability(np.random.default_rng(0).normal(0, 100, nights), scatter)
    leaking = filter_probability(np.full(nights, 700.0), scatter)
    for values in (quiet, leaking):
        assert ((values >= 0) & (values <= 1)).all()
    assert leaking[-1] > 0.95
    assert quiet[-1] < 0.05


def test_unknown_hours_neither_accuse_nor_acquit() -> None:
    values = np.full(50, np.nan)
    result = filter_probability(values, np.full(50, 100.0), initial=0.5)
    assert (np.diff(result) <= 1e-9).all() or np.ptp(result) < 0.5
    assert np.isfinite(result).all()


def test_larger_leaks_are_easier_to_see(service) -> None:
    context = service.detection.contexts["MTR-RSA-AP"]
    small, large = leak_visibility(context, 80.0), leak_visibility(context, 1_500.0)
    assert large.after_last_night > small.after_last_night
    assert large.nights_until_likely is not None and large.nights_until_likely <= 3


# ----- scoring -----------------------------------------------------------------------------------------------


def test_detector_quality_on_the_small_dataset(service, dataset) -> None:
    """A loose lower limit that catches regressions. The published numbers come from the evaluation script."""
    index = {m: c.index for m, c in service.detection.contexts.items()}
    result = summarize([match(service.detection.incidents, dataset.events, index)])
    assert result["recall"] >= 0.75
    assert result["precision"] >= 0.70


def test_scoring_counts_misses_and_false_alerts(service, dataset) -> None:
    index = {m: c.index for m, c in service.detection.contexts.items()}
    nothing = summarize([match([], dataset.events, index)])
    assert nothing["recall"] == 0.0
    assert nothing["alerts"] == 0
    no_events = summarize([match(service.detection.incidents, dataset.events.iloc[:0], index)])
    assert no_events["false_alerts"] == no_events["alerts"]
