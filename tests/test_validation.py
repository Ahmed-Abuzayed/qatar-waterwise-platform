"""Uploaded data is often messy. Problems must be repaired visibly or rejected with a clear message."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from waterwise.data import DataValidationError, read_upload, validate_readings
from waterwise.data.district import ZONE_BY_METER
from waterwise.data.io import causal_fill
from waterwise.data.validation import STANDARD_COLUMNS


def test_minimal_file_is_accepted(raw_readings: pd.DataFrame) -> None:
    clean, report = validate_readings(raw_readings)
    assert list(clean.columns) == list(STANDARD_COLUMNS)
    assert report.rows_out == len(raw_readings)
    assert report.meters == 1


def test_missing_readings_stay_missing(raw_readings: pd.DataFrame) -> None:
    """Gaps must not be filled silently, because a filled value is not a measurement."""
    raw_readings.loc[20:25, "consumption_l"] = np.nan
    clean, _ = validate_readings(raw_readings)
    assert clean["consumption_l"].isna().sum() == 6
    assert (clean.loc[clean["consumption_l"].isna(), "meter_status"] == "missing").all()


def test_missing_rows_are_added_as_gaps(raw_readings: pd.DataFrame) -> None:
    clean, _ = validate_readings(raw_readings.drop(index=range(50, 60)))
    assert len(clean) == len(raw_readings)
    assert clean["consumption_l"].isna().sum() == 10


def test_exact_duplicates_are_removed(raw_readings: pd.DataFrame) -> None:
    clean, report = validate_readings(pd.concat([raw_readings, raw_readings.iloc[:5]]))
    assert len(clean) == len(raw_readings)
    assert not clean.duplicated(["meter_id", "timestamp"]).any()
    assert any("duplicate" in issue.code for issue in report.issues)


def test_conflicting_duplicates_are_reported(raw_readings: pd.DataFrame) -> None:
    conflict = raw_readings.iloc[[7]].assign(consumption_l=9_999.0)
    clean, report = validate_readings(pd.concat([raw_readings, conflict]))
    assert len(clean) == len(raw_readings)
    assert report.warnings, "A conflicting value needs the user's attention."


def test_negative_values_become_missing(raw_readings: pd.DataFrame) -> None:
    raw_readings.loc[3, "consumption_l"] = -40.0
    clean, report = validate_readings(raw_readings)
    assert np.isnan(clean["consumption_l"].iloc[3])
    assert report.warnings


def test_zero_consumption_is_kept(raw_readings: pd.DataFrame) -> None:
    raw_readings["consumption_l"] = 0.0
    clean, _ = validate_readings(raw_readings)
    assert (clean["consumption_l"] == 0).all()


def test_physically_impossible_value_becomes_missing(raw_readings: pd.DataFrame) -> None:
    raw_readings.loc[100, "consumption_l"] = 1e9
    clean, report = validate_readings(raw_readings)
    assert report.count("above_meter_capacity") == 1
    assert np.isnan(clean["consumption_l"].iloc[100])
    assert clean["meter_status"].iloc[100] == "invalid"


def test_known_meter_uses_its_own_capacity(raw_readings: pd.DataFrame) -> None:
    capacity = ZONE_BY_METER["MTR-HTL-GR"].meter_max_flow_lph
    raw_readings.loc[100, "consumption_l"] = capacity * 1.01
    clean, _ = validate_readings(raw_readings.assign(meter_id="MTR-HTL-GR"))
    assert np.isnan(clean["consumption_l"].iloc[100])


def test_extreme_but_possible_value_is_kept_with_a_warning(raw_readings: pd.DataFrame) -> None:
    """A burst pipe also looks extreme, so the value must not disappear."""
    raw_readings.loc[100, "consumption_l"] = 60_000.0
    clean, report = validate_readings(raw_readings)
    assert report.count("extreme_value") == 1
    assert clean["consumption_l"].iloc[100] == 60_000.0


def test_invalid_dates_are_dropped_with_a_warning(raw_readings: pd.DataFrame) -> None:
    raw = raw_readings.astype({"timestamp": str})
    raw.loc[4, "timestamp"] = "2026-13-45 99:00"
    clean, report = validate_readings(raw)
    assert report.warnings
    assert len(clean) == len(raw_readings), "The hour stays in the table as a gap."
    assert clean["consumption_l"].isna().sum() == 1


def test_only_invalid_dates_are_rejected() -> None:
    raw = pd.DataFrame({"timestamp": ["never", "soon"], "consumption_l": [1, 2]})
    with pytest.raises(DataValidationError):
        validate_readings(raw)


def test_missing_consumption_column_is_rejected(raw_readings: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError, match="consumption"):
        validate_readings(raw_readings.drop(columns="consumption_l"))


def test_no_occupancy_data_is_allowed(raw_readings: pd.DataFrame) -> None:
    clean, _ = validate_readings(raw_readings)
    assert clean["occupancy"].isna().all()


def test_cubic_meters_are_converted(raw_readings: pd.DataFrame) -> None:
    raw = raw_readings.rename(columns={"consumption_l": "m3"}).assign(m3=lambda d: d["m3"] / 1000)
    clean, _ = validate_readings(raw)
    np.testing.assert_allclose(clean["consumption_l"], raw_readings["consumption_l"])


@pytest.mark.parametrize("name", ["liters", "litres", "Consumption", "water_l"])
def test_common_column_names_are_understood(raw_readings: pd.DataFrame, name: str) -> None:
    clean, _ = validate_readings(raw_readings.rename(columns={"consumption_l": name}))
    assert clean["consumption_l"].notna().all()


@pytest.mark.parametrize("content", [b"", b"   \n  ", b"\x00\x01\x02\x03"])
def test_empty_or_binary_uploads_are_rejected(content: bytes) -> None:
    with pytest.raises(DataValidationError):
        read_upload(content)


def test_header_without_rows_is_rejected() -> None:
    with pytest.raises(DataValidationError):
        read_upload(b"timestamp,consumption_l\n")


@pytest.mark.parametrize("delimiter", [",", ";", "\t"])
def test_delimiters_are_detected(raw_readings: pd.DataFrame, delimiter: str) -> None:
    content = raw_readings.to_csv(index=False, sep=delimiter).encode()
    clean, _ = read_upload(content)
    assert len(clean) == len(raw_readings)


def test_causal_fill_never_uses_the_future() -> None:
    values = np.arange(400, dtype=float)
    values[200:210] = np.nan
    changed = values.copy()
    changed[210:] = 1e6
    np.testing.assert_array_equal(causal_fill(values)[:210], causal_fill(changed)[:210])


def test_quarter_hour_data_is_summed_to_hours() -> None:
    index = pd.date_range("2026-01-05", periods=4 * 24, freq="15min")
    clean, report = validate_readings(pd.DataFrame({"timestamp": index, "consumption_l": 25.0}))
    assert len(clean) == 24
    assert (clean["consumption_l"] == 100.0).all()
    assert any(issue.code == "resampled" for issue in report.issues)


def test_daily_data_is_refused_with_a_reason() -> None:
    index = pd.date_range("2026-01-05", periods=30, freq="D")
    with pytest.raises(DataValidationError, match="Hourly"):
        validate_readings(pd.DataFrame({"timestamp": index, "consumption_l": 25.0}))


def test_day_first_dates_are_understood(raw_readings: pd.DataFrame) -> None:
    raw = raw_readings.assign(timestamp=raw_readings["timestamp"].dt.strftime("%d/%m/%Y %H:%M"))
    clean, _ = validate_readings(raw)
    assert clean["timestamp"].tolist() == raw_readings["timestamp"].tolist()


def test_utc_timestamps_become_local_time(raw_readings: pd.DataFrame) -> None:
    raw = raw_readings.assign(timestamp=raw_readings["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    clean, _ = validate_readings(raw)
    assert clean["timestamp"].iloc[0] == raw_readings["timestamp"].iloc[0] + pd.Timedelta(hours=3)


def test_words_for_on_and_off_are_understood(raw_readings: pd.DataFrame) -> None:
    raw = raw_readings.assign(irrigation=["yes", "no"] * 120, cleaning=[True, False] * 120)
    clean, _ = validate_readings(raw)
    assert clean["irrigation_on"].tolist() == [1, 0] * 120
    assert clean["cleaning_on"].tolist() == [1, 0] * 120


def test_implausible_drivers_become_missing(raw_readings: pd.DataFrame) -> None:
    raw = raw_readings.assign(occupancy=100.0, temperature_c=30.0)
    raw.loc[10:20, "occupancy"], raw.loc[10:20, "temperature_c"] = -5.0, 480.0
    clean, report = validate_readings(raw)
    assert np.isnan(clean["occupancy"].iloc[15])
    assert np.isnan(clean["temperature_c"].iloc[15])
    assert report.count("negative_occupancy") == report.count("implausible_temperature") == 11


def test_text_in_the_value_column_becomes_missing(raw_readings: pd.DataFrame) -> None:
    raw = raw_readings.astype({"consumption_l": object})
    raw.loc[7, "consumption_l"] = "n/a (offline)"
    clean, report = validate_readings(raw)
    assert np.isnan(clean["consumption_l"].iloc[7])
    assert report.count("non_numeric") == 1


def test_report_can_be_shown_as_a_table(raw_readings: pd.DataFrame) -> None:
    _, report = validate_readings(raw_readings.drop(index=range(50, 60)))
    table = report.to_frame()
    assert list(table.columns) == ["severity", "check", "rows", "detail"]
    assert len(table) == len(report.issues)
