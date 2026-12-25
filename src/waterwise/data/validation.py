"""Validation and cleaning of meter readings.

The same function checks the synthetic dataset and user uploads. It never silently changes data:
every correction is counted and reported. Problems that make analysis impossible raise
:class:`DataValidationError` with a message written for the person who supplied the file.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .district import BUILDING_TYPE_LABELS, ZONE_BY_METER

REQUIRED_COLUMNS: tuple[str, ...] = ("timestamp", "consumption_l")
EARLIEST = pd.Timestamp("2000-01-01")
LATEST = pd.Timestamp("2100-01-01")
LOCAL_TIMEZONE = "Asia/Qatar"

#: No building meter passes more than 1,000 m3 per hour. Used when the capacity of a meter is not known.
MAX_PLAUSIBLE_LPH = 1_000_000.0

#: Accepted alternative column names (compared in lower case, with spaces as underscores).
COLUMN_ALIASES: dict[str, str] = {
    "datetime": "timestamp",
    "date_time": "timestamp",
    "time": "timestamp",
    "date": "timestamp",
    "consumption": "consumption_l",
    "consumption_litres": "consumption_l",
    "consumption_liters": "consumption_l",
    "liters": "consumption_l",
    "litres": "consumption_l",
    "water_l": "consumption_l",
    "volume_l": "consumption_l",
    "value": "consumption_l",
    "m3": "consumption_m3",
    "volume_m3": "consumption_m3",
    "water_m3": "consumption_m3",
    "meter": "meter_id",
    "building": "building_id",
    "zone": "zone_id",
    "type": "building_type",
    "people": "occupancy",
    "occupants": "occupancy",
    "temperature": "temperature_c",
    "temp_c": "temperature_c",
    "humidity": "humidity_pct",
    "irrigation": "irrigation_on",
    "irrigation_status": "irrigation_on",
    "cleaning": "cleaning_on",
    "cleaning_schedule": "cleaning_on",
    "event": "event_flag",
    "event_indicator": "event_flag",
}

#: Columns the analytics expect, with the value used when a file does not provide them.
OPTIONAL_DEFAULTS: dict[str, object] = {
    "building_id": "UPLOAD-01",
    "building_type": "other",
    "zone_id": "UPLOAD-Z1",
    "meter_id": "UPLOAD-M1",
    "occupancy": np.nan,
    "temperature_c": np.nan,
    "humidity_pct": np.nan,
    "irrigation_on": 0,
    "cleaning_on": 0,
    "event_flag": 0,
    "meter_status": "ok",
}

STANDARD_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "building_id",
    "building_type",
    "zone_id",
    "meter_id",
    "consumption_l",
    "occupancy",
    "temperature_c",
    "humidity_pct",
    "irrigation_on",
    "cleaning_on",
    "event_flag",
    "meter_status",
)


class DataValidationError(ValueError):
    """Raised when a dataset cannot be analyzed at all."""


@dataclass(frozen=True)
class ValidationIssue:
    """One finding. ``severity`` is ``info`` or ``warning``."""

    code: str
    severity: str
    message: str
    count: int = 0


@dataclass
class ValidationReport:
    """Everything that was found and changed while cleaning a dataset."""

    rows_in: int = 0
    rows_out: int = 0
    meters: int = 0
    first_timestamp: pd.Timestamp | None = None
    last_timestamp: pd.Timestamp | None = None
    issues: list[ValidationIssue] = field(default_factory=list)

    def add(self, code: str, severity: str, message: str, count: int = 0) -> None:
        """Record a finding."""
        self.issues.append(ValidationIssue(code, severity, message, int(count)))

    def count(self, code: str) -> int:
        """Return how many rows were affected by one kind of finding."""
        return sum(issue.count for issue in self.issues if issue.code == code)

    @property
    def warnings(self) -> list[ValidationIssue]:
        """Findings that deserve the user's attention."""
        return [issue for issue in self.issues if issue.severity == "warning"]

    def to_frame(self) -> pd.DataFrame:
        """Return the findings as a table for display."""
        return pd.DataFrame(
            [(i.severity, i.code, i.count, i.message) for i in self.issues],
            columns=["severity", "check", "rows", "detail"],
        )


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    renamed: dict[str, str] = {}
    taken = {str(c).strip().lower().replace(" ", "_") for c in frame.columns}
    for column in frame.columns:
        key = str(column).strip().lower().replace(" ", "_")
        target = COLUMN_ALIASES.get(key, key)
        # An alias never overwrites a column that already uses the standard name.
        if target != key and (target in taken or target in renamed.values()):
            target = key
        renamed[column] = target
    frame = frame.rename(columns=renamed)
    return frame.loc[:, ~frame.columns.duplicated()]


def _parse_timestamps(values: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values):
        parsed = values
    else:
        text = values.astype("string").str.strip()
        parsed = pd.to_datetime(text, errors="coerce", format="ISO8601")
        if parsed.isna().mean() > 0.5:
            # Not ISO 8601: try day-first formats, which are the local convention.
            parsed = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=True)
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert(LOCAL_TIMEZONE).dt.tz_localize(None)
    return parsed


def _to_number(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)


def _to_flag(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.astype(np.int8)
    if not pd.api.types.is_numeric_dtype(values):
        text = values.astype("string").str.strip().str.lower()
        mapped = text.map({"on": 1, "yes": 1, "true": 1, "1": 1, "off": 0, "no": 0, "false": 0, "0": 0})
        return pd.to_numeric(mapped, errors="coerce").fillna(0).astype(np.int8)
    return (pd.to_numeric(values, errors="coerce").fillna(0) > 0).astype(np.int8)


def validate_readings(raw: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate, clean and regularize readings to one row per meter and hour.

    Args:
        raw: Readings with at least ``timestamp`` and ``consumption_l`` (or ``consumption_m3``).

    Returns:
        The cleaned frame with :data:`STANDARD_COLUMNS`, and a report of every correction.

    Raises:
        DataValidationError: If the data is empty, lacks required columns, contains no usable
            timestamp or is coarser than hourly.
    """
    if raw is None or raw.shape[1] == 0 or len(raw) == 0:
        raise DataValidationError("The file is empty. It needs a header row and at least one reading.")

    report = ValidationReport(rows_in=len(raw))
    frame = _normalize_columns(raw).copy()

    if "consumption_l" not in frame.columns and "consumption_m3" in frame.columns:
        frame["consumption_l"] = _to_number(frame["consumption_m3"]) * 1000.0
        report.add("unit_conversion", "info", "Converted consumption from m3 to liters.", len(frame))
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        found = ", ".join(str(c) for c in raw.columns[:15])
        raise DataValidationError(f"Missing required column(s): {', '.join(missing)}. Columns found: {found}.")

    for column, default in OPTIONAL_DEFAULTS.items():
        if column not in frame.columns:
            frame[column] = default
    for column in ("building_id", "building_type", "zone_id", "meter_id", "meter_status"):
        default = OPTIONAL_DEFAULTS[column]
        frame[column] = frame[column].astype("string").str.strip().fillna(str(default)).astype(str)
    frame["meter_status"] = frame["meter_status"].str.lower()

    # Timestamps -----------------------------------------------------------------------------------
    frame["timestamp"] = _parse_timestamps(frame["timestamp"])
    bad_time = frame["timestamp"].isna()
    if bad_time.all():
        raise DataValidationError("No timestamp could be read. Use a format such as 2026-05-31 14:00 (ISO 8601).")
    if bad_time.any():
        report.add("invalid_timestamp", "warning", "Rows with unreadable dates were removed.", bad_time.sum())
    out_of_range = ~bad_time & ~frame["timestamp"].between(EARLIEST, LATEST)
    if out_of_range.any():
        report.add(
            "implausible_date", "warning", "Rows dated before 2000 or after 2100 were removed.",
            out_of_range.sum(),
        )  # fmt: skip
    frame = frame.loc[~bad_time & ~out_of_range].copy()
    if frame.empty:
        raise DataValidationError("No reading has a plausible date (between 2000 and 2100).")

    # Values ---------------------------------------------------------------------------------------
    supplied = frame["consumption_l"].notna()
    frame["consumption_l"] = _to_number(frame["consumption_l"])
    unreadable = supplied & frame["consumption_l"].isna()
    if unreadable.any():
        report.add("non_numeric", "warning", "Non-numeric consumption was treated as missing.", unreadable.sum())
    negative = frame["consumption_l"] < 0
    if negative.any():
        report.add("negative_value", "warning", "Negative consumption was treated as missing.", negative.sum())
        frame.loc[negative, "consumption_l"] = np.nan
        frame.loc[negative, "meter_status"] = "invalid"
    limits = frame["meter_id"].map({m: z.meter_max_flow_lph for m, z in ZONE_BY_METER.items()}).astype(float)
    impossible = frame["consumption_l"] > limits.fillna(MAX_PLAUSIBLE_LPH)
    if impossible.any():
        report.add(
            "above_meter_capacity", "warning",
            "Readings above any plausible flow through the meter were treated as missing.", impossible.sum(),
        )  # fmt: skip
        frame.loc[impossible, "consumption_l"] = np.nan
        frame.loc[impossible, "meter_status"] = "invalid"
    unknown_limit = limits.isna()
    if unknown_limit.any():
        typical = frame.loc[unknown_limit].groupby("meter_id")["consumption_l"].quantile(0.99)
        ceiling = frame["meter_id"].map(typical).astype(float)
        extreme = unknown_limit & (frame["consumption_l"] > 20 * ceiling.clip(lower=1.0))
        if extreme.any():
            report.add(
                "extreme_value", "warning",
                "Readings more than 20 times the 99th percentile were kept, but look implausible.",
                extreme.sum(),
            )  # fmt: skip

    for column in ("occupancy", "temperature_c", "humidity_pct"):
        frame[column] = _to_number(frame[column])
    bad_people = frame["occupancy"] < 0
    if bad_people.any():
        report.add("negative_occupancy", "warning", "Negative occupancy was treated as missing.", bad_people.sum())
        frame.loc[bad_people, "occupancy"] = np.nan
    bad_weather = ~frame["temperature_c"].between(-30, 65) & frame["temperature_c"].notna()
    if bad_weather.any():
        report.add(
            "implausible_temperature", "warning", "Temperatures outside -30 to 65 C were treated as missing.",
            bad_weather.sum(),
        )  # fmt: skip
        frame.loc[bad_weather, "temperature_c"] = np.nan
    frame["humidity_pct"] = frame["humidity_pct"].clip(0, 100)
    for column in ("irrigation_on", "cleaning_on", "event_flag"):
        frame[column] = _to_flag(frame[column])

    frame["building_type"] = frame["building_type"].str.lower()
    unknown_type = ~frame["building_type"].isin(list(BUILDING_TYPE_LABELS))
    if unknown_type.any():
        report.add("unknown_building_type", "info", "Unknown building types were set to 'other'.", unknown_type.sum())
        frame.loc[unknown_type, "building_type"] = "other"

    frame = _resolve_duplicates(frame, report)
    frame = _to_hourly(frame, report)
    frame = regularize_hourly(frame, report)

    if frame["consumption_l"].notna().sum() == 0:
        raise DataValidationError("No usable consumption value remains after validation.")
    if (frame["consumption_l"].fillna(0) == 0).all():
        report.add("all_zero", "warning", "Every reading is zero. Check the meter or the unit.", len(frame))
    if frame["occupancy"].notna().sum() == 0:
        report.add(
            "no_occupancy", "info",
            "No occupancy data: the analysis relies on time-of-day patterns, so demand spikes caused by "
            "visitors cannot be told apart from leaks as reliably.",
        )  # fmt: skip
    if frame["temperature_c"].notna().sum() == 0:
        report.add("no_weather", "info", "No temperature data: weather effects cannot be estimated.")

    report.rows_out = len(frame)
    report.meters = int(frame["meter_id"].nunique())
    report.first_timestamp = frame["timestamp"].min()
    report.last_timestamp = frame["timestamp"].max()
    return frame, report


def _resolve_duplicates(frame: pd.DataFrame, report: ValidationReport) -> pd.DataFrame:
    keys = ["meter_id", "timestamp"]
    duplicated = frame.duplicated(keys, keep=False)
    if not duplicated.any():
        return frame
    exact = frame.duplicated([*keys, "consumption_l"], keep="first")
    if exact.any():
        report.add("duplicate_rows", "warning", "Repeated identical readings were removed.", exact.sum())
        frame = frame.loc[~exact]
    conflicting = frame.duplicated(keys, keep="last")
    if conflicting.any():
        report.add(
            "conflicting_duplicates", "warning",
            "Different values for the same meter and hour: the last one was kept.", conflicting.sum(),
        )  # fmt: skip
        frame = frame.loc[~conflicting]
    return frame


def _to_hourly(frame: pd.DataFrame, report: ValidationReport) -> pd.DataFrame:
    """Aggregate sub-hourly data to hourly totals and reject data that is coarser than hourly."""
    frame = frame.sort_values(["meter_id", "timestamp"])
    steps = frame.groupby("meter_id")["timestamp"].diff().dropna()
    if len(steps) and steps.median() > pd.Timedelta(hours=1):
        raise DataValidationError(
            f"Readings are {steps.median() / pd.Timedelta(hours=1):.0f} hours apart. "
            "Hourly (or finer) data is needed to detect night flow and leaks."
        )
    floored = frame["timestamp"].dt.floor("h")
    if (floored == frame["timestamp"]).all():
        return frame
    report.add("resampled", "info", "Readings between full hours were summed to hourly totals.", len(frame))
    frame = frame.assign(timestamp=floored)
    aggregated = frame.groupby(["meter_id", "timestamp"], as_index=False, sort=True).agg(
        building_id=("building_id", "first"),
        building_type=("building_type", "first"),
        zone_id=("zone_id", "first"),
        consumption_l=("consumption_l", lambda s: s.sum(min_count=1)),
        occupancy=("occupancy", "mean"),
        temperature_c=("temperature_c", "mean"),
        humidity_pct=("humidity_pct", "mean"),
        irrigation_on=("irrigation_on", "max"),
        cleaning_on=("cleaning_on", "max"),
        event_flag=("event_flag", "max"),
        meter_status=("meter_status", "last"),
    )
    return aggregated


def regularize_hourly(frame: pd.DataFrame, report: ValidationReport | None = None) -> pd.DataFrame:
    """Return one row per meter and hour, inserting explicit missing rows for gaps."""
    pieces: list[pd.DataFrame] = []
    inserted = 0
    for _, group in frame.groupby("meter_id", sort=True):
        group = group.set_index("timestamp").sort_index()
        full = pd.date_range(group.index[0], group.index[-1], freq="h", name="timestamp")
        inserted += len(full) - len(group)
        expanded = group.reindex(full)
        for column in ("building_id", "building_type", "zone_id", "meter_id"):
            expanded[column] = group[column].iloc[0]
        for column in ("irrigation_on", "cleaning_on", "event_flag"):
            expanded[column] = expanded[column].fillna(0).astype(np.int8)
        for column in ("occupancy", "temperature_c", "humidity_pct"):
            # Drivers change slowly: bridge gaps of up to three hours, leave longer ones missing.
            expanded[column] = expanded[column].interpolate(limit=3, limit_area="inside")
        gap = expanded["consumption_l"].isna()
        status = expanded["meter_status"].fillna("missing")
        expanded["meter_status"] = status.where(~(gap & (status == "ok")), "missing")
        pieces.append(expanded.reset_index())
    if report is not None:
        if inserted:
            report.add("gaps_filled", "warning", "Missing hours were added as empty readings.", inserted)
        missing = int(sum(p["consumption_l"].isna().sum() for p in pieces))
        if missing:
            report.add("missing_values", "info", "Hours without a usable reading.", missing)
    return pd.concat(pieces, ignore_index=True)[list(STANDARD_COLUMNS)]
