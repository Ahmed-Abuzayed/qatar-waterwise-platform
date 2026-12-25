"""Reading and writing datasets: generated CSV files, uploads and per-meter frames."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from .generator import SimulatedDataset
from .validation import DataValidationError, ValidationReport, validate_readings

logger = logging.getLogger(__name__)

READINGS_FILE = "readings.csv"
EVENTS_FILE = "ground_truth_events.csv"
COMPONENTS_FILE = "ground_truth_components.csv"
SIMULATION_FILE = "simulation.json"

MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def save_dataset(dataset: SimulatedDataset, folder: Path) -> dict[str, Path]:
    """Write a simulated dataset to ``folder`` and return the paths."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = {
        "readings": folder / READINGS_FILE,
        "events": folder / EVENTS_FILE,
        "components": folder / COMPONENTS_FILE,
        "simulation": folder / SIMULATION_FILE,
    }
    dataset.readings.to_csv(paths["readings"], index=False)
    dataset.events.to_csv(paths["events"], index=False)
    dataset.components.to_csv(paths["components"], index=False)
    config = dataset.config
    about = {"start": config.start, "days": config.days, "seed": config.seed, "events": config.event_mode}
    paths["simulation"].write_text(json.dumps(about, indent=2) + "\n", encoding="utf-8")
    return paths


def simulation_seed(folder: Path) -> str:
    """Seed of the simulation that wrote the files in ``folder``, or ``unknown``."""
    path = folder / SIMULATION_FILE
    return str(json.loads(path.read_text(encoding="utf-8"))["seed"]) if path.is_file() else "unknown"


def load_readings_csv(path: Path) -> pd.DataFrame:
    """Load generated readings from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist. Run: python scripts/generate_demo_data.py")
    return pd.read_csv(path, parse_dates=["timestamp"], keep_default_na=True, na_values=[""])


def load_events_csv(path: Path) -> pd.DataFrame:
    """Load the ground-truth event table from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist. Run: python scripts/generate_demo_data.py")
    return pd.read_csv(path, parse_dates=["start_time", "end_time"])


def read_upload(content: bytes | BinaryIO | str | Path) -> tuple[pd.DataFrame, ValidationReport]:
    """Parse and validate a CSV file supplied by a user.

    Args:
        content: Raw bytes, an open binary file or a path.

    Raises:
        DataValidationError: If the file is empty, too large, not a CSV or fails validation.
    """
    if isinstance(content, (str, Path)):
        content = Path(content).read_bytes()
    elif not isinstance(content, bytes):
        content = content.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise DataValidationError("The file is larger than 50 MB. Upload a shorter period.")
    if not content.strip():
        raise DataValidationError("The file is empty. It needs a header row and at least one reading.")
    text = None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None or "\x00" in text:
        raise DataValidationError("The file is not a text CSV file.")
    header = next(line for line in text.splitlines() if line.strip())
    delimiter = max((",", ";", "\t", "|"), key=header.count)
    try:
        raw = pd.read_csv(io.StringIO(text), sep=delimiter, skipinitialspace=True)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as exc:
        raise DataValidationError(f"The file could not be read as CSV: {exc}") from exc
    return validate_readings(raw)


def split_by_meter(readings: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return one time-indexed frame per meter, sorted by time."""
    frames: dict[str, pd.DataFrame] = {}
    for meter_id, group in readings.groupby("meter_id", sort=True):
        frames[str(meter_id)] = group.set_index("timestamp").sort_index()
    return frames


def causal_fill(values: np.ndarray) -> np.ndarray:
    """Fill gaps using only earlier data, for use in lag features.

    Each missing hour takes the mean of the same hour one day and one week earlier, falling back to
    the last known value. Filled values are never treated as measurements: they are not scored, not
    used as training targets and not reported as consumption.
    """
    filled = np.asarray(values, dtype=float).copy()
    last_known = 0.0
    for i in np.flatnonzero(np.isnan(filled)):
        candidates = [filled[i - lag] for lag in (24, 168) if i >= lag and np.isfinite(filled[i - lag])]
        if candidates:
            filled[i] = float(np.mean(candidates))
        else:
            earlier = filled[:i][np.isfinite(filled[:i])]
            filled[i] = float(earlier[-1]) if len(earlier) else last_known
    return filled
