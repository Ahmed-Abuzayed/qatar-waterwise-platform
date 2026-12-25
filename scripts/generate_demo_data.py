"""Generate the synthetic demonstration dataset and the small sample files.

Usage:
    python scripts/generate_demo_data.py [--seed 42] [--days 365]
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

from waterwise.config import SYNTHETIC_DATA_NOTICE, configure_logging, get_settings
from waterwise.data import SimulationConfig, generate_dataset, save_dataset, validate_readings
from waterwise.data.generator import DEFAULT_DAYS

logger = logging.getLogger("generate_demo_data")


def write_samples(readings: pd.DataFrame, folder) -> None:
    """Write three small CSV files that demonstrate the upload feature."""
    folder.mkdir(parents=True, exist_ok=True)
    columns = [c for c in readings.columns if c != "simulated_anomaly"]
    window = readings["timestamp"].between("2026-04-01", "2026-05-26 23:00")
    hotel = readings.loc[window & (readings["meter_id"] == "MTR-HTL-GR"), columns]

    # 1. A complete file: eight weeks of one meter that contains a simulated gradual leak.
    hotel.to_csv(folder / "upload_example.csv", index=False)

    # 2. The smallest valid file: only time and consumption, in m3.
    minimal = pd.DataFrame(
        {"timestamp": hotel["timestamp"], "consumption_m3": (hotel["consumption_l"] / 1000).round(3)}
    )
    minimal.to_csv(folder / "upload_minimal.csv", index=False)

    # 3. A deliberately messy file that exercises every validation rule.
    messy = hotel.head(24 * 21).copy()
    messy["timestamp"] = messy["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    messy["consumption_l"] = messy["consumption_l"].astype(object)
    messy.iloc[30, messy.columns.get_loc("consumption_l")] = -250
    messy.iloc[55, messy.columns.get_loc("consumption_l")] = "error"
    messy.iloc[80, messy.columns.get_loc("consumption_l")] = 9_999_999
    messy.iloc[100, messy.columns.get_loc("timestamp")] = "31/31/2026 25:00"
    messy.iloc[120, messy.columns.get_loc("occupancy")] = -5
    messy = messy.drop(messy.index[200:206])
    conflicting = messy.iloc[[150]].copy()
    conflicting["consumption_l"] = 4321
    messy = pd.concat([messy, messy.iloc[[140, 141]], conflicting], ignore_index=True)
    messy.to_csv(folder / "upload_messy.csv", index=False)


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=settings.seed, help="random seed (default: %(default)s)")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS, help="simulated days (default: %(default)s)")
    args = parser.parse_args(argv)

    configure_logging()
    logger.info(SYNTHETIC_DATA_NOTICE)
    dataset = generate_dataset(SimulationConfig(seed=args.seed, days=args.days))
    _, report = validate_readings(dataset.readings)
    paths = save_dataset(dataset, settings.raw_dir)
    if args.seed == SimulationConfig.seed and args.days == DEFAULT_DAYS:
        # The examples are part of the repository. Another dataset must not change them.
        write_samples(dataset.readings, settings.sample_dir)

    readings = dataset.readings
    logger.info(
        "Wrote %s rows for %d meters, %s to %s.",
        f"{len(readings):,}",
        readings["meter_id"].nunique(),
        readings["timestamp"].min(),
        readings["timestamp"].max(),
    )
    logger.info("Missing readings: %.2f%%.", 100 * np.mean(readings["consumption_l"].isna()))
    for issue in report.issues:
        logger.info("Validation %s: %s (%d rows)", issue.code, issue.message, issue.count)
    for name, path in paths.items():
        logger.info("%-10s -> %s", name, path)


if __name__ == "__main__":
    main()
