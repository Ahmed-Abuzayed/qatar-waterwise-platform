"""Result files of an evaluation run. The report, the charts and the dashboard read them."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..reinforcement_learning.experiment import ExperimentResult

SUMMARY_FILE = "summary.json"


@dataclass(frozen=True)
class SavedResults:
    """Result files of one evaluation run."""

    tables: dict[str, pd.DataFrame]
    summary: dict
    learning: ExperimentResult

    @classmethod
    def load(cls, folder: Path) -> SavedResults:
        """Read everything that :meth:`waterwise.evaluation.runner.Results.save` wrote."""
        path = folder / SUMMARY_FILE
        if not path.is_file():
            raise FileNotFoundError(f"No results in {folder}. Run: python scripts/run_evaluation.py")
        return cls(
            tables={file.stem: pd.read_csv(file) for file in sorted(folder.glob("*.csv"))},
            summary=json.loads(path.read_text(encoding="utf-8")),
            learning=ExperimentResult.load(folder),
        )
