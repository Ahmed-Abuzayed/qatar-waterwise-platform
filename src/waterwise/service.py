"""One entry point for the dashboard, the API and the scripts.

:class:`WaterWise` reads the database, loads (or rebuilds) the trained models and offers the project's analyses as
methods. Expensive results are kept in memory.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import datetime
from functools import cached_property
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import Engine

from .anomaly_detection import DetectionResult, Incident, detect_anomalies
from .anomaly_detection.whatif import LeakVisibility, leak_visibility
from .config import EconomicAssumptions, Settings, get_settings
from .data.district import ZONE_BY_ID
from .data.io import split_by_meter
from .database import DatabaseNotReadyError, get_engine, is_ready, queries, results, session_scope
from .forecasting.service import ForecastService
from .game_theory.analysis import DistrictAnalysis, analyze_district
from .optimization.recommendations import Recommendation, recommend
from .optimization.scenario import DistrictModel, Scenario

logger = logging.getLogger(__name__)

ARTIFACT_FILE = "models.joblib"
_CACHE_SIZE = 16


@dataclass
class Artifacts:
    """Trained models and detection results that belong to one database."""

    #: Identifies the database content the models were trained on.
    dataset_id: str
    detection: DetectionResult
    forecaster: ForecastService
    district: DistrictModel

    @classmethod
    def build(cls, dataset_id: str, frames: dict[str, pd.DataFrame]) -> Artifacts:
        """Run the detection and train all models."""
        detection = detect_anomalies(frames)
        flagged = {meter: context.flagged for meter, context in detection.contexts.items()}
        return cls(
            dataset_id=dataset_id,
            detection=detection,
            forecaster=ForecastService.train(frames),
            district=DistrictModel.fit(frames, flagged),
        )

    def save(self, path: Path) -> None:
        """Write the models to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: Path) -> Artifacts | None:
        """Read models written by :meth:`save`. Returns ``None`` if the file is missing or unreadable.

        joblib files can run code when they are loaded, so only files written by this project are used.
        """
        if not path.is_file():
            return None
        try:
            loaded = joblib.load(path)
        except Exception:  # a file from another library version cannot be read
            logger.warning("Could not read %s. The models will be trained again.", path)
            return None
        return loaded if isinstance(loaded, Artifacts) else None


class WaterWise:
    """Analyses for the district stored in the database."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.RLock()
        self._analyses: OrderedDict[tuple, DistrictAnalysis] = OrderedDict()

    # ----- data -----------------------------------------------------------------------------------------------

    @property
    def engine(self) -> Engine:
        """Database engine."""
        return get_engine(self.settings.database_url)

    def ready(self) -> bool:
        """True if the database has been initialized."""
        return is_ready(self.engine)

    def require_ready(self) -> None:
        """Raise a helpful error if the database is missing."""
        if not self.ready():
            raise DatabaseNotReadyError(
                "The database is not ready. Run: python scripts/generate_demo_data.py and then "
                "python scripts/initialize_database.py"
            )

    @cached_property
    def info(self) -> dict[str, str]:
        """Facts about the loaded dataset."""
        self.require_ready()
        return queries.dataset_info(self.engine)

    @cached_property
    def frames(self) -> dict[str, pd.DataFrame]:
        """Hourly history per meter."""
        with self._lock:
            self.require_ready()
            return split_by_meter(queries.load_readings(self.engine))

    @property
    def period(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """First and last reading time."""
        index = next(iter(self.frames.values())).index
        return index[0], index[-1]

    # ----- models ---------------------------------------------------------------------------------------------

    @cached_property
    def artifacts(self) -> Artifacts:
        """Trained models, loaded from disk or rebuilt if they do not fit the database."""
        with self._lock:
            self.require_ready()
            path = self.settings.processed_dir / ARTIFACT_FILE
            dataset_id = self.info.get("dataset_id", "")
            found = Artifacts.load(path)
            if found is not None and found.dataset_id == dataset_id:
                return found
            logger.info("Training models, because no matching saved models were found.")
            built = Artifacts.build(dataset_id, self.frames)
            built.save(path)
            return built

    @property
    def detection(self) -> DetectionResult:
        """Alerts and the detection context of every meter."""
        return self.artifacts.detection

    @property
    def forecaster(self) -> ForecastService:
        """Trained forecast models."""
        return self.artifacts.forecaster

    @property
    def district(self) -> DistrictModel:
        """Fitted demand models of all zones."""
        return self.artifacts.district

    # ----- analyses -------------------------------------------------------------------------------------------

    def incidents(self, *, active_only: bool = False) -> list[Incident]:
        """Alerts with recorded inspections applied."""
        with session_scope(self.engine) as session:
            inspected = results.inspected_alerts(session)
        items = [replace(x, **inspected.get(x.anomaly_id, {})) for x in self.detection.incidents]
        return [x for x in items if x.status == "active"] if active_only else items

    def analyze(
        self,
        scenario: Scenario | None = None,
        economics: EconomicAssumptions | None = None,
        buildings: list[str] | None = None,
    ) -> DistrictAnalysis:
        """Optimize the coming day under a scenario and compare all regimes (cached)."""
        scenario = scenario or Scenario()
        economics = economics or self.settings.economics
        key = (scenario, economics, tuple(sorted(buildings)) if buildings is not None else None)
        with self._lock:
            if key in self._analyses:
                self._analyses.move_to_end(key)
                return self._analyses[key]
        analysis = analyze_district(self.district, scenario, economics, buildings)
        with self._lock:
            self._analyses[key] = analysis
            while len(self._analyses) > _CACHE_SIZE:
                self._analyses.popitem(last=False)
        return analysis

    def recommendations(self, scenario: Scenario | None = None) -> list[Recommendation]:
        """Ranked actions for the current alerts and the coming day."""
        return recommend(self.incidents(active_only=True), self.district, self.analyze(scenario), self.frames)

    def leak_check(self, zone_id: str, leak_lph: float) -> LeakVisibility:
        """How likely the detector would report a leak of this size in a zone."""
        context = self.detection.contexts.get(ZONE_BY_ID[zone_id].meter_id)
        if context is None:
            return LeakVisibility(leak_lph, np.full(14, np.nan), None)
        return leak_visibility(context, leak_lph)

    def record_inspection(
        self,
        anomaly_id: str,
        outcome: str,
        *,
        inspected_at: datetime | None = None,
        inspector: str = "",
        note: str = "",
        is_simulated: bool = False,
    ) -> None:
        """Store the result of an on-site check. Confirms or closes a possible leak."""
        with session_scope(self.engine) as session:
            results.record_inspection(
                session,
                anomaly_id,
                outcome,
                inspected_at=inspected_at or self.period[1].to_pydatetime(),
                inspector=inspector,
                note=note,
                is_simulated=is_simulated,
            )

    def inspections(self) -> dict[str, results.InspectionRecord]:
        """Latest recorded inspection of every inspected alert."""
        with session_scope(self.engine) as session:
            return results.latest_inspections(session)

    def undo_inspection(self, anomaly_id: str) -> None:
        """Remove all recorded inspections of an alert and show the result of the detector again."""
        found = next((x for x in self.detection.incidents if x.anomaly_id == anomaly_id), None)
        if found is None:
            raise LookupError(f"Alert {anomaly_id!r} does not exist.")
        with session_scope(self.engine) as session:
            results.remove_inspections(session, found)
