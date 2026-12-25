"""FastAPI application: read-only access to data, forecasts, alerts and district simulations."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import Body, Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse

from .. import __version__
from ..anomaly_detection import CLASS_LABELS, Incident, detect_anomalies
from ..config import SYNTHETIC_DATA_NOTICE
from ..data import DataValidationError, validate_readings
from ..data.district import BUILDING_BY_ID, ZONE_BY_METER
from ..data.io import split_by_meter
from ..database import DatabaseNotReadyError, queries
from ..evaluation.loaded import evaluate_loaded
from ..forecasting.service import ForecastError
from ..game_theory import CENTRALIZED, CURRENT, DistrictAnalysis
from ..optimization.scenario import ScenarioError
from ..optimization.solver import SolverError
from ..service import WaterWise
from . import schemas as s

logger = logging.getLogger(__name__)

SIMULATION_NOTICE = (
    "Simulated result for a fictional district. It supports decisions and does not control any equipment."
)
DESCRIPTION = f"""
Decision-support API for water demand forecasting, leak detection and coordinated conservation.

**{SYNTHETIC_DATA_NOTICE}** Prices, tariffs and flexibility are assumptions. The API only reads data and runs
simulations. It cannot control valves, pumps or schedules, and it is not an official utility system.
"""


class NotFoundError(LookupError):
    """Raised when a requested building or meter does not exist."""


ERRORS: dict[int | str, dict[str, Any]] = {
    400: {"model": s.ErrorResponse, "description": "The request cannot be processed."},
    404: {"model": s.ErrorResponse, "description": "Unknown building or meter."},
    503: {"model": s.ErrorResponse, "description": "The database has not been initialized."},
}


def get_service(request: Request) -> WaterWise:
    """Return the shared service of the application."""
    service: WaterWise = request.app.state.service
    service.require_ready()
    return service


Service = Annotated[WaterWise, Depends(get_service)]


def create_app(service: WaterWise | None = None) -> FastAPI:
    """Build the application. Tests can pass their own service."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if not app.state.service.ready():
            logger.warning("The database is not ready. Run scripts/initialize_database.py first.")
        yield

    app = FastAPI(
        title="Qatar WaterWise API",
        version=__version__,
        description=DESCRIPTION,
        lifespan=lifespan,
        openapi_tags=[
            {"name": "Status", "description": "Is the service running and which data is loaded?"},
            {"name": "Data", "description": "Buildings, meters and hourly readings."},
            {"name": "Analysis", "description": "Forecasts, alerts and recommendations."},
            {"name": "Simulation", "description": "District optimization and game theory (simulated)."},
            {"name": "Evaluation", "description": "Quality metrics for the loaded dataset."},
        ],
    )
    app.state.service = service or WaterWise()
    _add_error_handlers(app)
    _add_routes(app)
    return app


def _add_error_handlers(app: FastAPI) -> None:
    def respond(status: int, code: str, message: str) -> JSONResponse:
        return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})

    handled: list[tuple[type[Exception], int, str]] = [
        (DatabaseNotReadyError, 503, "database_not_ready"),
        (NotFoundError, 404, "not_found"),
        (ForecastError, 400, "forecast_not_possible"),
        (DataValidationError, 400, "invalid_data"),
        (ScenarioError, 400, "invalid_scenario"),
        (SolverError, 500, "solver_failed"),
    ]
    for error_type, status, code in handled:

        def handler(_: Request, exc: Exception, status: int = status, code: str = code) -> JSONResponse:
            return respond(status, code, str(exc))

        app.add_exception_handler(error_type, handler)

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unexpected error", exc_info=exc)
        return respond(500, "internal_error", "Something went wrong. The server log has the details.")


def _add_routes(app: FastAPI) -> None:
    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get("/health", tags=["Status"], response_model=s.Health)
    def health(request: Request) -> s.Health:
        """Report whether the service can answer requests."""
        current: WaterWise = request.app.state.service
        if not current.ready():
            return s.Health(status="database_missing", version=__version__, notice=SYNTHETIC_DATA_NOTICE)
        first, last = queries.reading_period(current.engine)
        return s.Health(
            status="ok",
            version=__version__,
            dataset=current.info.get("label"),
            first_reading=first,
            last_reading=last,
            notice=SYNTHETIC_DATA_NOTICE,
        )

    @app.get("/buildings", tags=["Data"], response_model=list[s.BuildingOut], responses=_errors(503))
    def buildings(service: Service) -> list[dict[str, Any]]:
        """List all buildings of the simulated district."""
        return _records(queries.list_buildings(service.engine))

    @app.get("/meters", tags=["Data"], response_model=list[s.MeterOut], responses=_errors(404, 503))
    def meters(service: Service, building_id: str | None = None) -> list[dict[str, Any]]:
        """List all meters, optionally of one building."""
        _check_ids(building_id, None)
        return _records(queries.list_meters(service.engine, building_id))

    @app.get("/readings", tags=["Data"], response_model=s.ReadingsPage, responses=_errors(400, 404, 503))
    def readings(
        service: Service,
        meter_id: str | None = None,
        building_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: Annotated[int, Query(ge=1, le=10_000)] = 500,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, Any]:
        """Return hourly readings, sorted by meter and time."""
        _check_ids(building_id, meter_id)
        first, last = _naive(start), _naive(end)
        if first is not None and last is not None and first > last:
            raise DataValidationError("start must not be after end.")
        page = queries.load_readings(
            service.engine,
            meter_id=meter_id,
            building_id=building_id,
            start=first,
            end=last,
            limit=limit,
            offset=offset,
        )
        return {"count": len(page), "limit": limit, "offset": offset, "readings": _records(page)}

    @app.post("/forecast", tags=["Analysis"], response_model=s.ForecastResponse, responses=ERRORS)
    def forecast(
        service: Service,
        body: Annotated[
            s.ForecastRequest,
            Body(
                openapi_examples={
                    "district": {"summary": "District, next day", "value": {"horizon": "day"}},
                    "meter": {
                        "summary": "One meter, next week",
                        "value": {"horizon": "week", "scope": "meter", "scope_id": "MTR-HTL-GR"},
                    },
                }
            ),
        ],
    ) -> s.ForecastResponse:
        """Forecast the hours that follow the last reading, with a prediction interval."""
        if body.scope == "building":
            _check_ids(body.scope_id, None)
        elif body.scope == "meter":
            _check_ids(None, body.scope_id)
        table = service.forecaster.forecast(
            service.frames, body.horizon, scope=body.scope, scope_id=body.scope_id, level=body.level
        )
        return s.ForecastResponse(
            horizon=body.horizon,
            scope=body.scope,
            scope_id=body.scope_id if body.scope != "district" else None,
            model=service.forecaster.champions[body.horizon],
            origin_time=service.period[1],
            interval_level=body.level,
            total_predicted_m3=float(table["predicted_l"].sum() / 1000.0),
            points=[s.ForecastPoint(**row) for row in _records(table)],
        )

    @app.post("/detect-anomalies", tags=["Analysis"], response_model=s.DetectResponse, responses=ERRORS)
    def detect(
        service: Service,
        body: Annotated[
            s.DetectRequest,
            Body(
                openapi_examples={
                    "active": {
                        "summary": "Everything that needs attention now",
                        "value": {"active_only": True},
                    },
                    "leaks": {
                        "summary": "All possible leaks of the hotel",
                        "value": {"building_id": "HTL-01", "classifications": ["possible_leak"]},
                    },
                }
            ),
        ],
    ) -> s.DetectResponse:
        """Return explained alerts for the stored data or for readings in the request."""
        if body.readings is not None:
            raw = pd.DataFrame([r.model_dump() for r in body.readings])
            clean, _ = validate_readings(raw)
            result = detect_anomalies(split_by_meter(clean))
            incidents, skipped = result.incidents, result.skipped
        else:
            _check_ids(body.building_id, body.meter_id)
            incidents, skipped = service.incidents(), service.detection.skipped
        chosen = [x for x in incidents if _matches(x, body)]
        chosen.sort(key=lambda x: x.detected_at, reverse=True)
        return s.DetectResponse(count=len(chosen), skipped_meters=skipped, anomalies=[_anomaly(x) for x in chosen])

    @app.post("/recommendations", tags=["Analysis"], response_model=list[s.RecommendationOut], responses=ERRORS)
    def recommendations(
        service: Service, body: Annotated[s.RecommendationRequest, Body()] = s.RecommendationRequest()
    ) -> list[s.RecommendationOut]:
        """Return ranked conservation actions with savings, costs, reasons and downsides."""
        items = service.recommendations(body.scenario.to_scenario())[: body.limit]
        fields = s.RecommendationOut.model_fields
        return [s.RecommendationOut(**{name: getattr(item, name) for name in fields}) for item in items]

    @app.post("/optimize-district", tags=["Simulation"], response_model=s.OptimizeResponse, responses=ERRORS)
    def optimize(
        service: Service,
        body: Annotated[
            s.OptimizeRequest,
            Body(
                openapi_examples={
                    "default": {"summary": "Expected day", "value": {}},
                    "hot": {
                        "summary": "Hot day with a mall event and a tight limit",
                        "value": {
                            "scenario": {
                                "temperature_offset_c": 5,
                                "visitors": 1500,
                                "peak_limit_m3h": 36,
                                "conservation_target_pct": 6,
                            }
                        },
                    },
                }
            ),
        ],
    ) -> s.OptimizeResponse:
        """Compare the current schedule with the coordinated one for a simulated day."""
        analysis = service.analyze(body.scenario.to_scenario(), buildings=body.buildings)
        regimes = _regimes(analysis)
        problem = analysis.result.problem
        plan = analysis.result[CENTRALIZED].plan
        return s.OptimizeResponse(
            date=analysis.day.date,
            before=regimes[CURRENT],
            after=regimes[CENTRALIZED],
            target_pct=analysis.result.target.target_pct,
            target_reached=analysis.result.target.feasible,
            largest_possible_saving_pct=analysis.result.target.possible_pct,
            confidence=analysis.plan_confidence,
            load_before_m3h=_rounded(analysis.result[CURRENT].load),
            load_after_m3h=_rounded(analysis.result[CENTRALIZED].load),
            schedule=[
                s.TaskSchedule(
                    task_id=task.task_id,
                    building_id=task.owner,
                    task=task.label,
                    current_m3h=_rounded(task.current),
                    proposed_m3h=_rounded(plan.x[k]),
                )
                for k, task in enumerate(problem.tasks)
            ],
            findings=analysis.findings,
            notice=SIMULATION_NOTICE,
        )

    @app.post("/game-theory/analyze", tags=["Simulation"], response_model=s.GameResponse, responses=ERRORS)
    def game(service: Service, body: Annotated[s.OptimizeRequest, Body()] = s.OptimizeRequest()) -> s.GameResponse:
        """Compare independent, centralized, cooperative and incentive-based behavior."""
        analysis = service.analyze(body.scenario.to_scenario(), buildings=body.buildings)
        result, regret = analysis.result, analysis.regret
        players = analysis.game.players
        return s.GameResponse(
            date=analysis.day.date,
            price_of_anarchy=result.price_of_anarchy,
            cooperative_gain_qar=result.cooperative_gain,
            equilibrium_deviation_bound_qar=result.equilibrium_bound,
            superadditive=analysis.game.superadditivity_gap() <= 0.05,
            chosen_allocation=analysis.chosen,
            regimes=list(_regimes(analysis).values()),
            utilities=[s.UtilityOut(**row) for row in _records(analysis.utility_table().drop(columns="label"))],
            allocations=[
                s.AllocationOut(
                    method=a.method,
                    label=a.label,
                    stable=a.core.stable,
                    largest_group_gain_from_leaving_qar=a.core.excess,
                    gains_qar=dict(zip(players, a.gains.tolist(), strict=True)),
                    transfers_qar=dict(zip(players, a.transfers.tolist(), strict=True)),
                )
                for a in analysis.allocations.values()
            ],
            regret=[
                s.RegretOut(
                    plan=plan,
                    regret_qar=dict(zip(regret.scenarios, regret.regrets[i].tolist(), strict=True)),
                    worst_regret_qar=float(regret.worst_regret[i]),
                    chosen=i == regret.choice,
                )
                for i, plan in enumerate(regret.plans)
            ],
            findings=analysis.findings,
            notice=SIMULATION_NOTICE,
        )

    @app.post("/evaluate", tags=["Evaluation"], response_model=s.EvaluateResponse, responses=ERRORS)
    def evaluate(
        service: Service, body: Annotated[s.EvaluateRequest, Body()] = s.EvaluateRequest()
    ) -> s.EvaluateResponse:
        """Compute quality metrics for the loaded dataset.

        The complete evaluation on unseen simulated districts is run by ``scripts/run_evaluation.py``.
        """
        rows = evaluate_loaded(service, list(body.components) if body.components else None)
        return s.EvaluateResponse(
            dataset=service.info.get("label", ""),
            metrics=[s.MetricOut(**row) for row in rows],
            notice=SYNTHETIC_DATA_NOTICE,
        )


# --------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------


def _errors(*codes: int) -> dict[int | str, dict[str, Any]]:
    return {code: ERRORS[code] for code in codes}


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a table to dictionaries with ``None`` for missing values."""
    return [
        {k: None if isinstance(v, float) and not np.isfinite(v) else v for k, v in row.items()}
        for row in frame.to_dict("records")
    ]


def _rounded(values: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in values]


def _naive(value: datetime | None) -> datetime | None:
    """The data uses local Doha time without a time zone. Convert aware times (UTC+3)."""
    if value is None or value.tzinfo is None:
        return value
    return pd.Timestamp(value).tz_convert("Asia/Qatar").tz_localize(None).to_pydatetime()


def _check_ids(building_id: str | None, meter_id: str | None) -> None:
    if building_id is not None and building_id not in BUILDING_BY_ID:
        raise NotFoundError(f"Unknown building {building_id!r}. See GET /buildings.")
    if meter_id is not None and meter_id not in ZONE_BY_METER:
        raise NotFoundError(f"Unknown meter {meter_id!r}. See GET /meters.")


def _matches(incident: Incident, body: s.DetectRequest) -> bool:
    start, end = _naive(body.start), _naive(body.end)
    return (
        (not body.active_only or incident.status == "active")
        and (body.building_id is None or incident.building_id == body.building_id)
        and (body.meter_id is None or incident.meter_id == body.meter_id)
        and (body.classifications is None or incident.classification in body.classifications)
        and (start is None or incident.end_time > start)
        and (end is None or incident.start_time < end)
    )


def _anomaly(incident: Incident) -> s.AnomalyOut:
    values = {
        name: getattr(incident, name)
        for name in s.AnomalyOut.model_fields
        if name not in ("classification_label", "evidence")
    }
    return s.AnomalyOut(
        **values,
        classification_label=CLASS_LABELS[incident.classification],
        evidence=[s.EvidenceRow(**row) for row in incident.evidence],
    )


def _regimes(analysis: DistrictAnalysis) -> dict[str, s.RegimeOut]:
    fields = s.RegimeOut.model_fields
    return {
        row["regime"]: s.RegimeOut(**{k: v for k, v in row.items() if k in fields})
        for row in _records(analysis.regime_table())
    }
