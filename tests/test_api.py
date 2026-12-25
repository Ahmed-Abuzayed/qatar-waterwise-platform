"""Every endpoint: normal use, input checks and readable errors."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import TypeAdapter
from scripts.update_api_docs import guide_block

from waterwise.api.app import create_app
from waterwise.api.examples import ERROR_EXAMPLES, EXAMPLES, Example, saved_answers
from waterwise.config import PROJECT_ROOT, SYNTHETIC_DATA_NOTICE, Settings
from waterwise.service import WaterWise


def error_code(response) -> str:
    return response.json()["error"]["code"]


# ----- status and data ---------------------------------------------------------------------------------------


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["notice"] == SYNTHETIC_DATA_NOTICE


def test_health_without_database(tmp_path) -> None:
    empty = WaterWise(Settings(data_dir=tmp_path, database_url=f"sqlite:///{tmp_path / 'none.db'}"))
    client = TestClient(create_app(empty), raise_server_exceptions=False)
    assert client.get("/health").json()["status"] == "database_missing"
    response = client.get("/buildings")
    assert response.status_code == 503
    assert response.json() == {"error": ERROR_EXAMPLES[503]}
    assert "initialize_database.py" in ERROR_EXAMPLES[503]["message"]


def test_root_leads_to_the_documentation(client: TestClient) -> None:
    assert client.get("/", follow_redirects=False).headers["location"] == "/docs"
    paths = client.get("/openapi.json").json()["paths"]
    assert {
        "/health", "/buildings", "/meters", "/readings", "/forecast", "/detect-anomalies", "/recommendations",
        "/optimize-district", "/game-theory/analyze", "/evaluate",
    } <= set(paths)  # fmt: skip


def test_buildings_and_meters(client: TestClient) -> None:
    buildings = client.get("/buildings").json()
    assert len(buildings) == 6
    assert all(b["is_synthetic"] for b in buildings)
    assert len(client.get("/meters").json()) == 10
    assert {m["meter_id"] for m in client.get("/meters", params={"building_id": "HTL-01"}).json()} == {
        "MTR-HTL-GR",
        "MTR-HTL-PD",
    }


def test_readings_can_be_filtered_and_paged(client: TestClient) -> None:
    query = {"meter_id": "MTR-MAL-RT", "start": "2026-05-01T00:00:00", "end": "2026-05-01T23:00:00"}
    page = client.get("/readings", params=query).json()
    assert page["count"] == 24
    second = client.get("/readings", params={**query, "limit": 10, "offset": 20}).json()
    assert second["count"] == 4
    assert second["readings"][0] == page["readings"][20]


def test_missing_readings_are_null(client: TestClient, frames) -> None:
    frame = frames["MTR-HTL-GR"]
    gap = frame.index[frame["consumption_l"].isna()][0]
    query = {"meter_id": "MTR-HTL-GR", "start": gap.isoformat(), "end": gap.isoformat()}
    reading = client.get("/readings", params=query).json()["readings"][0]
    assert reading["consumption_l"] is None
    assert reading["meter_status"] != "ok"


def test_time_zones_are_converted_to_local_time(client: TestClient) -> None:
    """The data uses local time in Doha (UTC+3)."""
    local = client.get("/readings", params={"meter_id": "MTR-HTL-GR", "start": "2026-05-01T03:00:00", "limit": 1})
    utc = client.get("/readings", params={"meter_id": "MTR-HTL-GR", "start": "2026-05-01T00:00:00Z", "limit": 1})
    assert local.json()["readings"] == utc.json()["readings"]


@pytest.mark.parametrize(
    ("query", "status"),
    [
        ({"meter_id": "NOPE"}, 404),
        ({"building_id": "NOPE"}, 404),
        ({"start": "not-a-date"}, 422),
        ({"limit": 0}, 422),
        ({"offset": -1}, 422),
        ({"start": "2026-06-01", "end": "2026-05-01"}, 400),
    ],
)
def test_wrong_reading_queries(client: TestClient, query: dict[str, object], status: int) -> None:
    assert client.get("/readings", params=query).status_code == status


# ----- analysis ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("horizon", "points"), [("hour", 1), ("day", 24), ("week", 168)])
def test_forecast(client: TestClient, horizon: str, points: int) -> None:
    body = client.post("/forecast", json={"horizon": horizon}).json()
    assert len(body["points"]) == points
    assert all(p["lower_l"] <= p["predicted_l"] <= p["upper_l"] for p in body["points"])
    total = sum(p["predicted_l"] for p in body["points"]) / 1000
    assert body["total_predicted_m3"] == pytest.approx(total, rel=1e-4)
    # Estimates are sent with at most six significant digits.
    assert all(len(f"{p['predicted_l']}".replace(".", "").strip("0")) <= 6 for p in body["points"])


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"horizon": "year"}, 422),
        ({"horizon": "day", "scope": "building"}, 422),
        ({"horizon": "day", "scope": "building", "scope_id": "NOPE"}, 404),
        ({"horizon": "day", "level": 1.5}, 422),
        ({"horizon": "day", "unknown": 1}, 422),
    ],
)
def test_wrong_forecast_requests(client: TestClient, body: dict[str, object], status: int) -> None:
    assert client.post("/forecast", json=body).status_code == status


def test_stored_alerts_can_be_filtered(client: TestClient) -> None:
    everything = client.post("/detect-anomalies", json={}).json()
    leaks = client.post("/detect-anomalies", json={"classifications": ["possible_leak"]}).json()
    assert 0 < leaks["count"] < everything["count"]
    assert {a["classification"] for a in leaks["anomalies"]} == {"possible_leak"}
    alert = leaks["anomalies"][0]
    assert alert["explanation"] and alert["evidence"] and alert["recommended_action"]


def test_own_readings_can_be_checked(client: TestClient, clean_frames) -> None:
    frame = clean_frames["MTR-RSA-AP"].iloc[-24 * 60 :]
    use = frame["consumption_l"].copy()
    use.iloc[-24 * 6 :] += 1_500.0
    readings = [{"timestamp": t.isoformat(), "consumption_l": float(v), "meter_id": "MY-METER"} for t, v in use.items()]
    body = client.post("/detect-anomalies", json={"readings": readings, "active_only": True}).json()
    assert body["count"] >= 1
    assert body["anomalies"][0]["meter_id"] == "MY-METER"
    assert body["anomalies"][0]["classification"] == "possible_leak"


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"readings": []}, 422),
        ({"readings": [{"timestamp": "yesterday", "consumption_l": 1}]}, 422),
        ({"readings": [{"timestamp": "2026-01-01T00:00:00", "consumption_l": None}]}, 400),
        ({"classifications": ["ghost"]}, 422),
        ({"start": "2026-06-01", "end": "2026-05-01"}, 422),
        ({"building_id": "NOPE"}, 404),
    ],
)
def test_wrong_detection_requests(client: TestClient, body: dict[str, object], status: int) -> None:
    assert client.post("/detect-anomalies", json=body).status_code == status


def test_recommendations(client: TestClient) -> None:
    items = client.post("/recommendations", json={"limit": 3}).json()
    assert [item["priority"] for item in items] == [1, 2, 3]
    assert client.post("/recommendations").status_code == 200


# ----- simulation --------------------------------------------------------------------------------------------


def test_optimization_shows_before_and_after(client: TestClient) -> None:
    body = client.post("/optimize-district", json={}).json()
    assert body["after"]["peak_m3h"] < body["before"]["peak_m3h"]
    assert body["before"]["fairness"] is None
    assert max(body["load_after_m3h"]) == pytest.approx(body["after"]["peak_m3h"], abs=1e-3)
    assert "Simulated" in body["notice"]
    assert all(len(task["proposed_m3h"]) == 24 for task in body["schedule"])


def test_scenario_changes_the_result(client: TestClient) -> None:
    usual = client.post("/optimize-district", json={}).json()["before"]["water_m3"]
    hot = client.post("/optimize-district", json={"scenario": {"temperature_offset_c": 5, "visitors": 1500}}).json()
    assert hot["before"]["water_m3"] > usual


def test_game_theory(client: TestClient) -> None:
    body = client.post("/game-theory/analyze", json={"buildings": ["HTL-01", "LND-01"]}).json()
    assert body["price_of_anarchy"] >= 0.999
    assert body["equilibrium_deviation_bound_qar"] < 0.01
    assert {u["player_id"] for u in body["utilities"]} == {"HTL-01", "LND-01", "OPERATOR"}
    for allocation in body["allocations"]:
        assert sum(allocation["transfers_qar"].values()) == pytest.approx(0.0, abs=1e-3)
        assert sum(allocation["gains_qar"].values()) == pytest.approx(body["cooperative_gain_qar"], abs=1e-3)


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"buildings": []}, 422),
        ({"buildings": ["NOPE"]}, 422),
        ({"scenario": {"temperature_offset_c": 99}}, 422),
        ({"scenario": {"leak_lph": 100}}, 400),
        ({"scenario": {"leak_zone": "NOPE", "leak_lph": 100}}, 400),
    ],
)
def test_wrong_scenarios(client: TestClient, body: dict[str, object], status: int) -> None:
    assert client.post("/optimize-district", json=body).status_code == status


# ----- evaluation --------------------------------------------------------------------------------------------


def test_evaluation_covers_all_components(client: TestClient) -> None:
    body = client.post("/evaluate").json()
    table = pd.DataFrame(body["metrics"])
    assert set(table["component"]) == {"forecasting", "anomaly_detection", "optimization", "game_theory"}
    recall = table[(table["component"] == "anomaly_detection") & (table["metric"] == "recall")]["value"].item()
    assert 0.0 <= recall <= 1.0


# ----- documentation -----------------------------------------------------------------------------------------


def test_every_endpoint_documents_a_request_and_an_answer(client: TestClient) -> None:
    for path, methods in client.get("/openapi.json").json()["paths"].items():
        for operation in methods.values():
            assert operation["responses"]["200"]["content"]["application/json"]["example"], path
            if "requestBody" in operation:
                assert operation["requestBody"]["content"]["application/json"]["examples"], path


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda x: f"{x.path} {x.summary}")
def test_example_requests_are_accepted(client: TestClient, example: Example) -> None:
    assert client.request(example.method, example.url, json=example.body).status_code == 200


def test_example_answers_fit_the_response_models(client: TestClient) -> None:
    """Fails if a field changes and the saved answers do not."""
    models = {route.path: route.response_model for route in client.app.routes if isinstance(route, APIRoute)}
    assert set(saved_answers()) == {x.path for x in EXAMPLES}
    for path, saved in saved_answers().items():
        model = TypeAdapter(models[path])
        assert model.dump_python(model.validate_python(saved["answer"]), mode="json") == saved["answer"], path


def test_error_examples_are_real_messages(client: TestClient) -> None:
    wrong_period = client.get("/readings", params={"start": "2026-06-01", "end": "2026-05-01"})
    unknown_building = client.get("/meters", params={"building_id": "NOPE"})
    assert wrong_period.json() == {"error": ERROR_EXAMPLES[400]}
    assert unknown_building.json() == {"error": ERROR_EXAMPLES[404]}


def test_api_guide_is_up_to_date(client: TestClient) -> None:
    guide = (PROJECT_ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    assert guide_block(client.app.openapi(), saved_answers()) in guide
    assert json.dumps({"error": ERROR_EXAMPLES[404]}) in guide


# ----- errors ------------------------------------------------------------------------------------------------


def test_unexpected_errors_do_not_leak_details(service, monkeypatch) -> None:
    def broken(*_: object, **__: object) -> None:
        raise RuntimeError("secret path /root")

    monkeypatch.setattr(type(service), "analyze", broken)
    client = TestClient(create_app(service), raise_server_exceptions=False)
    response = client.post("/optimize-district", json={})
    assert response.status_code == 500
    assert "secret" not in response.text
