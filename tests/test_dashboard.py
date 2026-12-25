"""The dashboard pages, run with Streamlit's own test tool on a small temporary installation."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from ui import text
from waterwise.config import PROJECT_ROOT, get_settings
from waterwise.data.district import ZONES
from waterwise.service import WaterWise

APP = PROJECT_ROOT / "app" / "streamlit_app.py"
PAGES = {
    "overview": "Doha Mixed-Use District",
    "site_map": "Site map",
    "forecast": "Forecast",
    "alerts": "Alerts",
    "savings": "Savings",
    "cooperation": "Cooperation",
    "simulator": "Simulator",
    "learning": "Learning agent",
    "upload": "Upload data",
    "method": "Method and results",
}
OpenPage = Callable[..., AppTest]


def _forget_caches() -> None:
    get_settings.cache_clear()
    st.cache_data.clear()
    st.cache_resource.clear()


@pytest.fixture(scope="module")
def open_page(service: WaterWise) -> Iterator[OpenPage]:
    """Opens a page of the dashboard. Keyword arguments are written to the session first."""

    def open_page(name: str, **session: object) -> AppTest:
        page = AppTest.from_file(str(APP), default_timeout=60).run()
        for key, value in session.items():
            page.session_state[key] = value
        return check(page.switch_page(f"views/{name}.py").run())

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("WATERWISE_DATA_DIR", str(service.settings.data_dir))
        patch.setenv("WATERWISE_DATABASE_URL", service.settings.database_url)
        _forget_caches()
        yield open_page
    _forget_caches()


def check(page: AppTest) -> AppTest:
    """The page has run without an error message from Python."""
    assert not page.exception, [error.value for error in page.exception]
    return page


def metrics(page: AppTest) -> dict[str, str]:
    """Label and value of all metrics."""
    return {metric.label: metric.value.replace(text.NBSP, " ") for metric in page.metric}


def words(page: AppTest) -> str:
    """All running text of the page."""
    parts = [*page.markdown, *page.caption, *page.info, *page.warning, *page.success, *page.error, *page.html]
    return " ".join(str(part.value) for part in parts).replace(text.NBSP, " ")


# ----- all pages -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("name", "title"), PAGES.items())
def test_every_page_opens(open_page: OpenPage, name: str, title: str) -> None:
    page = open_page(name)
    assert page.title[0].value == title
    note = page.sidebar.caption[0].value
    assert "Simulated data" in note
    assert "does not control any real equipment" in note


@pytest.mark.parametrize("name", ["overview", "forecast", "savings", "cooperation", "simulator", "learning", "method"])
def test_every_chart_can_be_read_as_a_table(open_page: OpenPage, name: str) -> None:
    page = open_page(name)
    switches = [control.key for control in page.segmented_control if str(control.key).startswith("view-")]
    assert switches
    before = len(page.dataframe)
    for key in switches:
        page.segmented_control(key=key).set_value("Table")
    check(page.run())
    assert len(page.dataframe) == before + len(switches)


def test_start_page_without_a_database(tmp_path: Path, open_page: OpenPage, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WATERWISE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("WATERWISE_DATABASE_URL", f"sqlite:///{tmp_path / 'empty.db'}")
    get_settings.cache_clear()
    try:
        page = check(AppTest.from_file(str(APP), default_timeout=60).run())
        assert "Welcome" in page.title[0].value
        assert [button.label for button in page.button] == ["Create the demonstration district"]
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()


# ----- monitor -------------------------------------------------------------------------------------------------------
def test_overview_shows_the_values_of_the_analysis(open_page: OpenPage, service: WaterWise) -> None:
    used = 0.0
    for meter, frame in service.frames.items():
        expected = pd.Series(service.detection.contexts[meter].expected, index=frame.index)
        used += frame["consumption_l"].fillna(expected).iloc[-24:].sum()
    shown = metrics(open_page("overview"))
    assert shown["Used in the last 24 hours"] == f"{used / 1000:,.0f} m\u00b3"
    actionable = [x for x in service.incidents() if x.status == "active" and x.is_actionable]
    assert shown["Alerts that need action"] == str(len(actionable))


def test_map_explains_every_zone(open_page: OpenPage) -> None:
    page = open_page("site_map")
    for zone in ZONES:
        page.session_state["zone"] = zone.zone_id
        check(page.run())
        assert zone.meter_id in words(page)


def test_map_can_show_the_use_per_square_meter(open_page: OpenPage) -> None:
    page = open_page("site_map")
    options = page.segmented_control(key="map-color").options
    assert len(options) == 2
    for option in reversed(options):
        check(page.segmented_control(key="map-color").set_value(option).run())


@pytest.mark.parametrize("horizon", ["hour", "day", "week"])
def test_forecast_for_every_kind_of_area(open_page: OpenPage, horizon: str) -> None:
    page = open_page("forecast")
    areas = page.selectbox(key="forecast-scope").options
    assert len(areas) == 1 + 6 + 10
    page.segmented_control(key="forecast-horizon").set_value(horizon)
    for area, level in ((areas[0], 80), (areas[1], 90), (areas[-1], 95)):
        page.selectbox(key="forecast-scope").set_value(area)
        page.segmented_control(key="forecast-level").set_value(level)
        check(page.run())
        assert any("%" in value for value in metrics(page).values())


def test_every_alert_can_be_opened(open_page: OpenPage, service: WaterWise) -> None:
    page = open_page("alerts")
    incidents = service.incidents()
    assert incidents
    for incident in incidents:
        page.session_state["alert"] = incident.anomaly_id
        check(page.run())
        shown = words(page)
        assert incident.meter_id in shown
        assert text.pretty(incident.explanation) in shown


def test_inspection_confirms_a_leak_and_can_be_removed(open_page: OpenPage, service: WaterWise) -> None:
    leak = next(x for x in service.incidents() if x.classification == "possible_leak")
    page = open_page("alerts", alert=leak.anomaly_id)
    assert "only an inspection can confirm" in " ".join(str(p.help) for p in page.pills).lower()
    next(b for b in page.button if b.label == "Leak found").click()
    check(page.run())
    assert "found the leak" in words(page)
    assert "Confirmed" in words(page)
    next(b for b in page.button if b.label == "Remove the inspection").click()
    check(page.run())
    assert "found the leak" not in words(page)
    assert any(b.label == "Leak found" for b in page.button)


# ----- decide --------------------------------------------------------------------------------------------------------
def test_savings_match_the_optimizer(open_page: OpenPage, service: WaterWise) -> None:
    result = service.analyze().result
    before, after = result["current"], result["centralized"]
    shown = metrics(open_page("savings"))
    assert shown["Coordinate the schedules"] == f"{before.water - after.water:,.0f} m\u00b3"
    assert shown["Lower the peak"] == f"{after.peak:,.0f} m\u00b3/h"


def test_every_action_can_be_opened(open_page: OpenPage, service: WaterWise) -> None:
    page = open_page("savings")
    for position, action in enumerate(service.recommendations(), start=1):
        page.session_state["action"] = str(position)
        check(page.run())
        assert text.pretty(action.downside) in words(page)


def test_sharing_rules(open_page: OpenPage, service: WaterWise) -> None:
    page = open_page("cooperation")
    for rule, allocation in service.analyze().allocations.items():
        check(page.segmented_control(key="coop-rule").set_value(rule).run())
        assert ("Stable: no group" in words(page)) == allocation.core.stable
        assert ("Not stable" in words(page)) == (not allocation.core.stable)


def test_simulator_starts_without_a_plan(open_page: OpenPage) -> None:
    page = open_page("simulator")
    assert 'Press "Optimize District"' in words(page)
    assert "Hours over the limit" not in metrics(page)


@pytest.mark.parametrize(
    "example", ["Normal day", "Heat wave", "Event in the mall", "Leak in the hotel", "Water shortage"]
)
def test_simulator_examples(open_page: OpenPage, example: str) -> None:
    page = open_page("simulator")
    check(page.pills(key="sim-example").set_value(example).run())
    use = metrics(page)["Use of the day"]
    next(b for b in page.button if b.label == "Optimize District").click()
    check(page.run())
    shown = metrics(page)
    assert {"Water use", "Peak", "Hours over the limit", "District cost", "Disruption"} <= shown.keys()
    assert float(shown["Water use"].split()[0].replace(",", "")) <= float(use.split()[0].replace(",", ""))


def test_simulator_says_when_the_plan_is_old(open_page: OpenPage) -> None:
    page = open_page("simulator")
    next(b for b in page.button if b.label == "Optimize District").click()
    check(page.run())
    assert "The conditions have changed" not in words(page)
    check(page.slider(key="sim-temperature").set_value(5.0).run())
    assert "The conditions have changed" in words(page)


def test_simulator_with_extreme_inputs(open_page: OpenPage) -> None:
    page = open_page("simulator")
    page.slider(key="sim-occupancy").set_value(200)
    page.slider(key="sim-temperature").set_value(10.0)
    page.slider(key="sim-visitors").set_value(10_000)
    page.slider(key="sim-target").set_value(30)
    page.slider(key="sim-limit").set_value(15)
    check(page.run())
    next(b for b in page.button if b.label == "Optimize District").click()
    check(page.run())
    warnings = " ".join(w.value for w in page.warning).replace(text.NBSP, " ")
    assert "misses the target of 30%" in warnings
    assert "stays above the limit" in warnings


# ----- more ----------------------------------------------------------------------------------------------------------
def test_learning_agent_answers_for_every_situation(open_page: OpenPage) -> None:
    page = open_page("learning")
    for weather in page.segmented_control(key="agent-weather").options:
        for leak in page.segmented_control(key="agent-leak").options:
            page.segmented_control(key="agent-weather").set_value(weather.lower())
            page.segmented_control(key="agent-leak").set_value(leak.lower())
            check(page.run())
            assert "Leak inspection" in words(page)


@pytest.mark.parametrize("example", ["Hotel", "Only time and use", "File with errors"])
def test_upload_examples(open_page: OpenPage, example: str) -> None:
    page = open_page("upload")
    check(page.pills(key="upload-example").set_value(example).run())
    shown = metrics(page)
    assert int(shown["Hours"].replace(",", "")) >= 500
    assert int(shown["Alerts"]) >= 1
    assert not page.error


def _csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode()


def test_upload_with_two_meters(open_page: OpenPage) -> None:
    sample = pd.read_csv(PROJECT_ROOT / "data" / "sample" / "upload_example.csv")
    readings = sample[["timestamp", "consumption_l", "occupancy", "temperature_c"]]
    leaking = readings.assign(meter_id="Block B")
    leaking.loc[leaking.index[-96:], "consumption_l"] += 2_500
    page = open_page("upload")
    page.file_uploader(key="upload-file").set_value(
        ("two.csv", _csv(pd.concat([readings.assign(meter_id="<b>Block A</b>"), leaking])), "text/csv")
    )
    check(page.run())
    assert page.selectbox(key="upload-meter").options == ["<b>Block A</b>", "Block B"]
    # The newest finding is the leak of the second meter, although the first one is selected.
    assert "Block B" in words(page)
    # Names from a file are shown as text and never become part of the page.
    assert "<b>Block A</b>" not in " ".join(block.value for block in page.html)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "empty"),
        (b"name,color\nx,red\n", "Missing required column"),
        (b"timestamp,consumption_l\nyesterday,5\n", "No timestamp could be read"),
        (b"\x00\x01\x02\xff\xfe binary", ""),
    ],
)
def test_upload_explains_unusable_files(open_page: OpenPage, content: bytes, message: str) -> None:
    page = open_page("upload")
    page.file_uploader(key="upload-file").set_value(("bad.csv", content, "text/csv"))
    check(page.run())
    assert "cannot be analyzed" in page.error[0].value
    assert message in page.error[0].value
    assert not page.metric


def test_upload_of_a_short_file(open_page: OpenPage) -> None:
    time = pd.date_range("2026-03-01", periods=5 * 24, freq="h")
    page = open_page("upload")
    content = _csv(pd.DataFrame({"timestamp": time, "consumption_l": 300 + 100 * np.sin(time.hour / 24 * 2 * np.pi)}))
    page.file_uploader(key="upload-file").set_value(("short.csv", content, "text/csv"))
    check(page.run())
    assert "No forecast" in words(page)
    assert "was not checked" in words(page)


def test_method_page_shows_the_published_numbers(open_page: OpenPage) -> None:
    published = json.loads((PROJECT_ROOT / "evaluation" / "results" / "summary.json").read_text(encoding="utf-8"))
    shown = words(open_page("method"))
    detection = published["detection"]
    assert f"{100 * detection['recall']:.0f}% of {detection['events']}" in shown
    assert f"{100 * detection['precision']:.0f}% of {detection['alerts']}" in shown
    assert f"{published['coordination']['price_of_anarchy_mean']:.3f}" in shown


# ----- text helpers --------------------------------------------------------------------------------------------------
def test_numbers() -> None:
    assert text.number(12_345.6) == "12,346"
    assert text.number(-0.04, 1) == "0.0"
    assert text.number(float("nan")) == "-"
    assert text.signed(3.21, 1) == "+3.2"
    assert text.signed(-3.21, 1) == "-3.2"
    assert text.signed(0.0) == "0"
    assert text.rounded(10_349) == 10_300
    assert text.liters(27_649) == f"27,600{text.NBSP}L"
    assert text.flow(13_845) == f"13.8{text.NBSP}m\u00b3/h"
    assert text.flow(420) == f"420{text.NBSP}L/h"
    assert text.flow(420, like=13_845) == f"0.4{text.NBSP}m\u00b3/h"


def test_words() -> None:
    assert text.duration(1) == "1 hour"
    assert text.duration(5) == "5 hours"
    assert text.duration(72) == "3 days"
    assert text.plural(1, "day") == "1 day"
    assert text.plural(2, "day") == "2 days"
    assert text.joined(["a"]) == "a"
    assert text.joined(["a", "b", "c"]) == "a, b and c"
    assert text.pretty("5 m3") == "5 m\u00b3"
