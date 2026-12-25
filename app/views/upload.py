"""Upload data: check a file with meter readings, find leaks in it and forecast the next days."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from ui import charts
from ui.components import alert_item, chart_card, page_header, section
from ui.item_list import item_list
from ui.panels import alert_summary, evidence_table
from ui.text import day, joined, number, percent, plural, pretty
from ui.theme import palette
from waterwise.anomaly_detection.pipeline import DetectionResult, detect_anomalies
from waterwise.config import PROJECT_ROOT
from waterwise.data.io import read_upload, split_by_meter
from waterwise.data.validation import DataValidationError, ValidationReport
from waterwise.forecasting.models import BLEND, BOOSTING, LINEAR, MOVING_AVERAGE, SEASONAL_NAIVE
from waterwise.forecasting.service import ForecastError, ForecastService

SAMPLES: dict[str, tuple[str, str]] = {
    "Hotel": ("upload_example.csv", "Eight weeks of a hotel meter with all columns"),
    "Only time and use": ("upload_minimal.csv", "The same readings with two columns, in cubic meters"),
    "File with errors": ("upload_messy.csv", "Three weeks with gaps, duplicates and impossible values"),
}
FORECAST_METHODS = {
    SEASONAL_NAIVE: "the use of the same hour one week before",
    MOVING_AVERAGE: "average use of the same hour in the last seven days",
    LINEAR: "a linear model",
    BOOSTING: "boosted decision trees",
    BLEND: "average of a linear model and boosted decision trees",
}
COLUMNS = pd.DataFrame(
    [
        ("timestamp", "Needed. Start of the hour in local time, for example 2026-05-31 14:00"),
        ("consumption_l", "Needed. Water use of the hour in liters. Or consumption_m3 in cubic meters"),
        ("meter_id", "Needed for files with several meters"),
        ("occupancy", "Helps to tell busy days from leaks. Number of people in the building"),
        ("temperature_c", "Helps to tell hot days from leaks. Outdoor temperature"),
        (
            "irrigation_on, cleaning_on, event_flag",
            "Helps to find water at the wrong time. 1 while it runs, otherwise 0",
        ),
    ],
    columns=["Column", "What it is for"],
).set_index("Column")


@dataclass(frozen=True)
class Upload:
    """A checked file with its analysis."""

    digest: str
    name: str
    clean: pd.DataFrame
    report: ValidationReport
    frames: dict[str, pd.DataFrame]
    detection: DetectionResult
    forecaster: ForecastService | None
    forecast_problem: str


def analyze(content: bytes, name: str, digest: str) -> Upload:
    """Check the file, look for anomalies and train the forecast."""
    forecaster, problem = None, ""
    box = st.empty()
    try:
        with box, st.status("Analyzing the file ...", expanded=True):
            st.write("Checking the readings")
            clean, report = read_upload(content)
            frames = split_by_meter(clean)
            st.write("Looking for leaks and sensor problems")
            detection = detect_anomalies(frames)
            st.write("Training and testing the forecast")
            try:
                forecaster = ForecastService.train(frames)
            except ForecastError as exc:
                problem = str(exc)
    finally:
        box.empty()
    return Upload(digest, name, clean, report, frames, detection, forecaster, problem)


p = palette()
page_header(
    "Upload data",
    "Check your own hourly meter readings. The file is only analyzed in the memory of this app. It is not saved, and it is gone "
    "when you close the page.",
)

# ----- file ----------------------------------------------------------------------------------------------------------
left, right = st.columns([2, 3])
with left, st.card("Choose a file", key="card-file"):
    file = st.file_uploader("CSV file with hourly readings", type=["csv", "txt"], key="upload-file")
    example = st.pills(
        "Or try an example with simulated data", list(SAMPLES), key="upload-example", disabled=file is not None,
        help="\n\n".join(f"**{name}:** {text}" for name, (_, text) in SAMPLES.items()),
    )  # fmt: skip
    with st.popover("Download the examples", icon=":material/download:", type="tertiary"):
        for name, (path, text) in SAMPLES.items():
            st.download_button(
                name, (PROJECT_ROOT / "data" / "sample" / path).read_bytes(), path, "text/csv", key=f"sample-{path}",
                help=text, on_click="ignore", width="stretch",
            )  # fmt: skip
with right, st.card("Columns", caption="Common other names, such as datetime or liters, also work", key="card-columns"):
    st.table(COLUMNS)
    st.caption(
        "Alerts need at least two weeks of data, forecasts at least four. From ten weeks on, the full forecast models are used."
    )

content, name = None, ""
if file is not None:
    content, name = file.getvalue(), file.name
elif example:
    name = SAMPLES[example][0]
    content = (PROJECT_ROOT / "data" / "sample" / name).read_bytes()
if content is None:
    st.session_state.pop("upload", None)
    st.stop()

digest = hashlib.sha256(content).hexdigest()
upload: Upload | None = st.session_state.get("upload")
if upload is None or upload.digest != digest:
    st.session_state.pop("upload", None)
    try:
        upload = analyze(content, name, digest)
    except DataValidationError as exc:
        st.error(f"This file cannot be analyzed. {exc}", icon=":material/error:")
        st.stop()
    st.session_state["upload"] = upload

# ----- data check ----------------------------------------------------------------------------------------------------
report, detection = upload.report, upload.detection
section(f"Results for {upload.name}")
missing = upload.clean["consumption_l"].isna()
active = detection.active()
with st.grid(4, min_column_width=190):
    st.metric(
        "Hours",
        number(report.rows_out),
        plural(report.meters, "meter"),
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Period", f"{day(report.first_timestamp)} to {day(report.last_timestamp)}",
        plural(round((report.last_timestamp - report.first_timestamp) / pd.Timedelta(days=1)), "day"),
        delta_color="off", delta_arrow="off", border=True, height="stretch",
    )  # fmt: skip
    st.metric(
        "Hours without data", number(missing.sum()), percent(100 * missing.mean(), 1), delta_color="off", delta_arrow="off",
        border=True, height="stretch",
    )  # fmt: skip
    st.metric(
        "Alerts", number(len(detection.incidents)), f"{number(len(active))} active", delta_color="off", delta_arrow="off",
        border=True, height="stretch",
    )  # fmt: skip

with st.card("Data check", caption="Everything that was corrected or left out", key="card-check"):
    if report.issues:
        labels = {"warning": "Warning", "info": "Note"}
        issues = [
            (x.message.rstrip("."), labels[x.severity], number(x.count) if x.count else "") for x in report.issues
        ]
        st.table(pd.DataFrame(issues, columns=["Finding", "Kind", "Rows"]).set_index("Finding"))
    else:
        st.success("No problems found.", icon=":material/check_circle:")

meters = list(upload.frames)
meter = meters[0]
if len(meters) > 1:
    meter = st.selectbox("Meter", meters, key="upload-meter")


# ----- use and forecast ----------------------------------------------------------------------------------------------
def measured_and_expected(meter_id: str) -> tuple[pd.Series, pd.Series]:
    """Hourly use of one meter. The expected use is empty if the file is too short to learn it."""
    measured = upload.frames[meter_id]["consumption_l"].astype(float)
    context = detection.contexts.get(meter_id)
    normal = pd.Series(context.expected, index=measured.index) if context is not None else pd.Series(dtype=float)
    return measured, normal


frame = upload.frames[meter]
actual, expected = measured_and_expected(meter)
if upload.forecaster is None:
    st.info(f"No forecast: {upload.forecast_problem}", icon=":material/info:")
else:
    horizon = st.segmented_control(
        "Forecast", ["day", "week"], default="day", required=True, key="upload-horizon",
        format_func={"day": "Next 24 hours", "week": "Next 7 days"}.__getitem__,
    )  # fmt: skip
    forecast = upload.forecaster.forecast(upload.frames, horizon, scope="meter", scope_id=meter)
    history = upload.forecaster.history(horizon, "meter", meter)
    error = 100 * (history["actual"] - history["predicted"]).abs().sum() / history["actual"].abs().sum()
    drivers = ["the hour of the week"]
    drivers += ["the people"] if frame["occupancy"].notna().any() else []
    drivers += ["the weather"] if frame["temperature_c"].notna().any() else []
    past = 24 * (3 if horizon == "day" else 14)
    recent, usual = actual.iloc[-past:], expected.iloc[-past:]
    shown = pd.concat(
        [
            pd.DataFrame({"Time": recent.index, "Measured (L/h)": recent.to_numpy()}),
            pd.DataFrame(
                {
                    "Time": forecast["target_time"],
                    "Forecast (L/h)": forecast["predicted_l"],
                    "Low (L/h)": forecast["lower_l"],
                    "High (L/h)": forecast["upper_l"],
                }
            ),
        ]
    )
    chart_card(
        f"Use and forecast of {meter}",
        charts.use_and_forecast(p, recent, usual, forecast),
        shown,
        key="upload-chart",
        caption=f"Expected: normal use for {joined(drivers)}",
        alt="Measured and expected use of the last days, followed by the forecast with its interval.",
        note=(
            f"Method: {FORECAST_METHODS[upload.forecaster.champions[horizon]]}. In tests on the last weeks of this file, it was off "
            f"by {percent(error, 1)} of the use."
        ),
        digits=0,
    )

# ----- alerts --------------------------------------------------------------------------------------------------------
section(
    "Alerts", "Possible leaks and sensor problems in this file, newest first. Only an inspection can confirm a leak."
)
for skipped, reason in detection.skipped.items():
    st.info(f"{skipped} was not checked. {reason}", icon=":material/info:")
found = sorted(detection.incidents, key=lambda x: (x.status == "active", x.start_time), reverse=True)
if not found:
    if len(detection.skipped) < len(meters):
        st.success("Nothing unusual was found.", icon=":material/check_circle:")
else:
    left, right = st.columns([2, 3])
    ids = [x.anomaly_id for x in found]
    current = st.session_state.get("upload-alert")
    current = current if current in ids else ids[0]
    with left, st.card("Findings", key="card-upload-list"):
        if picked := item_list([alert_item(x) for x in found], key=f"upload-list-{digest[:8]}", selected=current):
            st.session_state["upload-alert"] = picked
            st.rerun()
    x = next(x for x in found if x.anomaly_id == current)
    with right:
        with st.card(x.title, key="card-upload-alert"):
            alert_summary(x)
            st.info(pretty(f"**Next step:** {x.recommended_action}"), icon=":material/task_alt:")
            with st.expander("Evidence"):
                evidence_table(x)
        measured, normal = measured_and_expected(x.meter_id)
        margin = pd.Timedelta(days=3 if x.duration_h < 96 else 6)
        window = slice(max(x.start_time - margin, measured.index[0]), min(x.end_time + margin, measured.index[-1]))
        around, normal = measured.loc[window], normal.loc[window]
        chart_card(
            "Use around the alert",
            charts.alert_period(p, around, normal, x.start_time, min(x.end_time, measured.index[-1]), x.detected_at),
            pd.DataFrame(
                {"Time": around.index, "Measured (L/h)": around.to_numpy(), "Expected (L/h)": normal.to_numpy()}
            ),
            key="upload-period",
            caption="Red: period of the alert",
            alt="Measured and expected use around the alert.",
            digits=0,
        )

# ----- downloads -----------------------------------------------------------------------------------------------------
section("Downloads")
with st.container(horizontal=True, gap="small"):
    st.download_button(
        "Cleaned readings", upload.clean.to_csv(index=False).encode(), "cleaned_readings.csv", "text/csv",
        icon=":material/download:", on_click="ignore",
    )  # fmt: skip
    if detection.incidents:
        table = pd.DataFrame(
            [
                {
                    "meter_id": x.meter_id,
                    "kind": x.classification,
                    "cause": x.cause,
                    "status": x.status,
                    "start_time": x.start_time,
                    "end_time": x.end_time,
                    "confidence": x.confidence,
                    "leak_probability": x.leak_probability,
                    "abnormal_l_per_day": round(x.abnormal_l_per_day),
                    "explanation": x.explanation,
                }
                for x in detection.incidents
            ]
        )
        st.download_button(
            "Alerts",
            table.to_csv(index=False).encode(),
            "alerts.csv",
            "text/csv",
            icon=":material/download:",
            on_click="ignore",
        )
    if upload.forecaster is not None:
        st.download_button(
            "Forecast", forecast.to_csv(index=False).encode(), "forecast.csv", "text/csv", icon=":material/download:",
            on_click="ignore",
        )  # fmt: skip
