"""Forecast: expected use of the next hour, day or week, with its uncertainty and its reasons."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ui import charts
from ui.components import chart_card, page_header
from ui.data import DRIVER_LABELS, driver_series, forecast_change, hourly, service
from ui.text import NBSP, flow, m3, number, percent, signed
from ui.theme import palette
from waterwise.data.district import BUILDINGS, ZONE_BY_METER, ZONES
from waterwise.forecasting.backtest import aggregate
from waterwise.forecasting.features import HORIZONS
from waterwise.forecasting.metrics import wape
from waterwise.forecasting.models import BLEND, BOOSTING, LINEAR, MOVING_AVERAGE, SEASONAL_NAIVE

HORIZON_NAMES = {"hour": "Next hour", "day": "Next 24 hours", "week": "Next 7 days"}
PAST_DAYS = {"hour": 2, "day": 4, "week": 7}
MODEL_NAMES = {
    SEASONAL_NAIVE: "Repeat last week",
    MOVING_AVERAGE: "Average of last 7 days",
    LINEAR: "Linear regression",
    BOOSTING: "Gradient boosting",
    BLEND: "Average of linear and boosting",
}

w = service()
p = palette()
fc = w.forecaster

scopes: dict[str, tuple[str, str | None, tuple[str, ...]]] = {"Whole district": ("district", None, tuple(w.frames))}
for b in BUILDINGS:
    scopes[b.name] = (
        "building",
        b.building_id,
        tuple(m for m in w.frames if ZONE_BY_METER[m].building_id == b.building_id),
    )
for z in ZONES:
    scopes[f"Zone: {z.name}"] = ("meter", z.meter_id, (z.meter_id,))

page_header(
    "Forecast",
    "How much water will be needed, how sure is that, and what drives it? The models learn from the simulated history and "
    "know the irrigation and cleaning schedules in advance.",
)
with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
    name = st.selectbox("Area", list(scopes), key="forecast-scope", width=330)
    horizon = st.segmented_control(
        "Period",
        list(HORIZONS),
        default="day",
        required=True,
        format_func=HORIZON_NAMES.__getitem__,
        key="forecast-horizon",
    )
    level = st.segmented_control(
        "Interval", [80, 90, 95], default=90, required=True, format_func=lambda v: f"{v}%", key="forecast-level",
        help="Share of the hours that the interval is meant to contain.",
    )  # fmt: skip
scope, scope_id, meters = scopes[name]

forecast = fc.forecast(w.frames, horizon, scope=scope, scope_id=scope_id, level=level / 100)
history = fc.history(horizon, scope, scope_id)
error = wape(history["actual"], history["predicted"])
naive_rows = fc.validation[
    (fc.validation["horizon"] == horizon)
    & fc.validation["meter_id"].isin(meters)
    & fc.validation["model"].isin(MODEL_NAMES)
]
by_model = {m: wape(g["actual"], g["predicted"]) for m, g in aggregate(naive_rows).groupby("model")}
naive = by_model[SEASONAL_NAIVE]
used = fc.champions[horizon]

# ----- key figures ---------------------------------------------------------------------------------------------------
h = hourly()
load = h.filled[list(meters)].sum(axis=1)
total = float(forecast["predicted_l"].sum())
top = forecast.loc[forecast["predicted_l"].idxmax()]
steps = HORIZONS[horizon]
highest = float(load.iloc[-168:].max())
before = float(load.iloc[-steps:].sum())
with st.grid(3, min_column_width=230):
    if horizon == "hour":
        st.metric(
            f"Forecast for {top['target_time']:%H:%M} to {top['target_time'] + pd.Timedelta(hours=1):%H:%M}",
            flow(total, like=highest),
            delta_description=f"{flow(top['lower_l'], like=highest)} to {flow(top['upper_l'], like=highest)} with {level}% confidence",
            border=True,
            height="stretch",
        )
    else:
        st.metric(
            f"Forecast for the {HORIZON_NAMES[horizon].lower()}",
            m3(total, 0 if total > 99_500 else 1),
            f"{signed(100 * (total / before - 1), 1)}%" if before else None,
            delta_color="off",
            delta_description=f"vs the last {'24 hours' if horizon == 'day' else '7 days'}",
            border=True,
            height="stretch",
        )
    if horizon == "hour":
        same = load.iloc[-168]
        st.metric(
            "Same hour last week",
            flow(same, like=highest),
            border=True,
            height="stretch",
            help="Measured use, one week before the forecast hour.",
        )
    else:
        st.metric(
            "Highest hour",
            flow(top["predicted_l"], like=highest),
            delta_description=f"{top['target_time']:%A}, {top['target_time']:%H:%M}",
            border=True,
            height="stretch",
        )
    st.metric(
        "Typical error",
        percent(error, 1),
        delta_description=f"vs {percent(naive, 1)} for repeating last week",
        border=True,
        height="stretch",
        help=(
            "Total absolute error in percent of total use (WAPE) in the last five weeks. In each of these weeks the models only "
            "knew the data before it."
        ),
    )

# ----- chart with drivers --------------------------------------------------------------------------------------------
past_hours = PAST_DAYS[horizon] * 24
actual = load.iloc[-past_hours:]
earlier = history["predicted"].reindex(actual.index)
inputs = driver_series(horizon, meters, past_hours)
table = pd.DataFrame({"Time": [*actual.index, *forecast["target_time"]]})
table["Measured (L/h)"] = [*actual, *[np.nan] * steps]
table["Earlier forecast (L/h)"] = [*earlier, *[np.nan] * steps]
for column, label in (("predicted_l", "Forecast (L/h)"), ("lower_l", "Low (L/h)"), ("upper_l", "High (L/h)")):
    table[label] = [*[np.nan] * past_hours, *forecast[column]]
labels = {"temperature": "Temperature (\u00b0C)", "occupancy": "People", "irrigation": "Irrigation zones running"}
for column, label in labels.items():
    if column in inputs:
        table[label] = inputs[column].to_numpy()
missing = int(h.measured[list(meters)].iloc[-past_hours:].isna().sum().sum())
chart_card(
    f"{name.removeprefix('Zone: ')}: measured use and forecast",
    charts.forecast_with_drivers(p, actual, earlier, forecast, inputs, level=level),
    table,
    key="forecast",
    caption="In the lower panels, gray is measured and blue is assumed for the forecast.",
    alt="Hourly use with the forecast and its interval, above the temperature, the number of people and the irrigation schedule.",
    note=(
        "The earlier forecast is what the model would have predicted for hours that are now known. Future weather and occupancy are "
        "averages of comparable recent hours, not a weather forecast."
        + (f" {missing} meter hours without data show the expected value." if missing else "")
    ),
    digits=0,
)

# ----- reasons and quality -------------------------------------------------------------------------------------------
left, right = st.columns(2)
with left:
    if horizon == "hour":
        with st.card("What drives the next hour?", key="card-next-hour"):
            last = load.iloc[-1]
            st.markdown(
                f"The model mainly looks at the last hours, the same hour of earlier days and the schedules. The last measured hour "
                f"was {flow(last, like=highest)}, the next one is expected at **{flow(total, like=highest)}**. Choose a longer period to see the effect of "
                "weather, people and irrigation."
            )
    else:
        found = forecast_change(horizon, meters)
        reasons = {**DRIVER_LABELS, "unexplained": "Leaks and other deviations"}
        direction = "more" if found.change_l > 0 else "less"
        chart_card(
            "Why is it different from last week?",
            charts.drivers(p, found, reasons, height=270),
            pd.DataFrame(
                {
                    "Reason": [reasons[n] for n in found.drivers],
                    "m\u00b3 per day": [v / 1000 for v in found.drivers.values()],
                }
            ),
            key="forecast-drivers",
            caption="Forecast vs the average of the last seven days, m\u00b3 per day",
            alt="Bars with the contribution of each reason to the difference between the forecast and the last seven days.",
            note=(
                f"The forecast is {number(abs(found.change_l) / 1000, 1)}{NBSP}m\u00b3 per day {direction} than the last seven days "
                f"({signed(found.change_pct, 1)}%). Extra use of the last days, such as leaks or an event, is continued only in part."
            ),
        )
with right:
    order = [m for m in MODEL_NAMES if m in by_model]
    chart_card(
        "How good are the models?",
        charts.error_bars(p, [MODEL_NAMES[m] for m in order], [by_model[m] for m in order], order.index(used)),
        pd.DataFrame({"Model": [MODEL_NAMES[m] for m in order], "Error (%)": [by_model[m] for m in order]}),
        key="models",
        caption="Error in percent of use in the last five weeks. Blue: used here.",
        alt="Bars with the forecast error of five models. The model in use is highlighted.",
        note=(
            "The average of linear regression and gradient boosting is the default. Another model replaces it only if its recent "
            "error is at least 5% lower. A longer test over 31 weeks is on the page Method and results."
        ),
    )
