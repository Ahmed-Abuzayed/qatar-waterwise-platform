"""Overview: what happens in the district, why, and what needs attention."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui import charts
from ui.components import RISK_COLORS, alert_item, chart_card, legend, page_header
from ui.data import (
    DRIVER_LABELS,
    EVIDENCE_LABELS,
    NORMAL,
    RISK_LABELS,
    change,
    end_uses,
    hourly,
    last_day,
    needs_action,
    saved_by_repairs,
    service,
    zone_status,
)
from ui.item_list import item_list
from ui.map_marks import risk_marks
from ui.site_plan import site_plan
from ui.text import day, joined, m3, number, percent, plural, signed
from ui.theme import palette
from waterwise.anomaly_detection.incidents import SENSOR_ANOMALY
from waterwise.data.district import DEFAULT_PEAK_LIMIT_M3H, END_USE_LABELS

w = service()
p = palette()
incidents = w.incidents()
alerts = needs_action(incidents)
today = last_day()
tomorrow = w.forecaster.forecast(w.frames, "day")
limit_lph = DEFAULT_PEAK_LIMIT_M3H * 1000.0
limit = number(DEFAULT_PEAK_LIMIT_M3H)
avoidable = sum(x.abnormal_l_per_day for x in alerts)
peak = tomorrow.loc[tomorrow["predicted_l"].idxmax()]


def summary() -> str:
    """The situation in three sentences."""
    share = today.deviation_pct
    if abs(share) < 3:
        text = f"The district used **{m3(today.use_l)}** in the last 24 hours, about as much as expected."
    else:
        text = (
            f"The district used **{m3(today.use_l)}** in the last 24 hours, "
            f"**{percent(abs(share))} {'more' if share > 0 else 'less'} than expected**."
        )
    losses = [x for x in alerts if x.abnormal_l_per_day > 0]
    silent = [x for x in alerts if x.classification == SENSOR_ANOMALY]
    parts = []
    if losses:
        parts.append(f"**{plural(len(losses), 'problem wastes', 'problems waste')} about {m3(avoidable)} per day**")
    if silent:
        parts.append(f"{plural(len(silent), 'meter sends', 'meters send')} no usable data")
    text += f" {joined(parts)}." if parts else " No alert needs action."
    high = peak["predicted_l"] > limit_lph
    text += (
        f" Tomorrow's peak is expected at {peak['target_time']:%H:%M} with {m3(peak['predicted_l'])} per hour, "
        f"{'above' if high else 'below'} the shared limit of {limit}."
    )
    return text


with page_header("Doha Mixed-Use District", summary()), st.container(horizontal_alignment="right"):
    days = st.segmented_control(
        "Period for changes and savings",
        [7, 30, 90],
        default=30,
        required=True,
        format_func=lambda d: f"{d} days",
        key="period",
        persist_state="session",
    )

# ----- key figures ---------------------------------------------------------------------------------------------------
saved, ended = saved_by_repairs(incidents, days)
critical = sum(x.severity == "critical" for x in alerts)
with st.grid(3, min_column_width=230):
    st.metric(
        "Used in the last 24 hours",
        m3(today.use_l),
        f"{signed(today.deviation_pct, 1)}%",
        delta_color="inverse" if abs(today.deviation_pct) >= 3 else "off",
        delta_description=f"vs {m3(today.expected_l)} expected",
        border=True,
        height="stretch",
        help=(
            "Expected use comes from a demand model with people, weather and schedules as inputs."
            + (
                f" {percent(100 * today.estimated_share)} of the value is estimated, because a meter sent no data."
                if today.estimated_share > 0.005
                else ""
            )
        ),
    )
    total = float(tomorrow["predicted_l"].sum())
    st.metric(
        "Forecast for the next 24 hours",
        m3(total),
        f"{signed(100 * (total / today.use_l - 1), 1)}%",
        delta_color="off",
        delta_description="vs the last 24 hours",
        border=True,
        height="stretch",
    )
    over = today.peak_lph / limit_lph - 1
    st.metric(
        "Peak in the last 24 hours",
        f"{number(today.peak_lph / 1000)} m\u00b3/h",
        f"{signed(100 * over)}%",
        delta_color="inverse",
        delta_description=f"vs limit of {limit} at {today.peak_time:%H:%M}",
        border=True,
        height="stretch",
        help="The shared limit is an assumption of the simulation.",
    )
    st.metric(
        "Alerts that need action",
        len(alerts),
        plural(critical, "critical alert") if critical else None,
        delta_color="inverse",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Avoidable use",
        m3(avoidable),
        f"{percent(100 * avoidable / today.use_l)} of use",
        delta_color="off",
        delta_arrow="off",
        delta_description="per day, estimated",
        border=True,
        height="stretch",
        help="Sum of the abnormal use of all open alerts. It is only avoidable if the findings are right.",
    )
    st.metric(
        "Water saved by repairs",
        m3(saved),
        plural(ended, "problem ended", "problems ended"),
        delta_color="off",
        delta_arrow="off",
        delta_description=f"in {days} days, estimated",
        border=True,
        height="stretch",
        help=(
            "Estimate for slow leaks, open valves and wrong irrigation programs that ended in the period. It assumes that each "
            "loss would have gone on until today, for at most 30 days. Sudden breaks are not counted."
        ),
    )

# ----- map and alerts ------------------------------------------------------------------------------------------------
left, right = st.columns([3, 2])
with left, st.card("Where is the problem?", caption="Schematic site plan. Select a zone for details.", key="card-map"):
    status = zone_status(incidents)
    problems = {zone_id for zone_id, x in status.items() if x.risk != NORMAL}
    if zone := site_plan(risk_marks(status), key="overview-map", label_size=1.45, labels_for=problems):
        st.session_state["zone"] = zone
        st.switch_page("views/site_map.py")
    legend([(RISK_COLORS[r], t) for r, t in RISK_LABELS.items()])
with (
    right,
    st.card("Needs attention", caption="Largest loss first. Select an alert to see the evidence.", key="card-alerts"),
):
    picked = None
    if alerts:
        picked = item_list([alert_item(x) for x in alerts], key="overview-alerts")
    else:
        st.success("No open alerts.", icon=":material/check_circle:")
    if explained := [x for x in incidents if x.status == "active" and not x.is_actionable]:
        st.caption("Unusual, but explained. No repair needed:")
        picked = item_list([alert_item(x) for x in explained], key="overview-explained") or picked
    if picked:
        st.session_state["alert"] = picked
        st.switch_page("views/alerts.py")
    st.page_link("views/alerts.py", label="All alerts", icon=":material/arrow_forward:", icon_position="right")

# ----- use and forecast ----------------------------------------------------------------------------------------------
h = hourly()
recent = slice(h.measured.index[-7 * 24], None)
load = h.filled.sum(axis=1).loc[recent]
expected = h.expected.sum(axis=1).loc[recent]
table = pd.concat(
    [
        pd.DataFrame({"Time": load.index, "Measured": load / 1000, "Expected": expected / 1000}),
        pd.DataFrame(
            {
                "Time": tomorrow["target_time"],
                "Forecast": tomorrow["predicted_l"] / 1000,
                "Low": tomorrow["lower_l"] / 1000,
                "High": tomorrow["upper_l"] / 1000,
            }
        ),
    ]
)
gap = int(h.measured.loc[recent].isna().sum().sum())
chart_card(
    "Use and forecast of the district",
    charts.use_and_forecast(p, load, expected, tomorrow, limit_lph=limit_lph),
    table,
    key="use",
    caption="Cubic meters per hour, last seven days and the next 24 hours",
    alt=(
        f"Hourly water use of the last seven days with a daily peak of up to {number(load.max() / 1000)} cubic meters per hour, "
        "the expected use, and the forecast for the next day with an interval."
    ),
    note=(f"{plural(gap, 'meter hour')} without data: the chart uses the expected value there. " if gap else "")
    + "The interval is meant to contain 90% of the hours.",
)

# ----- why and where -------------------------------------------------------------------------------------------------
left, right = st.columns(2)
found = change(days)
with left:
    direction = "rose" if found.change_l > 0 else "fell"
    names = {name: DRIVER_LABELS[name].lower() for name in DRIVER_LABELS}
    chart_card(
        "Why did use change?",
        charts.drivers(p, found, height=330),
        pd.DataFrame(
            {
                "Reason": [DRIVER_LABELS[n] for n in found.drivers],
                "m\u00b3 per day": [v / 1000 for v in found.drivers.values()],
            }
        ),
        key="drivers",
        caption=f"Last {days} days vs the {days} days before, m\u00b3 per day",
        alt="Bars with the contribution of each reason to the change in daily use.",
        note=(
            f"Daily use {direction} by {number(abs(found.change_l) / 1000)} m\u00b3 ({percent(abs(found.change_pct), 1)}). "
            f"Main reason: {names[found.main]}. Estimated by the demand model."
        ),
    )
with right:
    uses = end_uses(days)
    shown = uses.assign(
        Purpose=uses["use"].map(END_USE_LABELS),
        Evidence=uses["evidence"].map(EVIDENCE_LABELS),
        daily=uses["l_per_day"] / 1000,
    )[["Purpose", "Evidence", "daily"]].rename(columns={"daily": "m\u00b3 per day"})
    chart_card(
        "Where does the water go?",
        charts.end_uses(p, uses, height=330),
        shown.sort_values("m\u00b3 per day", ascending=False),
        key="uses",
        caption=f"Average of the last {days} days, m\u00b3 per day",
        alt="Bars with the daily use for each purpose, split by how reliable the value is.",
        note=(
            "Only irrigation and the cooling plant have their own meters. Restrooms, kitchens and other indoor use share meters, "
            "so their split is an assumption."
        ),
    )
st.caption(f"Latest reading: {day(w.period[1], year=True)}, {w.period[1]:%H:%M}. All readings are simulated.")
