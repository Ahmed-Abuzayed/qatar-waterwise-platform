"""Alerts: what was found, why it was reported and what to do next."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui import charts
from ui.components import alert_item, chart_card, class_badge, facts, page_header
from ui.data import hourly, service
from ui.item_list import item_list
from ui.text import day, duration, flow, liters, moment, percent, pretty
from ui.theme import palette
from waterwise.anomaly_detection import Incident
from waterwise.anomaly_detection.incidents import (
    CAUSE_LABELS,
    CLASS_LABELS,
    CONFIRMED_LEAK,
    CONTINUOUS_FLOW,
    POSSIBLE_LEAK,
    RISING_FLOW,
)
from waterwise.data.district import BUILDING_BY_ID, ZONE_BY_ID
from waterwise.database.results import LEAK_CONFIRMED, NO_LEAK_FOUND

ACTIVE, ENDED = "Active", "Ended"
SEVERITY_COLORS = {"critical": "red", "high": "orange", "medium": "yellow", "low": "gray"}
CLASS_HELP = {
    "Confirmed leak": "An inspection on site found the leak.",
    "Possible leak": "The flow fits a leak, but only an inspection can confirm it.",
    "Operational issue": "Water runs at the wrong time or in the wrong amount, for example a wrong irrigation program.",
    "Sensor anomaly": "The meter sends no data or impossible data. This says nothing about the water.",
    "Unusual but explainable": "Use is high for a known reason, for example many visitors.",
}

w = service()
p = palette()
incidents = sorted(w.incidents(), key=lambda x: x.start_time, reverse=True)

page_header(
    "Alerts",
    "Rules, statistical tests and a machine-learning model watch every meter. Each alert says what was seen, what would be "
    "normal and how sure the finding is.",
)

# ----- list ----------------------------------------------------------------------------------------------------------
wanted = st.session_state.pop("alert", None)
if wanted:
    st.session_state["alert-open"] = wanted
    # Make sure that the filters show the alert that was chosen on another page.
    target = next((x for x in incidents if x.anomaly_id == wanted), None)
    if target:
        st.session_state["alert-status"] = ACTIVE if target.status == "active" else ENDED
        st.session_state["alert-classes"] = []

left, right = st.columns([2, 3])
with left, st.card("Findings", caption="Newest first", key="card-list"):
    status = st.segmented_control(
        "Status", [ACTIVE, ENDED], default=ACTIVE, required=True, key="alert-status", label_visibility="collapsed",
        format_func=lambda s: f"{s} ({sum((x.status == 'active') == (s == ACTIVE) for x in incidents)})",
    )  # fmt: skip
    in_status = [x for x in incidents if (x.status == "active") == (status == ACTIVE)]
    present = [c for c in CLASS_LABELS if any(x.classification == c for x in in_status)]
    classes = st.pills(
        "Kind", present, selection_mode="multi", format_func=CLASS_LABELS.__getitem__, key="alert-classes",
        help="\n\n".join(f"**{name}:** {text}" for name, text in CLASS_HELP.items()),
    )  # fmt: skip
    shown = [x for x in in_status if not classes or x.classification in classes]
    ids = [x.anomaly_id for x in shown]
    current = st.session_state.get("alert-open")
    if current not in ids and ids:
        most_urgent = max(shown, key=lambda x: (x.is_actionable, x.abnormal_l_per_day))
        current = most_urgent.anomaly_id
    if shown:
        with st.container(height=640 if len(shown) > 7 else "content", border=False):
            if picked := item_list([alert_item(x) for x in shown], key=f"alerts-{status}", selected=current):
                st.session_state["alert-open"] = picked
                st.rerun()
    else:
        st.info("No finding of this kind.", icon=":material/check_circle:")


# ----- details -------------------------------------------------------------------------------------------------------
def inspection(x: Incident) -> None:
    """Result of the on-site check, or a form to record one."""
    if done := w.inspections().get(x.anomaly_id):
        result = "found the leak" if done.outcome == LEAK_CONFIRMED else "found no leak, so the alert was closed"
        by = f" by {done.inspector}" if done.inspector else ""
        text = f"The inspection on {day(pd.Timestamp(done.inspected_at), year=True)}{by} {result}."
        st.success(f"{text} {done.note}", icon=":material/plumbing:")
        if st.button("Remove the inspection", icon=":material/undo:", help="Shows the finding of the detector again."):
            w.undo_inspection(x.anomaly_id)
            st.session_state["alert"] = x.anomaly_id
            st.rerun()
        return
    with st.popover("Record an inspection", icon=":material/plumbing:"):
        st.markdown(
            "Only a check on site can confirm a leak. The entry is part of the simulation and can be removed again."
        )
        note = st.text_input("What was found?", max_chars=200, placeholder="For example: worn valve seat replaced")
        found, nothing = st.columns(2)
        outcome = None
        if found.button("Leak found", type="primary", width="stretch"):
            outcome = LEAK_CONFIRMED
        if nothing.button("No leak found", width="stretch"):
            outcome = NO_LEAK_FOUND
        if outcome:
            w.record_inspection(
                x.anomaly_id, outcome, inspector="Dashboard user (simulated)", note=note, is_simulated=True
            )
            st.session_state["alert"] = x.anomaly_id
            st.rerun()


def details(x: Incident) -> None:
    """Everything about one alert."""
    zone, building = ZONE_BY_ID[x.zone_id], BUILDING_BY_ID[x.building_id]
    with st.card(CAUSE_LABELS[x.cause], caption=f"{zone.name}, {building.name}", key="card-details"):
        with st.container(horizontal=True, gap="xsmall"):
            class_badge(x)
            st.badge(f"{x.severity.capitalize()} severity", color=SEVERITY_COLORS[x.severity])
            st.badge(f"{x.confidence.capitalize()} confidence", color="gray")
        st.markdown(pretty(x.explanation))
        items = [
            ("Start", moment(x.start_time)),
            ("Reported", moment(x.detected_at)),
            ("Duration" if x.status != "active" else "Running for", duration(x.duration_h)),
        ]
        if x.abnormal_l_per_day:
            items += [
                ("Abnormal flow", flow(x.abnormal_flow_lph)),
                ("Abnormal use per day", liters(x.abnormal_l_per_day)),
                ("Lost so far" if x.status == "active" else "Lost in total", liters(x.abnormal_total_l)),
            ]
        if x.leak_probability is not None:
            share = 100 * x.leak_probability
            text = "Confirmed" if x.classification == CONFIRMED_LEAK else "Over 99%" if share > 99 else percent(share)
            items.append(("Leak probability", text))
        items.append(("Meter", x.meter_id))
        facts(items)
        if x.status != "active":
            step = f"**Ended.** Advice while it was active: {x.recommended_action}"
        elif x.classification == CONFIRMED_LEAK:
            step = "**Next step:** Repair the leak and check in the next two nights that the flow is back to normal."
        else:
            step = f"**Next step:** {x.recommended_action}"
        st.info(pretty(step), icon=":material/task_alt:")
        if x.classification in (POSSIBLE_LEAK, CONFIRMED_LEAK):
            inspection(x)
    with st.card("Evidence", caption="Observed values next to the normal ones", key="card-evidence"):
        rows = [e for e in x.evidence if e["normal"]]
        st.table(
            pd.DataFrame(rows)
            .rename(columns={"observation": "Observation", "value": "Observed", "normal": "Normal"})
            .set_index("Observation")
        )
        for e in x.evidence:
            if not e["normal"]:
                st.caption(f"{e['observation']}: {e['value']}")


chosen = next((x for x in shown if x.anomaly_id == current), None)
if chosen is None:
    st.stop()
with right:
    details(chosen)

# ----- charts --------------------------------------------------------------------------------------------------------
h = hourly()
end = h.measured.index[-1]
margin = pd.Timedelta(days=3 if chosen.duration_h < 96 else 6)
window = slice(max(chosen.start_time - margin, h.measured.index[0]), min(chosen.end_time + margin, end))
actual, expected = h.measured.loc[window, chosen.meter_id], h.expected.loc[window, chosen.meter_id]
flagged = pd.Series(w.detection.contexts[chosen.meter_id].flagged, index=h.measured.index).loc[window]
table = pd.DataFrame(
    {
        "Time": actual.index,
        "Measured (L/h)": actual.to_numpy(),
        "Expected (L/h)": expected.to_numpy(),
        "Abnormal": flagged.to_numpy(),
    }
)
zone_name = ZONE_BY_ID[chosen.zone_id].name
if chosen.cause in (RISING_FLOW, CONTINUOUS_FLOW):
    first = max(chosen.start_time - pd.Timedelta(days=28), h.measured.index[0])
    both = pd.DataFrame({"measured": h.measured[chosen.meter_id], "expected": h.expected[chosen.meter_id]}).loc[
        first : chosen.end_time + margin
    ]
    night = both[both.index.hour.isin([1, 2, 3, 4])]
    nights = night.groupby(night.index.normalize()).mean()
    chart_card(
        f"Night flow of {zone_name}",
        charts.night_flow(p, nights, chosen.start_time),
        pd.DataFrame(
            {"Night": nights.index, "Measured (L/h)": nights["measured"], "Expected (L/h)": nights["expected"]}
        ),
        key="night",
        caption="Average from 01:00 to 05:00, when normal use is lowest. Red: period of the alert.",
        alt="Average night flow for each night, measured and expected, with the period of the alert highlighted.",
        digits=0,
    )
chart_card(
    f"Hourly use of {zone_name}",
    charts.alert_period(p, actual, expected, chosen.start_time, min(chosen.end_time, end), chosen.detected_at),
    table,
    key="alert-chart",
    caption=f"{day(actual.index[0])} to {day(actual.index[-1])}. Red: period of the alert.",
    alt="Hourly measured and expected use around the alert, with the period of the alert highlighted.",
    digits=0,
)
