"""Site map: status and details of every zone."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui import charts
from ui.components import RISK_COLORS, chart_card, class_badge, data_table, facts, legend, page_header
from ui.data import NORMAL, RISK_HELP, RISK_LABELS, hourly, service, zone_status
from ui.map_marks import intensity_marks, risk_marks
from ui.site_plan import site_plan
from ui.text import m3, number, percent, pretty, signed
from ui.theme import is_dark, palette
from waterwise.data.district import BUILDING_TYPE_LABELS, BUILDINGS, ZONE_BY_ID, ZONES

RISK, INTENSITY = "Risk", "Water per area"

w = service()
p = palette()
status = zone_status(w.incidents())
if st.session_state.get("zone") not in ZONE_BY_ID:
    order = list(RISK_LABELS)
    st.session_state["zone"] = max(status, key=lambda z: (order.index(status[z].risk), status[z].day.use_l))

with (
    page_header(
        "Site map",
        "Ten zones in five buildings and three irrigated areas, each with its own water meter. Select a zone.",
    ),
    st.container(horizontal_alignment="right"),
):
    color_by = st.segmented_control(
        "Color zones by", [RISK, INTENSITY], default=RISK, required=True, key="map-color", persist_state="session"
    )

left, right = st.columns([3, 2])
with left, st.card("District", caption="Schematic plan, not a real place", key="card-plan"):
    marks = risk_marks(status) if color_by == RISK else intensity_marks(status, p)
    size = 1.3 if color_by == RISK else 1.12
    picked = site_plan(marks, key="plan", selected=st.session_state["zone"], label_size=size)
    if picked and picked != st.session_state["zone"]:
        st.session_state["zone"] = picked
        st.rerun()
    if color_by == RISK:
        legend([(RISK_COLORS[r], t) for r, t in RISK_LABELS.items()])
    else:
        dark = is_dark()
        paper = "#333c46" if dark else "#f7f9fb"
        shades = [f"color-mix(in oklab, {p.blue} {k}%, {paper})" for k in (10, 50, 90)]
        legend(list(zip(shades, ["Low", "Medium", "High use per square meter"], strict=True)))

with right:
    zone_id = st.session_state["zone"]
    zone, now = ZONE_BY_ID[zone_id], status[zone_id]
    building = next(b for b in BUILDINGS if b.building_id == zone.building_id)
    with st.card(
        zone.name, caption=f"{building.name} ({BUILDING_TYPE_LABELS[building.building_type]})", key="card-zone"
    ):
        chosen = st.selectbox(
            "Zone", [z.zone_id for z in ZONES], index=[z.zone_id for z in ZONES].index(zone_id),
            format_func=lambda z: ZONE_BY_ID[z].name, label_visibility="collapsed", key=f"zone-list-{zone_id}",
        )  # fmt: skip
        if chosen != zone_id:
            st.session_state["zone"] = chosen
            st.rerun()
        if now.incident:
            class_badge(now.incident)
            st.markdown(pretty(now.incident.explanation))
            if st.button("Open the alert", icon=":material/arrow_forward:", icon_position="right"):
                st.session_state["alert"] = now.incident.anomaly_id
                st.switch_page("views/alerts.py")
        else:
            st.badge(RISK_LABELS[NORMAL], icon=":material/check:", color="green")
            st.markdown(RISK_HELP[NORMAL])
        people = w.frames[zone.meter_id]["occupancy"].iloc[-1]
        facts(
            [
                ("Last 24 hours", m3(now.day.use_l, 1)),
                ("Expected", m3(now.day.expected_l, 1)),
                ("Difference", f"{signed(now.day.deviation_pct, 1)}%"),
                ("Per square meter", f"{number(now.intensity, 1)} L per day"),
                ("Area", f"{number(zone.area_m2)} m\u00b2"),
                ("People now", number(people) if zone.kind == "indoor" else "Not used"),
                ("Meter", zone.meter_id),
                (
                    "Data",
                    "Complete"
                    if now.day.estimated_share < 0.005
                    else f"{percent(100 * now.day.estimated_share)} estimated",
                ),
            ],
            columns=2,
        )

h = hourly()
actual, expected = h.measured[zone.meter_id].iloc[-14 * 24 :], h.expected[zone.meter_id].iloc[-14 * 24 :]
chart_card(
    f"{zone.name}: last 14 days",
    charts.small_history(p, actual, expected),
    pd.DataFrame({"Time": actual.index, "Measured (L/h)": actual.to_numpy(), "Expected (L/h)": expected.to_numpy()}),
    key="zone-history",
    caption="Measured use and the use the demand model expects from people, weather and schedules",
    alt=f"Hourly measured and expected use of {zone.name} in the last 14 days.",
    digits=0,
)

with st.card("All zones", caption="Values of the last 24 hours", key="card-zones"):
    rows = []
    for z in ZONES:
        s = status[z.zone_id]
        rows.append(
            {
                "Building": s.building,
                "Zone": z.name,
                "Status": RISK_LABELS[s.risk],
                "Use (m\u00b3)": s.day.use_l / 1000,
                "Expected (m\u00b3)": s.day.expected_l / 1000,
                "Difference (%)": s.day.deviation_pct,
                "L/m\u00b2 per day": s.intensity,
                "Meter": z.meter_id,
            }
        )
    data_table(pd.DataFrame(rows), digits=1, key="zones-table", height="content")
