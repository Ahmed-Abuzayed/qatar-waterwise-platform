"""Savings: which actions help most, and a better schedule for the coming day."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ui import charts
from ui.components import CLASS_STYLE, chart_card, facts, page_header, section
from ui.data import service
from ui.item_list import Item, item_list
from ui.panels import schedule_card, task_table
from ui.text import day, flow, liters, m3, number, percent, plural, pretty, qar, signed
from ui.theme import palette
from waterwise.data.district import BUILDING_BY_ID
from waterwise.game_theory.regimes import CENTRALIZED, CURRENT
from waterwise.optimization.recommendations import (
    COORDINATE,
    REDUCE_IRRIGATION,
    REPLACE_FIXTURES,
    SHIFT_CLEANING,
    SHIFT_FLEXIBLE_USE,
    SHIFT_IRRIGATION,
    Recommendation,
)

ICONS = {
    COORDINATE: "group",
    REPLACE_FIXTURES: "faucet",
    REDUCE_IRRIGATION: "drop",
    SHIFT_IRRIGATION: "clock",
    SHIFT_CLEANING: "clock",
    SHIFT_FLEXIBLE_USE: "clock",
}
DISRUPTION_COLORS = {"none": "green", "low": "green", "medium": "orange", "high": "red"}

w = service()
p = palette()
actions = w.recommendations()
analysis = w.analyze()
today, plan = analysis.result[CURRENT], analysis.result[CENTRALIZED]
classes = {x.anomaly_id: x.classification for x in w.incidents(active_only=True)}
urgent = [r for r in actions if r.urgent]
stopped = sum(r.water_saving_l_per_day for r in urgent)

page_header(
    "Savings",
    "What to do first, what it saves and what speaks against it. Savings are estimates, costs are assumptions.",
)

# ----- key figures ---------------------------------------------------------------------------------------------------
with st.grid(4, min_column_width=210):
    st.metric(
        "Stop current losses",
        m3(stopped),
        f"{qar(sum(r.cost_saving_qar_per_day for r in urgent))} per day",
        delta_color="off",
        delta_arrow="off",
        delta_description=plural(sum(r.water_saving_l_per_day > 0 for r in urgent), "repair"),
        border=True,
        height="stretch",
        help="Per day, as long as the problems are not fixed. The savings are only real if the alerts are right.",
    )
    st.metric(
        "Coordinate the schedules",
        m3(1000 * (today.water - plan.water)),
        f"{percent(100 * (1 - plan.water / today.water), 1)} of use",
        delta_color="off",
        delta_arrow="off",
        delta_description=f"on {day(analysis.day.date)}",
        border=True,
        height="stretch",
        help="Water saved by the coordinated schedule on the coming day, compared with the current schedule.",
    )
    st.metric(
        "Lower the peak",
        f"{number(plan.peak)} m\u00b3/h",
        f"{signed(100 * (plan.peak / today.peak - 1))}%",
        delta_color="inverse",
        delta_description=f"from {number(today.peak)} m\u00b3/h",
        border=True,
        height="stretch",
        help=f"Highest hour of the coming day. The shared limit is {number(today.peak_limit)} m\u00b3 per hour.",
    )
    st.metric(
        "Energy-cost proxy",
        qar(plan.energy_cost),
        f"{signed(100 * (plan.energy_cost / today.energy_cost - 1))}%",
        delta_color="inverse",
        delta_description=f"from {qar(today.energy_cost)}",
        border=True,
        height="stretch",
        help=(
            f"Energy for supply and pumping per day: {number(plan.energy_kwh_per_m3, 1)} kWh per m\u00b3 at a simulated hourly "
            "price. It is a proxy, not an electricity bill."
        ),
    )


# ----- actions -------------------------------------------------------------------------------------------------------
def tone(r: Recommendation) -> str:
    """Status color for open problems, blue for improvements."""
    return CLASS_STYLE[classes[r.anomaly_id]][0] if r.anomaly_id in classes else p.blue


def days_text(days: float) -> str:
    """Payback time in days or years."""
    return plural(max(round(days), 1), "day") if days < 365 else f"{number(days / 365, 1)} years"


def row(r: Recommendation) -> Item:
    """Row of the ranked list."""
    icon = CLASS_STYLE[classes[r.anomaly_id]][1] if r.anomaly_id in classes else ICONS.get(r.action, "wrench")
    pays = "No direct saving" if r.payback_days is None else f"Pays back in {days_text(r.payback_days)}"
    return Item(
        item_id=str(r.priority),
        title=f"{r.priority}. {r.title}",
        text=f"{pays}, {r.confidence} confidence",
        value=liters(r.water_saving_l_per_day) if r.water_saving_l_per_day > 0 else "",
        unit="per day" if r.water_saving_l_per_day > 0 else "",
        tone=tone(r),
        icon=icon,
    )


def details(r: Recommendation) -> None:
    """Everything about one action."""
    where = "All buildings" if r.action == COORDINATE else BUILDING_BY_ID[r.building_id].name
    with st.card(r.title, caption=f"{where}: {r.action_label.lower()}", key="card-action"):
        with st.container(horizontal=True, gap="xsmall"):
            if r.urgent:
                st.badge("Do this now", icon=":material/priority_high:", color="red")
            else:
                st.badge("Improvement", icon=":material/trending_up:", color="blue")
            level = "No" if r.disruption == "none" else r.disruption.capitalize()
            st.badge(f"{level} disruption", color=DISRUPTION_COLORS[r.disruption])
            st.badge(f"{r.confidence.capitalize()} confidence", color="gray")
        st.markdown(f"**Why:** {pretty(r.reason)}")
        st.markdown(f"**What speaks against it:** {pretty(r.downside)}")
        facts(
            [
                ("Water saving per day", liters(r.water_saving_l_per_day) if r.water_saving_l_per_day else "None"),
                ("Cost saving per day", qar(r.cost_saving_qar_per_day) if r.cost_saving_qar_per_day > 0.5 else "None"),
                ("Cost of the action", qar(r.implementation_cost_qar)),
                ("Payback", "None" if r.payback_days is None else days_text(r.payback_days)),
                ("Lower peak", flow(r.peak_reduction_lph) if r.peak_reduction_lph >= 1 else "None"),
                ("Disruption", r.disruption.capitalize()),
                ("Confidence", r.confidence.capitalize()),
                ("Rank", f"{r.priority} of {len(actions)}"),
            ]
        )
        st.caption(f"How it was estimated: {pretty(r.estimate_basis)}")
        if COORDINATE in r.overlaps:
            st.info(
                "The coordinated schedule already includes this action. Do not add the savings.",
                icon=":material/layers:",
            )
        if r.anomaly_id and st.button("Open the alert", icon=":material/arrow_forward:", icon_position="right"):
            st.session_state["alert"] = r.anomaly_id
            st.switch_page("views/alerts.py")
        if r.action == COORDINATE:
            st.page_link("views/cooperation.py", label="Who gains and who pays?", icon=":material/handshake:")


section("Actions")
left, right = st.columns([2, 3])
ranks = [str(r.priority) for r in actions]
with left, st.card("Ranked actions", caption="Open problems first, then by net benefit", key="card-actions"):
    chosen = st.session_state.get("action", "1")
    chosen = chosen if chosen in ranks else "1"
    if actions:
        with st.container(height=600, border=False):
            if picked := item_list([row(r) for r in actions], key="actions", selected=chosen):
                st.session_state["action"] = picked
                st.rerun()
    else:
        st.success("Nothing to recommend.", icon=":material/check_circle:")
with right:
    if actions:
        details(actions[ranks.index(chosen)])
        st.caption(
            "Net benefit is the cost saving, reduced for low confidence and high disruption, minus the cost of the action "
            "spread over one year."
        )

saving = [r for r in actions if r.water_saving_l_per_day > 0]
chart_card(
    "Water saving by action",
    charts.action_savings(
        p,
        [r.title for r in saving],
        [r.water_saving_l_per_day / 1000 for r in saving],
        [p.neutral if COORDINATE in r.overlaps else p.blue for r in saving],
    ),
    pd.DataFrame(
        {
            "Rank": [r.priority for r in actions],
            "Action": [r.title for r in actions],
            "Water (L per day)": [r.water_saving_l_per_day for r in actions],
            "Savings (QAR per day)": [r.cost_saving_qar_per_day for r in actions],
            "Cost (QAR)": [r.implementation_cost_qar for r in actions],
            "Payback (days)": [r.payback_days if r.payback_days is not None else np.nan for r in actions],
            "Peak (L/h)": [r.peak_reduction_lph for r in actions],
            "Disruption": [r.disruption for r in actions],
            "Confidence": [r.confidence for r in actions],
        }
    ),
    key="action-savings",
    caption="Cubic meters per day. Gray: already part of the coordinated schedule, so do not add it.",
    alt="Bars with the estimated daily water saving of each action.",
    digits=0,
)

# ----- schedule ------------------------------------------------------------------------------------------------------
section(
    f"Better schedule for {day(analysis.day.date)}",
    "The optimizer moves irrigation, cleaning and tank refills of all buildings together. Showers, kitchens and cooling stay "
    "as they are. The plan is a recommendation: nothing is switched automatically.",
)
schedule_card(p, analysis, key="savings")
risk = analysis.risk[CENTRALIZED]
with st.card("What changes for each building?", caption="Hours and amounts on the coming day", key="card-tasks"):
    facts(
        [
            ("Water saved", m3(1000 * (today.water - plan.water), 1)),
            ("Hours over the limit", f"{today.overload_hours} \u2192 {plan.overload_hours}"),
            ("Disruption, as a cost", f"{qar(plan.disruption)} per day"),
            ("Net benefit", f"{qar(today.social_cost - plan.social_cost)} per day"),
            ("Limit kept", f"{percent(100 * risk.limit_kept)} of simulated days"),
        ],
        columns=5,
    )
    task_table(analysis, key="savings")
    st.caption(
        "Disruption is the assumed value of changed hours, less water and staff effort. The net benefit already includes it. "
        "The confidence in the saving is medium: all owners have to take part, and the prices are assumptions."
    )
