"""Cooperation: what happens if every building decides alone, and how to share the gain of working together."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ui import charts
from ui.components import CHART_CONFIG, chart_card, data_table, facts, page_header, section
from ui.data import service
from ui.panels import SHORT, gains_card, sharing_card
from ui.text import day, m3, number, percent, pretty, qar, signed
from ui.theme import palette
from waterwise.game_theory import (
    CENTRALIZED,
    COOPERATIVE,
    CURRENT,
    INCENTIVE,
    INDEPENDENT,
    REGIMES,
)

MEANING = {
    INDEPENDENT: "Every owner picks the schedule that is cheapest for them. Nobody can do better by changing only their own plan.",
    CENTRALIZED: "One planner picks the schedule with the lowest total cost. Best for the district, but some owners can lose.",
    COOPERATIVE: "The same schedule, plus side payments that share the gain, so that every owner has a reason to join.",
    INCENTIVE: "The operator publishes an hourly charge and a saving bonus. Every owner still decides alone.",
}
TERMS = {
    "Nash equilibrium": "A state in which nobody can do better by changing only their own plan. It describes independent decisions.",
    "Price of anarchy": "Total cost with independent decisions divided by the lowest possible total cost. 1.00 means that nothing is lost.",
    "Cooperative game": "It asks what every possible group of players could gain on its own. Here that is 128 groups of seven players.",
    "Shapley value": "A fair share based on contribution: the average value that a player adds when groups form in random order.",
    "Nash bargaining": "The split that rational partners would agree on if all have the same power and nothing to gain without a deal.",
    "Stable split": "No group of players would gain more by leaving and working together alone. Experts call this set the core.",
    "Minimax regret": "Choose the plan whose worst disappointment is smallest, compared with the best plan for each possible day.",
    "Fairness index": "Jain's index of the relative gains of the owners. 1 means that all gain the same share of their own cost. "
    "Equal is not always fair, because some owners contribute more than others.",
}

w = service()
p = palette()
analysis = w.analyze()
result = analysis.result
table = analysis.regime_table().set_index("regime")
colors = charts.regime_colors(p)
independent, central = table.loc[INDEPENDENT], table.loc[CENTRALIZED]

page_header(
    "Cooperation",
    f"Six owners share a supply limit of {number(result[CURRENT].peak_limit)} m\u00b3 per hour. Deciding alone, they reach "
    f"{percent(100 * independent['improvement_share'])} of the possible improvement. Working together adds "
    f"{qar(result.cooperative_gain)} per day (simulated for {day(analysis.day.date)}).",
)

# ----- four ways -----------------------------------------------------------------------------------------------------
with st.grid(4, min_column_width=235):
    for key, text in MEANING.items():
        r = table.loc[key]
        with st.card(r["label"], key=f"card-{key}"):
            st.markdown(text)
            facts(
                [
                    ("Peak", f"{signed(-r['peak_reduction_pct'])}%"),
                    ("Water", f"{signed(-r['water_saved_pct'], 1)}%"),
                    ("Net benefit", f"{qar(table.loc[CURRENT, 'total_cost_qar'] - r['total_cost_qar'])}"),
                    ("Fairness", number(r["fairness"], 2)),
                ],
                columns=2,
                min_width=80,
            )
less_equal = table.loc[COOPERATIVE, "fairness"] < central["fairness"]
st.caption(
    "Changes compared with the current schedule. The net benefit is per day and includes the assumed cost of disruption. "
    "Fairness shows how equal the gains are: 1 means that every owner saves the same share of their cost."
    + (" The cooperative split is less equal on purpose: owners who contribute more get more." if less_equal else "")
)

# ----- load and findings ---------------------------------------------------------------------------------------------
left, right = st.columns([3, 2])
with left:
    shown = [CURRENT, INDEPENDENT, CENTRALIZED]
    same = float(np.abs(result[INCENTIVE].load - result[CENTRALIZED].load).max()) < 1.0
    if not same:
        shown.append(INCENTIVE)
    loads = {SHORT[k]: (result[k].load, colors[k]) for k in shown}
    everything = {SHORT[k]: result[k].load for k in REGIMES}
    chart_card(
        "District load by hour",
        charts.day_load(p, loads, result[CURRENT].peak_limit, height=475),
        pd.DataFrame({"Hour": charts.HOUR_LABELS, **everything}),
        key="loads",
        caption=(
            "m\u00b3 per hour. The cooperative schedule equals the centralized one"
            + (", and incentives lead to almost the same." if same else ".")
        ),
        alt="Lines with the district load by hour for the current schedule and the ways to coordinate.",
    )
with right, st.card("Main findings", key="card-findings"):
    st.markdown("\n".join(f"- {pretty(x)}" for x in analysis.findings))

# ----- comparison ----------------------------------------------------------------------------------------------------
section("Compare the results")
MEASURES = [
    ("Peak", "peak_m3h", 1, "m\u00b3/h", "Highest hour of the day, m\u00b3 per hour"),
    ("Total water", "water_m3", 0, "m\u00b3", "Cubic meters per day"),
    ("Water saved", "water_saved_m3", 1, "m\u00b3", "Cubic meters per day vs the current schedule"),
    ("Energy-cost proxy", "energy_cost_qar", 0, "QAR", "QAR per day at simulated hourly prices"),
    ("District cost", "total_cost_qar", 0, "QAR", "QAR per day, including disruption"),
    ("Fairness of the gains", "fairness", 2, "", "Jain's index: 1 means equal relative gains"),
]
with st.grid(3, min_column_width=300):
    for title, column, digits, unit, caption in MEASURES:
        keys = [k for k in REGIMES if not pd.isna(table.loc[k, column])]
        with st.card(title, caption=caption, key=f"card-{column}"):
            figure = charts.small_bars(
                p,
                [SHORT[k] for k in keys],
                [table.loc[k, column] for k in keys],
                [colors[k] for k in keys],
                digits=digits,
                unit=unit,
            )
            values = "; ".join(f"{SHORT[k]} {number(table.loc[k, column], digits)}" for k in keys)
            st.plotly_chart(figure, theme=None, config=CHART_CONFIG, key=f"chart-{column}", alt=f"{title}: {values}")
with st.expander("All values as a table"):
    shown = table.reset_index(drop=True).rename(
        columns={
            "label": "Way to coordinate",
            "water_m3": "Water (m\u00b3)",
            "water_saved_pct": "Saved (%)",
            "peak_m3h": "Peak (m\u00b3/h)",
            "peak_reduction_pct": "Lower peak (%)",
            "hours_over_limit": "Hours over",
            "energy_cost_qar": "Energy",
            "disruption_qar": "Disruption",
            "total_cost_qar": "Total cost",
            "fairness": "Fairness",
        }
    )
    names = ["Way to coordinate", "Water (m\u00b3)", "Saved (%)", "Peak (m\u00b3/h)", "Lower peak (%)", "Hours over"]
    names += ["Energy", "Disruption", "Total cost", "Fairness"]
    data_table(
        shown[names],
        digits={"Hours over": 0, "Fairness": 2, "Energy": 0, "Disruption": 0, "Total cost": 0},
        key="regimes",
        height="content",
    )
    st.caption("Costs in QAR per day. Hours over: hours above the shared limit.")

# ----- who gains -----------------------------------------------------------------------------------------------------
section(
    "Who gains, and what is a fair share?",
    "A plan only works if every owner agrees to it. The operator can pay owners that carry a burden for the others.",
)
left, right = st.columns(2)
with left:
    gains_card(p, analysis, key="coop")
with right:
    sharing_card(p, analysis, key="coop")

# ----- incentives and regret -----------------------------------------------------------------------------------------
left, right = st.columns(2)
with left:
    chart_card(
        "Incentive: the hourly charge",
        charts.hourly_charge(p, result.toll),
        pd.DataFrame({"Hour": charts.HOUR_LABELS, "Charge (QAR per m\u00b3)": result.toll}),
        key="toll",
        caption="QAR per m\u00b3, the same for every owner",
        alt="Bars with the published charge for each hour.",
        digits=2,
        note=(
            f"Water is charged more in hours with a high load. The operator pays the money back in proportion to normal use and adds a "
            f"bonus of {number(result.rebate, 2)} QAR for each saved m\u00b3. The owners reach "
            f"{percent(100 * table.loc[INCENTIVE, 'improvement_share'], 2)} of the possible improvement without a central planner."
        ),
    )
with (
    right,
    st.card(
        "What if the forecast is wrong?",
        caption="Extra cost compared with the best plan for that day, QAR per day",
        key="card-regret",
    ),
):
    regret = analysis.regret
    rows = pd.DataFrame(regret.regrets, columns=[s.split(" (")[0] for s in regret.scenarios])
    rows.insert(
        0,
        "Plan made for",
        ["Current schedule", *[x.removeprefix("Plan for ").strip('"').split(" (")[0] for x in regret.plans[1:]]],
    )
    rows["Worst"] = regret.worst_regret
    data_table(rows, key="regret", height="content")
    best, worst_current = regret.choice, regret.worst_regret[0]
    st.markdown(
        f"**Safest choice: {pretty(regret.plans[best]).replace('Plan for', 'the plan for')}.** On the worst of these days it costs "
        f"{number(regret.worst_regret[best], 1)} QAR more than a perfect plan. Keeping the current schedule would cost up to "
        f"{qar(worst_current)} more. All optimized plans are close together, so the exact choice matters little."
    )

# ----- terms ---------------------------------------------------------------------------------------------------------
section("The terms in plain words")
with st.grid(2, min_column_width=340, gap="small"):
    for term, text in TERMS.items():
        st.markdown(f"**{term}.** {text}")
st.caption(
    f"Price of anarchy on this day: {number(result.price_of_anarchy, 3)}. Conservation target: {percent(result.target.target_pct)}, reached: "
    f"{percent(result.target.reached_pct, 1)} ({m3(1000 * central['water_saved_m3'], 1)}). All prices and disruption costs are assumptions."
)
