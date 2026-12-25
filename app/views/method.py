"""Method and results: how the analyses work, how well they did in tests and where they can be wrong."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui import charts
from ui.components import chart_card, data_table, facts, page_header, section
from ui.data import published_results
from ui.text import NBSP, duration, number, percent, plural, qar, signed
from ui.theme import palette
from waterwise.data.district import BUILDING_BY_ID
from waterwise.data.events import EVENT_LABELS, OCCUPANCY_SPIKE
from waterwise.evaluation.forecast_study import APP_CHOICE, STUDY_LABELS
from waterwise.forecasting.features import HORIZON_LABELS, HORIZONS
from waterwise.forecasting.models import SEASONAL_NAIVE
from waterwise.game_theory import ALLOCATION_LABELS, CENTRALIZED, INCENTIVE, INDEPENDENT

KINDS = [
    (
        "Measured",
        "Water use, weather and number of people for every hour. In this demo, a simulator created these readings.",
    ),
    (
        "Estimated",
        "Normal use, end uses such as hotel rooms or cooling, and abnormal liters. A model derives them from the readings.",
    ),
    ("Predicted", "Use of the next hour, day or week. Always shown with an interval."),
    (
        "Simulated",
        "Plans, savings, costs, scenarios and the learning agent. They follow from the model and the assumptions.",
    ),
    (
        "Assumed",
        "Prices, tank sizes, hours that can move, the value of comfort and the split between restrooms and kitchens.",
    ),
    (
        "Confirmed",
        "Only used for leaks that an inspection has found. The one in this demo is part of the simulation too.",
    ),
]
METHODS = [
    ("Normal use", "Statistical model", "Adds up the effects of hour, people, heat, irrigation and cleaning. No effect can be negative."),
    ("Forecast", "Statistical model", "Average of a linear model and boosted trees, unless another model was clearly better in the last weeks."),
    ("Forecast interval", "Statistical method", "Based on the errors of recent weeks, not on a formula for ideal data."),
    ("Alerts", "Heuristic", "Rules, statistical charts and an Isolation Forest work together. Their limits were tuned on other simulated years."),
    (
        "Leak probability",
        "Statistical model",
        "Updated every hour with Bayes' rule, mainly from the quiet hours between 01:00 and 05:00.",
    ),
    ("Coordinated plan", "Exact for this model", "The costs form a bowl-shaped problem with one best solution. The result is within 0.001 QAR per day of it."),
    ("Independent decisions", "Exact for this model", "The Nash equilibrium. It is unique, because all owners share one potential function."),
    ("Fair shares", "Exact for this model", "The Shapley value uses all 128 possible groups of the seven players."),
    ("Incentives", "Heuristic", "An hourly charge that follows the network cost, and the best saving bonus from a small grid."),
    ("Order of the actions", "Heuristic", "Urgent repairs first, then by expected value. Uncertain or disruptive actions count less."),
    ("Learning agent", "Approximation", "Q-learning with rough levels instead of exact values."),
]  # fmt: skip
LIMITS = [
    "**Simulated data.** No real building, meter, tariff or utility record is used. The same author wrote the simulator and the "
    "detector, so results on real meters will be worse.",
    "**Not an official system.** The project has no connection to Kahramaa or any other organization.",
    "**Leaks need an inspection.** The app can only say that a pattern fits a leak.",
    "**Sensors can be wrong.** Missing or stuck meters are detected, but a slowly drifting meter looks like a leak.",
    "**Buildings differ.** Models need at least two weeks of data to find alerts and four weeks to forecast, and they relearn "
    "each building.",
    "**Savings are calculated, not proven.** They depend on assumed prices, flexible hours and comfort costs, and on every "
    "owner taking part.",
    "**No automatic control.** Closing valves or skipping irrigation automatically could damage equipment, plants or hygiene. "
    "People have to decide.",
]

p = palette()
results = published_results()
tables, summary = results.tables, results.summary
forecasting, detection, coordination = (summary[name] for name in ("forecasting", "detection", "coordination"))

page_header(
    "Method and results",
    "How the analyses work, how well they did in tests and where they can be wrong.",
)
st.info(
    f"All results come from simulated data. Last full test: {pd.Timestamp(summary['created_utc']):%-d %B %Y}. "
    "The complete report is in the file docs/evaluation_report.md.",
    icon=":material/science:",
)

# ----- results -------------------------------------------------------------------------------------------------------
section("How good are the results?")
forecast_tab, alert_tab, plan_tab, model_tab = st.tabs(["Forecast", "Alerts", "Coordination", "Explanations"])
horizons = list(HORIZONS)

with forecast_tab:
    scope = st.segmented_control(
        "Scope", ["district", "meters"], default="district", required=True, key="method-scope", label_visibility="collapsed",
        format_func={"district": "Whole district", "meters": "Single meters"}.__getitem__,
    )  # fmt: skip
    errors = tables[f"forecast_{scope}"].pivot_table(index="model", columns="horizon", values="wape")
    left, right = st.columns([3, 2])
    with left:
        models = [m for m in STUDY_LABELS if m in errors.index]
        chart_card(
            "Average forecast error",
            charts.grouped_bars(
                p,
                [HORIZON_LABELS[h] for h in horizons],
                {
                    "Repeating last week": (errors.loc[SEASONAL_NAIVE, horizons], p.neutral),
                    "This app": (errors.loc[APP_CHOICE, horizons], p.blue),
                },
                unit="%",
            ),
            pd.DataFrame(
                {"Model": [STUDY_LABELS[m] for m in models]}
                | {HORIZON_LABELS[h] + " (%)": errors.loc[models, h].to_numpy() for h in horizons}
            ),
            key="method-forecast",
            caption=f"Percent of total use in {forecasting['test_weeks']} unseen weeks",
            alt="Bars with the forecast error of the app and of repeating last week for three horizons.",
            note="The table view shows all models. The app picks the model from the weeks before each test week.",
        )
    with right:
        buildings = tables["forecast_buildings"]
        day_ahead = buildings[(buildings["model"] == APP_CHOICE) & (buildings["horizon"] == "day")].sort_values("wape")
        names = [BUILDING_BY_ID[b].name for b in day_ahead["building_id"]]
        chart_card(
            "Error by building, next day",
            charts.error_bars(p, names, day_ahead["wape"].tolist(), None),
            pd.DataFrame({"Building": names, "Error (%)": day_ahead["wape"].to_numpy()}),
            key="method-buildings",
            caption="Percent of the use of the building",
            alt="Bars with the day-ahead forecast error of every building.",
            note="Small buildings with irregular use, such as the school, are the hardest to predict.",
        )
    coverage = forecasting["coverage_pct"]
    peak = forecasting["district_day"]
    facts(
        [
            ("Error of the daily peak, next day", percent(peak["peak_error_pct"], 1)),
            ("Error of the peak hour, next day", f"{number(peak['peak_timing_error_h'], 1)} hours"),
            ("90% interval, whole district", f"holds {percent(coverage['district_day'])} of the hours"),
            ("90% interval, single meters", f"holds {percent(coverage['meter_day'])} of the hours"),
        ],
        min_width=200,
    )

with alert_tab:
    approaches = tables["detection_approaches"]
    left, right = st.columns([3, 2])
    with left:
        chart_card(
            "Do several methods help?",
            charts.share_dots(
                p,
                approaches["label"].tolist(),
                {
                    "Problems found": ((100 * approaches["recall"]).tolist(), p.blue),
                    "Alerts that were right": ((100 * approaches["precision"]).tolist(), p.orange),
                },
            ),
            pd.DataFrame(
                {
                    "Method": approaches["label"],
                    "Found (%)": 100 * approaches["recall"],
                    "Slow leaks found (%)": 100 * approaches["slow_leak_recall"],
                    "Right (%)": 100 * approaches["precision"],
                    "F1": approaches["f1"],
                    "False alerts": approaches["false_alerts"],
                }
            ),
            key="method-approaches",
            caption="Leaks and irrigation faults, without sensor problems",
            alt="Dots with the share of problems found and the share of right alerts for six versions of the detector.",
            note="Rules alone raise fewer false alerts, but they miss more of the slowly growing leaks.",
            digits={"Found (%)": 0, "Slow leaks found (%)": 0, "Right (%)": 0, "F1": 2, "False alerts": 0},
        )
    with right, st.card("By kind of problem", caption="All methods together", key="card-kinds"):
        events = tables["detection_by_event"].set_index("event_type")
        order = [e for e in EVENT_LABELS if e in events.index and e != OCCUPANCY_SPIKE]
        st.table(
            pd.DataFrame(
                {
                    "Problem": [EVENT_LABELS[e] for e in order],
                    "Found": [percent(x) for x in events.loc[order, "found_pct"]],
                    "Delay": [duration(x).replace(" ", NBSP) for x in events.loc[order, "median_delay_h"]],
                }
            ).set_index("Problem")
        )
        st.caption("Delay: typical time until the alert. Small leaks hide in the normal variation for days.")
    facts(
        [
            ("Problems found", f"{percent(100 * detection['recall'])} of {detection['events']}"),
            ("Alerts that were right", f"{percent(100 * detection['precision'])} of {detection['alerts']}"),
            ("False alerts", f"{number(12 * detection['false_alerts_per_meter_month'], 2)} per meter and year"),
            ("Tested on", f"{detection['years']} unseen simulated years"),
        ],
        min_width=200,
    )

with plan_tab:
    effects = coordination["effects"]
    keys = {INDEPENDENT: "Independent decisions", INCENTIVE: "With incentives", CENTRALIZED: "Coordinated plan"}
    colors = charts.regime_colors(p)
    left, middle, right = st.columns(3)
    for column, title, field, text in (
        (left, "Lower peak", "peak_reduction_pct", "Percent, compared with the current schedule"),
        (middle, "Less water", "water_reduction_pct", "Percent, compared with the current schedule"),
    ):
        values = [effects[k][field] for k in keys]
        with column:
            chart_card(
                title,
                charts.small_bars(p, list(keys.values()), values, [colors[k] for k in keys], digits=1, unit="%"),
                pd.DataFrame({"Way": list(keys.values()), "Percent": values}),
                key=f"method-{field}",
                caption=text,
                alt=f"{title}: "
                + ", ".join(f"{n} {number(v, 1)}%" for n, v in zip(keys.values(), values, strict=True)),
            )
    rules = coordination["stable_pct"]
    with (
        right,
        st.card(
            "Is the sharing rule stable?", caption="Days on which no group would do better alone", key="card-stable"
        ),
    ):
        data_table(
            pd.DataFrame(
                {"Rule": [ALLOCATION_LABELS[k] for k in rules], "Stable days (%)": [rules[k] for k in rules]}
            ).sort_values("Stable days (%)", ascending=False),
            digits=0,
            key="method-rules",
            height="content",
        )
    facts(
        [
            (
                "Price of anarchy",
                f"{coordination['price_of_anarchy_mean']:.3f}, at most {coordination['price_of_anarchy_max']:.3f}",
            ),
            ("Gain of cooperation", f"{qar(coordination['cooperative_gain_mean_qar'])} per day"),
            ("Incentives reach", f"{percent(100 * coordination['incentive_share_mean'], 1)} of the best result"),
            ("Tested on", f"{plural(coordination['days'], 'day')} in {coordination['years']} unseen years"),
        ],
        min_width=200,
    )
    st.caption(
        "The plans were made with forecasts and then scored with the use that really followed in the simulation. The low price of "
        "anarchy means that owners who only think of themselves already get close to the best plan in total cost. Coordination "
        "mainly lowers the peak and saves water."
    )

with model_tab:
    explanations = summary["explanations"]
    left, right = st.columns([6, 5])
    with left, st.card("End uses", caption="Estimated share against the truth in the simulator", key="card-shares"):
        shares = tables["decomposition"]
        st.table(
            pd.DataFrame(
                {
                    "Zone": shares["zone"].str.replace(r" \(.*\)", "", regex=True),
                    "End use": shares["label"].str.replace(r" \(.*\)", "", regex=True),
                    "Estimated": [percent(x, 1) for x in shares["estimated_pct"]],
                    "True": [percent(x, 1) for x in shares["true_pct"]],
                }
            ),
            hide_index=True,
            height=300,
        )
        st.caption(
            f"On average {number(explanations['mean_abs_error_pp'], 1)} percentage points off, at most "
            f"{number(explanations['max_abs_error_pp'], 1)}. The split of use by people into rooms, restrooms and kitchens is an "
            "assumption and was not tested."
        )
    with right, st.card("What-if questions", caption="Change of the daily use", key="card-whatif"):
        changes = tables["what_if"]
        st.table(
            pd.DataFrame(
                {
                    "Change": changes["change"],
                    "Predicted": [f"{signed(x, 1)}%" for x in changes["predicted_change_pct"]],
                    "True": [f"{signed(x, 1)}%" for x in changes["true_change_pct"]],
                }
            ).set_index("Change")
        )
        st.caption(
            "The model learned these effects only from normal days. The simulator then repeated the same days with the change."
        )

# ----- method --------------------------------------------------------------------------------------------------------
section("How does it work?", "Heuristic means: a sensible rule without a proof that it is the best one.")
with st.card("Methods", key="card-methods"):
    st.table(pd.DataFrame(METHODS, columns=["Part", "Type", "In short"]).set_index("Part"))

section("What kind of number is this?")
with st.card("Labels in this app", key="card-labels"):
    st.table(pd.DataFrame(KINDS, columns=["Label", "Meaning"]).set_index("Label"))

section("Limits")
with st.card("What to keep in mind", key="card-limits"):
    st.markdown("\n".join(f"- {text}" for text in LIMITS))
