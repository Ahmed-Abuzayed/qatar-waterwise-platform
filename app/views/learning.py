"""Learning agent: results of the simulated reinforcement-learning experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ui import charts
from ui.components import chart_card, data_table, facts, page_header, section
from ui.data import published_results
from ui.text import number, signed
from ui.theme import CHART_CONFIG, palette
from waterwise.reinforcement_learning import COMPONENTS, policy_table
from waterwise.reinforcement_learning.environment import (
    MOISTURE_EDGES,
    MOISTURE_LABELS,
    N_ACTIONS,
    STATE_SHAPE,
    SUSPICION_LABELS,
    WEATHER_LABELS,
)
from waterwise.reinforcement_learning.policies import (
    COORDINATED_RULES,
    FIXED,
    GREEDY,
    PLANNER,
    Q_LEARNING,
    RULES,
)

#: Name and short explanation of every strategy.
STRATEGIES: dict[str, tuple[str, str]] = {
    FIXED: ("Fixed schedule", "Runs the usual program every day and inspects once in 30 days."),
    RULES: (
        "Simple rules",
        "Irrigate at night, use less water if the soil is moist, inspect if a leak is very likely.",
    ),
    COORDINATED_RULES: (
        "Coordinated rules",
        "The same amounts with the coordinated schedule, and earlier inspections.",
    ),
    GREEDY: ("Save water only", "Never irrigates, whatever happens to the lawns."),
    PLANNER: ("Optimizer", "Calculates the best action from the average result of every action in each situation."),
    Q_LEARNING: ("Learning agent", "Starts without any knowledge and learns from the reward of each day."),
}
PARTS: dict[str, str] = {
    "water_saved": "Water saved",
    "peak_demand_penalty": "Lower peaks",
    "energy_cost": "Energy",
    "operational_disruption": "Disruption",
    "comfort_penalty": "Dry lawns",
    "missed_anomaly_penalty": "Missed leaks",
}

p = palette()
results = published_results()
learning = results.learning
scores = learning.scores.set_index("policy")
settings = learning.settings
days = settings["environment"]["days"]
reward = scores["reward_qar_per_day"]
trained = learning.curve["simulated_days"].max()
lead = reward[Q_LEARNING] - reward[COORDINATED_RULES]
spread = scores.loc[Q_LEARNING, "reward_high"] - scores.loc[Q_LEARNING, "reward_low"]

page_header(
    "Learning agent",
    f"This agent learned by trial and error on {number(trained / 1e6, 1)} million simulated days. Every morning it chooses the "
    "irrigation, the schedule and whether to inspect for leaks. It exists only in the simulation and controls nothing.",
)

with st.grid(4, min_column_width=200):
    st.metric(
        "Reward per day", f"{number(reward[Q_LEARNING])} QAR", signed(reward[Q_LEARNING] - reward[RULES]),
        delta_description="vs simple rules", border=True, height="stretch",
        help="Average of the agent. Value of saved water minus the costs of peaks, energy, disruption, dry lawns and missed leaks. "
        "Zero is the current schedule on a day without leaks.",
    )  # fmt: skip
    st.metric(
        "vs coordinated rules", f"{signed(lead, 1)} QAR",
        "no real difference" if abs(lead) < spread else "a real difference",
        delta_color="off", delta_arrow="off", border=True, height="stretch",
        help="These rules use the coordinated schedule. The agent found the same idea by itself.",
    )  # fmt: skip
    water = 100 * (scores.loc[Q_LEARNING, "water_m3_per_day"] / scores.loc[FIXED, "water_m3_per_day"] - 1)
    st.metric(
        "Water use",
        f"{signed(water, 1)}%",
        "vs the fixed schedule",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    dry = scores["dry_days_per_episode"]
    st.metric(
        "Days with dry lawns", f"{number(dry[Q_LEARNING])} of {days}", f"{number(dry[COORDINATED_RULES])} with coordinated rules",
        delta_color="off", delta_arrow="off", border=True, height="stretch",
        help="Days on which the soil holds less than half of the water it can store.",
    )  # fmt: skip

left, right = st.columns(2)
shown = [FIXED, RULES, PLANNER, COORDINATED_RULES, Q_LEARNING]
with left:
    chart_card(
        "Average reward by strategy",
        charts.strategy_rewards(
            p,
            [STRATEGIES[k][0] for k in shown],
            [reward[k] for k in shown],
            [(scores.loc[k, "reward_low"], scores.loc[k, "reward_high"]) for k in shown],
            shown.index(Q_LEARNING),
        ),
        pd.DataFrame(
            {
                "Strategy": [STRATEGIES[k][0] for k in scores.index],
                "QAR per day": reward.to_numpy(),
                "Low": scores["reward_low"].to_numpy(),
                "High": scores["reward_high"].to_numpy(),
            }
        ),
        key="rewards",
        caption=f"QAR per day on {number(settings['test_episodes'])} unseen periods of {days} days",
        alt="Bars: " + "; ".join(f"{STRATEGIES[k][0]} {number(reward[k])} QAR per day" for k in shown),
        note=(
            f'"{STRATEGIES[GREEDY][0]}" is far off the scale: {number(reward[GREEDY])} QAR per day. It ruins the lawns. '
            "The thin lines are 95% intervals."
        ),
    )
with right:
    runs = settings["reward_of_each_training_run"]
    chart_card(
        "How the agent improved",
        charts.learning_curve(
            p,
            learning.curve["simulated_days"].iloc[1:].to_list(),
            learning.curve["reward_qar_per_day"].iloc[1:].to_list(),
            {STRATEGIES[k][0]: reward[k] for k in (RULES, COORDINATED_RULES)},
        ),
        learning.curve.rename(columns={"simulated_days": "Simulated days", "reward_qar_per_day": "QAR per day"}),
        key="curve",
        caption="Average reward in test runs during the training",
        alt="Line with the reward of the agent during the training. It passes the simple rules early and then levels off.",
        note=f"{len(runs)} separate trainings ended between {number(min(runs))} and {number(max(runs))} QAR per day.",
        digits={"Simulated days": 0},
    )

# ----- what it learned -----------------------------------------------------------------------------------------------
section("What did it learn?", "Choose a morning and see what the agent would do.")
policy = policy_table(learning.actions)
left, right = st.columns([2, 3])
with left, st.card("The situation", key="card-morning"):
    moisture = st.slider("Water in the soil", 30, 100, 58, format="%d%%", key="agent-soil", persist_state="session")
    weather = st.segmented_control(
        "Weather", list(WEATHER_LABELS), default="usual", required=True, format_func=str.capitalize, key="agent-weather",
        persist_state="session",
    )  # fmt: skip
    suspicion = st.segmented_control(
        "Suspicion of a leak", list(SUSPICION_LABELS), default="low", required=True, format_func=str.capitalize,
        key="agent-leak", persist_state="session",
    )  # fmt: skip
    demand = st.segmented_control(
        "Day", ["normal", "event"], default="normal", required=True, key="agent-day", persist_state="session",
        format_func={"normal": "Normal day", "event": "Event in the mall"}.__getitem__,
    )  # fmt: skip
same = policy[(policy["leak_suspicion"] == suspicion) & (policy["demand"] == demand)]
level = int(np.digitize(moisture / 100, MOISTURE_EDGES))
action = same[(same["soil"] == MOISTURE_LABELS[level]) & (same["weather"] == weather)].iloc[0]
with right, st.card("What the agent does", key="card-action"):
    amount = action["irrigation_pct"]
    facts(
        [
            ("Irrigation", f"{number(amount)}% of the usual amount" if amount else "None"),
            ("Schedule", action["schedule"]),
            ("Leak inspection", "Yes" if action["inspect"] else "No"),
        ],
        columns=3,
        min_width=150,
    )
    amounts = same.pivot_table(index="weather", columns="soil", values="irrigation_pct", sort=False)
    amounts = amounts.loc[list(WEATHER_LABELS), list(MOISTURE_LABELS)].rename(index=str.capitalize)
    st.plotly_chart(
        charts.policy_map(p, amounts, [100 * edge for edge in MOISTURE_EDGES], (WEATHER_LABELS.index(weather), level)),
        theme=None,
        config=CHART_CONFIG,
        key="chart-policy",
        alt="Irrigation in percent of the usual amount, from dry to wet soil. "
        + "; ".join(
            f"{w}: " + ", ".join(f"{v:.0f}" for v in row)
            for w, row in zip(amounts.index, amounts.to_numpy(), strict=True)
        ),
    )
    share = 100 * np.reshape(settings["state_share_of_agent"], STATE_SHAPE).sum(axis=(1, 2, 3))
    common = [i for i, value in enumerate(share) if value >= 2]
    st.caption(
        f"Irrigation in percent of the usual amount. The frame marks your situation. On {number(share[common].sum())}% of the days "
        f"the soil is between {100 * MOISTURE_EDGES[common[0] - 1]:g} and {100 * MOISTURE_EDGES[common[-1]]:g}%. The agent has little "
        "experience with other levels, so its choices there are less reliable."
    )

# ----- reward --------------------------------------------------------------------------------------------------------
section(
    "What counts as a good day?",
    "Reward = water saved - peak penalty - energy - disruption - dry lawns - missed leaks, all in QAR per day.",
)
with st.card("Parts of the reward", caption="QAR per day. Negative numbers are costs", key="card-parts"):
    parts = pd.DataFrame({"Strategy": [STRATEGIES[k][0] for k in scores.index]})
    for name in COMPONENTS:
        parts[PARTS[name]] = scores[name].to_numpy()
    parts["Total"] = reward.to_numpy()
    data_table(parts, digits=0, key="parts", height="content")
    with st.expander("What does each strategy do?"):
        st.markdown("\n".join(f"- **{name}:** {text}" for name, text in STRATEGIES.values()))

with st.card("What this means", key="card-agent-limits"):
    lesson = (
        "The agent and the coordinated rules are equally good. The agent found the idea without help, but this problem does not "
        "need machine learning: a short rule is easier to check and to explain."
        if lead < spread
        else "The agent does better than the best rule in this simulation."
    )
    st.markdown(
        f"- {lesson}\n"
        f"- The agent sees only rough levels: {number(settings['states'])} possible mornings and {N_ACTIONS} possible actions.\n"
        "- The simulation is simple. Lawns, leaks and prices follow assumptions, not measurements.\n"
        "- Before any real use, it would need tests with real data, fixed safety limits and approval by people."
    )
