"""Larger parts of pages: alert details and the cards about the coordination of the district."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from waterwise.anomaly_detection import Incident
from waterwise.anomaly_detection.incidents import CONFIRMED_LEAK
from waterwise.data.district import BUILDING_BY_ID
from waterwise.game_theory import (
    ALLOCATION_LABELS,
    CENTRALIZED,
    COOPERATIVE,
    CURRENT,
    INCENTIVE,
    INDEPENDENT,
    REGIMES,
    DistrictAnalysis,
)
from waterwise.optimization.recommendations import hour_ranges

from . import charts
from .components import chart_card, class_badge, data_table, facts
from .text import NBSP, duration, flow, liters, moment, number, percent, plural, pretty, qar
from .theme import CHART_CONFIG, Palette

#: Short names of the ways to run the district.
SHORT: dict[str, str] = {
    CURRENT: "Current schedule",
    INDEPENDENT: "Independent",
    CENTRALIZED: "Centralized",
    COOPERATIVE: "Cooperative",
    INCENTIVE: "Incentives",
}

SEVERITY_COLORS: dict[str, str] = {"critical": "red", "high": "orange", "medium": "yellow", "low": "gray"}

_RULES: dict[str, str] = {
    "shapley": "Pays each player the average of what they add to every possible group. Whoever contributes more gets more.",
    "nash_bargaining": "Every player has the same bargaining power here, so everybody gets the same amount.",
    "proportional": "Splits the gain by normal water use. Simple, but large users profit even if they contribute little.",
}


def alert_summary(x: Incident) -> None:
    """What was found, how sure it is and how much water it costs."""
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


def evidence_table(x: Incident) -> None:
    """Observed values next to the normal ones."""
    rows = [e for e in x.evidence if e["normal"]]
    st.table(
        pd.DataFrame(rows)
        .rename(columns={"observation": "Observation", "value": "Observed", "normal": "Normal"})
        .set_index("Observation")
    )
    for e in x.evidence:
        if not e["normal"]:
            st.caption(f"{e['observation']}: {e['value']}")


def schedule_card(p: Palette, analysis: DistrictAnalysis, *, key: str) -> None:
    """Fixed and flexible use by hour, with the current and with the coordinated schedule."""
    now, plan, risk = analysis.result[CURRENT], analysis.result[CENTRALIZED], analysis.risk[CENTRALIZED]
    schedule = analysis.schedule(CENTRALIZED)
    fixed = now.load - schedule.groupby("hour")["current_m3h"].sum().reindex(range(24), fill_value=0.0).to_numpy()
    hourly = schedule.pivot_table(index="hour", columns="kind", values=["current_m3h", "proposed_m3h"], aggfunc="sum")
    table = pd.DataFrame({"Hour": charts.HOUR_LABELS, "Fixed use": fixed})
    for column, word in (("current_m3h", "now"), ("proposed_m3h", "proposed")):
        for kind, label in charts.KIND_LABELS.items():
            if (column, kind) in hourly:
                table[f"{label}, {word}"] = hourly[(column, kind)].to_numpy()
    leak = "" if analysis.scenario.leak_lph > 0 else ", without leaks"
    chart_card(
        "Use by hour",
        charts.schedule_stack(p, schedule, fixed, now.peak_limit),
        table,
        key=f"{key}-schedule",
        caption=f"Expected cubic meters per hour{leak}",
        alt=(
            f"Stacked bars by hour. Today the peak is {number(now.peak)} cubic meters per hour at {now.peak_hour:02d}:00. "
            f"With the proposed schedule it is {number(plan.peak)}."
        ),
        note=(
            f"If demand differs from the forecast as it did in recent weeks, the proposed peak lies between {number(risk.peak_low)} "
            f"and {number(risk.peak_high)}{NBSP}m\u00b3 per hour, and the limit is kept on {percent(100 * risk.limit_kept)} of the "
            "simulated days."
        ),
    )


def task_table(analysis: DistrictAnalysis, *, key: str) -> None:
    """Hours and amounts of every flexible task, now and as proposed."""
    rows = []
    for _, task in analysis.schedule(CENTRALIZED).groupby("task_id", sort=False):
        now, new = task["current_m3h"].to_numpy(), task["proposed_m3h"].to_numpy()
        spread = task["kind"].iloc[0] == "tank"
        rows.append(
            {
                "Building": BUILDING_BY_ID[task["building_id"].iloc[0]].name,
                "Task": task["task"].iloc[0],
                "Main hours now": _main_hours(now, spread),
                "Main hours proposed": _main_hours(new, spread),
                "Now (m\u00b3)": now.sum(),
                "Proposed (m\u00b3)": new.sum(),
                "Change (%)": 100 * (new.sum() / max(now.sum(), 1e-9) - 1),
            }
        )
    data_table(pd.DataFrame(rows), key=f"{key}-tasks", height="content")
    st.caption("Storage tanks refill nearly all day. Their main hours are the shortest period with half of the water.")


def _main_hours(flow: np.ndarray, spread: bool) -> str:
    """Hours in which a task runs. For a tank that refills nearly all day: the shortest period with half of the water."""
    if flow.max() <= 0:
        return "None"
    if not spread:
        return hour_ranges(np.flatnonzero(flow > 0.25 * flow.max())).replace(" and ", ", ")
    for length in range(1, 24):
        sums = [float(np.take(flow, range(start, start + length), mode="wrap").sum()) for start in range(24)]
        if max(sums) >= 0.5 * flow.sum():
            start = int(np.argmax(sums))
            return f"{start:02d}:00-{(start + length) % 24:02d}:00"
    return "All day"


def gains_card(p: Palette, analysis: DistrictAnalysis, *, key: str) -> None:
    """Gain of every owner and the operator, compared with the current schedule."""
    colors = charts.regime_colors(p)
    utility = analysis.utility_table()
    names = list(analysis.game.names)
    wide = utility.pivot_table(index="player", columns="regime", values="gain_qar").loc[names]
    series = {k: (SHORT[k], colors[k]) for k in (INDEPENDENT, COOPERATIVE, INCENTIVE)}
    owners = wide.iloc[:-1]
    loss = owners[INDEPENDENT] - owners[CENTRALIZED]
    note = ""
    if loss.max() > 0.5:
        name = loss.idxmax()
        note = (
            f"Under the centralized plan without payments, {name} would gain only {qar(owners.loc[name, CENTRALIZED])} per day, "
            f"less than the {qar(owners.loc[name, INDEPENDENT])} it gets alone."
        )
    chart_card(
        "Gain of every player",
        charts.player_gains(p, utility.rename(columns={"regime": "series"}), series, column="gain_qar"),
        pd.DataFrame({"Player": names, **{SHORT[k]: wide[k].to_numpy() for k in REGIMES if k != CURRENT}}),
        key=f"{key}-gains",
        caption="QAR per day compared with the current schedule",
        alt="Dots with the daily gain of each owner and the operator under three ways to coordinate.",
        note=note,
    )


def sharing_card(p: Palette, analysis: DistrictAnalysis, *, key: str) -> None:
    """The gain of cooperation, split by the rule that the user selects."""
    with st.card(
        "How to share the gain",
        caption=f"{qar(analysis.result.cooperative_gain, 1)} per day on top of independent decisions",
        key=f"card-{key}-share",
    ):
        rule = st.segmented_control(
            "Sharing rule", list(_RULES), default="shapley", required=True, format_func=ALLOCATION_LABELS.__getitem__,
            key=f"{key}-rule", label_visibility="collapsed",
        )  # fmt: skip
        chosen = analysis.allocations[rule]
        st.markdown(_RULES[rule])
        names = list(analysis.game.names)
        figure = charts.small_bars(
            p, names, [max(g, 0.0) for g in chosen.gains], [p.blue] * len(names), digits=1, unit="QAR per day"
        )
        values = "; ".join(f"{n} {number(g, 1)}" for n, g in zip(names, chosen.gains, strict=True))
        st.plotly_chart(figure, theme=None, config=CHART_CONFIG, key=f"chart-{key}-share", alt=f"QAR per day: {values}")
        if chosen.core.stable:
            st.success("Stable: no group of players would do better on its own.", icon=":material/verified:")
        else:
            group = chosen.core.group
            st.warning(
                f"Not stable: a group of {plural(len(group), 'player')} ({', '.join(group)}) would gain "
                f"{qar(chosen.core.excess, 1)} per day more on its own.",
                icon=":material/warning:",
            )
        with st.expander("Who pays whom?"):
            data_table(
                pd.DataFrame(
                    {
                        "Player": names,
                        "Share of the gain (QAR)": chosen.gains,
                        "Receives or pays (QAR)": chosen.transfers,
                    }
                ),
                key=f"{key}-transfers",
            )
            st.caption("Per day. A negative value means that the player pays. All payments add up to zero.")
