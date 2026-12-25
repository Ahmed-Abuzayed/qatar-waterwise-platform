"""Simulator: change the conditions of the coming day, see the effect, and let the optimizer plan the day."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui import charts
from ui.components import chart_card, data_table, facts, page_header, section
from ui.data import service
from ui.panels import SHORT, gains_card, schedule_card, sharing_card, task_table
from ui.text import day, joined, liters, m3, number, percent, plural, pretty, qar, signed
from ui.theme import CHART_CONFIG, palette
from waterwise.data.district import BUILDING_BY_ID, DEFAULT_PEAK_LIMIT_M3H, ZONE_BY_ID
from waterwise.game_theory import CENTRALIZED, CURRENT, REGIMES
from waterwise.optimization.scenario import EVENT_BUILDINGS, DistrictDay, Scenario

w = service()
p = palette()
economics = w.settings.economics

NO_LEAK = "none"
#: Input name -> start value. The names are also the keys of the widgets.
DEFAULTS: dict[str, object] = {
    "temperature": 0.0,
    "occupancy": 100,
    "visitors": 0,
    "event": "MAL-01",
    "shift": 0,
    "amount": 100,
    "leak_zone": NO_LEAK,
    "leak": 2_000,
    "target": 5,
    "limit": int(DEFAULT_PEAK_LIMIT_M3H),
    "water_price": economics.water_price_qar_per_m3,
    "energy_price": economics.energy_price_qar_per_kwh,
}
EXAMPLES: dict[str, dict[str, object]] = {
    "Normal day": {},
    "Heat wave": {"temperature": 6.0, "amount": 115},
    "Event in the mall": {"visitors": 4_000},
    "Leak in the hotel": {"leak_zone": "HTL-GR", "leak": 1_500},
    "Water shortage": {"limit": 30, "target": 7, "water_price": 9.0},
}


def widget(name: str) -> str:
    """Session key of an input."""
    return f"sim-{name}"


def load_example() -> None:
    """Set all inputs to the values of the selected example."""
    chosen = st.session_state["sim-example"]
    if chosen:
        for name, value in {**DEFAULTS, **EXAMPLES[chosen]}.items():
            st.session_state[widget(name)] = value


def leave_example() -> None:
    """The inputs no longer match an example."""
    st.session_state["sim-example"] = None


for name, value in DEFAULTS.items():
    st.session_state.setdefault(widget(name), value)
st.session_state.setdefault("sim-example", "Normal day")

controls = page_header(
    "Simulator",
    f"Change the conditions of {day(w.district.date)}, then let the optimizer plan the day. Everything here is simulated.",
)
st.pills("Examples", list(EXAMPLES), key="sim-example", on_change=load_example, persist_state="session")

# ----- inputs --------------------------------------------------------------------------------------------------------
left, right = st.columns([2, 3])
common = {"on_change": leave_example, "persist_state": "session"}
with left, st.card("Conditions", key="card-inputs"):
    st.caption("Weather and people")
    st.slider("Outdoor temperature", -10.0, 10.0, step=0.5, format="%+.1f \u00b0C", key=widget("temperature"), **common)
    st.slider("Occupancy of the buildings", 0, 200, step=5, format="%d%%", key=widget("occupancy"), **common)
    a, b = st.columns([3, 2], vertical_alignment="bottom")
    a.slider("Event visitors", 0, 10_000, step=250, format="localized", key=widget("visitors"), **common)
    b.selectbox(
        "Place of the event",
        EVENT_BUILDINGS,
        format_func=lambda x: BUILDING_BY_ID[x].name,
        key=widget("event"),
        **common,
    )
    st.caption("Irrigation and leaks")
    a, b = st.columns(2)
    a.slider("Irrigation starts later by", -12, 12, step=1, format="%+d h", key=widget("shift"), **common)
    b.slider("Irrigation amount", 0, 200, step=5, format="%d%%", key=widget("amount"), **common)
    a, b = st.columns(2, vertical_alignment="bottom")
    a.selectbox(
        "Leak",
        [NO_LEAK, *w.district.models],
        format_func=lambda z: "No leak" if z == NO_LEAK else ZONE_BY_ID[z].name,
        key=widget("leak_zone"),
        **common,
    )
    b.slider(
        "Leak in liters per hour", 100, 10_000, step=100, format="localized", key=widget("leak"),
        disabled=st.session_state[widget("leak_zone")] == NO_LEAK, **common,
    )  # fmt: skip
    st.caption("Goals and prices")
    a, b = st.columns(2)
    a.slider(
        "Conservation target", 0, 30, step=1, format="%d%%", key=widget("target"), **common,
        help="Water that the coordinated plan should save, compared with the current schedule.",
    )  # fmt: skip
    b.slider("Shared limit per hour", 15, 90, step=1, format="%d m\u00b3", key=widget("limit"), **common)
    a, b = st.columns(2)
    a.number_input(
        "Water price (QAR/m\u00b3)", 0.0, 100.0, step=0.5, key=widget("water_price"), **common,
        help="A simulated price, not an official tariff.",
    )  # fmt: skip
    b.number_input(
        "Energy price (QAR/kWh)", 0.0, 5.0, step=0.01, key=widget("energy_price"), **common,
        help="Average price. The simulation makes energy cheaper at night and more expensive in the afternoon.",
    )  # fmt: skip

get = {name: st.session_state[widget(name)] for name in DEFAULTS}
has_leak = get["leak_zone"] != NO_LEAK
scenario = Scenario(
    temperature_offset_c=float(get["temperature"]),
    occupancy_pct=float(get["occupancy"]),
    visitors=int(get["visitors"]),
    event_building=str(get["event"]),
    irrigation_shift_h=int(get["shift"]),
    irrigation_amount_pct=float(get["amount"]),
    leak_zone=str(get["leak_zone"]) if has_leak else None,
    leak_lph=float(get["leak"]) if has_leak else 0.0,
    conservation_target_pct=float(get["target"]),
    peak_limit_m3h=float(get["limit"]),
    water_price=float(get["water_price"]),
    energy_price=float(get["energy_price"]),
)

with controls, st.container(horizontal_alignment="right"):
    if st.button("Optimize District", type="primary", icon=":material/play_arrow:", help="Takes one or two seconds."):
        st.session_state["sim-optimized"] = scenario
        with st.spinner("Planning the day for all buildings ..."):
            w.analyze(scenario)
optimized = st.session_state.get("sim-optimized")
analysis = w.analyze(scenario) if optimized == scenario else None

# ----- live effect ---------------------------------------------------------------------------------------------------
usual, now = w.district.simulate(Scenario()), w.district.simulate(scenario)


def beyond_experience(result: DistrictDay) -> list[str]:
    """Conditions that never occurred in the history, so that the models have to extrapolate."""
    found = []
    frames = w.frames.values()
    if result.temperature.max() > max(f["temperature_c"].max() for f in frames):
        found.append("hotter")
    if scenario.occupancy_pct > 100 or scenario.visitors:
        most = {
            ZONE_BY_ID[z].building_id: w.frames[ZONE_BY_ID[z].meter_id]["occupancy"].max() for z in w.district.models
        }
        if any(people.max() > most[b] for b, people in result.occupancy.items()):
            found.append("more crowded")
    return found


load, usual_load = now.district_load, usual.district_load
with right:
    check = w.leak_check(scenario.leak_zone, scenario.leak_lph) if has_leak else None
    with st.grid(3, min_column_width=170):
        st.metric(
            "Use of the day",
            m3(1000 * load.sum()),
            f"{signed(100 * (load.sum() / usual_load.sum() - 1), 1)}%",
            delta_color="inverse" if abs(load.sum() / usual_load.sum() - 1) > 0.0005 else "off",
            delta_description="vs a normal day",
            border=True,
            height="stretch",
        )
        over = load.max() / scenario.peak_limit_m3h - 1
        st.metric(
            f"Peak at {int(load.argmax()):02d}:00",
            f"{number(load.max(), 1)} m\u00b3/h",
            f"{signed(100 * over)}%",
            delta_color="inverse",
            delta_description=f"vs limit of {number(scenario.peak_limit_m3h)}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Leak probability",
            f"{number(min(100 * check.by_night[2], 99))}%" if check else "No leak",
            "after 3 nights" if check else None,
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
            help="How sure the detector would be that this zone has a leak. Based on the scatter of its normal nights.",
        )
    changed = scenario != Scenario(water_price=scenario.water_price, energy_price=scenario.energy_price) and (
        abs(load - usual_load).max() > 0.01
    )
    lines = {"Normal day": (usual_load, p.neutral if changed else p.ink)}
    if changed:
        lines["Your scenario"] = (load, p.ink)
    if analysis:
        lines["Optimized plan"] = (analysis.result[CENTRALIZED].load, p.blue)
    notes = []
    if analysis:
        plan = analysis.result[CENTRALIZED]
        notes.append(
            f"The plan cuts the peak from {number(load.max(), 1)} to {number(plan.peak, 1)} m\u00b3 per hour. See the details below."
        )
    if unknown := beyond_experience(now):
        notes.append(
            f"This day would be {joined(unknown)} than any day in the history, so the models extrapolate and are less reliable."
        )
    chart_card(
        "Expected use by hour",
        charts.day_load(p, lines, scenario.peak_limit_m3h, height=300 if check else 440),
        pd.DataFrame({"Hour": charts.HOUR_LABELS, **{n: v for n, (v, _) in lines.items()}}),
        key="sim-load",
        caption="m\u00b3 per hour with the current schedules",
        alt=f"Lines with the expected use by hour. The scenario peaks at {number(load.max())} cubic meters per hour.",
        note=" ".join(notes),
    )
    if optimized and not analysis:
        st.info(
            'The conditions have changed. Press "Optimize District" again to update the plan.',
            icon=":material/refresh:",
        )
    if check:
        zone = ZONE_BY_ID[scenario.leak_zone]
        lost = 1000 * float(now.zones[zone.zone_id]["leak"].sum()) / 1000
        nights = check.nights_until_likely
        with st.card(f"Would the leak in {zone.name} be found?", key="card-sim-leak"):
            when = f"likely after {plural(nights, 'night')}" if nights else "not reliably within two weeks"
            st.markdown(f"It wastes about **{liters(lost)} per day**. The detector would report it **{when}**.")
            st.plotly_chart(
                charts.leak_nights(p, check.by_night),
                theme=None,
                config=CHART_CONFIG,
                key="chart-sim-leak",
                alt=f"Leak probability by night, {number(100 * check.by_night[-1])}% after two weeks.",
            )

if not analysis:
    st.caption('Press "Optimize District" to plan this day. The optimizer moves irrigation, cleaning and tank refills.')
    st.stop()

# ----- optimized plan ------------------------------------------------------------------------------------------------
actions = w.recommendations(scenario)
before, after = analysis.result[CURRENT], analysis.result[CENTRALIZED]
target = analysis.result.target

section(
    "Optimized plan",
    "Before: the schedules of today. After: the coordinated schedule with the lowest total cost for all owners and the operator.",
)
if target.reached_pct < target.target_pct - 0.1:
    st.warning(
        f"The plan saves {percent(target.reached_pct, 1)} and misses the target of {percent(target.target_pct)}. The assumed "
        f"flexibility allows at most {percent(target.possible_pct, 1)} on this day.",
        icon=":material/flag:",
    )
if after.overload_hours:
    st.warning(
        f"Even the best plan stays above the limit for {plural(after.overload_hours, 'hour')}, because use that cannot be moved is "
        "already too high.",
        icon=":material/warning:",
    )


def compare(label: str, old: float, new: float, text: str, was: str, help_text: str | None = None) -> None:
    """Value after the optimization with the change from before."""
    change = 100 * (new / old - 1) if old else 0.0
    st.metric(
        label, text, f"{signed(change, 1)}%", delta_color="inverse" if abs(change) >= 0.05 else "off",
        delta_description=f"from {was}", border=True, height="stretch", help=help_text,
    )  # fmt: skip


with st.grid(3, min_column_width=230):
    compare("Water use", before.water, after.water, m3(1000 * after.water), m3(1000 * before.water))
    compare(
        "Peak", before.peak, after.peak, f"{number(after.peak, 1)} m\u00b3/h", f"{number(before.peak, 1)} m\u00b3/h"
    )
    st.metric(
        "Hours over the limit",
        after.overload_hours,
        f"from {before.overload_hours}",
        delta_color="off",
        delta_arrow="off",
        delta_description=f"limit {number(scenario.peak_limit_m3h)} m\u00b3 per hour",
        border=True,
        height="stretch",
    )
    compare("Energy-cost proxy", before.energy_cost, after.energy_cost, qar(after.energy_cost), qar(before.energy_cost))
    compare(
        "District cost", before.social_cost, after.social_cost, qar(after.social_cost), qar(before.social_cost),
        "Water, energy and network costs of all owners and the operator, plus the assumed cost of disruption.",
    )  # fmt: skip
    st.metric(
        "Disruption",
        qar(after.disruption),
        "per day",
        delta_color="off",
        delta_arrow="off",
        delta_description="assumed cost, part of the district cost",
        border=True,
        height="stretch",
        help="Value of changed hours, less water for lawns and showers, and staff effort.",
    )

schedule_card(p, analysis, key="sim")
with st.card("Operational impact", caption="What each owner would have to change", key="card-sim-impact"):
    task_table(analysis, key="sim")

left, right = st.columns(2)
with left:
    gains_card(p, analysis, key="sim")
with right:
    sharing_card(p, analysis, key="sim")

left, right = st.columns(2)
with left, st.card("Ways to coordinate", caption="The whole district on this day", key="card-sim-regimes"):
    table = analysis.regime_table().set_index("regime").loc[list(REGIMES)]
    data_table(
        pd.DataFrame(
            {
                "Way": [SHORT[k] for k in REGIMES],
                "Water (m\u00b3)": table["water_m3"].to_numpy(),
                "Peak (m\u00b3/h)": table["peak_m3h"].to_numpy(),
                "Cost (QAR)": table["total_cost_qar"].to_numpy(),
                "Fairness": table["fairness"].to_numpy(),
            }
        ),
        digits={"Water (m\u00b3)": 0, "Peak (m\u00b3/h)": 1, "Cost (QAR)": 0, "Fairness": 2},
        key="sim-regimes",
        height="content",
    )
    facts(
        [
            ("Price of anarchy", number(analysis.result.price_of_anarchy, 3)),
            ("Gain of cooperation", f"{qar(analysis.result.cooperative_gain)} per day"),
        ],
        columns=2,
    )
    st.page_link("views/cooperation.py", label="What do these terms mean?", icon=":material/help:")
with right, st.card("Recommended actions", caption="For this scenario and the open alerts", key="card-sim-actions"):
    data_table(
        pd.DataFrame(
            {
                "Action": [pretty(r.title) for r in actions[:8]],
                "L per day": [r.water_saving_l_per_day for r in actions[:8]],
            }
        ),
        digits=0,
        key="sim-actions",
        height="content",
    )
    st.page_link("views/savings.py", label="Costs, payback and downsides", icon=":material/water_drop:")
