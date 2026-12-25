"""Write the evaluation report and the result sections of other documents from saved result files.

No number in these texts is typed by hand. Statements that depend on a result are chosen by the result.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

from ..anomaly_detection.incidents import CLASS_LABELS
from ..data.calendar import RAMADAN_PERIODS
from ..data.district import BUILDING_BY_ID, ZONE_BY_METER
from ..data.events import EVENT_LABELS, OCCUPANCY_SPIKE, SENSOR_DROPOUT, SENSOR_STUCK
from ..forecasting.features import HORIZON_LABELS, HORIZONS
from ..forecasting.models import BLEND, MODEL_LABELS, SEASONAL_NAIVE
from ..game_theory.cooperative import SHAPLEY
from ..game_theory.regimes import CENTRALIZED, COOPERATIVE, CURRENT, INCENTIVE, INDEPENDENT, REGIMES
from ..reinforcement_learning.environment import COMPONENTS
from ..reinforcement_learning.policies import COORDINATED_RULES, FIXED, GREEDY, PLANNER, Q_LEARNING, RULES
from .coordination_study import PERFECT
from .detection_study import COMBINED, DEVELOPMENT_SEEDS, THRESHOLD, WITHOUT_FOREST
from .forecast_study import APP_CHOICE, STUDY_LABELS
from .saved import SavedResults

COMMAND = "python scripts/run_evaluation.py"

COMPONENT_LABELS: dict[str, str] = {
    "water_saved": "Water saved",
    "peak_demand_penalty": "Peak",
    "energy_cost": "Energy",
    "operational_disruption": "Disruption",
    "comfort_penalty": "Comfort and lawn",
    "missed_anomaly_penalty": "Missed leaks",
}


# --------------------------------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------------------------------


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[object]], left: int = 1) -> str:
    """Format a table. The first ``left`` columns are aligned to the left, all others to the right."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" if i < left else "---:" for i in range(len(headers))) + "|",
    ]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def replace_block(text: str, name: str, content: str) -> str:
    """Replace everything between ``<!-- name:start -->`` and ``<!-- name:end -->``."""
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"The document needs exactly one block named {name!r}.")
    head, rest = text.split(start)
    _, tail = rest.split(end)
    return f"{head}{start}\n{content.strip()}\n{end}{tail}"


def _date(value: object) -> str:
    stamp = pd.Timestamp(str(value))
    return f"{stamp.day} {stamp:%B %Y}"


def _pct(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}%"


def _hours(value: float) -> str:
    if value != value:
        return "-"
    return f"{value:.0f} h" if value < 48 else f"{value / 24:.1f} days"


def _join(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _image(name: str, text: str) -> str:
    return f"![{text}](../evaluation/charts/{name}.png)"


# --------------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------------


def build_report(results: SavedResults) -> str:
    """Return the complete evaluation report as Markdown."""
    sections = [_header(results), _setup(results), _overview(results), _forecasting(results), _detection(results)]
    sections += [_explanations(results), _coordination(results), _game(results), _learning(results), _limits()]
    return "\n\n".join(section.strip() for section in sections) + "\n"


def _header(r: SavedResults) -> str:
    s = r.summary
    packages = ", ".join(f"{name} {number}" for name, number in s["packages"].items())
    return f"""
# Evaluation report

> All data in this report is simulated. The numbers show how the methods behave in this simulation. They are not
> evidence of savings or accuracy in real buildings.

This file is written by `{COMMAND}`. Do not edit it by hand. The run started on {_date(s["created_utc"][:10])} and took
{s["minutes"]:.0f} minutes with Python {s["python"]}, {packages}. The tables behind it are in
[evaluation/results](../evaluation/results).
"""


def _setup(r: SavedResults) -> str:
    plan = r.summary["plan"]
    held_out = plan["detection_seeds"]
    rows = [
        (
            "Demonstration year",
            f"Seed {r.summary['dataset']['seed']}",
            "Shown in the app. Also used during development, for example to choose the default forecast model.",
        ),
        (
            "Development years",
            f"Seeds {DEVELOPMENT_SEEDS[0]} to {DEVELOPMENT_SEEDS[-1]}",
            "Used to choose thresholds and the default forecast model. Not used in this report.",
        ),
        (
            "Held-out years",
            f"Seeds {held_out[0]} to {held_out[-1]}",
            "Never used for any choice. All detection and coordination results come from them.",
        ),
    ]
    return f"""
## How the evaluation is set up

Every simulated year has 8,760 hours, ten meters and its own weather, occupancy and problems. The simulator keeps a
record of the true causes. The analysis never reads that record, it is only used for scoring.

{markdown_table(["Data", "Random seed", "Role"], rows, left=3)}
"""


def _overview(r: SavedResults) -> str:
    f, d, c, q = (r.summary[name] for name in ("forecasting", "detection", "coordination", "learning"))
    central, alone = c["effects"][CENTRALIZED], c["effects"][INDEPENDENT]
    reward = q["reward_qar_per_day"]
    rows: list[tuple[str, str, str]] = [
        (
            f"District forecast error, {HORIZON_LABELS[h].lower()}",
            _pct(f[f"district_{h}"]["wape"]),
            f"{_pct(f[f'district_{h}']['naive_wape'])} for repeating last week",
        )
        for h in HORIZONS
    ]
    rows += [
        (
            "Problems found (recall)",
            _pct(100 * d["recall"], 0),
            f"{d['events']} simulated problems in {d['years']} years",
        ),
        ("Alerts that were right (precision)", _pct(100 * d["precision"], 0), f"{d['alerts']} alerts"),
        ("Typical time until detection", _hours(d["median_delay_h"]), f"{_hours(d['mean_delay_h'])} on average"),
        (
            "Lower district peak with the coordinated plan",
            _pct(central["peak_reduction_pct"], 0),
            f"{_pct(alone['peak_reduction_pct'], 0)} if every building optimizes alone",
        ),
        (
            "Less water with the coordinated plan",
            _pct(central["water_reduction_pct"]),
            f"{_pct(alone['water_reduction_pct'])} if every building optimizes alone",
        ),
        (
            "Price of anarchy",
            f"{c['price_of_anarchy_mean']:.3f}",
            f"at most {c['price_of_anarchy_max']:.3f} on {c['days']} days",
        ),
        (
            "Simulated reward of the learning agent",
            f"{reward[Q_LEARNING]:,.0f} QAR per day",
            f"{reward[RULES]:,.0f} for simple rules, {reward[COORDINATED_RULES]:,.0f} for rules with the coordinated plan",
        ),
    ]
    return f"""
## Results at a glance

{markdown_table(["Measure", "Result", "Compared with"], rows, left=3)}
"""


# ----- forecasting -------------------------------------------------------------------------------------------


def _forecasting(r: SavedResults) -> str:
    f = r.summary["forecasting"]
    meters = r.tables["forecast_meters"].set_index(["horizon", "model"])
    district = r.tables["forecast_district"].set_index(["horizon", "model"])
    names = [*MODEL_LABELS, APP_CHOICE]
    rows = [
        (
            HORIZON_LABELS[h],
            STUDY_LABELS[m],
            f"{meters.loc[(h, m), 'mae']:,.0f}",
            f"{meters.loc[(h, m), 'rmse']:,.0f}",
            _pct(meters.loc[(h, m), "mape"]),
            _pct(meters.loc[(h, m), "wape"]),
        )
        for h in HORIZONS
        for m in names
    ]
    peak_rows = [
        (
            HORIZON_LABELS[h],
            STUDY_LABELS[m],
            _pct(district.loc[(h, m), "wape"]),
            _pct(district.loc[(h, m), "mape"]),
            _pct(district.loc[(h, m), "peak_error_pct"]),
            f"{district.loc[(h, m), 'peak_timing_error_h']:.1f} h",
        )
        for h in HORIZONS
        for m in (SEASONAL_NAIVE, APP_CHOICE)
    ]
    others = r.tables["forecast_other_years"].query("level == 'district'")
    other_rows = [
        (
            row.dataset,
            HORIZON_LABELS[row.horizon],
            row.test_weeks,
            _pct(row.app_wape),
            _pct(row.naive_wape),
            _pct(row.improvement_pct, 0),
        )
        for row in others.itertuples()
    ]
    coverage = r.tables["forecast_coverage"]
    coverage_rows = [
        (
            "District" if row.scope == "district" else "Single meters",
            HORIZON_LABELS[row.horizon],
            _pct(row.nominal_pct, 0),
            _pct(row.coverage_pct),
            _pct(row.mean_width_pct_of_use, 0),
        )
        for row in coverage.itertuples()
    ]
    return f"""
## 1. Forecasting

**Method.** The study replays what the app does. For every test week it compares all models on the five weeks before,
picks one and predicts the week. Nothing from the test week or later is used. There are {f["test_weeks"]} test weeks, from
{_date(f["test_start"])} to {_date(f["test_end"])}. Errors are in liters per hour. WAPE is the total absolute error in percent
of total use. MAPE leaves out hours with almost no use, where percentages mean little.

### All meters

{_image("forecast_error", "Bar charts of the forecast error of five models for three horizons")}

{markdown_table(["Horizon", "Model", "MAE", "RMSE", "MAPE", "WAPE"], rows, left=2)}

### District total and daily peak

{markdown_table(["Horizon", "Model", "WAPE", "MAPE", "Error of the daily peak", "Error of the peak hour"], peak_rows, left=2)}

### By building and by meter

Error (WAPE) of the model that the app would have used.

{_by_group(r)}

### Week by week

{_image("forecast_by_week", "Line chart of the weekly forecast error of the app and of repeating last week")}

{_image("forecast_example", "Line chart of forecast and actual use in the last test week")}

### Other simulated years

The demonstration year helped to choose the default model. The held-out years did not, so they are the cleaner test.

{markdown_table(["Data", "Horizon", "Test weeks", "App", "Repeating last week", "Lower error"], other_rows, left=2)}

### Do the intervals keep their promise?

{markdown_table(["Scope", "Horizon", "Promised", "Reached", "Mean width in % of use"], coverage_rows, left=2)}

### What works and what does not

{_forecast_findings(r)}
"""


def _by_group(r: SavedResults) -> str:
    def rows(table: pd.DataFrame, key: str, names: dict[str, str]) -> list[tuple[str, ...]]:
        app = table[table["model"] == APP_CHOICE].set_index([key, "horizon"])["wape"]
        groups = list(dict.fromkeys(table[key]))
        ordered = sorted(groups, key=lambda g: float(app[g, "day"]))
        return [(names[g], *(_pct(app[g, h]) for h in HORIZONS)) for g in ordered]

    horizons = [HORIZON_LABELS[h] for h in HORIZONS]
    table = r.tables["forecast_buildings"]
    use = table.query("model == @APP_CHOICE and horizon == 'hour'").set_index("building_id")
    use = use["mae"] / use["wape"]
    share = {BUILDING_BY_ID[b].name: _pct(100 * use[b] / use.sum(), 0) for b in use.index}
    names = {k: b.name for k, b in BUILDING_BY_ID.items()}
    buildings = [(row[0], share[row[0]], *row[1:]) for row in rows(table, "building_id", names)]
    meters = rows(r.tables["forecast_by_meter"], "meter_id", {k: z.name for k, z in ZONE_BY_METER.items()})
    return (
        markdown_table(["Building", "Share of all use", *horizons], buildings)
        + "\n\n"
        + markdown_table(["Zone (one meter each)", *horizons], meters)
    )


def _forecast_findings(r: SavedResults) -> str:
    f = r.summary["forecasting"]
    meters = r.tables["forecast_meters"].set_index(["horizon", "model"])["wape"]
    lines = []
    best = [h for h in HORIZONS if meters[h].drop(APP_CHOICE).idxmin() == BLEND]
    if best:
        where = "every horizon" if len(best) == len(HORIZONS) else _join([HORIZON_LABELS[h].lower() for h in best])
        lines.append(f"Averaging the linear and the boosting model gives the lowest error for {where}.")
    worse = {h: meters[h, APP_CHOICE] - meters[h, BLEND] for h in HORIZONS}
    if max(worse.values()) > 0.05:
        h = max(worse, key=lambda k: worse[k])
        lines.append(
            f"The automatic choice does not pay off here. For the {HORIZON_LABELS[h].lower()} it has "
            f"{_pct(meters[h, APP_CHOICE])} error, always using the average would have {_pct(meters[h, BLEND])}. It stays in "
            "the app because on other data one of the simpler models may be clearly better."
        )
    gains = {h: f[f"district_{h}"]["improvement_pct"] for h in HORIZONS}
    lines.append(
        "Compared with repeating last week, the district error is "
        + _join([f"{_pct(gains[h], 0)} lower for the {HORIZON_LABELS[h].lower()}" for h in HORIZONS])
        + "."
    )
    if gains["week"] < 0.6 * gains["day"]:
        lines.append(
            "The advantage shrinks with the horizon. A week ahead, neither the weather nor the number of people is "
            "known, so last week's pattern is hard to beat."
        )
    weekly = r.tables["forecast_by_week"].query("horizon == 'day'").nlargest(2, "app_wape").sort_values("week_start")
    dates = [_date(w) for w in weekly["week_start"]]
    text = f"The largest errors are in the weeks from {_join(dates)} (up to {_pct(weekly['app_wape'].max(), 0)})."
    first, last = RAMADAN_PERIODS[0]
    near = [
        pd.Timestamp(first) - pd.Timedelta(days=7) <= pd.Timestamp(w) <= pd.Timestamp(last) + pd.Timedelta(days=14)
        for w in weekly["week_start"]
    ]
    if all(near):
        text += (
            " This is when Ramadan ends. Daily routines change within days, and one year of data shows the models this "
            "change only once."
        )
    lines.append(text)
    day = r.tables["forecast_buildings"].query("model == @APP_CHOICE and horizon == 'day'")
    day = day.set_index("building_id")["wape"]
    harder = int((day > f["district_day"]["wape"]).sum())
    lines.append(
        f"{BUILDING_BY_ID[str(day.idxmin())].name} is the easiest building to predict ({_pct(day.min(), 0)} for the next "
        f"day), {BUILDING_BY_ID[str(day.idxmax())].name} the hardest ({_pct(day.max(), 0)}). {harder} of {len(day)} buildings "
        "are harder to predict than the whole district, because errors partly cancel out in the total."
    )
    low = r.tables["forecast_coverage"].query("scope == 'meter'")["coverage_pct"].min()
    if low < 88:
        lines.append(
            f"The intervals of single meters are too narrow: they contain as little as {_pct(low, 0)} of the hours "
            "instead of 90%. The errors of the last five weeks understate what a new season brings."
        )
    others = f["other_years"]
    lines.append(
        f"The held-out years ({others['day']['years']}) show a similar picture: the day-ahead error is "
        f"{_pct(others['day']['app_wape'])} against {_pct(others['day']['naive_wape'])} for repeating last week."
    )
    return "\n".join(f"- {line}" for line in lines)


# ----- detection ---------------------------------------------------------------------------------------------


def _detection(r: SavedResults) -> str:
    d = r.summary["detection"]
    by_event = r.tables["detection_by_event"].set_index("event_type")
    order = [e for e in EVENT_LABELS if e in by_event.index and e != OCCUPANCY_SPIKE]
    event_rows = [
        (
            EVENT_LABELS[e],
            int(by_event.loc[e, "events"]),
            _pct(by_event.loc[e, "found_pct"], 0),
            _hours(by_event.loc[e, "median_delay_h"]),
            _hours(by_event.loc[e, "slowest_delay_h"]),
            _pct(by_event.loc[e, "right_class_pct"], 0),
        )
        for e in order
    ]
    size_rows = [
        (
            f"{row.size}",
            row.leaks,
            _pct(row.found_pct, 0),
            _hours(row.median_delay_h),
            "-" if pd.isna(row.median_estimate_ratio) else _pct(100 * row.median_estimate_ratio, 0),
        )
        for row in r.tables["detection_by_size"]
        .rename(columns={"size": "bin"})
        .assign(size=lambda t: t["bin"])
        .itertuples()
    ]
    approach_rows = [
        (
            row.label,
            _pct(100 * row.precision, 0),
            _pct(100 * row.recall, 0),
            _pct(100 * row.slow_leak_recall, 0),
            f"{row.f1:.2f}",
            _hours(row.median_delay_h),
            _hours(row.mean_delay_h),
            f"{12 * row.false_alerts_per_meter_month:.2f}",
        )
        for row in r.tables["detection_approaches"].itertuples()
    ]
    return f"""
## 2. Leak and anomaly detection

**Method.** {d["years"]} held-out years with {d["events"]} random problems of six kinds and {d["spikes"]} harmless events with
many people. An alert is right if it overlaps a problem on the same meter. A problem is found if at least one alert
overlaps it. The detector works hour by hour and only uses data from the past. The first 56 days of each year are its
learning period and contain no problems.

| Measure | Result |
|---|---:|
| Precision | {_pct(100 * d["precision"])} |
| Recall | {_pct(100 * d["recall"])} |
| F1 score | {d["f1"]:.3f} (single years: {d["f1_lowest_year"]:.2f} to {d["f1_highest_year"]:.2f}) |
| Median time until detection | {_hours(d["median_delay_h"])} |
| Mean time until detection | {_hours(d["mean_delay_h"])} |
| False alerts | {d["false_alerts"]} ({12 * d["false_alerts_per_meter_month"]:.2f} per meter and year) |
| Right class among found problems | {_pct(100 * d["class_accuracy"])} |
| Harmless events explained by the number of people | {_pct(100 * d["spikes_explained"], 0)} |
| Harmless events reported as a problem | {_pct(100 * d["spikes_escalated"], 0)} |

### By kind of problem

{_image("detection_delay", "Dot plot of the hours until each simulated problem was detected")}

{markdown_table(["Problem", "Cases", "Found", "Median delay", "Longest delay", "Right class"], event_rows)}

{_missed_problems(r)}

### Can an alert be trusted?

{_alert_trust(r)}

### By size of the leak

The last column compares the estimated with the true flow for leaks of constant size.

{markdown_table(["True flow in liters per hour", "Leaks", "Found", "Median delay", "Estimated flow"], size_rows)}

### Is the combination worth it?

The same years with only one family of methods at a time, without the machine-learning part, and with a simple alarm at the
mean plus three standard deviations of the same hour in the last eight weeks. Sensor faults are left out here, because all
versions find them with the same rules.

{_image("detection_approaches", "Bar charts of F1 score, delay and false alerts for six detection approaches")}

{markdown_table(["Method", "Precision", "Recall", "Slow leaks found", "F1", "Median delay", "Mean delay", "False alerts per meter and year"], approach_rows)}

### Can the leak probability be taken literally?

{_image("leak_probability", "Scatter plot of predicted leak probability against the observed share of nights with a leak")}

### What works and what does not

{_detection_findings(r)}
"""


def _missed_problems(r: SavedResults) -> str:
    events = r.tables["detection_events"]
    problems = events[events["event_type"] != OCCUPANCY_SPIKE]
    missed = problems[~problems["detected"]]
    if missed.empty:
        return "No problem was missed."
    hours = (pd.to_datetime(missed["end_time"]) - pd.to_datetime(missed["start_time"])) / pd.Timedelta(hours=1)
    rows = [
        (
            EVENT_LABELS[row.event_type],
            ZONE_BY_METER[f"MTR-{row.zone_id}"].name,
            f"{pd.Timestamp(row.start_time):%H:%M}",
            _hours(duration),
            f"{row.magnitude:,.0f}" if row.magnitude > 0 else "-",
        )
        for row, duration in zip(missed.itertuples(), hours, strict=True)
    ]
    table = markdown_table(["Missed problem", "Zone", "Began at", "Lasted", "Liters per hour"], rows, left=3)
    return f"{len(missed)} of {len(problems)} problems were missed:\n\n{table}"


def _alert_trust(r: SavedResults) -> str:
    alerts = r.tables["detection_alerts"]
    false = alerts[~alerts["matched"]]
    leaks = alerts[alerts["classification"] == "possible_leak"]
    if false.empty:
        return "There were no false alerts."
    kinds = false["classification"].map(CLASS_LABELS).value_counts()
    rows = [
        (level, len(part), int(part["matched"].sum()), _pct(100 * part["matched"].mean(), 0))
        for level in ("high", "medium", "low")
        if len(part := leaks[leaks["confidence"] == level])
    ]
    below = 100 * leaks.groupby("matched")["leak_probability"].agg(lambda p: (p < 0.5).mean())
    return f"""
False alerts by class: {_join([f"{k.lower()} ({n})" for k, n in kinds.items()])}. The app shows a confidence with every
alert. For possible leaks it says a lot:

{markdown_table(["Confidence", "Leak alerts", "Right", "Share"], rows)}

The leak probability helps as well. It stayed below 50% for {_pct(below.get(False, 0.0), 0)} of the false leak alerts and for
{_pct(below.get(True, 0.0), 0)} of the right ones.
""".strip()


def _detection_findings(r: SavedResults) -> str:
    d = r.summary["detection"]
    lines = []
    approaches = r.tables["detection_approaches"].set_index("approach")
    combined = approaches.loc[COMBINED]
    without = approaches.loc[WITHOUT_FOREST]
    singles = approaches.drop(index=[COMBINED, WITHOUT_FOREST])
    top_f1 = singles["f1"].idxmax()
    if combined["f1"] >= singles["f1"].max():
        lines.append("The combination has the highest F1 score.")
    else:
        best = approaches.loc[top_f1]
        text = (
            f'The combination does not have the highest F1 score. "{best["label"]}" reaches {best["f1"]:.2f} against '
            f"{combined['f1']:.2f}. Its strength is recall"
        )
        if combined["slow_leak_recall"] > best["slow_leak_recall"]:
            text += (
                f", above all for slowly growing leaks: it finds {_pct(100 * combined['slow_leak_recall'], 0)} of them "
                f"instead of {_pct(100 * best['slow_leak_recall'], 0)}"
            )
        lines.append(
            f"{text}. A missed leak usually costs more than an unnecessary look at a valve. If false alerts matter more, one "
            "family of methods is enough."
        )
    full_recall = singles[singles["recall"] >= combined["recall"] - 0.005]
    if combined["recall"] >= singles["recall"].max():
        text = f"No single method finds more: the combination finds {_pct(100 * combined['recall'], 0)} of the water problems"
        if len(full_recall):
            rest = full_recall["mean_delay_h"].min()
            text += f" and needs {_hours(combined['mean_delay_h'])} on average. The best single method with the same recall needs {_hours(rest)}"
        lines.append(text + ".")
    gain = combined["f1"] - without["f1"]
    verdict = "adds little" if abs(gain) < 0.01 else "helps" if gain > 0 else "does not pay off here"
    lines.append(
        f"The Isolation Forest, the only machine-learning detector, {verdict}. Recall is "
        f"{_pct(100 * combined['recall'])} with it and {_pct(100 * without['recall'])} without it, precision "
        f"{_pct(100 * combined['precision'])} and {_pct(100 * without['precision'])}, and the mean delay "
        f"{_hours(combined['mean_delay_h'])} and {_hours(without['mean_delay_h'])}."
    )
    slow = r.tables["detection_by_event"].set_index("event_type")["median_delay_h"].dropna()
    lines.append(
        f"{EVENT_LABELS[slow.idxmax()]}s take the longest: {_hours(slow.max())} at the median. At first they are smaller than "
        "the normal variation of a night, so an earlier alarm would mean more false alerts."
    )
    table = r.tables["detection_calibration"]
    middle = table[(table["from"] >= 0.4) & (table["to"] <= 0.9)]
    if len(middle) and middle["nights"].sum() > 0:
        predicted = (middle["predicted"] * middle["nights"]).sum() / middle["nights"].sum()
        observed = (middle["observed"] * middle["nights"]).sum() / middle["nights"].sum()
        text = (
            f"The leak probability separates clearly at both ends. Between 40% and 90% it is rarely used "
            f"({int(middle['nights'].sum())} of {int(table['nights'].sum()):,} nights), and there it says {_pct(100 * predicted, 0)} "
            f"on average while {_pct(100 * observed, 0)} of the nights had a leak."
        )
        if predicted > observed + 0.1:
            text += " In this range it is too confident."
        lines.append(text)
    lines.append(
        f"The Brier score is {d['brier']:.4f}. Always predicting the average rate would give {d['brier_reference']:.4f}. "
        "Lower is better."
    )
    return "\n".join(f"- {line}" for line in lines)


# ----- explanations ------------------------------------------------------------------------------------------


def _explanations(r: SavedResults) -> str:
    e = r.summary["explanations"]
    use_rows = [
        (row.zone, row.label, _pct(row.estimated_pct), _pct(row.true_pct), f"{row.largest_error_pp:.1f}")
        for row in r.tables["decomposition"].itertuples()
    ]
    change_rows = [
        (
            row.change,
            f"{row.true_change_pct:+.1f}%",
            f"{row.predicted_change_pct:+.1f}%",
            f"{row.mean_abs_error_pp:.2f}",
        )
        for row in r.tables["what_if"].itertuples()
    ]
    return f"""
## 3. Explanations: where the water goes and what-if questions

**Method.** The demand model is fitted on {e["years"]} held-out years. Its estimates for the last 90 days are compared with the
true end uses that the simulator keeps hidden. For the what-if questions the same year is simulated again with other
weather or occupancy and the same random numbers.

### Share of each end use

{markdown_table(["Zone", "End use", "Estimated", "True", "Largest error (points)"], use_rows, left=2)}

The mean error is {e["mean_abs_error_pp"]:.1f} percentage points, the largest is {e["max_abs_error_pp"]:.1f}. One meter cannot
separate restrooms from kitchens, so the app splits that part with assumed shares and marks it as an assumption. That
split is not scored here.

### What-if questions

{_image("what_if", "Dot plot of predicted and true changes of water use for four what-if questions")}

{markdown_table(["Change", "True effect on the district", "Predicted effect", "Mean error (points)"], change_rows)}

These errors are a best case. The demand model adds up the same kinds of drivers as the simulator. Real buildings have
habits that neither of them contains.
"""


# ----- coordination ------------------------------------------------------------------------------------------


def _coordination(r: SavedResults) -> str:
    c = r.summary["coordination"]
    effects = r.tables["coordination_effects"].set_index("approach")

    def cell(key: str, name: str) -> str:
        row = effects.loc[key]
        return f"{row[name]:.1f}% ({row[f'{name}_low']:.1f} to {row[f'{name}_high']:.1f})"

    rows = [
        (
            effects.loc[key, "label"],
            cell(key, "water_reduction_pct"),
            cell(key, "peak_reduction_pct"),
            cell(key, "energy_cost_reduction_pct"),
            cell(key, "bill_reduction_pct"),
            cell(key, "total_cost_reduction_pct"),
            f"{effects.loc[key, 'disruption_qar']:.0f}",
            f"{int(effects.loc[key, 'hours_over_limit_after'])}",
        )
        for key in effects.index
    ]
    before = int(effects["hours_over_limit_before"].iloc[0])
    central, alone, perfect = (effects.loc[k] for k in (CENTRALIZED, INDEPENDENT, PERFECT))
    share = c["independent_share_mean"]
    return f"""
## 4. Coordinated schedules

**Method.** {c["days"]} days from {c["years"]} held-out years. For each day the models are fitted on the past only and a plan is
made for the coming day. Then the plan is applied to what really happened on that day in the simulation. All costs,
limits and comfort weights are assumptions, listed in the [mathematical model](mathematical_model.md).

{_image("coordination_effects", "Bar charts of the reduction of peak, water and bills for four approaches")}

Mean reduction against the current schedule, with the 95% interval of the mean:

{markdown_table(["Approach", "Water", "Peak", "Energy cost", "Bills", "Total cost", "Disruption (QAR per day)", "Hours over the limit"], rows)}

- With the current schedules the district was over its limit for {before} hours on these {c["days"]} days.
- Energy use falls by the same percentage as water, because the model uses one energy intensity for every m3. The energy
  cost falls more, because work moves to hours with a lower assumed price.
- Optimizing alone already brings most of the cost reduction: {alone["total_cost_reduction_pct"]:.1f}% of a possible
  {central["total_cost_reduction_pct"]:.1f}% in the table above, and {_pct(100 * share, 0)} of the possible improvement in the plan of an
  average day. Coordination lowers the peak by another
  {central["peak_reduction_pct"] - alone["peak_reduction_pct"]:.0f} percentage points and saves
  {central["water_reduction_pct"] - alone["water_reduction_pct"]:.1f} points more water.
- The water saving is close to the conservation target because the operator's value of saved water is set to reach it. It
  is a choice, not a discovery.
- A perfect forecast would lower the peak by {perfect["peak_reduction_pct"]:.1f}% instead of
  {central["peak_reduction_pct"]:.1f}%, so forecast errors cost little here.

{_image("example_day", "Line chart of the hourly district load for three schedules")}
"""


def _game(r: SavedResults) -> str:
    c = r.summary["coordination"]
    rules = r.tables["coordination_rules"]
    rule_rows = [
        (row.label, _pct(row.stable_pct, 0), f"{max(row.largest_excess_qar, 0.0):.1f}", f"{row.mean_jain_index:.2f}")
        for row in rules.itertuples()
    ]
    utilities = r.tables["example_day_utilities"]
    regimes = list(dict.fromkeys(utilities["regime"]))
    table = utilities.set_index(["player", "regime"])["gain_qar"]
    players = list(dict.fromkeys(utilities["player"]))
    shown = [k for k in REGIMES if k in regimes and k != CURRENT]
    labels = utilities.drop_duplicates("regime").set_index("regime")["label"]
    utility_rows = [(p, *(f"{table[p, k]:+,.0f}" for k in shown)) for p in players]
    utility_rows.append(("**District**", *(f"**{sum(table[p, k] for p in players):+,.0f}**" for k in shown)))
    assumption_rows = [
        (
            row.assumption,
            f"{row.price_of_anarchy:.3f}",
            f"{row.cooperative_gain_qar:.0f}",
            _pct(row.independent_share_pct, 0),
            _pct(row.incentive_share_pct, 2),
            _pct(row.independent_peak_reduction_pct, 0),
            _pct(row.central_peak_reduction_pct, 0),
            "yes" if row.shapley_stable else "no",
        )
        for row in r.tables["assumptions"].itertuples()
    ]
    stable = c["stable_pct"][SHAPLEY]
    return f"""
## 5. Game theory

**Independent decisions** are computed as a Nash equilibrium: no building can lower its own cost by changing only its own
schedule. On all {c["days"]} days such a change could gain at most {c["largest_equilibrium_bound_qar"]:.5f} QAR per day, so the
computed equilibrium is exact for practical purposes.

- **Price of anarchy.** Independent decisions cost {100 * (c["price_of_anarchy_mean"] - 1):.1f}% more than the best plan on average
  and at most {100 * (c["price_of_anarchy_max"] - 1):.1f}% more. Most of the total cost is water that is needed anyway, so
  this ratio is small by nature.
- **Gain from cooperation.** {c["cooperative_gain_mean_qar"]:.0f} QAR per day on average, or
  {c["cooperative_gain_pct_of_cost"]:.1f}% of the total cost.
- **Incentives.** One published hourly charge with a saving bonus reaches {_pct(100 * c["incentive_share_mean"])} of the possible
  improvement without anybody controlling the buildings. The operator in the simulation knows the costs of all buildings
  when it sets the charge. A real operator does not, so this is an upper limit.
- **Fairness across buildings.** {_fairness_text(r)}

### Sharing the gain

{_image("fair_sharing", "Dot plot of the gain of every player under three sharing rules")}

A rule is stable if no group of players would be better off on its own. Jain's index measures how equal the shares are
(1 means equal). Equal is not the same as fair: the Shapley value pays by contribution.

{markdown_table(["Rule", "Stable days", "Largest gain from leaving (QAR per day)", "Jain's index"], rule_rows)}

{"The Shapley value was stable on every day." if stable >= 100 else f"The Shapley value was stable on {_pct(stable, 0)} of the days."}

### Gain of every player on the demonstration day

Change against the current schedule in QAR per day ({_date(r.summary["example_day"])}). Positive is better.

{markdown_table(["Player", *[labels[k] for k in shown]], utility_rows)}

### Do the conclusions depend on the assumptions?

The demonstration day with other assumptions:

{markdown_table(["Assumption", "Price of anarchy", "Cooperative gain (QAR)", "Reached alone", "Reached with incentives", "Peak cut alone", "Peak cut together", "Shapley stable"], assumption_rows)}

{_assumption_text(r)}
"""


def _fairness_text(r: SavedResults) -> str:
    """How equal the gains of the buildings are, and why the most equal plan can still fail."""
    index = r.tables["coordination_effects"].set_index("approach")["fairness"]
    text = (
        "Jain's index measures how equal the gains are, each as a share of the cost of the building. 1 means\n"
        f"  equal. The average is {index[INDEPENDENT]:.2f} for independent decisions, {index[CENTRALIZED]:.2f} for the "
        f"centralized plan, {index[COOPERATIVE]:.2f} for the\n"
        f"  cooperative allocation and {index[INCENTIVE]:.2f} with incentives."
    )
    gains = r.tables["example_day_utilities"].set_index(["regime", "player"])["gain_qar"]
    alone, central = gains[INDEPENDENT], gains[CENTRALIZED]
    player = (alone - central).idxmax()
    if alone[player] - central[player] > 0.5:
        text += (
            " Equal gains are not enough for an agreement: on the\n"
            f"  demonstration day, {player} would gain {central[player]:.0f} QAR under the centralized plan, but "
            f"{alone[player]:.0f} QAR alone."
        )
    return text


def _assumption_text(r: SavedResults) -> str:
    table = r.tables["assumptions"].set_index("assumption")
    ratio, unstable = table["price_of_anarchy"], table.index[~table["shapley_stable"]]
    text = (
        f'The price of anarchy stays between {ratio.min():.3f} ("{ratio.idxmin()}") and {ratio.max():.3f} '
        f'("{ratio.idxmax()}").'
    )
    if len(unstable):
        names = _join([f'"{name}"' for name in unstable])
        text += (
            f" With {names} not even the Shapley value is stable: some group of players would do better on its own, so a "
            "voluntary agreement could fail."
        )
    return text


# ----- learning ----------------------------------------------------------------------------------------------


def _learning(r: SavedResults) -> str:
    q = r.summary["learning"]
    scores = r.learning.scores.set_index("policy")
    rows = [
        (
            scores.loc[p, "label"],
            f"{scores.loc[p, 'reward_qar_per_day']:,.0f} ({scores.loc[p, 'reward_low']:,.0f} to {scores.loc[p, 'reward_high']:,.0f})",
            f"{scores.loc[p, 'water_m3_per_day']:.0f}",
            f"{scores.loc[p, 'peak_m3h']:.0f}",
            f"{scores.loc[p, 'dry_days_per_episode']:.1f}",
            f"{scores.loc[p, 'leak_days_per_episode']:.1f}",
            f"{scores.loc[p, 'inspections_per_episode']:.1f}",
        )
        for p in scores.index
    ]
    part_rows = [(scores.loc[p, "label"], *(f"{scores.loc[p, c]:,.0f}" for c in COMPONENTS)) for p in scores.index]
    reward = scores["reward_qar_per_day"]
    days = r.learning.curve["simulated_days"].iloc[-1]
    against_rules, against_planner = (_compared(scores, name) for name in (COORDINATED_RULES, PLANNER))
    lesson = (
        "The agent found a better\n  strategy than the best rule."
        if against_rules == "better than"
        else "The agent found the\n  coordinated schedule by itself, but this problem does not need reinforcement learning: a short rule is easier to\n"
        "  check and to explain."
    )
    return f"""
## 6. Reinforcement learning (simulation only)

**Method.** An agent chooses once per simulated day when and how much to irrigate and whether to send an inspector. It
learns by trial and error in {days:,.0f} simulated days. All policies are then tested on the same {q["test_episodes"]} unseen
periods of {r.learning.settings["environment"]["days"]} days. The agent is not connected to any real system.

{_image("learning_policies", "Bar chart of the average reward of five policies")}

{markdown_table(["Policy", "Reward in QAR per day (95% interval)", "Water (m3 per day)", "Highest peak (m3 per hour)", "Days with a dry lawn", "Days with a leak", "Inspections"], rows)}

Reward by component, in QAR per day:

{markdown_table(["Policy", *[COMPONENT_LABELS[c] for c in COMPONENTS]], part_rows)}

{_image("learning_curve", "Line chart of the reward during training")}

- The agent is {against_rules} the rules with the coordinated plan ({reward[Q_LEARNING]:,.0f} against {reward[COORDINATED_RULES]:,.0f}). {lesson}
- The agent is {against_planner} centralized optimization ({reward[Q_LEARNING]:,.0f} against {reward[PLANNER]:,.0f}). That planner calculates with the
  average result of random actions in each rough situation, so it is a reference and not an upper limit.
{_training_runs(q)}
- Saving water at any price is the worst policy ({reward[GREEDY]:,.0f}). It lets the lawn dry out.
- The fixed schedule ({reward[FIXED]:,.0f}) inspects only once in 30 days, so leaks run for a long time. Part of the
  advantage of the other policies comes from acting on the leak alarm, not from better irrigation.
"""


def _compared(scores: pd.DataFrame, other: str) -> str:
    """The agent against another policy in words. Small differences count as equal."""
    mine, theirs = scores.loc[Q_LEARNING], scores.loc[other]
    spread = max(mine["reward_high"] - mine["reward_low"], theirs["reward_high"] - theirs["reward_low"])
    difference = mine["reward_qar_per_day"] - theirs["reward_qar_per_day"]
    return "about as good as" if abs(difference) < spread else "better than" if difference > 0 else "worse than"


def _training_runs(q: dict[str, object]) -> str:
    if q["training_runs"] == 1:
        return "- This is the result of a single training run."
    return (
        f"- {q['training_runs']} training runs with different random numbers end between {q['worst_training_run']:,.0f} and "
        f"{q['best_training_run']:,.0f} QAR per day. The table shows the first one."
    )


def _limits() -> str:
    return """
## What these numbers do not show

- The detector, the demand model and the simulator were written by the same author with the same picture of a building
  in mind. Results on real meters will be worse.
- The simulated problems have clean shapes. Real leaks, sensor faults and habits are messier.
- Prices, comfort costs, network costs and flexibility are assumptions. The savings in money are only as good as these
  assumptions.
- No leak in this project was confirmed by a real inspection.
"""


# --------------------------------------------------------------------------------------------------
# Result section of the README
# --------------------------------------------------------------------------------------------------


def result_block(r: SavedResults, docs: str = "docs/") -> str:
    """Short result table for the README and the final status. ``docs`` is the path to the report's folder."""
    f, d, c, q = (r.summary[name] for name in ("forecasting", "detection", "coordination", "learning"))
    central, alone = c["effects"][CENTRALIZED], c["effects"][INDEPENDENT]
    reward = q["reward_qar_per_day"]
    day, week = f["district_day"], f["district_week"]
    rows = [
        (
            "Forecast",
            f"{_pct(day['wape'])} error for the next day, {_pct(week['wape'])} for the next week",
            f"{_pct(day['naive_wape'])} for repeating last week",
            f"{f['test_weeks']} test weeks, district total",
        ),
        (
            "Detection",
            f"{_approach(r, COMBINED, 'recall')} of leaks and irrigation faults found, "
            f"{_approach(r, COMBINED, 'precision')} of the alerts right",
            f"{_approach(r, THRESHOLD, 'recall')} and {_approach(r, THRESHOLD, 'precision')} for a simple threshold",
            f"{_water_problems(r)} simulated problems in {d['years']} held-out years",
        ),
        (
            "Coordination",
            f"{_pct(central['peak_reduction_pct'], 0)} lower peak, {_pct(central['water_reduction_pct'], 0)} less water",
            f"{_pct(alone['peak_reduction_pct'], 0)} and {_pct(alone['water_reduction_pct'], 0)} if every building optimizes "
            "alone",
            f"{c['days']} days planned ahead and scored afterwards",
        ),
        (
            "Learning agent",
            f"{reward[Q_LEARNING]:,.0f} QAR per day",
            f"{reward[RULES]:,.0f} for simple rules, {reward[COORDINATED_RULES]:,.0f} for rules with the coordinated plan",
            f"{q['test_episodes']} unseen periods",
        ),
    ]
    return f"""
All results come from simulated data (run of {_date(r.summary["created_utc"][:10])}). They say nothing about savings in real
buildings.

{markdown_table(["Part", "Result", "Compared with", "Test"], rows, left=4)}

Independent decisions cost {100 * (c["price_of_anarchy_mean"] - 1):.1f}% more than the best joint plan on average, so the price of
anarchy is only {c["price_of_anarchy_mean"]:.3f}. The full [evaluation report]({docs}evaluation_report.md) also shows what does not
work well.
"""


def _approach(r: SavedResults, name: str, metric: str) -> str:
    return _pct(100 * float(r.tables["detection_approaches"].set_index("approach").loc[name, metric]), 0)


def _water_problems(r: SavedResults) -> int:
    events = r.tables["detection_events"]["event_type"]
    return int((~events.isin([OCCUPANCY_SPIKE, SENSOR_DROPOUT, SENSOR_STUCK])).sum())


def write_documents(results: SavedResults, root: Path) -> list[Path]:
    """Write the evaluation report and refresh the result table in the README and in the final status."""
    report = root / "docs" / "evaluation_report.md"
    report.write_text(build_report(results), encoding="utf-8")
    written = [report]
    for path in (root / "README.md", root / "docs" / "final_status.md"):
        if path.is_file():
            block = result_block(results, "" if path.parent == report.parent else "docs/")
            path.write_text(replace_block(path.read_text(encoding="utf-8"), "results", block), encoding="utf-8")
            written.append(path)
    return written
