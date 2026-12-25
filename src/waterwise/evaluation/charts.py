"""Static charts for the evaluation report and the README. Every chart is drawn from saved result files."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Outline

from ..data.calendar import RAMADAN_PERIODS
from ..data.events import (
    GRADUAL_LEAK,
    IRRIGATION_WRONG_TIME,
    OCCUPANCY_SPIKE,
    SENSOR_DROPOUT,
    SENSOR_STUCK,
    SUDDEN_PIPE_EVENT,
    VALVE_PASSING,
)
from ..forecasting.features import HORIZON_LABELS, HORIZONS
from ..forecasting.models import BLEND, MODEL_LABELS
from ..game_theory.cooperative import ALLOCATION_LABELS, BARGAINING, PROPORTIONAL, SHAPLEY
from ..game_theory.regimes import CENTRALIZED, CURRENT, INCENTIVE, INDEPENDENT, REGIME_LABELS
from ..reinforcement_learning.experiment import ExperimentResult
from ..reinforcement_learning.policies import FIXED, GREEDY, PLANNER, Q_LEARNING, RULES
from .coordination_study import PERFECT
from .detection_study import COMBINED
from .runner import SUMMARY_FILE

SURFACE, INK, SECONDARY = "#ffffff", "#191919", "#666666"
GRID, AXIS, CONTEXT = "#e7e7e7", "#c2c2c2", "#b5b5b5"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

EVENT_LABELS: dict[str, str] = {
    GRADUAL_LEAK: "Slowly growing leak",
    SUDDEN_PIPE_EVENT: "Sudden pipe leak",
    VALVE_PASSING: "Valve that does not close",
    IRRIGATION_WRONG_TIME: "Irrigation at the wrong time",
    SENSOR_DROPOUT: "Sensor without data",
    SENSOR_STUCK: "Sensor stuck at one value",
    OCCUPANCY_SPIKE: "Event with many people",
}

_STYLE = {
    "font.family": ["Inter", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9.5,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": SECONDARY,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "axes.titlecolor": INK,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "xtick.color": SECONDARY,
    "ytick.color": INK,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9.5,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "savefig.dpi": 200,
}


@dataclass(frozen=True)
class SavedResults:
    """Result files of one evaluation run."""

    tables: dict[str, pd.DataFrame]
    summary: dict
    learning: ExperimentResult

    @classmethod
    def load(cls, folder: Path) -> SavedResults:
        """Read everything that :meth:`waterwise.evaluation.runner.Results.save` wrote."""
        path = folder / SUMMARY_FILE
        if not path.is_file():
            raise FileNotFoundError(f"No results in {folder}. Run: python scripts/run_evaluation.py")
        return cls(
            tables={file.stem: pd.read_csv(file) for file in sorted(folder.glob("*.csv"))},
            summary=json.loads(path.read_text(encoding="utf-8")),
            learning=ExperimentResult.load(folder),
        )


# --------------------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------------------


def _figure(
    title: str, subtitle: str, size: tuple[float, float], columns: int = 1, **options
) -> tuple[Figure, np.ndarray]:
    """Create a figure with a left-aligned headline above the plots."""
    figure, axes = plt.subplots(1, columns, figsize=size, squeeze=False, **options)
    height = size[1]
    top = 1.0 - 0.78 / height
    figure.subplots_adjust(top=top, bottom=0.62 / height, left=0.09, right=0.97, wspace=0.12)
    figure.text(0.02, 1.0 - 0.14 / height, title, fontsize=13, fontweight="bold", color=INK, va="top")
    figure.text(0.02, 1.0 - 0.42 / height, subtitle, fontsize=9.5, color=SECONDARY, va="top")
    return figure, axes[0]


def _clean(ax: Axes, grid: str = "y") -> None:
    for side in ("top", "right", "left" if grid == "y" else "bottom"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid)
    ax.set_axisbelow(True)


def _bars(
    ax: Axes,
    labels: list[str],
    values: np.ndarray,
    focus: int,
    text: Callable[[float], str],
    *,
    limit: float,
    errors: np.ndarray | None = None,
    show_labels: bool = True,
) -> None:
    """Horizontal bars with rounded ends. One bar carries the accent color, the others are context."""
    positions = np.arange(len(labels))[::-1]
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlim(min(0.0, 1.25 * float(np.min(values))), limit)
    ax.figure.canvas.draw()
    for i, (y, value) in enumerate(zip(positions, values, strict=True)):
        _rounded_bar(ax, y, float(value), 0.52, BLUE if i == focus else CONTEXT)
        end = float(value)
        if errors is not None:
            low, high = errors[i]
            ax.plot([low, high], [y, y], color=INK, linewidth=1.2, solid_capstyle="butt")
            end = max(end, float(high))
        ax.annotate(
            text(float(value)), (max(end, 0.0), y), xytext=(5, 0), textcoords="offset points", va="center",
            fontsize=9.5, color=INK, fontweight="semibold" if i == focus else "normal",
        )  # fmt: skip
    ax.set_yticks(positions, labels if show_labels else [""] * len(labels))
    ax.set_xticks([])
    ax.axvline(0, color=AXIS, linewidth=0.8)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def _rounded_bar(ax: Axes, y: float, value: float, height: float, color: str) -> None:
    """Bar from zero to ``value`` with rounded corners at the data end only."""
    if value == 0:
        return
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    radius = 0.045 * ax.figure.dpi
    rx = min(radius / abs(x1 - x0), abs(value))
    ry = min(radius / abs(y1 - y0), height / 2)
    sign = 1.0 if value > 0 else -1.0
    low, high, inner = y - height / 2, y + height / 2, value - sign * rx
    vertices = [
        (0, low), (inner, low), (value, low), (value, low + ry), (value, high - ry), (value, high), (inner, high),
        (0, high), (0, low),
    ]  # fmt: skip
    codes = [
        Outline.MOVETO, Outline.LINETO, Outline.CURVE3, Outline.CURVE3, Outline.LINETO, Outline.CURVE3,
        Outline.CURVE3, Outline.LINETO, Outline.CLOSEPOLY,
    ]  # fmt: skip
    ax.add_patch(PathPatch(Outline(vertices, codes), facecolor=color, linewidth=0))


def _legend(figure: Figure, entries: list[tuple[str, Line2D]]) -> None:
    """Legend in the top right corner, next to the headline."""
    top = 1.0 - 0.1 / figure.get_size_inches()[1]
    figure.legend(
        [handle for _, handle in entries], [label for label, _ in entries], loc="upper right", ncols=len(entries),
        bbox_to_anchor=(0.985, top), borderaxespad=0, borderpad=0, columnspacing=1.6, handlelength=1.6,
    )  # fmt: skip


def _line_handle(color: str, *, dashed: bool = False) -> Line2D:
    return Line2D([], [], color=color, linewidth=2, linestyle=(0, (4, 3)) if dashed else "-")


def _dot_handle(color: str, *, hollow: bool = False) -> Line2D:
    face = SURFACE if hollow else color
    return Line2D(
        [], [], color=color, marker="o", linestyle="", markersize=7, markerfacecolor=face, markeredgewidth=1.6
    )


def _day(text: str) -> str:
    return f"{pd.Timestamp(text):%-d %B %Y}"


# --------------------------------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------------------------------


def forecast_error(results: SavedResults) -> Figure:
    """Error of all models for the three horizons."""
    table = results.tables["forecast_meters"].set_index(["horizon", "model"])["wape"]
    facts = results.summary["forecasting"]
    figure, axes = _figure(
        "Forecast error by model",
        f"Absolute error in % of total use (WAPE), all meters, {facts['test_weeks']} test weeks. Lower is better.",
        (9.6, 3.1),
        columns=len(HORIZONS),
    )
    figure.subplots_adjust(left=0.265, bottom=0.05, top=0.68)
    names = list(MODEL_LABELS)
    limit = 1.25 * float(table.loc[(slice(None), names)].max())
    for i, (ax, horizon) in enumerate(zip(axes, HORIZONS, strict=True)):
        _bars(
            ax,
            [MODEL_LABELS[m] for m in names],
            table.loc[horizon].loc[names].to_numpy(),
            names.index(BLEND),
            lambda v: f"{v:.1f}%",
            limit=limit,
            show_labels=i == 0,
        )
        ax.set_title(HORIZON_LABELS[horizon])
    return figure


def forecast_by_week(results: SavedResults) -> Figure:
    """Error of the day-ahead district forecast in every test week."""
    table = results.tables["forecast_by_week"].query("horizon == 'day'")
    weeks = pd.to_datetime(table["week_start"]) + pd.Timedelta(days=3.5)
    figure, (ax,) = _figure(
        "Day-ahead forecast error of the district, week by week",
        "Total absolute error in % of total use (WAPE)",
        (9.6, 3.7),
    )
    figure.subplots_adjust(left=0.05)
    for first, last in RAMADAN_PERIODS:
        start = max(pd.Timestamp(first), weeks.iloc[0] - pd.Timedelta(days=3.5))
        if pd.Timestamp(last) > start:
            ax.axvspan(start, pd.Timestamp(last), color="#f0f0f0", linewidth=0)
            ax.annotate(
                "Ramadan", (start, 1), xycoords=("data", "axes fraction"), xytext=(5, -5),
                textcoords="offset points", va="top", color=SECONDARY, fontsize=9,
            )  # fmt: skip
    ax.plot(weeks, table["naive_wape"], color=CONTEXT, linewidth=2)
    ax.plot(weeks, table["app_wape"], color=BLUE, linewidth=2)
    ax.set_ylim(0, 1.12 * float(table[["naive_wape", "app_wape"]].to_numpy().max()))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(axis="y", colors=SECONDARY)
    _clean(ax)
    entries = [("App", _line_handle(BLUE)), ("Same hour last week", _line_handle(CONTEXT))]
    _legend(figure, entries)
    return figure


def forecast_example(results: SavedResults) -> Figure:
    """Actual use and day-ahead forecast with its interval in the last test week."""
    table = results.tables["forecast_example"].iloc[-7 * 24 :]
    times = pd.to_datetime(table["timestamp"])
    figure, (ax,) = _figure(
        "Day-ahead forecast and actual use of the district",
        "m3 per hour in the last test week (synthetic data). The band is meant to contain 90% of the hours.",
        (9.6, 3.7),
    )
    figure.subplots_adjust(left=0.05)
    ax.fill_between(times, table["lower"] / 1000, table["upper"] / 1000, color=BLUE, alpha=0.16, linewidth=0)
    ax.plot(times, table["actual"] / 1000, color=INK, linewidth=1.6)
    ax.plot(times, table["predicted"] / 1000, color=BLUE, linewidth=1.8)
    ax.set_xlim(times.iloc[0], times.iloc[-1])
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %-d %b"))
    ax.tick_params(axis="y", colors=SECONDARY)
    _clean(ax)
    band = Line2D([], [], color=BLUE, alpha=0.25, linewidth=8)
    entries = [("Actual", _line_handle(INK)), ("Forecast", _line_handle(BLUE)), ("90% interval", band)]
    _legend(figure, entries)
    return figure


def _spread(values: np.ndarray, per_column: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Offsets that make dots with the same value visible (for a logarithmic axis)."""
    x, y = values.astype(float).copy(), np.zeros(len(values))
    for value in np.unique(values):
        same = np.flatnonzero(values == value)
        columns = int(np.ceil(len(same) / per_column))
        for order, i in enumerate(same):
            column, place = divmod(order, per_column)
            height = min(len(same) - column * per_column, per_column)
            x[i] = value * 10 ** (0.026 * (column - (columns - 1) / 2))
            y[i] = 0.13 * (place - (height - 1) / 2)
    return x, y


def detection_delay(results: SavedResults) -> Figure:
    """Hours until detection for every simulated event."""
    events = results.tables["detection_events"]
    names = [n for n in EVENT_LABELS if n != OCCUPANCY_SPIKE and (events["event_type"] == n).any()]
    figure, (ax,) = _figure(
        "Time until an event was detected",
        f"Every dot is one simulated event in {results.summary['detection']['years']} held-out districts. "
        "The vertical line marks the median.",
        (9.6, 3.9),
    )
    figure.subplots_adjust(left=0.235, right=0.88)
    for row, name in enumerate(reversed(names)):
        part = events[events["event_type"] == name]
        delay = np.sort(np.maximum(part.loc[part["detected"], "delay_h"].dropna().to_numpy(), 1.0))
        x, y = _spread(delay)
        ax.scatter(x, row + y, s=34, color=BLUE, alpha=0.6, edgecolor=SURFACE, linewidth=0.6, zorder=3)
        ax.plot([np.median(delay)] * 2, [row - 0.34, row + 0.34], color=INK, linewidth=2, zorder=4)
        ax.annotate(
            f"{len(delay)} of {len(part)} found", (1, row), xycoords=("axes fraction", "data"), xytext=(8, 0),
            textcoords="offset points", va="center", fontsize=9, color=SECONDARY,
        )  # fmt: skip
    ax.set_yticks(range(len(names)), [EVENT_LABELS[n] for n in reversed(names)])
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 6, 12, 24, 72, 168], ["1 h", "3 h", "6 h", "12 h", "1 day", "3 days", "7 days"])
    ax.minorticks_off()
    ax.set_xlim(0.8, max(260, 1.2 * float(events["delay_h"].max())))
    _clean(ax, grid="x")
    ax.spines["left"].set_visible(False)
    return figure


def detection_approaches(results: SavedResults) -> Figure:
    """Single methods against the combination."""
    table = results.tables["detection_approaches"]
    labels = table["label"].tolist()
    focus = table["approach"].tolist().index(COMBINED)
    panels: list[tuple[str, np.ndarray, Callable[[float], str]]] = [
        ("F1 score (higher is better)", table["f1"].to_numpy(), "{:.2f}".format),
        ("Mean hours until detection", table["mean_delay_h"].to_numpy(), "{:.0f} h".format),
        (
            "False alerts per year and meter",
            12 * table["false_alerts_per_meter_month"].to_numpy(),
            lambda v: f"{v:.1f}",
        ),
    ]
    figure, axes = _figure(
        "Single detection methods and their combination",
        f"Leaks, valves and wrong irrigation times in {results.summary['detection']['years']} held-out districts",
        (9.6, 3.1),
        columns=len(panels),
    )
    figure.subplots_adjust(left=0.235, bottom=0.05, top=0.68)
    for i, (ax, (title, values, text)) in enumerate(zip(axes, panels, strict=True)):
        _bars(ax, labels, values, focus, text, limit=1.35 * float(values.max()), show_labels=i == 0)
        ax.set_title(title)
    return figure


def leak_probability(results: SavedResults) -> Figure:
    """Predicted leak probability against how often there really was a leak."""
    table = results.tables["detection_calibration"]
    figure, (ax,) = _figure(
        "Can the leak probability be taken literally?",
        "Groups of nights with their number. On the dashed line, prediction and reality agree.",
        (7.2, 5.2),
    )
    figure.subplots_adjust(left=0.11, right=0.95, bottom=0.12)
    ax.plot([0, 100], [0, 100], color=SECONDARY, linewidth=1.5, linestyle=(0, (4, 3)))
    x, y = 100 * table["predicted"], 100 * table["observed"]
    ax.scatter(x, y, s=72, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    for left, low, nights in zip(x, y, table["nights"], strict=True):
        near_edge = left > 90
        ax.annotate(
            f"{nights:,}", (left, low), xytext=(0, -16) if near_edge else (9, 0), textcoords="offset points",
            ha="center" if near_edge else "left", va="center", fontsize=8.5, color=SECONDARY,
        )  # fmt: skip
    ax.set_xlim(-2, 104)
    ax.set_ylim(-2, 104)
    ax.set_xlabel("Predicted probability of a leak")
    ax.set_ylabel("Nights with a leak")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.tick_params(axis="y", colors=SECONDARY)
    ax.grid(True)
    _clean(ax)
    return figure


def coordination_effects(results: SavedResults) -> Figure:
    """Realized effect of the planned schedules."""
    table = results.tables["coordination_effects"].set_index("approach")
    keys = [INDEPENDENT, CENTRALIZED, INCENTIVE, PERFECT]
    labels = [
        "Independent decisions", "Centralized or cooperative", "Incentive-based", "Centralized, perfect forecast",
    ]  # fmt: skip
    panels = {
        "peak_reduction_pct": "Lower district peak",
        "water_reduction_pct": "Less water",
        "bill_reduction_pct": "Lower bills of the buildings",
    }
    days = results.summary["coordination"]["days"]
    figure, axes = _figure(
        "Effect of day-ahead plans on the simulated day",
        f"Reduction against the current schedule, mean of {days} days. The black line is the 95% interval of the mean.",
        (9.6, 2.9),
        columns=len(panels),
    )
    figure.subplots_adjust(left=0.235, bottom=0.05, top=0.66)
    for i, (ax, (name, title)) in enumerate(zip(axes, panels.items(), strict=True)):
        errors = table.loc[keys, [f"{name}_low", f"{name}_high"]].to_numpy()
        values = table.loc[keys, name].to_numpy()
        _bars(
            ax, labels, values, 1, lambda v: f"{v:.1f}%", limit=1.35 * float(errors.max()), errors=errors,
            show_labels=i == 0,
        )  # fmt: skip
        ax.set_title(title)
    return figure


def example_day(results: SavedResults) -> Figure:
    """Hourly district load of the demonstration day under three regimes."""
    table = results.tables["example_day_load"]
    limit = float(results.summary["plan_limit_m3h"])
    figure, (ax,) = _figure(
        "District load on the planning day",
        f"m3 per hour, simulated for {_day(results.summary['example_day'])}",
        (9.6, 3.9),
    )
    figure.subplots_adjust(left=0.05)
    colors = {CURRENT: INK, INDEPENDENT: ORANGE, CENTRALIZED: BLUE}
    for key, color in colors.items():
        ax.plot(table["hour"], table[key], color=color, linewidth=2)
    ax.axhline(limit, color=SECONDARY, linewidth=1.5, linestyle=(0, (4, 3)))
    ax.annotate(
        f"Shared limit {limit:g}", (23, limit), xytext=(0, 5), textcoords="offset points", ha="right", fontsize=9,
        color=SECONDARY,
    )  # fmt: skip
    ax.set_xlim(0, 23)
    ax.set_ylim(0, 1.1 * max(limit, float(table[list(colors)].to_numpy().max())))
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.tick_params(axis="y", colors=SECONDARY)
    _clean(ax)
    entries = [(REGIME_LABELS[key], _line_handle(color)) for key, color in colors.items()]
    _legend(figure, entries)
    return figure


def fair_sharing(results: SavedResults) -> Figure:
    """Gain of every player under three sharing rules."""
    table = results.tables["example_day_sharing"]
    players = list(dict.fromkeys(table["player"]))[::-1]
    colors = {PROPORTIONAL: ORANGE, BARGAINING: AQUA, SHAPLEY: BLUE}
    figure, (ax,) = _figure(
        "Three ways to share the gain from cooperation",
        "Gain of every player over independent decisions, in QAR per day (simulated)",
        (9.6, 4.1),
    )
    figure.subplots_adjust(left=0.2)
    for row, player in enumerate(players):
        values = table[table["player"] == player].set_index("method")["gain_qar"]
        ax.plot([values.min(), values.max()], [row, row], color=GRID, linewidth=3, zorder=1, solid_capstyle="round")
        for method, color in colors.items():
            ax.scatter(values[method], row, s=70, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    ax.set_yticks(range(len(players)), players)
    ax.axvline(0, color=AXIS, linewidth=0.8)
    _clean(ax, grid="x")
    ax.spines["left"].set_visible(False)
    entries = [(ALLOCATION_LABELS[m], _dot_handle(c)) for m, c in colors.items()]
    _legend(figure, entries)
    return figure


def what_if(results: SavedResults) -> Figure:
    """Predicted and true effect of other conditions."""
    table = results.tables["what_if"].iloc[::-1].reset_index(drop=True)
    figure, (ax,) = _figure(
        "What-if questions: predicted and true change of water use",
        "District total in % over 90 days. The truth is a second simulation with the same random numbers.",
        (9.6, 2.9),
    )
    figure.subplots_adjust(left=0.22)
    ax.axvline(0, color=AXIS, linewidth=0.8)
    for row in table.itertuples():
        ax.scatter(row.true_change_pct, row.Index, s=110, facecolor=SURFACE, edgecolor=INK, linewidth=1.8, zorder=2)
        ax.scatter(row.predicted_change_pct, row.Index, s=32, color=BLUE, zorder=3)
        side = 1 if row.true_change_pct > 0 else -1
        ax.annotate(
            f"{row.predicted_change_pct:+.1f}% predicted, {row.true_change_pct:+.1f}% true",
            (row.true_change_pct, row.Index), xytext=(11 * side, 0), textcoords="offset points",
            ha="left" if side > 0 else "right", va="center", fontsize=9, color=INK,
        )  # fmt: skip
    ax.set_yticks(range(len(table)), table["change"])
    ax.set_ylim(-0.6, len(table) - 0.4)
    reach = float(table[["true_change_pct", "predicted_change_pct"]].abs().to_numpy().max())
    ax.set_xlim(-2.4 * reach, 2.0 * reach)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0%")
    _clean(ax, grid="x")
    ax.spines["left"].set_visible(False)
    entries = [("Predicted", _dot_handle(BLUE)), ("True", _dot_handle(INK, hollow=True))]
    _legend(figure, entries)
    return figure


def learning_policies(results: SavedResults) -> Figure:
    """Average reward of the policies on unseen episodes."""
    scores = results.learning.scores.set_index("policy")
    greedy = scores.loc[GREEDY, "reward_qar_per_day"]
    shown = scores.drop(index=GREEDY)
    figure, (ax,) = _figure(
        "Simulated control policies on days they had never seen",
        f"Average reward in QAR per day. Greedy water reduction ({greedy:,.0f}) is far outside the scale and left out.",
        (9.6, 2.7),
    )
    figure.subplots_adjust(left=0.235, bottom=0.05)
    values = shown["reward_qar_per_day"].to_numpy()
    _bars(
        ax, shown["label"].tolist(), values, shown.index.tolist().index(Q_LEARNING), lambda v: f"{v:,.0f}",
        limit=1.2 * float(shown["reward_high"].max()), errors=shown[["reward_low", "reward_high"]].to_numpy(),
    )  # fmt: skip
    return figure


def learning_curve(results: SavedResults) -> Figure:
    """Reward of the agent during training against two references."""
    curve = results.learning.curve
    scores = results.learning.scores.set_index("policy")["reward_qar_per_day"]
    figure, (ax,) = _figure(
        "Learning curve of the agent",
        "Average reward in QAR per day after so many simulated days. Dashed: other policies on the test days.",
        (9.6, 3.4),
    )
    figure.subplots_adjust(left=0.07)
    days, reward = curve["simulated_days"].to_numpy(), curve["reward_qar_per_day"].to_numpy()
    high = 1.25 * max(float(reward.max()), scores[PLANNER])
    low = min(0.0, scores[FIXED]) - 0.3 * high
    ax.plot(days, reward, color=BLUE, linewidth=2)
    for name, label, offset in ((PLANNER, "Centralized optimization", 5), (RULES, "Rule-based conservation", -13)):
        ax.axhline(scores[name], color=SECONDARY, linewidth=1.5, linestyle=(0, (4, 3)))
        ax.annotate(
            f"{label} {scores[name]:,.0f}", (days[-1], scores[name]), xytext=(0, offset),
            textcoords="offset points", ha="right", fontsize=9, color=SECONDARY,
        )  # fmt: skip
    if reward[0] < low:
        ax.annotate(
            f"Before training: {reward[0]:,.0f}, outside the chart", (days[1], low), xytext=(8, 8),
            textcoords="offset points", fontsize=9, color=SECONDARY,
        )  # fmt: skip
    ax.set_xlim(0, days[-1])
    ax.set_ylim(low, high)
    unit, name = (1e6, "million") if days[-1] >= 2e6 else (1e3, "thousand")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / unit:g} {name}" if v else "0")
    ax.tick_params(axis="y", colors=SECONDARY)
    _clean(ax)
    return figure


CHARTS: dict[str, Callable[[SavedResults], Figure]] = {
    "forecast_error": forecast_error,
    "forecast_by_week": forecast_by_week,
    "forecast_example": forecast_example,
    "detection_delay": detection_delay,
    "detection_approaches": detection_approaches,
    "leak_probability": leak_probability,
    "what_if": what_if,
    "example_day": example_day,
    "coordination_effects": coordination_effects,
    "fair_sharing": fair_sharing,
    "learning_policies": learning_policies,
    "learning_curve": learning_curve,
}


def draw_charts(results: SavedResults, folder: Path) -> list[Path]:
    """Draw all charts as PNG files."""
    folder.mkdir(parents=True, exist_ok=True)
    # Fonts from the list that are not installed are skipped. That is expected and needs no warning.
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    paths = []
    with mpl.rc_context(_STYLE):
        for name, draw in CHARTS.items():
            figure = draw(results)
            path = folder / f"{name}.png"
            # Fixed metadata keeps the files identical if the results did not change.
            figure.savefig(path, metadata={"Software": None})
            plt.close(figure)
            paths.append(path)
    return paths
