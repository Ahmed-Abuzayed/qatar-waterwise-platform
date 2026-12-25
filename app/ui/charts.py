"""All charts of the dashboard. Every function returns a finished Plotly figure."""

from __future__ import annotations

import textwrap
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from waterwise.data.district import END_USE_LABELS
from waterwise.game_theory.regimes import CENTRALIZED, COOPERATIVE, CURRENT, INCENTIVE, INDEPENDENT

from .data import ASSUMED, DRIVER_LABELS, ESTIMATED, EVIDENCE_LABELS, MEASURED, Change
from .text import number, signed
from .theme import Palette, style

DASH = "6px,5px"
DAY_FORMAT = "%a %-d %b"
HOUR_LABELS = [f"{h:02d}:00" for h in range(24)]


def flow_unit(highest_lph: float) -> tuple[float, str]:
    """Divisor and unit that fit the size of a flow."""
    return (1000.0, "m\u00b3/h") if highest_lph >= 9500 else (1.0, "L/h")


def _line(
    figure: go.Figure,
    x: Sequence,
    y: Sequence,
    name: str,
    color: str,
    *,
    unit: str,
    width: float = 2.0,
    dash: str | None = None,
    digits: int = 1,
    row: int | None = None,
    show_legend: bool = True,
    step: bool = False,
    rank: int = 1000,
) -> None:
    figure.add_trace(
        go.Scatter(
            x=x, y=y, name=name, mode="lines", showlegend=show_legend, connectgaps=False,
            line={"color": color, "width": width, "dash": dash, "shape": "hv" if step else "linear"},
            hovertemplate=f"%{{y:,.{digits}f}} {unit}", legendrank=rank,
        ),
        row=row, col=1 if row else None,
    )  # fmt: skip


def _band(
    figure: go.Figure,
    x: Sequence,
    low: Sequence,
    high: Sequence,
    name: str,
    color: str,
    unit: str,
    row: int | None = None,
) -> None:
    where = {"row": row, "col": 1 if row else None}
    invisible = {"width": 0}
    figure.add_trace(go.Scatter(x=x, y=low, mode="lines", line=invisible, showlegend=False, hoverinfo="skip"), **where)
    figure.add_trace(
        go.Scatter(
            x=x, y=high, mode="lines", line=invisible, fill="tonexty", fillcolor=color, name=name,
            customdata=np.column_stack([low, high]),
            hovertemplate=f"%{{customdata[0]:,.1f}} to %{{customdata[1]:,.1f}} {unit}",
        ),
        **where,
    )  # fmt: skip


def _reference(
    figure: go.Figure, value: float, text: str, p: Palette, row: int | None = None, *, below: bool = False
) -> None:
    """Dashed line with its name above it, or below it if a curve needs the space above."""
    figure.add_hline(
        y=value, line={"color": p.secondary, "width": 1.5, "dash": DASH}, row=row, col=1 if row else None,
        annotation={
            "text": text, "font": {"size": 12, "color": p.secondary}, "xanchor": "right", "yanchor": "top" if below else "bottom",
            "x": 1, "yshift": -3 if below else 0, "bgcolor": p.surface, "opacity": 0.9, "borderpad": 1,
        },
    )  # fmt: skip


def _limit(figure: go.Figure, x: Sequence, limit: float, p: Palette) -> None:
    """Shared limit as a dashed line that is named in the legend."""
    figure.add_trace(
        go.Scatter(
            x=[x[0], x[-1]], y=[limit, limit], mode="lines", name=f"Shared limit ({number(limit, 0 if float(limit).is_integer() else 1)})",
            line={"color": p.secondary, "width": 1.5, "dash": DASH}, hoverinfo="skip", legendrank=2000,
        )
    )  # fmt: skip


def _time_axis(figure: go.Figure, days: float) -> None:
    if days <= 3:
        figure.update_xaxes(tickformat="%H:%M<br>%a %-d %b", dtick=6 * 3_600_000)
    elif days <= 12:
        figure.update_xaxes(tickformat=DAY_FORMAT, dtick=86_400_000)
    else:
        figure.update_xaxes(tickformat="%-d %b", nticks=9)
    figure.update_xaxes(hoverformat="%a %-d %b, %H:%M")


def use_and_forecast(
    p: Palette,
    actual: pd.Series,
    expected: pd.Series,
    forecast: pd.DataFrame,
    *,
    limit_lph: float | None = None,
    height: int = 330,
) -> go.Figure:
    """Measured use, the use the demand model expects, and the forecast with its interval."""
    highest = max(float(np.nanmax(actual)), float(forecast["upper_l"].max()))
    scale, unit = flow_unit(highest)
    digits = 1 if scale > 1 else 0
    figure = go.Figure()
    if len(expected):
        _line(figure, expected.index, expected / scale, "Expected", p.neutral, unit=unit, digits=digits, rank=20)
    _line(figure, actual.index, actual / scale, "Measured", p.ink, unit=unit, digits=digits, rank=10)
    times = forecast["target_time"]
    _band(figure, times, forecast["lower_l"] / scale, forecast["upper_l"] / scale, "Forecast interval", p.band, unit)
    _line(figure, times, forecast["predicted_l"] / scale, "Forecast", p.blue, unit=unit, digits=digits, rank=30)
    figure.add_vline(x=times.iloc[0], line={"color": p.axis, "width": 1})
    if limit_lph is not None:
        _limit(figure, [actual.index[0], times.iloc[-1]], limit_lph / scale, p)
    figure.update_yaxes(rangemode="tozero", title={"text": unit, "font": {"size": 12}})
    first = actual.index[0] if len(actual) else times.iloc[0]
    _time_axis(figure, (times.iloc[-1] - first) / pd.Timedelta(days=1))
    return style(figure, p, height=height, unified=True)


def forecast_with_drivers(
    p: Palette,
    actual: pd.Series,
    past_forecast: pd.Series,
    forecast: pd.DataFrame,
    drivers: pd.DataFrame,
    *,
    level: int,
) -> go.Figure:
    """Use and forecast with the drivers in separate panels below, on one time axis.

    ``drivers`` has the columns ``temperature``, ``occupancy`` and ``irrigation`` (zones that run) for all hours, and
    ``known`` marks the past.
    """
    highest = max(float(np.nanmax(actual)), float(forecast["upper_l"].max()))
    scale, unit = flow_unit(highest)
    digits = 1 if scale > 1 else 0
    panels = [name for name in ("temperature", "occupancy", "irrigation") if name in drivers]
    titles = {
        "temperature": "Temperature (\u00b0C)",
        "occupancy": "People in the buildings",
        "irrigation": "Irrigation zones running",
    }
    figure = make_subplots(
        rows=1 + len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.075,
        row_heights=[0.52, *[0.48 / max(len(panels), 1)] * len(panels)],
        subplot_titles=["", *[titles[name] for name in panels]],
    )  # fmt: skip
    if len(past_forecast):
        _line(
            figure,
            past_forecast.index,
            past_forecast / scale,
            "Earlier forecast",
            p.blue_mid,
            unit=unit,
            digits=digits,
            row=1,
            rank=20,
        )
    _line(figure, actual.index, actual / scale, "Measured", p.ink, unit=unit, digits=digits, row=1, rank=10)
    times = forecast["target_time"]
    _band(
        figure,
        times,
        forecast["lower_l"] / scale,
        forecast["upper_l"] / scale,
        f"{level}% interval",
        p.band,
        unit,
        row=1,
    )
    many = len(times) > 1
    _line(figure, times, forecast["predicted_l"] / scale, "Forecast", p.blue, unit=unit, digits=digits, row=1, rank=30)
    if not many:
        point = forecast.iloc[0]
        figure.data[-1].update(
            mode="markers", marker={"size": 10, "color": p.blue, "line": {"color": p.surface, "width": 2}}
        )
        figure.data[-1].error_y = {
            "type": "data", "symmetric": False, "thickness": 2, "width": 4, "color": p.blue,
            "array": [(point["upper_l"] - point["predicted_l"]) / scale],
            "arrayminus": [(point["predicted_l"] - point["lower_l"]) / scale],
        }  # fmt: skip
    for k, name in enumerate(panels, start=2):
        past, later = drivers[drivers["known"]], drivers[~drivers["known"]]
        joined = pd.concat([past.tail(1), later])
        digits = 1 if name == "temperature" else 0
        words = {"temperature": "\u00b0C", "occupancy": "people", "irrigation": "zones"}[name]
        step = name == "irrigation"
        _line(
            figure,
            past.index,
            past[name],
            "Measured",
            p.secondary,
            unit=words,
            digits=digits,
            row=k,
            show_legend=False,
            step=step,
        )
        _line(
            figure,
            joined.index,
            joined[name],
            "Assumed",
            p.blue,
            unit=words,
            digits=digits,
            row=k,
            show_legend=False,
            step=step,
        )
        if step:
            figure.update_yaxes(range=[0, max(3.2, float(drivers[name].max()) + 0.2)], dtick=1, row=k, col=1)
        elif name == "occupancy":
            figure.update_yaxes(rangemode="tozero", nticks=4, tickformat=",", row=k, col=1)
        else:
            figure.update_yaxes(nticks=4, row=k, col=1)
    figure.add_vline(x=times.iloc[0], line={"color": p.axis, "width": 1})
    figure.update_yaxes(rangemode="tozero", title={"text": unit, "font": {"size": 12}}, row=1, col=1)
    first = actual.index[0] if len(actual) else times.iloc[0]
    _time_axis(figure, (times.iloc[-1] - first) / pd.Timedelta(days=1))
    style(figure, p, height=300 + 95 * len(panels), unified=True)
    figure.update_layout(hoversubplots="axis")
    figure.update_annotations(font={"size": 12.5, "color": p.ink}, x=0, xanchor="left")
    return figure


def alert_period(
    p: Palette, actual: pd.Series, expected: pd.Series, start: pd.Timestamp, end: pd.Timestamp, detected: pd.Timestamp
) -> go.Figure:
    """Measured and expected use around an alert. The abnormal period has a red background."""
    scale, unit = flow_unit(float(np.nanmax([actual.max(), expected.max()])))
    digits = 1 if scale > 1 else 0
    figure = go.Figure()
    figure.add_vrect(x0=start, x1=end, fillcolor=p.alarm_band, line_width=0, layer="below")
    _line(figure, expected.index, expected / scale, "Expected", p.neutral, unit=unit, digits=digits, rank=20)
    _line(figure, actual.index, actual / scale, "Measured", p.ink, unit=unit, digits=digits, rank=10)
    figure.add_vline(
        x=detected, line={"color": p.secondary, "width": 1.5, "dash": DASH},
        annotation={
            "text": "Alert", "font": {"size": 12, "color": p.secondary}, "xanchor": "left", "yanchor": "top", "y": 1.0,
            "bgcolor": p.surface, "opacity": 0.9, "borderpad": 1, "xshift": 3,
        },
    )  # fmt: skip
    figure.update_yaxes(rangemode="tozero", title={"text": unit, "font": {"size": 12}})
    _time_axis(figure, (actual.index[-1] - actual.index[0]) / pd.Timedelta(days=1))
    return style(figure, p, height=320, unified=True)


def night_flow(p: Palette, nights: pd.DataFrame, start: pd.Timestamp) -> go.Figure:
    """Average flow between 01:00 and 05:00 for each night, measured and expected."""
    scale, unit = flow_unit(float(np.nanmax(nights[["measured", "expected"]].to_numpy())))
    digits = 1 if scale > 1 else 0
    figure = go.Figure()
    figure.add_vrect(x0=start.normalize(), x1=nights.index[-1], fillcolor=p.alarm_band, line_width=0, layer="below")
    _line(figure, nights.index, nights["expected"] / scale, "Expected", p.neutral, unit=unit, digits=digits, rank=20)
    _line(figure, nights.index, nights["measured"] / scale, "Measured", p.ink, unit=unit, digits=digits, rank=10)
    figure.update_yaxes(rangemode="tozero", title={"text": unit, "font": {"size": 12}})
    _time_axis(figure, (nights.index[-1] - nights.index[0]) / pd.Timedelta(days=1))
    figure.update_xaxes(hoverformat=DAY_FORMAT)
    return style(figure, p, height=260, unified=True)


def small_history(p: Palette, actual: pd.Series, expected: pd.Series) -> go.Figure:
    """Compact history of one zone."""
    scale, unit = flow_unit(float(np.nanmax([actual.max(), expected.max()])))
    digits = 1 if scale > 1 else 0
    figure = go.Figure()
    _line(figure, expected.index, expected / scale, "Expected", p.neutral, unit=unit, digits=digits, rank=20)
    _line(figure, actual.index, actual / scale, "Measured", p.ink, unit=unit, digits=digits, rank=10)
    figure.update_yaxes(rangemode="tozero", nticks=5, title={"text": unit, "font": {"size": 12}})
    figure.update_xaxes(tickformat="%-d %b", nticks=5, hoverformat="%a %-d %b, %H:%M")
    return style(figure, p, height=230, unified=True)


def _end_labels(values: Sequence[float], texts: Sequence[str], p: Palette) -> dict:
    return {
        "text": [f" {t} " for t in texts], "textposition": "outside", "cliponaxis": False,
        "textfont": {"color": p.ink, "size": 12.5},
    }  # fmt: skip


def _bar_width(height: float, count: int) -> float:
    """Relative bar width that keeps bars at most 22 pixels thick."""
    return min(0.62, 22.0 / (height / max(count, 1)))


def drivers(p: Palette, change: Change, labels: Mapping[str, str] = DRIVER_LABELS, *, height: int = 300) -> go.Figure:
    """What added to and what lowered the daily use, in m3 per day."""
    names = [name for name in labels if abs(change.drivers[name]) >= 50.0]
    names.sort(key=lambda name: change.drivers[name])
    values = [change.drivers[name] / 1000.0 for name in names]
    figure = go.Figure(
        go.Bar(
            x=values, y=[labels[n] for n in names], orientation="h", width=_bar_width(height, len(names)),
            marker={"color": [p.orange if v > 0 else p.blue for v in values]},
            hovertemplate="%{y}: %{x:+,.1f} m\u00b3 per day<extra></extra>",
            **_end_labels(values, [signed(v, 1) for v in values], p),
        )
    )  # fmt: skip
    span = max(max(map(abs, values), default=1.0), 0.1)
    low, high = min(min(values, default=0.0), 0.0), max(max(values, default=0.0), 0.0)
    figure.update_xaxes(range=[low - 0.24 * span * (low < 0), high + 0.24 * span], showticklabels=False, showline=False)
    figure.update_yaxes(showgrid=False, tickfont={"color": p.ink, "size": 12.5}, ticksuffix="  ")
    figure.add_vline(x=0, line={"color": p.axis, "width": 1})
    return style(figure, p, height=height, legend=False)


def end_uses(p: Palette, table: pd.DataFrame, *, height: int = 330) -> go.Figure:
    """Daily use by purpose. The shade of blue shows how reliable the value is."""
    order = table.groupby("use")["l_per_day"].sum().sort_values().index.tolist()
    if "unknown" in order:
        order.insert(0, order.pop(order.index("unknown")))
    total = table["l_per_day"].sum()
    colors = {MEASURED: p.blue, ESTIMATED: p.blue_mid, ASSUMED: p.blue_pale}
    figure = go.Figure()
    for evidence in (MEASURED, ESTIMATED, ASSUMED):
        part = table[table["evidence"] == evidence].set_index("use")["l_per_day"].reindex(order)
        if part.isna().all():
            continue
        figure.add_trace(
            go.Bar(
                x=part / 1000.0, y=[END_USE_LABELS[u] for u in order], orientation="h", name=EVIDENCE_LABELS[evidence],
                width=_bar_width(height - 34, len(order)),
                marker={"color": colors[evidence], "line": {"color": p.surface, "width": 1}},
                hovertemplate="%{y}: %{x:,.1f} m\u00b3 per day<extra>" + EVIDENCE_LABELS[evidence] + "</extra>",
            )
        )  # fmt: skip
    sums = table.groupby("use")["l_per_day"].sum()
    for use in order:
        figure.add_annotation(
            x=sums[use] / 1000.0, y=END_USE_LABELS[use], text=f" {number(sums[use] / 1000)} ({number(100 * sums[use] / total)}%)",
            showarrow=False, xanchor="left", font={"color": p.ink, "size": 12.5},
        )  # fmt: skip
    figure.update_layout(barmode="stack")
    figure.update_xaxes(range=[0, sums.max() / 1000.0 * 1.24], showticklabels=False, showline=False)
    figure.update_yaxes(showgrid=False, tickfont={"color": p.ink, "size": 12.5}, ticksuffix="  ")
    style(figure, p, height=height)
    # Start the legend below the card title and not at the axis.
    figure.update_layout(legend={"x": -0.42})
    return figure


# --------------------------------------------------------------------------------------------------
# Coordination
# --------------------------------------------------------------------------------------------------

KIND_LABELS = {"irrigation": "Irrigation", "cleaning": "Cleaning", "tank": "Tank refill"}


def regime_colors(p: Palette) -> dict[str, str]:
    """Color of each way to coordinate, the same on every page."""
    return {CURRENT: p.ink, INDEPENDENT: p.orange, CENTRALIZED: p.blue, COOPERATIVE: p.blue, INCENTIVE: p.aqua}


def day_load(
    p: Palette, loads: Mapping[str, tuple[Sequence[float], str]], limit: float, *, height: int = 330
) -> go.Figure:
    """District load by hour for several plans. ``loads`` maps the name to values in m3/h and a color."""
    figure = go.Figure()
    for name, (values, color) in loads.items():
        _line(figure, HOUR_LABELS, values, name, color, unit="m\u00b3/h")
    _limit(figure, HOUR_LABELS, limit, p)
    top = max([limit, *[float(np.max(v)) for v, _ in loads.values()]])
    figure.update_yaxes(range=[0, top * 1.12], title={"text": "m\u00b3/h", "font": {"size": 12}})
    figure.update_xaxes(dtick=3, tick0=0)
    return style(figure, p, height=height, unified=True)


def schedule_stack(p: Palette, schedule: pd.DataFrame, fixed: Sequence[float], limit: float) -> go.Figure:
    """Fixed and flexible use by hour, today and as proposed, in two panels with the same axis."""
    colors = {"irrigation": p.aqua, "cleaning": p.orange, "tank": p.blue}
    figure = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.03,
        subplot_titles=["Current schedule", "Proposed schedule"],
    )
    top = limit
    for col, column in enumerate(("current_m3h", "proposed_m3h"), start=1):
        total = np.asarray(fixed, dtype=float).copy()
        figure.add_trace(
            go.Bar(
                x=HOUR_LABELS, y=fixed, name="Fixed use", marker={"color": p.neutral}, showlegend=col == 1,
                hovertemplate="%{y:,.1f} m\u00b3/h",
            ),
            row=1, col=col,
        )  # fmt: skip
        for kind, label in KIND_LABELS.items():
            part = schedule[schedule["kind"] == kind].groupby("hour")[column].sum().reindex(range(24), fill_value=0.0)
            total += part.to_numpy()
            figure.add_trace(
                go.Bar(
                    x=HOUR_LABELS, y=part, name=label, marker={"color": colors[kind]}, showlegend=col == 1,
                    hovertemplate="%{y:,.1f} m\u00b3/h",
                ),
                row=1, col=col,
            )  # fmt: skip
        top = max(top, float(total.max()))
        figure.add_hline(y=limit, line={"color": p.secondary, "width": 1.5, "dash": DASH}, row=1, col=col)
    figure.add_annotation(
        x=1, xref="x2 domain", y=limit, yref="y2", text=f"Shared limit {number(limit)}", showarrow=False, xanchor="right",
        yanchor="bottom", font={"size": 12, "color": p.secondary},
    )  # fmt: skip
    figure.update_layout(barmode="stack", bargap=0.18)
    figure.update_xaxes(dtick=6, tick0=0)
    figure.update_yaxes(range=[0, top * 1.1])
    figure.update_yaxes(title={"text": "m\u00b3/h", "font": {"size": 12}}, row=1, col=1)
    style(figure, p, height=340, unified=True)
    figure.update_layout(barcornerradius=0, margin={"t": 58}, legend={"y": 1.09})
    for note in figure.layout.annotations[:2]:
        note.update(
            font={"size": 13, "color": p.ink}, x=0.0 if note.text.startswith("Current") else 0.515, xanchor="left"
        )
    return figure


def small_bars(
    p: Palette, names: Sequence[str], values: Sequence[float], colors: Sequence[str], *, digits: int, unit: str
) -> go.Figure:
    """One small bar chart for a single measure."""
    figure = go.Figure(
        go.Bar(
            x=values, y=list(names), orientation="h", width=0.6, marker={"color": list(colors)},
            hovertemplate=f"%{{y}}: %{{x:,.{digits}f}} {unit}<extra></extra>",
            **_end_labels(values, [number(v, digits) for v in values], p),
        )
    )  # fmt: skip
    top = max(max(values), 1e-9)
    figure.update_xaxes(range=[0, top * 1.28], showticklabels=False, showline=False)
    figure.update_yaxes(autorange="reversed", showgrid=False, tickfont={"color": p.ink, "size": 12.5}, ticksuffix="  ")
    figure.add_vline(x=0, line={"color": p.axis, "width": 1})
    return style(figure, p, height=20 + 32 * len(names), legend=False).update_layout(margin_r=22)


def player_gains(p: Palette, table: pd.DataFrame, series: Mapping[str, tuple[str, str]], *, column: str) -> go.Figure:
    """Dots per player: ``table`` has the columns ``player``, ``series`` and a value in QAR per day."""
    players = list(dict.fromkeys(table["player"]))
    figure = go.Figure()
    values = table[table["series"].isin(series)].groupby("player")[column]
    spread = pd.DataFrame({"min": values.min().clip(upper=0.0), "max": values.max().clip(lower=0.0)})
    for player in players:
        figure.add_trace(
            go.Scatter(
                x=[spread.loc[player, "min"], spread.loc[player, "max"]], y=[player, player], mode="lines",
                line={"color": p.grid, "width": 5}, showlegend=False, hoverinfo="skip",
            )
        )  # fmt: skip
    for key, (label, color) in series.items():
        part = table[table["series"] == key]
        figure.add_trace(
            go.Scatter(
                x=part[column], y=part["player"], mode="markers", name=label,
                marker={"size": 12, "color": color, "line": {"color": p.surface, "width": 2}},
                hovertemplate="%{y}: %{x:+,.1f} QAR per day<extra>" + label + "</extra>",
            )
        )  # fmt: skip
    figure.add_vline(x=0, line={"color": p.axis, "width": 1})
    figure.update_xaxes(
        showgrid=True,
        gridcolor=p.grid,
        showline=False,
        ticksuffix="",
        title={"text": "QAR per day", "font": {"size": 12}},
    )
    figure.update_yaxes(autorange="reversed", showgrid=False, tickfont={"color": p.ink, "size": 12.5}, ticksuffix="  ")
    return style(figure, p, height=90 + 38 * len(players))


def hourly_charge(p: Palette, charge: Sequence[float]) -> go.Figure:
    """Charge for each hour of the day in QAR per m3."""
    figure = go.Figure(
        go.Bar(
            x=HOUR_LABELS,
            y=charge,
            marker={"color": p.aqua},
            hovertemplate="%{x}: %{y:.2f} QAR per m\u00b3<extra></extra>",
        )
    )
    figure.update_layout(bargap=0.18)
    figure.update_yaxes(rangemode="tozero", nticks=5, tickformat=".1f")
    figure.update_xaxes(dtick=6, tick0=0)
    style(figure, p, height=230, legend=False)
    return figure.update_layout(barcornerradius=2)


def leak_nights(p: Palette, probability: np.ndarray) -> go.Figure:
    """Average leak probability after 1, 2, ... nights."""
    nights = np.arange(1, len(probability) + 1)
    figure = go.Figure()
    _line(figure, nights, 100 * probability, "Leak probability", p.blue, unit="%", digits=0)
    figure.data[-1].update(hovertemplate="After night %{x}: %{y:.0f}%<extra></extra>")
    _reference(figure, 80, "Likely leak (80%)", p)
    figure.update_yaxes(range=[0, 104], ticksuffix="%", dtick=25)
    figure.update_xaxes(dtick=1, title={"text": "Nights since the leak started", "font": {"size": 12}})
    return style(figure, p, height=250, legend=False)


def action_savings(p: Palette, names: Sequence[str], values: Sequence[float], colors: Sequence[str]) -> go.Figure:
    """Water saving of each recommended action."""
    figure = small_bars(p, names, values, colors, digits=1, unit="m\u00b3 per day")
    figure.update_layout(height=24 + 30 * len(names))
    return figure


def error_bars(p: Palette, names: Sequence[str], values: Sequence[float], highlight: int | None) -> go.Figure:
    """Forecast error per model or building in percent."""
    colors = [p.blue if highlight is None or i == highlight else p.neutral for i in range(len(names))]
    figure = small_bars(p, names, values, colors, digits=1, unit="%")
    figure.data[0].update(text=[f" {number(v, 1)}% " for v in values])
    return figure


def grouped_bars(
    p: Palette, groups: Sequence[str], series: Mapping[str, tuple[Sequence[float], str]], *, unit: str, digits: int = 1
) -> go.Figure:
    """Bars side by side: ``series`` gives a value for every group and a color."""
    figure = go.Figure()
    for name, (values, color) in series.items():
        figure.add_trace(
            go.Bar(
                x=list(groups), y=list(values), name=name, marker={"color": color}, width=0.22,
                text=[f"{number(v, digits)}{unit}" for v in values], textposition="outside", cliponaxis=False,
                textfont={"size": 12, "color": p.ink}, hovertemplate=f"%{{x}}: %{{y:,.{digits}f}}{unit}<extra>{name}</extra>",
            )
        )  # fmt: skip
    top = max(max(values) for values, _ in series.values())
    figure.update_layout(barmode="group", bargap=0.35, bargroupgap=0.06)
    figure.update_yaxes(range=[0, 1.12 * top], ticksuffix=unit, nticks=5)
    figure.update_xaxes(tickfont={"color": p.ink, "size": 12.5})
    style(figure, p, height=300)
    return figure.update_xaxes(tickfont={"color": p.ink, "size": 12.5})


def share_dots(p: Palette, names: Sequence[str], series: Mapping[str, tuple[Sequence[float], str]]) -> go.Figure:
    """Shares in percent as dots on a common scale, one row per name. Long names use two lines, for small screens."""
    figure = go.Figure()
    rows = ["  <br>".join(textwrap.wrap(name, 18)) for name in names]
    columns = np.array([values for values, _ in series.values()], dtype=float)
    for row, low, high in zip(rows, columns.min(axis=0), columns.max(axis=0), strict=True):
        figure.add_trace(
            go.Scatter(
                x=[low, high], y=[row, row], mode="lines", line={"color": p.grid, "width": 5}, showlegend=False,
                hoverinfo="skip",
            )
        )  # fmt: skip
    for label, (values, color) in series.items():
        figure.add_trace(
            go.Scatter(
                x=list(values), y=rows, text=list(names), mode="markers", name=label,
                marker={"size": 12, "color": color, "line": {"color": p.surface, "width": 2}},
                hovertemplate="%{text}: %{x:.0f}%<extra>" + label + "</extra>",
            )
        )  # fmt: skip
    figure.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ")
    style(figure, p, height=80 + 40 * len(names)).update_layout(margin_r=20)
    figure.update_xaxes(range=[0, 103], ticksuffix="%", dtick=25, showgrid=True, gridcolor=p.grid, showline=False)
    return figure.update_yaxes(tickfont={"color": p.ink, "size": 12.5})


def strategy_rewards(
    p: Palette, names: Sequence[str], values: Sequence[float], intervals: Sequence[tuple[float, float]], highlight: int
) -> go.Figure:
    """Average reward of every strategy with its 95% interval."""
    low, high = np.array(intervals, dtype=float).T
    means = np.array(values, dtype=float)
    figure = go.Figure(
        go.Bar(
            x=means, y=list(names), orientation="h", width=0.6, showlegend=False,
            marker={"color": [p.blue if i == highlight else p.neutral for i in range(len(names))]},
            error_x={"array": high - means, "arrayminus": means - low, "color": p.ink, "thickness": 1.5, "width": 4},
            customdata=np.column_stack([low, high]),
            hovertemplate="%{y}: %{x:,.0f} QAR per day<br>95% interval: %{customdata[0]:,.0f} to %{customdata[1]:,.0f}<extra></extra>",
        )
    )  # fmt: skip
    span = max(high.max(), 0.0) - min(low.min(), 0.0)
    for name, mean, upper in zip(names, means, high, strict=True):
        # The value of a loss stands on the free side of the zero line, where it cannot cover the name.
        figure.add_annotation(
            x=max(upper, 0.0), y=name, text=f"  {number(mean)}  ", showarrow=False, xanchor="left",
            font={"size": 12.5, "color": p.ink},
        )  # fmt: skip
    figure.update_xaxes(
        range=[min(low.min(), 0.0) - 0.04 * span, max(high.max(), 0.0) + 0.16 * span],
        showticklabels=False,
        showline=False,
    )
    figure.update_yaxes(autorange="reversed", showgrid=False, tickfont={"color": p.ink, "size": 12.5}, ticksuffix="  ")
    figure.add_vline(x=0, line={"color": p.axis, "width": 1})
    return style(figure, p, height=60 + 50 * len(names), legend=False).update_layout(margin_r=22)


def policy_map(p: Palette, amounts: pd.DataFrame, limits: Sequence[float], chosen: tuple[int, int]) -> go.Figure:
    """Irrigation amount in percent by soil moisture (columns) and weather (rows).

    ``limits`` are the borders between the columns in percent. ``chosen`` is the row and column of the marked cell.
    """
    values = amounts.to_numpy(dtype=float)
    dark_surface = p.surface != "#ffffff"
    colors = {0.0: p.ramp[0], 60.0: p.ramp[2], 80.0: p.ramp[3], 100.0: p.ramp[4 if dark_surface else 5]}
    steps = sorted(colors)
    scale = [[i / (len(steps) - 1), colors[step]] for i, step in enumerate(steps)]
    level = np.searchsorted(steps, values).astype(float)
    figure = go.Figure(
        go.Heatmap(
            z=level, x=np.arange(values.shape[1]), y=list(amounts.index), zmin=0, zmax=len(steps) - 1, colorscale=scale,
            showscale=False, xgap=2, ygap=2, customdata=values,
            text=np.tile(np.array(amounts.columns), (values.shape[0], 1)),
            hovertemplate="Soil water %{text}, %{y} weather:<br>%{customdata:.0f}% of the usual irrigation<extra></extra>",
        )
    )  # fmt: skip
    for row, weather in enumerate(amounts.index):
        for column in range(values.shape[1]):
            strong = values[row, column] >= 100
            figure.add_annotation(
                x=column, y=weather, text=f"{values[row, column]:.0f}", showarrow=False,
                font={"size": 12, "color": "#ffffff" if strong or dark_surface else p.ink},
            )  # fmt: skip
    row, column = chosen
    figure.add_shape(
        type="rect", x0=column - 0.5, x1=column + 0.5, y0=row - 0.5, y1=row + 0.5, line={"color": p.orange, "width": 2.5}
    )  # fmt: skip
    figure.update_xaxes(
        tickvals=np.arange(len(limits)) + 0.5, ticktext=[f"{x:g}" for x in limits], showline=False,
        title={"text": "Water in the soil, % of its capacity", "font": {"size": 12}},
    )  # fmt: skip
    figure.update_yaxes(autorange="reversed", showgrid=False, tickfont={"color": p.ink, "size": 12.5}, ticksuffix="  ")
    return style(figure, p, height=230, legend=False)


def learning_curve(
    p: Palette, days: Sequence[float], reward: Sequence[float], references: Mapping[str, float]
) -> go.Figure:
    """Reward of the learning agent over simulated training days."""
    figure = go.Figure()
    _line(figure, days, reward, "Learning agent", p.blue, unit="QAR per day", digits=0)
    figure.data[-1].update(hovertemplate="%{y:,.0f} QAR per day after %{x:,.0f} days<extra></extra>")
    for name, value in references.items():
        _reference(figure, value, f"{name} {number(value)}", p, below=reward[-1] >= value)
    low = min(min(reward[len(reward) // 10 :]), *references.values())
    top = max(max(reward), *references.values())
    figure.update_yaxes(
        range=[low - 0.15 * (top - low), top + 0.12 * (top - low)], title={"text": "QAR per day", "font": {"size": 12}}
    )
    figure.update_xaxes(title={"text": "Simulated training days", "font": {"size": 12}}, tickformat="~s")
    return style(figure, p, height=310, legend=False)
