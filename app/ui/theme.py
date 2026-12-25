"""Colors and chart style for the light and the dark theme."""

from __future__ import annotations

from dataclasses import dataclass

import plotly.graph_objects as go
import streamlit as st


@dataclass(frozen=True)
class Palette:
    """All colors of one theme. The series colors were checked for color-vision deficiencies on both surfaces."""

    surface: str
    ink: str
    secondary: str
    grid: str
    axis: str
    #: Gray for baselines and the current state.
    neutral: str
    blue: str
    orange: str
    aqua: str
    #: Light and dark tints of blue for ordered classes.
    blue_mid: str
    blue_pale: str
    band: str
    alarm_band: str
    ramp: tuple[str, ...]


LIGHT = Palette(
    surface="#ffffff",
    ink="#18212b",
    secondary="#5a6673",
    grid="#e8ebef",
    axis="#c3cad2",
    neutral="#a4aeb9",
    blue="#257de0",
    orange="#f47230",
    aqua="#00b894",
    blue_mid="#8fc0f5",
    blue_pale="#d3e6fb",
    band="rgba(37, 125, 224, 0.16)",
    alarm_band="rgba(220, 60, 61, 0.13)",
    ramp=("#eef5fd", "#cce3fd", "#99c8fb", "#5fa6f3", "#257de0", "#1a5cb0", "#0e3d7e"),
)
DARK = Palette(
    surface="#14181d",
    ink="#e8ecf0",
    secondary="#a3adb8",
    grid="#262d35",
    axis="#46505b",
    neutral="#75818e",
    blue="#338ced",
    orange="#e76624",
    aqua="#00a888",
    blue_mid="#2a65a6",
    blue_pale="#21405f",
    band="rgba(51, 140, 237, 0.24)",
    alarm_band="rgba(240, 90, 90, 0.20)",
    ramp=("#1b232c", "#1c3a5c", "#1f5188", "#2569b4", "#338ced", "#74b3f6", "#b5d7fb"),
)

#: Status colors are the same in both themes and never used for data series.
GOOD, WARNING, SERIOUS, CRITICAL = "#0aac23", "#fbb315", "#ee7f45", "#dc3c3d"

FONT = "Inter, sans-serif"
CHART_CONFIG = {"displayModeBar": False, "scrollZoom": False}


def is_dark() -> bool:
    """True if the viewer uses the dark theme."""
    return st.context.theme.type == "dark"


def palette() -> Palette:
    """Colors of the theme that is shown."""
    return DARK if is_dark() else LIGHT


def style(figure: go.Figure, p: Palette, *, height: int, legend: bool = True, unified: bool = False) -> go.Figure:
    """Apply the common look: thin grid, no frame, legend above the plot, readable hover labels."""
    figure.update_layout(
        template=go.layout.Template(),
        height=height,
        margin={"l": 4, "r": 8, "t": 34 if legend else 8, "b": 4},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT, "size": 12.5, "color": p.secondary},
        showlegend=legend,
        legend={
            "orientation": "h", "x": 0, "xanchor": "left", "y": 1.0, "yanchor": "bottom",
            "font": {"color": p.ink, "size": 12.5}, "itemwidth": 30, "bgcolor": "rgba(0,0,0,0)", "traceorder": "normal",
        },
        hovermode="x unified" if unified else "closest",
        hoverlabel={
            "bgcolor": p.surface, "bordercolor": p.axis, "font": {"family": FONT, "size": 12.5, "color": p.ink},
            "align": "left",
        },
        barcornerradius=4,
        dragmode=False,
    )  # fmt: skip
    figure.update_xaxes(
        showgrid=False, zeroline=False, linecolor=p.axis, ticks="", tickfont={"color": p.secondary},
        automargin=True, fixedrange=True, tickangle=0,
    )  # fmt: skip
    if not any(axis.tickformat for axis in figure.select_yaxes()):
        figure.update_yaxes(separatethousands=True)
    figure.update_yaxes(
        gridcolor=p.grid, gridwidth=1, zeroline=False, showline=False, ticks="", tickfont={"color": p.secondary}, automargin=True,
        fixedrange=True,
    )  # fmt: skip
    return figure
