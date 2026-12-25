"""Page elements that several pages use."""

from __future__ import annotations

from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from waterwise.anomaly_detection import Incident
from waterwise.anomaly_detection.incidents import (
    CAUSE_LABELS,
    CLASS_LABELS,
    CONFIRMED_LEAK,
    EXPLAINABLE,
    OPERATIONAL_FAULT,
    POSSIBLE_LEAK,
    SENSOR_ANOMALY,
)
from waterwise.data.district import ZONE_BY_ID

from .data import INEFFICIENT, NORMAL, RISK, UNUSUAL
from .item_list import Item
from .text import day, liters, moment, number
from .theme import CHART_CONFIG, CRITICAL, GOOD, SERIOUS

#: Darker than the status yellow, because the icon on it is white.
AMBER = "#d99a00"

RISK_COLORS: dict[str, str] = {NORMAL: GOOD, UNUSUAL: AMBER, INEFFICIENT: SERIOUS, RISK: CRITICAL}
RISK_ICONS: dict[str, str] = {NORMAL: "check", UNUSUAL: "info", INEFFICIENT: "wrench", RISK: "drop"}

#: Tone, icon of the list, badge color and badge icon for each kind of finding.
CLASS_STYLE: dict[str, tuple[str, str, str, str]] = {
    CONFIRMED_LEAK: (CRITICAL, "drop", "red", ":material/water_damage:"),
    POSSIBLE_LEAK: (CRITICAL, "drop", "red", ":material/water_drop:"),
    OPERATIONAL_FAULT: (SERIOUS, "wrench", "orange", ":material/build:"),
    SENSOR_ANOMALY: (AMBER, "signal", "yellow", ":material/sensors_off:"),
    EXPLAINABLE: (AMBER, "info", "yellow", ":material/info:"),
}

VIEW_ICONS = {"Chart": ":material/show_chart:", "Table": ":material/table:"}


def page_header(title: str, lead: str) -> DeltaGenerator:
    """Title and one or two sentences about the page. Returns the area on the right for controls."""
    left, right = st.columns([5, 2], vertical_alignment="bottom")
    with left:
        st.title(title, anchor=False)
        st.markdown(lead)
    return right


def section(title: str, text: str = "") -> None:
    """Heading of a part of the page."""
    st.subheader(title, anchor=False)
    if text:
        st.caption(text)


def chart_card(
    title: str,
    figure: go.Figure,
    table: pd.DataFrame,
    *,
    key: str,
    alt: str,
    caption: str | None = None,
    note: str = "",
    info: str | None = None,
    digits: dict[str, int] | int = 1,
) -> DeltaGenerator:
    """A card with a chart that can also be read as a table."""
    card = st.card(title, caption=caption, help=info, key=f"card-{key}")
    with card.header_extras:
        view = st.segmented_control(
            f"Show {title} as",
            list(VIEW_ICONS),
            default="Chart",
            required=True,
            format_func=VIEW_ICONS.__getitem__,
            key=f"view-{key}",
            label_visibility="collapsed",
        )
    with card:
        if view == "Table":
            data_table(table, digits=digits, key=f"table-{key}")
        else:
            st.plotly_chart(figure, theme=None, config=CHART_CONFIG, key=f"chart-{key}", alt=alt)
        if note:
            st.caption(note)
    return card


def data_table(
    table: pd.DataFrame, *, digits: dict[str, int] | int = 1, key: str | None = None, height: int | str = "auto"
) -> None:
    """Table with thousands separators. ``digits`` gives the decimals for all or for single number columns."""
    config, shown = {}, table.copy()
    for name in shown.columns:
        column = shown[name]
        if pd.api.types.is_bool_dtype(column):
            continue
        if pd.api.types.is_numeric_dtype(column) and column.isna().any():
            # Show unknown values as a dash instead of "None".
            places = digits if isinstance(digits, int) else digits.get(name, 1)
            shown[name] = [number(v, places) for v in column]
            config[name] = st.column_config.TextColumn(alignment="right")
            continue
        if pd.api.types.is_numeric_dtype(column):
            places = digits if isinstance(digits, int) else digits.get(name, 1)
            shown[name] = column.astype(float).round(places)
            config[name] = st.column_config.NumberColumn(format=f"%.{places}f" if places else "localized")
        elif pd.api.types.is_datetime64_any_dtype(column):
            config[name] = st.column_config.DatetimeColumn(format="D MMM, HH:mm")
    st.dataframe(shown, hide_index=True, column_config=config, key=key, height=height)


def zone_label(zone_id: str) -> str:
    """Name of a zone. Zones of uploaded files keep their own id."""
    return ZONE_BY_ID[zone_id].name if zone_id in ZONE_BY_ID else zone_id


def class_badge(incident: Incident) -> None:
    """Badge with the kind of finding."""
    _, _, color, icon = CLASS_STYLE[incident.classification]
    st.badge(CLASS_LABELS[incident.classification], icon=icon, color=color)


def alert_item(incident: Incident) -> Item:
    """Row for a list of alerts."""
    tone, icon, _, _ = CLASS_STYLE[incident.classification]
    loss = incident.abnormal_l_per_day
    if incident.status == "active":
        when = f"since {moment(incident.start_time)}"
    else:
        first, last = day(incident.start_time), day(incident.end_time)
        when = f"on {first}" if first == last else f"{first} to {last}"
    return Item(
        item_id=incident.anomaly_id,
        title=CAUSE_LABELS[incident.cause],
        text=f"{zone_label(incident.zone_id)}. {CLASS_LABELS[incident.classification]}, {when}",
        value=liters(loss) if loss else "",
        unit="per day" if loss else "",
        tone=tone,
        icon=icon,
    )


def facts(items: list[tuple[str, str]], *, columns: int = 4, min_width: int = 130) -> None:
    """Small label and value pairs."""
    with st.grid(columns, min_column_width=min_width, gap="small"):
        for label, value in items:
            # Values can come from an uploaded file, for example the name of a meter.
            st.html(f'<div class="fact"><span>{escape(label)}</span><b>{escape(value)}</b></div>')


STYLE = """
<style>
.stMainBlockContainer { max-width: 1400px; padding: 2.4rem 2.6rem 4rem; }
.fact { display: grid; gap: 1px; }
.fact span { font-size: 0.8rem; color: light-dark(#5a6673, #a3adb8); }
.fact b { font-size: 0.98rem; font-weight: 600; font-variant-numeric: tabular-nums; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 0.82rem; color: light-dark(#5a6673, #a3adb8); }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; }
[data-testid="stCardLabel"] [data-testid="stMarkdownContainer"], [data-testid="stCardLabel"] p { line-height: 1.45; }
[data-testid="stMetricLabel"] p { font-size: 0.86rem; }
[data-testid="stTable"] [data-testid="stMarkdownContainer"] { max-width: none; }
/* Long card titles and captions continue on the next line instead of ending in "...". */
[data-testid="stCardLabel"] .stMarkdownEllipsis, [data-testid="stCardLabel"] .stMarkdownEllipsis p { white-space: normal; }
[data-testid="stCardCaption"] { -webkit-line-clamp: none; }
/* In a narrow metric, the note moves below the change. */
[data-testid="stMetric"] div:has(> [data-testid="stMetricDelta"]) { flex-wrap: wrap; }
/* White text on the lighter blue of the dark theme would be hard to read. */
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primary"]:is(:hover, :focus, :active) {
  color: light-dark(#ffffff, #0b1016);
}
/* Cards stack as soon as the content area, not the window, gets too narrow for two of them. */
.stMainBlockContainer { container-type: inline-size; }
@container (max-width: 760px) {
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]) { flex-wrap: wrap; }
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width: 100%; }
}
@container (max-width: 520px) {
  .st-key-chart-policy { overflow-x: auto; }
  .st-key-chart-policy > * { min-width: 560px; }
}
</style>
"""


def legend(items: list[tuple[str, str]]) -> None:
    """Color legend as text with small squares."""
    st.html(
        '<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{t}</span>' for c, t in items) + "</div>"
    )
