"""Number, time and text formatting."""

from __future__ import annotations

import math

import pandas as pd

#: Keeps a number and its unit on one line.
NBSP = "\u00a0"


def number(value: float, digits: int = 0) -> str:
    """Number with thousands separators. A plain dash stands for an unknown value."""
    if value is None or not math.isfinite(value):
        return "-"
    text = f"{value:,.{digits}f}"
    return text[1:] if text.startswith("-") and not text.strip("-0.,") else text


def signed(value: float, digits: int = 0) -> str:
    """Number with a plus or minus sign."""
    text = number(value, digits)
    return text if text.startswith("-") or not text.strip("0.,") else f"+{text}"


def rounded(value: float) -> float:
    """Round to three significant digits, because estimates are not more precise."""
    if not value or not math.isfinite(value):
        return value
    return round(value, 2 - math.floor(math.log10(abs(value))))


def liters(value: float) -> str:
    """Estimated liters, for example "10,300 L"."""
    return f"{number(rounded(value))}{NBSP}L"


def m3(value_l: float, digits: int = 0) -> str:
    """Liters shown as cubic meters."""
    return f"{number(value_l / 1000.0, digits)}{NBSP}m\u00b3"


def qar(value: float, digits: int = 0) -> str:
    """Amount of money."""
    return f"{number(value, digits)}{NBSP}QAR"


def percent(value: float, digits: int = 0) -> str:
    """Percentage of a value that is already in percent."""
    return f"{number(value, digits)}%"


def moment(value: pd.Timestamp) -> str:
    """Day and time, for example "30 Sep, 05:00"."""
    return f"{value.day}{NBSP}{value:%b},{NBSP}{value:%H:%M}"


def day(value: pd.Timestamp, *, year: bool = False) -> str:
    """Day, for example "30 Sep 2026"."""
    return f"{value.day}{NBSP}{value:%b}{NBSP}{value:%Y}" if year else f"{value.day}{NBSP}{value:%b}"


def duration(hours: float) -> str:
    """Length of time in the most natural unit."""
    if hours < 48:
        count = round(hours)
        return f"{count} hour" if count == 1 else f"{count} hours"
    return f"{round(hours / 24)} days"


def pretty(text: str) -> str:
    """Backend texts write "m3". On screen the unit gets its superscript."""
    return text.replace("m3", "m\u00b3")


def flow(value_lph: float, *, like: float | None = None) -> str:
    """Flow in the unit that fits its size, or the size of ``like`` so that several values share a unit."""
    if (value_lph if like is None else like) >= 9500:
        return f"{number(value_lph / 1000.0, 1)}{NBSP}m\u00b3/h"
    return f"{number(rounded(value_lph))}{NBSP}L/h"


def plural(count: int, one: str, many: str | None = None) -> str:
    """Count with the right form of the noun."""
    return f"{count} {one if count == 1 else many or one + 's'}"


def joined(items: list[str]) -> str:
    """Items as an English enumeration."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
