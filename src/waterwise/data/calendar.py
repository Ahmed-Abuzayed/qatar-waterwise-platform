"""Calendar features for the simulated period.

The Friday-Saturday weekend is Qatar's standard weekend. Dates that follow the lunar calendar
(Ramadan and the two Eids) are *approximate* and the school calendar is simulated. They exist to
create realistic changes in behavior, not to serve as an official calendar.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

#: Friday and Saturday, with Monday = 0.
WEEKEND_DAYS: tuple[int, int] = (4, 5)

#: Approximate first and last day of Ramadan in the simulated period.
RAMADAN_PERIODS: tuple[tuple[date, date], ...] = ((date(2026, 2, 18), date(2026, 3, 19)),)


def _span(first: date, last: date) -> list[date]:
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


#: Simulated public-holiday calendar (Eid dates are approximate).
PUBLIC_HOLIDAYS: dict[date, str] = {
    date(2025, 12, 18): "National Day",
    date(2026, 2, 10): "National Sport Day",
    **dict.fromkeys(_span(date(2026, 3, 20), date(2026, 3, 24)), "Eid al-Fitr (approximate)"),
    **dict.fromkeys(_span(date(2026, 5, 26), date(2026, 5, 30)), "Eid al-Adha (approximate)"),
    date(2026, 12, 18): "National Day",
}

#: Simulated school breaks (first day, last day).
SCHOOL_BREAKS: tuple[tuple[date, date], ...] = (
    (date(2025, 12, 21), date(2026, 1, 3)),
    (date(2026, 3, 13), date(2026, 3, 26)),
    (date(2026, 6, 18), date(2026, 8, 29)),
)

DAY_TYPES: tuple[str, ...] = ("workday", "weekend", "ramadan")


def _in_periods(days: np.ndarray, periods: tuple[tuple[date, date], ...]) -> np.ndarray:
    mask = np.zeros(len(days), dtype=bool)
    for first, last in periods:
        mask |= (days >= np.datetime64(first)) & (days <= np.datetime64(last))
    return mask


def calendar_features(timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    """Return calendar columns for each timestamp.

    Columns: ``hour``, ``dow`` (Monday is 0), ``is_weekend``, ``is_holiday``, ``is_ramadan``,
    ``is_school_day`` and ``day_type`` (``workday``, ``weekend`` or ``ramadan``). Dates outside the
    documented holiday calendar simply fall back to the weekly pattern.
    """
    index = pd.DatetimeIndex(timestamps)
    days = index.normalize().to_numpy().astype("datetime64[D]")
    dow = np.asarray(index.day_of_week)
    is_weekend = np.isin(dow, WEEKEND_DAYS)
    holiday_days = np.array(sorted(PUBLIC_HOLIDAYS), dtype="datetime64[D]")
    is_holiday = np.isin(days, holiday_days)
    is_ramadan = _in_periods(days, RAMADAN_PERIODS)
    on_break = _in_periods(days, SCHOOL_BREAKS)
    is_school_day = ~(is_weekend | is_holiday | on_break)
    day_type = np.where(is_ramadan, "ramadan", np.where(is_weekend | is_holiday, "weekend", "workday"))
    return pd.DataFrame(
        {
            "hour": np.asarray(index.hour),
            "dow": dow,
            "is_weekend": is_weekend.astype(np.int8),
            "is_holiday": is_holiday.astype(np.int8),
            "is_ramadan": is_ramadan.astype(np.int8),
            "is_school_day": is_school_day.astype(np.int8),
            "day_type": day_type,
        },
        index=index,
    )
