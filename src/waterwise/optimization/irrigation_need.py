"""Estimate how much water a lawn needs from the weather.

Reference evapotranspiration follows the Hargreaves equation (FAO Irrigation and Drainage Paper 56, equation 52)
with extraterrestrial radiation from equation 21. It needs temperatures only. The result is an estimate for
planning. A soil-moisture probe should confirm it before irrigation is cut for long.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Latitude of Doha in degrees north.
LATITUDE = 25.3

#: Assumed crop coefficient of warm-season turf. Brown et al. (2001) report 0.78 to 0.83 for bermudagrass in a
#: desert climate (Arizona, June to September). Their values belong to another reference equation, so using them
#: here is an approximation.
TURF_COEFFICIENT = 0.80

#: Assumed extra water for uneven sprinkler coverage.
UNIFORMITY_ALLOWANCE = 1.20

_SOLAR_CONSTANT = 0.0820  # MJ per m2 and minute
_LATENT_HEAT = 2.45  # MJ per kg


def extraterrestrial_radiation(day_of_year: int, latitude: float = LATITUDE) -> float:
    """Daily radiation at the top of the atmosphere in MJ per m2 (FAO-56, equation 21)."""
    phi = np.radians(latitude)
    angle = 2.0 * np.pi * day_of_year / 365.0
    distance = 1.0 + 0.033 * np.cos(angle)
    declination = 0.409 * np.sin(angle - 1.39)
    sunset = np.arccos(np.clip(-np.tan(phi) * np.tan(declination), -1.0, 1.0))
    return float(
        24.0 * 60.0 / np.pi * _SOLAR_CONSTANT * distance
        * (sunset * np.sin(phi) * np.sin(declination) + np.cos(phi) * np.cos(declination) * np.sin(sunset))
    )  # fmt: skip


def hargreaves_et0(temperature: pd.Series, latitude: float = LATITUDE) -> pd.Series:
    """Reference evapotranspiration in mm per day from hourly temperatures (one value per day)."""
    daily = temperature.groupby(temperature.index.normalize()).agg(["min", "max", "count"])
    daily = daily[daily["count"] >= 20]
    mean = (daily["max"] + daily["min"]) / 2.0
    spread = np.maximum(daily["max"] - daily["min"], 0.0)
    radiation = np.array([extraterrestrial_radiation(int(d), latitude) for d in daily.index.day_of_year])
    return pd.Series(
        np.maximum(0.0023 * (mean + 17.8) * np.sqrt(spread) * radiation / _LATENT_HEAT, 0.0),
        index=daily.index,
    )


def turf_need_mm(temperature: pd.Series, efficiency: float, latitude: float = LATITUDE) -> float:
    """Water to apply per day in mm: turf use, divided by sprinkler efficiency, plus a coverage allowance."""
    et0 = hargreaves_et0(temperature, latitude)
    if et0.empty or efficiency <= 0:
        return float("nan")
    return float(et0.mean() * TURF_COEFFICIENT * UNIFORMITY_ALLOWANCE / efficiency)
