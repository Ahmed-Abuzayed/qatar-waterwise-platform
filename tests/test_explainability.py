"""The demand model has to split use into drivers that add up and must recover known effects."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from waterwise.data.district import EndUse
from waterwise.explainability.demand_model import (
    GROUP_LABELS,
    InsufficientDataError,
    decompose,
    explain_change,
    fit_demand_model,
)


def test_model_explains_most_of_the_normal_use(clean_frames: dict[str, pd.DataFrame]) -> None:
    for meter_id, frame in clean_frames.items():
        assert fit_demand_model(frame, meter_id).r_squared > 0.75, meter_id


def test_contributions_are_non_negative_and_add_up(clean_frames: dict[str, pd.DataFrame]) -> None:
    frame = clean_frames["MTR-MAL-RT"]
    model = fit_demand_model(frame, "MTR-MAL-RT")
    parts = model.contributions(frame)
    assert list(parts.columns) == list(GROUP_LABELS)
    assert (parts.to_numpy() >= 0).all()
    np.testing.assert_allclose(parts.sum(axis=1), model.expected(frame))


def test_decomposition_adds_up_to_the_measured_total(frames: dict[str, pd.DataFrame]) -> None:
    for meter_id, frame in frames.items():
        split = decompose(fit_demand_model(frame, meter_id), frame)
        assert split.sum() == pytest.approx(frame["consumption_l"].sum(), rel=1e-6), meter_id
        assert (split >= 0).all()


def test_decomposition_is_close_to_the_simulated_truth(clean_dataset, clean_frames) -> None:
    """The simulator knows the true end uses. The model never sees them."""
    uses = [use.value for use in EndUse]
    truth = clean_dataset.components.groupby("meter_id")[uses].sum()
    for meter_id, frame in clean_frames.items():
        estimate = decompose(fit_demand_model(frame, meter_id), frame)
        error = 100 * (estimate[uses] - truth.loc[meter_id]).abs().max() / truth.loc[meter_id].sum()
        assert error < 5.0, f"{meter_id}: {error:.1f} percentage points"


def test_change_explanation_is_exact(clean_frames: dict[str, pd.DataFrame]) -> None:
    frame = clean_frames["MTR-MAL-CP"]
    model = fit_demand_model(frame, "MTR-MAL-CP")
    spring, summer = frame.loc["2026-04-05":"2026-04-18"], frame.loc["2026-07-05":"2026-07-18"]
    result = explain_change(model, spring, summer)
    assert sum(result.drivers.values()) == pytest.approx(result.change_l_per_day)
    assert result.change_l_per_day > 0
    assert result.main_driver == "cooling", "Cooling towers need more water in summer."


def test_change_from_a_leak_is_not_blamed_on_a_driver(clean_frames: dict[str, pd.DataFrame]) -> None:
    frame = clean_frames["MTR-RSA-AP"].copy()
    model = fit_demand_model(frame, "MTR-RSA-AP")
    before, after = frame.loc["2026-06-07":"2026-06-13"], frame.loc["2026-06-14":"2026-06-20"].copy()
    after["consumption_l"] += 800.0
    result = explain_change(model, before, after)
    assert result.main_driver == "unexplained"
    assert result.drivers["unexplained"] == pytest.approx(24 * 800.0, rel=0.15)


def test_change_needs_two_periods(clean_frames: dict[str, pd.DataFrame]) -> None:
    frame = clean_frames["MTR-RSA-AP"]
    model = fit_demand_model(frame, "MTR-RSA-AP")
    with pytest.raises(ValueError):
        explain_change(model, frame.iloc[:0], frame)


def test_too_little_data_is_refused(clean_frames: dict[str, pd.DataFrame]) -> None:
    with pytest.raises(InsufficientDataError, match="usable hours"):
        fit_demand_model(clean_frames["MTR-RSA-AP"].iloc[:100], "MTR-RSA-AP")


def test_model_works_without_occupancy_and_weather(clean_frames: dict[str, pd.DataFrame]) -> None:
    frame = clean_frames["MTR-RSA-AP"].assign(occupancy=np.nan, temperature_c=np.nan, humidity_pct=np.nan)
    model = fit_demand_model(frame, "MTR-RSA-AP")
    assert not model.spec.has_occupancy
    assert np.isfinite(model.expected(frame)).all()


def test_meter_with_zero_use_gives_zero_expectation(hourly_index: pd.DatetimeIndex) -> None:
    frame = pd.DataFrame(
        {
            "consumption_l": 0.0,
            "occupancy": np.nan,
            "temperature_c": np.nan,
            "humidity_pct": np.nan,
            "irrigation_on": 0,
            "cleaning_on": 0,
            "event_flag": 0,
        },
        index=hourly_index,
    )
    model = fit_demand_model(frame, "EMPTY")
    np.testing.assert_allclose(model.expected(frame), 0.0, atol=1e-6)
    assert decompose(model, frame).sum() == pytest.approx(0.0, abs=1e-6)
