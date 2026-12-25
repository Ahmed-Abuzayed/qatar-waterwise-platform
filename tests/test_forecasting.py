"""Forecasts must not look into the future, must beat simple baselines and must state honest intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from waterwise.evaluation.forecast_study import replay_app
from waterwise.forecasting.backtest import (
    aggregate,
    fold_starts,
    improvement,
    run_backtest,
    score,
    select_champions,
)
from waterwise.forecasting.features import HORIZONS, build_feature_table, feature_names, meter_features
from waterwise.forecasting.intervals import calibrate
from waterwise.forecasting.metrics import bias, mae, mape, peak_errors, rmse, wape
from waterwise.forecasting.models import (
    BLEND,
    LINEAR,
    MODEL_LABELS,
    MOVING_AVERAGE,
    SEASONAL_NAIVE,
    make_model,
)
from waterwise.forecasting.service import ForecastError, ForecastService

# ----- metrics -----------------------------------------------------------------------------------------------


def test_metrics_match_hand_calculation() -> None:
    actual, predicted = np.array([100.0, 200.0, 300.0]), np.array([110.0, 180.0, 330.0])
    assert mae(actual, predicted) == pytest.approx(20.0)
    assert rmse(actual, predicted) == pytest.approx(np.sqrt((100 + 400 + 900) / 3))
    assert mape(actual, predicted) == pytest.approx(100 * (0.1 + 0.1 + 0.1) / 3)
    assert wape(actual, predicted) == pytest.approx(10.0)
    assert bias(actual, predicted) == pytest.approx(100 * 20 / 600)


def test_metrics_skip_missing_values() -> None:
    assert mae(np.array([1.0, np.nan, 3.0]), np.array([2.0, 5.0, np.nan])) == pytest.approx(1.0)


def test_percentage_error_ignores_hours_with_almost_no_use() -> None:
    """A tiny denominator would otherwise dominate the average."""
    actual, predicted = np.array([1000.0, 1000.0, 0.0, 1.0]), np.array([1100.0, 900.0, 50.0, 50.0])
    assert mape(actual, predicted) == pytest.approx(10.0)


def test_metrics_of_empty_or_zero_series_are_undefined() -> None:
    assert np.isnan(mae(np.array([]), np.array([])))
    assert np.isnan(wape(np.zeros(3), np.ones(3)))
    with pytest.raises(ValueError):
        mae(np.zeros(3), np.zeros(4))


def test_peak_error_measures_height_and_time() -> None:
    index = pd.date_range("2026-01-01", periods=24, freq="h")
    actual = pd.Series(1.0, index)
    predicted = pd.Series(1.0, index)
    actual.iloc[18], predicted.iloc[16] = 10.0, 9.0
    size, timing = peak_errors(actual, predicted)
    assert size == pytest.approx(10.0)
    assert timing == pytest.approx(2.0)


# ----- features ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("horizon", sorted(HORIZONS.values()))
def test_features_do_not_use_the_future(frames: dict[str, pd.DataFrame], horizon: int) -> None:
    """Changing everything after the forecast origin must not change the features of the target hours."""
    frame = frames["MTR-HTL-GR"]
    origin = 2_000
    changed = frame.copy()
    for column in ("consumption_l", "occupancy", "temperature_c", "humidity_pct"):
        changed.iloc[origin + 1 :, changed.columns.get_loc(column)] = 9.9e6
    before = meter_features(frame, horizon).drop(columns="target").iloc[: origin + horizon + 1]
    after = meter_features(changed, horizon).drop(columns="target").iloc[: origin + horizon + 1]
    pd.testing.assert_frame_equal(before, after)


def test_past_use_is_compared_only_within_the_same_irrigation_state() -> None:
    index = pd.date_range("2026-09-01", periods=30 * 24, freq="h")
    last_day = index >= index[-24]
    scheduled = np.where(last_day, np.isin(index.hour, [20, 21]), np.isin(index.hour, [5, 6]))
    frame = pd.DataFrame(
        {
            "consumption_l": np.where(scheduled, 8000.0, 0.0),
            "occupancy": 0.0,
            "temperature_c": 35.0,
            "humidity_pct": 40.0,
            "irrigation_on": scheduled.astype(int),
            "cleaning_on": 0,
            "event_flag": 0,
        },
        index=index,
    )
    today = meter_features(frame, 24).iloc[-24:]
    for name in ("lag_24", "lag_168", "same_hour_mean_7d", "same_weekhour_mean_4w"):
        assert today[name].to_numpy() == pytest.approx(frame["consumption_l"].to_numpy()[-24:])
    # The baselines still repeat the old program.
    assert today["baseline_last_week"].iloc[5] == 8000.0
    assert today["baseline_same_hour"].iloc[20] == 0.0
    assert not {"baseline_last_week", "baseline_same_hour"} & set(feature_names(today))


def test_unknown_horizon_is_rejected(frames: dict[str, pd.DataFrame]) -> None:
    with pytest.raises(ValueError, match="horizon"):
        meter_features(frames["MTR-HTL-GR"], 5)


# ----- models ------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_backtest(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    some = {m: frames[m] for m in ("MTR-HTL-GR", "MTR-SCH-BL", "MTR-IRR-Z1")}
    return run_backtest(some, n_folds=2, horizons=("day",))


@pytest.mark.parametrize("name", list(MODEL_LABELS))
def test_every_model_returns_finite_non_negative_values(frames: dict[str, pd.DataFrame], name: str) -> None:
    table = build_feature_table({"MTR-HTL-GR": frames["MTR-HTL-GR"]}, 24)
    known = table[table["target"].notna()].iloc[500:]
    predicted = make_model(name).fit(known.iloc[:-168]).predict(known.iloc[-168:])
    assert predicted.shape == (168,)
    assert np.isfinite(predicted).all()
    assert (predicted >= 0).all()


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(ValueError):
        make_model("crystal_ball")


def test_folds_are_consecutive_weeks_until_the_end() -> None:
    starts = fold_starts(pd.Timestamp("2026-06-30 23:00"), 3)
    assert starts == [pd.Timestamp("2026-06-10"), pd.Timestamp("2026-06-17"), pd.Timestamp("2026-06-24")]


def test_learned_model_beats_the_baselines(small_backtest: pd.DataFrame) -> None:
    pooled = score(small_backtest, {m: m for m in small_backtest["meter_id"].unique()})["pooled"]
    error = pooled.set_index("model")["mae"]
    assert error[LINEAR] < error[SEASONAL_NAIVE]
    assert error[LINEAR] < error[MOVING_AVERAGE]


def backtest_with_errors(errors: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "horizon": "day",
            "model": m,
            "fold": 0,
            "meter_id": "M",
            "timestamp": t,
            "actual": 100.0,
            "predicted": 100.0 - e,
        }
        for m, e in errors.items()
        for t in pd.date_range("2026-01-01", periods=5, freq="h")
    )


@pytest.mark.parametrize(
    ("errors", "expected"),
    [
        ({SEASONAL_NAIVE: 9.8, LINEAR: 11.0, BLEND: 10.0}, BLEND),  # a small lead in a few weeks is not enough
        ({SEASONAL_NAIVE: 9.0, LINEAR: 11.0, BLEND: 10.0}, SEASONAL_NAIVE),  # a clear lead is
        ({SEASONAL_NAIVE: 12.0, LINEAR: 8.0, BLEND: 10.0}, LINEAR),
        ({SEASONAL_NAIVE: 10.0, MOVING_AVERAGE: 10.0}, SEASONAL_NAIVE),  # the simpler one if they are equal
        ({SEASONAL_NAIVE: 10.0, MOVING_AVERAGE: 9.0}, MOVING_AVERAGE),
    ],
)
def test_default_model_is_replaced_only_by_a_clearly_better_one(errors: dict[str, float], expected: str) -> None:
    assert select_champions(backtest_with_errors(errors)) == {"day": expected}


def test_district_total_leaves_out_hours_without_reading() -> None:
    rows = pd.DataFrame(
        {
            "horizon": "day",
            "model": LINEAR,
            "fold": 0,
            "meter_id": ["A", "B"],
            "timestamp": pd.Timestamp("2026-01-01"),
            "actual": [10.0, np.nan],
            "predicted": [12.0, 50.0],
        }
    )
    total = aggregate(rows)
    assert total["actual"].tolist() == [10.0]
    assert total["predicted"].tolist() == [12.0]


# ----- intervals ---------------------------------------------------------------------------------------------


def test_interval_covers_the_requested_share() -> None:
    rng = np.random.default_rng(1)
    index = pd.date_range("2026-01-01", periods=24 * 200, freq="h")
    scale = 10 + 5 * np.sin(index.hour.to_numpy() / 24 * 2 * np.pi)
    errors = pd.Series(rng.standard_normal(len(index)) * scale, index)
    interval = calibrate(errors.iloc[:2400], 0.9)
    lower, upper = interval.bounds(index[2400:], np.full(2400, 1000.0))
    actual = 1000.0 + errors.iloc[2400:].to_numpy()
    assert np.mean((actual >= lower) & (actual <= upper)) == pytest.approx(0.9, abs=0.03)


def test_interval_contains_the_forecast_and_is_never_negative() -> None:
    index = pd.date_range("2026-01-01", periods=240, freq="h")
    interval = calibrate(pd.Series(50.0, index), 0.9)  # every past forecast was too low
    lower, upper = interval.bounds(index[:24], np.full(24, 5.0))
    assert (lower >= 0).all()
    assert (lower <= 5.0).all()
    assert (upper >= 5.0).all()


@pytest.mark.parametrize("level", [0.0, 1.0, 1.7])
def test_interval_level_is_checked(level: float) -> None:
    errors = pd.Series(1.0, pd.date_range("2026-01-01", periods=100, freq="h"))
    with pytest.raises(ValueError):
        calibrate(errors, level)


def test_replay_uses_only_earlier_weeks(service) -> None:
    """Changing a test week must not change its own forecast, model choice or interval."""
    backtest = service.forecaster.validation
    last = backtest["fold"].max()
    first, picks = replay_app(backtest, window=3)
    changed = backtest.copy()
    changed.loc[changed["fold"] == last, "actual"] *= 3.0
    second, other_picks = replay_app(changed, window=3)
    pd.testing.assert_frame_equal(picks, other_picks)
    columns = ["predicted", "lower", "upper"]
    pd.testing.assert_frame_equal(first[columns], second[columns])
    assert set(first["fold"]) == {3, 4}
    assert (first["lower"] <= first["predicted"]).all() and (first["predicted"] <= first["upper"]).all()


def test_improvement_is_relative_to_the_baseline() -> None:
    table = pd.DataFrame({"horizon": "day", "model": [SEASONAL_NAIVE, LINEAR], "mae": [10.0, 7.0]})
    assert improvement(table, LINEAR, SEASONAL_NAIVE) == {"day": pytest.approx(30.0)}


# ----- service -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("horizon", "hours"), HORIZONS.items())
def test_forecast_starts_after_the_last_reading(service, horizon: str, hours: int) -> None:
    table = service.forecaster.forecast(service.frames, horizon)
    last = service.period[1]
    assert table["target_time"].tolist() == list(pd.date_range(last + pd.Timedelta(hours=1), periods=hours, freq="h"))
    assert (table["lower_l"] <= table["predicted_l"]).all()
    assert (table["predicted_l"] <= table["upper_l"]).all()


def test_building_forecasts_add_up_to_the_district(service) -> None:
    total = service.forecaster.forecast(service.frames, "day")["predicted_l"].to_numpy()
    parts = sum(
        service.forecaster.forecast(service.frames, "day", scope="building", scope_id=b)["predicted_l"].to_numpy()
        for b in set(service.forecaster.meter_to_building.values())
    )
    np.testing.assert_allclose(parts, total)


def test_wider_level_gives_wider_interval(service) -> None:
    narrow = service.forecaster.forecast(service.frames, "day", level=0.6)
    wide = service.forecaster.forecast(service.frames, "day", level=0.95)
    assert (wide["upper_l"] - wide["lower_l"]).sum() > (narrow["upper_l"] - narrow["lower_l"]).sum()


def test_wrong_requests_are_rejected(service) -> None:
    with pytest.raises(ForecastError, match="horizon"):
        service.forecaster.forecast(service.frames, "month")
    with pytest.raises(ForecastError, match="Unknown building"):
        service.forecaster.forecast(service.frames, "day", scope="building", scope_id="XXX")
    with pytest.raises(ForecastError, match="scope"):
        service.forecaster.forecast(service.frames, "day", scope="city")


def test_short_history_is_refused_with_a_reason(frames: dict[str, pd.DataFrame]) -> None:
    with pytest.raises(ForecastError, match="28 days"):
        ForecastService.train({"MTR-HTL-GR": frames["MTR-HTL-GR"].iloc[: 24 * 10]})
    with pytest.raises(ForecastError):
        ForecastService.train({})


def test_upload_of_five_weeks_gets_a_simple_model(frames: dict[str, pd.DataFrame]) -> None:
    upload = frames["MTR-RSA-AP"].iloc[: 24 * 36].assign(meter_id="MY-METER", building_id="MY-BUILDING")
    trained = ForecastService.train({"MY-METER": upload})
    assert set(trained.champions.values()) <= {SEASONAL_NAIVE, MOVING_AVERAGE}
    table = trained.forecast({"MY-METER": upload}, "day", scope="meter", scope_id="MY-METER")
    assert len(table) == 24
