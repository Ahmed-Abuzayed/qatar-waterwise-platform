"""Tests of the evaluation studies and of the documents written from their results."""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from waterwise.anomaly_detection import detect_anomalies
from waterwise.config import PROJECT_ROOT
from waterwise.evaluation import coordination_study, detection_study, forecast_study
from waterwise.evaluation.charts import CHARTS, draw_charts
from waterwise.evaluation.report import build_report, markdown_table, replace_block, result_block
from waterwise.evaluation.runner import QUICK_PLAN, database_rows, run_evaluation
from waterwise.evaluation.saved import SavedResults
from waterwise.forecasting.features import HORIZONS
from waterwise.forecasting.models import BLEND, BOOSTING, LINEAR, SEASONAL_NAIVE
from waterwise.game_theory import CENTRALIZED, INDEPENDENT
from waterwise.optimization.problem import current_plan, evaluate
from waterwise.optimization.scenario import TANK
from waterwise.optimization.solver import central, solve

from .helpers import make_problem, make_task

PUBLISHED = PROJECT_ROOT / "evaluation" / "results"


# --------------------------------------------------------------------------------------------------
# Forecast replay
# --------------------------------------------------------------------------------------------------


def _backtest(weeks: int = 8, seed: int = 0) -> pd.DataFrame:
    """Backtest of two meters in which every model has a known error level."""
    rng = np.random.default_rng(seed)
    noise = {SEASONAL_NAIVE: 30.0, LINEAR: 15.0, BOOSTING: 16.0, BLEND: 10.0}
    tables = []
    for horizon in HORIZONS:
        for fold in range(weeks):
            times = pd.date_range("2026-01-05", periods=168, freq="h") + pd.Timedelta(weeks=fold)
            for meter in ("M1", "M2"):
                actual = 200.0 + 50.0 * np.sin(2 * np.pi * times.hour / 24) + rng.normal(0, 5, len(times))
                for model, spread in noise.items():
                    predicted = actual + rng.normal(0, spread, len(times))
                    tables.append(
                        pd.DataFrame(
                            {"horizon": horizon, "fold": fold, "model": model, "meter_id": meter, "timestamp": times}
                        ).assign(actual=actual, predicted=predicted)
                    )
    return pd.concat(tables, ignore_index=True)


def test_replay_of_a_week_does_not_use_that_week() -> None:
    backtest = _backtest()
    last = backtest["fold"] == backtest["fold"].max()
    replayed, picks = forecast_study.replay_app(backtest)
    changed = backtest.assign(actual=backtest["actual"].where(~last, 10.0 * backtest["actual"]))
    other, other_picks = forecast_study.replay_app(changed)
    pd.testing.assert_frame_equal(picks, other_picks)
    columns = ["horizon", "fold", "group", "timestamp", "predicted", "lower", "upper"]
    pd.testing.assert_frame_equal(replayed[columns], other[columns])


def test_replay_starts_after_the_validation_weeks() -> None:
    replayed, picks = forecast_study.replay_app(_backtest(weeks=7), window=5)
    assert sorted(replayed["fold"].unique()) == [5, 6]
    assert len(picks) == 2 * len(HORIZONS)


def test_summary_of_the_backtest_scores_the_chosen_model() -> None:
    backtest = _backtest()
    parts = [part for _, part in backtest.groupby("horizon", sort=False)]
    study = forecast_study.summarize_backtest(parts, {"M1": "B1", "M2": "B2"})
    assert set(study.choices["model"]) == {BLEND}
    table = study.pooled.set_index(["horizon", "model"])["wape"]
    for horizon in HORIZONS:
        assert table[horizon, forecast_study.APP_CHOICE] == pytest.approx(table[horizon, BLEND])
        assert table[horizon, BLEND] < table[horizon, LINEAR] < table[horizon, SEASONAL_NAIVE]
    assert study.test_weeks == 3
    assert study.coverage["coverage_pct"].between(80, 98).all()
    rows = forecast_study.robustness_rows("test", study)
    assert {row["level"] for row in rows} == {"meters", "district"}
    assert all(row["improvement_pct"] > 0 for row in rows)


# --------------------------------------------------------------------------------------------------
# Detection study
# --------------------------------------------------------------------------------------------------


def test_threshold_alarm_waits_for_the_learning_period_and_finds_a_jump(clean_frames) -> None:
    frame = clean_frames["MTR-SCH-BL"].copy()
    jump = len(frame) - 24 * 10
    frame.iloc[jump : jump + 24, frame.columns.get_loc("consumption_l")] += 20_000.0
    context = detect_anomalies({"MTR-SCH-BL": frame}).contexts["MTR-SCH-BL"]
    found = detection_study.threshold_detections(context)
    assert all(x.first >= context.commissioning_hours for x in found)
    assert any(x.first <= jump + 2 and x.last >= jump + 20 for x in found)


def test_night_table_marks_only_nights_with_a_leak(dataset, frames) -> None:
    result = detect_anomalies(frames)
    nights = detection_study.night_table(result, dataset.components, dataset.events)
    leaks = dataset.events[dataset.events["event_type"].isin(detection_study.LEAKS)]
    leaking = nights[nights["leak_lph"] > 0]
    assert len(leaking)
    assert set(leaking["meter_id"]) <= set(leaks["meter_id"])
    assert nights["probability"].dropna().between(0, 1).all()


# --------------------------------------------------------------------------------------------------
# Coordination study
# --------------------------------------------------------------------------------------------------


def test_transferred_plan_covers_the_true_amount_of_work() -> None:
    planned = make_problem()
    actual = make_problem([make_task("A", 6, 3, 7.8), make_task("B", 6, 2, 6.0)])
    plan = solve(planned, [central(planned)], current_plan(planned)).plan(0)
    moved = coordination_study.transfer_plan(plan, planned, actual)
    volumes = [task.volume for task in actual.tasks]
    delivered = [float(task.efficiency @ x) + s for task, x, s in zip(actual.tasks, moved.x, moved.s, strict=True)]
    assert delivered == pytest.approx(volumes, rel=1e-6)
    now, then = (evaluate(actual, p).district_load.sum() for p in (current_plan(actual), moved))
    assert then <= now + 1e-6


def test_a_task_that_was_not_planned_keeps_its_time() -> None:
    planned = make_problem([make_task("A", 6, 3, 6.0)])
    actual = make_problem()
    moved = coordination_study.transfer_plan(current_plan(planned), planned, actual)
    np.testing.assert_allclose(moved.x[1], actual.tasks[1].current)


def test_removing_tanks_keeps_the_load() -> None:
    tank = make_task("A", 6, 3, 6.0, kind=TANK)
    problem = make_problem([tank, make_task("B", 6, 2, 8.0)])
    without = coordination_study._without_tanks(problem)
    assert len(without.tasks) == 1
    before, after = (evaluate(p, current_plan(p)).district_load for p in (problem, without))
    np.testing.assert_allclose(before, after)


def test_other_limit_keeps_the_network_cost_of_a_given_load() -> None:
    problem = make_problem()
    lower = coordination_study._with_limit(problem, 10.0)
    assert lower.peak_limit == 10.0
    assert lower.stress_charge / lower.peak_limit == pytest.approx(problem.stress_charge / problem.peak_limit)


def test_bootstrap_interval_contains_the_mean_and_is_repeatable() -> None:
    values = np.random.default_rng(1).normal(5.0, 2.0, 40)
    low, high = coordination_study.bootstrap_mean(values)
    assert low < values.mean() < high
    assert (low, high) == coordination_study.bootstrap_mean(values)


# --------------------------------------------------------------------------------------------------
# Texts
# --------------------------------------------------------------------------------------------------


def test_markdown_table_aligns_numbers_to_the_right() -> None:
    lines = markdown_table(["Name", "Value"], [("a", 1), ("b", 2)]).splitlines()
    assert lines == ["| Name | Value |", "|---|---:|", "| a | 1 |", "| b | 2 |"]


def test_replace_block_changes_only_the_marked_part() -> None:
    text = "before\n<!-- results:start -->\nold\n<!-- results:end -->\nafter\n"
    new = replace_block(text, "results", "new")
    assert new == "before\n<!-- results:start -->\nnew\n<!-- results:end -->\nafter\n"
    assert replace_block(new, "results", "new") == new
    with pytest.raises(ValueError, match="exactly one block"):
        replace_block("no markers", "results", "new")


def test_database_rows_flatten_nested_numbers() -> None:
    empty = {name: {} for name in ("forecasting", "explanations", "coordination", "learning")}
    summary = {**empty, "detection": {"recall": 0.9, "by": {"leak": {"found": 3}}, "text": "x", "flag": True}}
    rows = database_rows(summary)
    assert {(r["component"], r["subject"], r["metric"], r["value"]) for r in rows} == {
        ("detection", "headline", "recall", 0.9),
        ("detection", "by/leak", "found", 3.0),
    }


# --------------------------------------------------------------------------------------------------
# Published results
# --------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def published() -> SavedResults:
    """The results that are part of the repository."""
    return SavedResults.load(PUBLISHED)


def test_published_report_belongs_to_the_published_results(published: SavedResults) -> None:
    text = (PROJECT_ROOT / "docs" / "evaluation_report.md").read_text(encoding="utf-8")
    assert text == build_report(published), "Run: python scripts/run_evaluation.py --report-only"


@pytest.mark.parametrize(("document", "docs"), [("README.md", "docs/"), ("docs/final_status.md", "")])
def test_documents_show_the_published_results(published: SavedResults, document: str, docs: str) -> None:
    text = (PROJECT_ROOT / document).read_text(encoding="utf-8")
    assert replace_block(text, "results", result_block(published, docs)) == text


def test_report_has_no_empty_numbers_and_all_images(published: SavedResults) -> None:
    text = build_report(published)
    assert not re.search(r"\bnan\b|\bNone\b", text)
    images = re.findall(r"\]\(\.\./evaluation/charts/(\w+)\.png\)", text)
    assert set(images) == set(CHARTS)


def test_report_wording_follows_the_numbers(published: SavedResults) -> None:
    table = published.tables["detection_approaches"]
    best = table.assign(f1=np.where(table["approach"] == detection_study.COMBINED, 0.99, 0.5))
    better = replace(published, tables={**published.tables, "detection_approaches": best})
    assert "The combination has the highest F1 score." in build_report(better)
    assert "the only machine-learning detector, helps." in build_report(better)
    worse = replace(published, tables={**published.tables, "detection_approaches": best.assign(f1=1.0 - best["f1"])})
    assert "does not have the highest F1 score" in build_report(worse)
    assert "above all for slowly growing leaks" in build_report(published)
    assert "the only machine-learning detector, does not pay off here." in build_report(worse)


def test_portfolio_numbers_match_the_results(published: SavedResults) -> None:
    """The texts are written by hand, so every percentage in them is compared with the published results."""
    forecast, detection, coordination = (published.summary[k] for k in ("forecasting", "detection", "coordination"))
    day, effects = forecast["district_day"], coordination["effects"]
    results = {
        f"{day['wape']:.1f}%",
        f"{day['naive_wape']:.1f}%",
        f"{100 * detection['recall']:.0f}%",
        f"{100 * detection['precision']:.0f}%",
        f"{100 * (coordination['price_of_anarchy_mean'] - 1):.1f}%",
    }
    peaks = {f"{effects[k]['peak_reduction_pct']:.0f}%" for k in (CENTRALIZED, INDEPENDENT)}
    water = {f"{effects[CENTRALIZED]['water_reduction_pct']:.0f}%"}

    portfolio = (PROJECT_ROOT / "docs" / "portfolio.md").read_text(encoding="utf-8")
    assert set(re.findall(r"\d+(?:\.\d+)?%", portfolio)) == results | peaks | water
    assert portfolio.count(f"{detection['events']} ") == 2
    assert f"{forecast['test_weeks']}-week" in portfolio

    demo = (PROJECT_ROOT / "docs" / "demo_script.md").read_text(encoding="utf-8")
    assert all(number in demo for number in results)
    assert f"{coordination['price_of_anarchy_mean']:.3f}" in demo


def test_all_charts_can_be_drawn(published: SavedResults, tmp_path) -> None:
    paths = draw_charts(published, tmp_path)
    assert [path.stem for path in paths] == list(CHARTS)
    assert all(path.stat().st_size > 5_000 for path in paths)


def test_missing_results_give_a_helpful_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="run_evaluation"):
        SavedResults.load(tmp_path)


@pytest.mark.slow
def test_quick_evaluation_runs_from_start_to_end(service, tmp_path) -> None:
    results = run_evaluation(service, QUICK_PLAN, workers=4)
    results.save(tmp_path)
    saved = SavedResults.load(tmp_path)
    assert build_report(saved).startswith("# Evaluation report")
    assert len(draw_charts(saved, tmp_path / "charts")) == len(CHARTS)
    assert database_rows(saved.summary)
