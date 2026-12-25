"""Recommendations have to be complete, consistent with the numbers and honest about their basis."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from waterwise.optimization.recommendations import (
    ACTION_LABELS,
    COORDINATE,
    INSPECT_VALVE,
    REPAIR_LEAK,
    RESTORE_SENSOR,
    Recommendation,
    rank,
    recommend,
)
from waterwise.optimization.scenario import Scenario


@pytest.fixture(scope="module")
def items(service) -> list[Recommendation]:
    return service.recommendations()


def make_item(title: str, *, saving: float, urgent: bool = False, cost: float = 100.0) -> Recommendation:
    return Recommendation(
        action=INSPECT_VALVE,
        title=title,
        building_id="LND-01",
        zone_id="IRR-Z1",
        water_saving_l_per_day=100.0 * saving,
        cost_saving_qar_per_day=saving,
        peak_reduction_lph=0.0,
        implementation_cost_qar=cost,
        disruption="none",
        confidence="high",
        reason="Reason.",
        downside="Downside.",
        estimate_basis="Test.",
        urgent=urgent,
    )


def test_every_recommendation_has_all_required_fields(items: list[Recommendation]) -> None:
    assert items
    for item in items:
        assert item.action in ACTION_LABELS
        assert item.water_saving_l_per_day >= 0
        assert item.cost_saving_qar_per_day >= 0
        assert item.implementation_cost_qar > 0
        assert item.disruption in {"none", "low", "medium", "high"}
        assert item.confidence in {"low", "medium", "high"}
        assert item.reason and item.downside and item.estimate_basis
        assert item.payback_days is None or item.payback_days > 0


def test_priorities_are_consecutive_and_urgent_findings_come_first(items: list[Recommendation]) -> None:
    assert [item.priority for item in items] == list(range(1, len(items) + 1))
    urgency = [item.urgent for item in items]
    assert urgency == sorted(urgency, reverse=True)


def test_only_the_first_action_says_why_it_is_first(items: list[Recommendation]) -> None:
    starts = [item.reason.startswith(("Do this first", "Start here")) for item in items]
    assert starts[0]
    assert not any(starts[1:])


def test_ranking_uses_net_benefit() -> None:
    small, large = make_item("small", saving=5.0), make_item("large", saving=50.0)
    urgent = make_item("urgent", saving=10.0, urgent=True)
    assert [x.title for x in rank([small, large, urgent])] == ["urgent", "large", "small"]


def test_advantages_are_only_claimed_if_they_are_true() -> None:
    first = rank([make_item("costly", saving=100.0, cost=9_000.0), make_item("other", saving=1.0)])[0]
    assert first.title == "costly"
    assert "assumed cost is low" not in first.reason


def test_payback_without_saving_is_unknown() -> None:
    assert make_item("no saving", saving=0.0).payback_days is None
    assert make_item("saving", saving=50.0).payback_days == pytest.approx(2.0)


def test_sensor_fault_claims_no_saving(service) -> None:
    incidents = [x for x in service.detection.incidents if x.classification == "sensor_anomaly"]
    assert incidents
    active = replace(incidents[0], status="active")
    found = recommend([active], service.district, service.analyze(), service.frames)
    item = next(x for x in found if x.anomaly_id == active.anomaly_id)
    assert item.action == RESTORE_SENSOR
    assert item.water_saving_l_per_day == 0


def test_leak_alert_leads_to_a_repair_with_the_measured_loss(service) -> None:
    incidents = service.detection.incidents
    leaks = [x for x in incidents if x.classification == "possible_leak" and x.cause != "valve_passing"]
    active = replace(leaks[0], status="active")
    found = recommend([active], service.district, service.analyze(), service.frames)
    item = next(x for x in found if x.anomaly_id == active.anomaly_id)
    assert item.action == REPAIR_LEAK
    assert item.water_saving_l_per_day == pytest.approx(active.abnormal_l_per_day)
    assert "possible" in item.title.lower()


@pytest.mark.parametrize(("zone", "action"), [("RSA-AP", REPAIR_LEAK), ("IRR-Z1", INSPECT_VALVE)])
def test_simulated_leak_leads_to_a_repair(service, zone: str, action: str) -> None:
    analysis = service.analyze(Scenario(leak_zone=zone, leak_lph=2_000.0))
    found = recommend([], service.district, analysis, service.frames)
    item = next(x for x in found if x.urgent)
    assert (item.action, item.zone_id, item.priority) == (action, zone, 1)
    assert "simulated" in item.title
    expected = analysis.day.zones[zone]["leak"].sum()
    assert item.water_saving_l_per_day == pytest.approx(expected)
    assert 0 < expected <= 48_000


def test_without_alerts_only_improvements_remain(service) -> None:
    found = recommend([], service.district, service.analyze(), service.frames)
    assert found
    assert not any(item.urgent for item in found)


def test_coordinated_plan_warns_about_double_counting(items: list[Recommendation]) -> None:
    plan = next(item for item in items if item.action == COORDINATE)
    assert plan.overlaps
    assert "must not be added" in plan.estimate_basis


def test_savings_never_exceed_total_use(service, items: list[Recommendation]) -> None:
    total = 1_000.0 * service.analyze().result["current"].water
    assert all(np.isfinite(item.water_saving_l_per_day) and item.water_saving_l_per_day < total for item in items)
