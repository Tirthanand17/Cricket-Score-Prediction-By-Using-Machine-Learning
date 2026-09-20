from __future__ import annotations

import pytest

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.live_evaluation.live_state import (
    NormalizedLiveDelivery,
    NormalizedLiveInningsSnapshot,
    build_t20_chase_prediction_request,
    build_unified_prediction_request,
    default_checkpoint_label,
)


def _deliveries(count: int) -> list[NormalizedLiveDelivery]:
    deliveries: list[NormalizedLiveDelivery] = []
    sequence = 1
    for legal_ball in range(1, count + 1):
        if legal_ball == 7:
            deliveries.append(
                NormalizedLiveDelivery(
                    sequence=sequence,
                    runs_total=1,
                    runs_batter=0,
                    is_legal=False,
                    wickets=0,
                )
            )
            sequence += 1
        runs = 4 if legal_ball in {5, 12, 18} else (0 if legal_ball % 3 == 0 else 1)
        deliveries.append(
            NormalizedLiveDelivery(
                sequence=sequence,
                runs_total=runs,
                runs_batter=runs,
                is_legal=True,
                wickets=1 if legal_ball == 10 else 0,
            )
        )
        sequence += 1
    return deliveries


def test_t20_adapter_matches_legal_endpoint_window_semantics() -> None:
    snapshot = NormalizedLiveInningsSnapshot(
        provider="official-feed",
        provider_fixture_id="fixture-1",
        format=CricketFormat.T20,
        match_date="2026-09-14",
        batting_team="A",
        bowling_team="B",
        venue="Ground",
        scheduled_overs=20,
        deliveries=_deliveries(18),
        batter_id="batter-a",
        non_striker_id="batter-b",
        bowler_id="bowler-a",
        provider_identity_status="model_native_ids",
    )
    request = build_unified_prediction_request(snapshot)
    state = request.state

    legal = [delivery for delivery in snapshot.deliveries if delivery.is_legal]
    assert state["legal_balls"] == 18
    assert state["runs"] == sum(delivery.runs_total for delivery in snapshot.deliveries)
    assert state["wickets"] == 1
    cumulative = []
    total = 0
    for delivery in snapshot.deliveries:
        total += delivery.runs_total
        if delivery.is_legal:
            cumulative.append(total)
    assert state["runs_last_12"] == cumulative[-1] - cumulative[-13]
    assert state["runs_last_18"] == cumulative[-1]
    last_12 = legal[-12:]
    assert state["dot_rate_last_12"] == pytest.approx(
        sum(item.runs_total == 0 for item in last_12) / 12
    )
    assert state["boundary_rate_last_12"] == pytest.approx(
        sum(item.runs_batter >= 4 for item in last_12) / 12
    )
    assert default_checkpoint_label(snapshot) == "after_3_overs"


def test_t20_chase_adapter_derives_target_aware_windows() -> None:
    snapshot = NormalizedLiveInningsSnapshot(
        provider="official-feed",
        provider_fixture_id="fixture-chase",
        format=CricketFormat.T20,
        match_date="2026-09-14",
        innings_no=2,
        batting_team="B",
        bowling_team="A",
        venue="Ground",
        scheduled_overs=20,
        target_runs=161,
        deliveries=_deliveries(18),
    )

    request = build_t20_chase_prediction_request(snapshot)

    assert request.target_runs == 161
    assert request.legal_balls == 18
    assert request.runs == sum(item.runs_total for item in snapshot.deliveries)
    assert request.wickets == 1
    assert request.runs_last_18 == request.runs
    assert request.runs_last_6 <= request.runs_last_12 <= request.runs_last_18
    assert default_checkpoint_label(snapshot) == "innings_2_after_3_overs"
    with pytest.raises(ValueError, match="first-innings"):
        build_unified_prediction_request(snapshot)


def test_t20_chase_adapter_rejects_revised_target() -> None:
    snapshot = NormalizedLiveInningsSnapshot(
        provider="official-feed",
        provider_fixture_id="fixture-dls",
        format=CricketFormat.T20,
        match_date="2026-09-14",
        innings_no=2,
        batting_team="B",
        bowling_team="A",
        scheduled_overs=15,
        revised_target=True,
        deliveries=_deliveries(12),
    )

    with pytest.raises(ValueError, match="revised/DLS"):
        build_t20_chase_prediction_request(snapshot)


def test_odi_adapter_derives_long_windows_and_names() -> None:
    snapshot = NormalizedLiveInningsSnapshot(
        provider="official-feed",
        provider_fixture_id="fixture-odi",
        format=CricketFormat.ODI,
        match_date="2026-09-14",
        batting_team="A",
        bowling_team="B",
        deliveries=_deliveries(60),
        batter_name="Current Batter",
        non_striker_name="Current Non-Striker",
        bowler_name="Current Bowler",
        provider_identity_status="name_resolved",
    )
    request = build_unified_prediction_request(snapshot)
    state = request.state

    assert state["legal_balls"] == 60
    assert state["scheduled_overs"] == 50
    assert state["runs_last_60"] == state["runs"]
    assert state["batter_name"] == "Current Batter"
    assert state["non_striker_name"] == "Current Non-Striker"
    assert state["bowler_name"] == "Current Bowler"
    assert default_checkpoint_label(snapshot) == "after_10_overs"


def test_odi_recent_window_uses_authoritative_current_totals() -> None:
    deliveries = _deliveries(61)
    snapshot = NormalizedLiveInningsSnapshot(
        provider="criclive",
        provider_fixture_id="152753",
        format=CricketFormat.ODI,
        match_date="2026-09-20",
        batting_team="Zimbabwe",
        bowling_team="Australia",
        deliveries=deliveries,
        current_runs=184,
        current_wickets=3,
        current_legal_balls=223,
        batter_name="Sikandar Raza",
        non_striker_name="Craig Ervine",
        bowler_name="Spencer Johnson",
        provider_identity_status="name_resolved",
    )

    request = build_unified_prediction_request(snapshot)
    state = request.state
    cumulative: list[int] = []
    total = 0
    for delivery in deliveries:
        total += delivery.runs_total
        if delivery.is_legal:
            cumulative.append(total)

    assert state["runs"] == 184
    assert state["wickets"] == 3
    assert state["legal_balls"] == 223
    assert state["runs_last_60"] == cumulative[-1] - cumulative[-61]
    assert default_checkpoint_label(snapshot) == "after_223_legal_balls"


def test_odi_recent_window_rejects_insufficient_truncated_history() -> None:
    snapshot = NormalizedLiveInningsSnapshot(
        provider="criclive",
        provider_fixture_id="152753",
        format=CricketFormat.ODI,
        match_date="2026-09-20",
        batting_team="Zimbabwe",
        bowling_team="Australia",
        deliveries=_deliveries(20),
        current_runs=184,
        current_wickets=3,
        current_legal_balls=223,
    )

    with pytest.raises(ValueError, match="warming up"):
        build_unified_prediction_request(snapshot)


def test_snapshot_requires_complete_authoritative_state() -> None:
    with pytest.raises(ValueError, match="must be supplied together"):
        NormalizedLiveInningsSnapshot(
            provider="criclive",
            provider_fixture_id="fixture-incomplete",
            format=CricketFormat.ODI,
            match_date="2026-09-20",
            batting_team="A",
            bowling_team="B",
            deliveries=_deliveries(10),
            current_runs=50,
        )


def test_test_adapter_requires_validated_checkpoint_when_schema_is_applied() -> None:
    snapshot = NormalizedLiveInningsSnapshot(
        provider="official-feed",
        provider_fixture_id="fixture-test",
        format=CricketFormat.TEST,
        match_date="2026-09-14",
        batting_team="A",
        bowling_team="B",
        deliveries=_deliveries(120),
    )
    request = build_unified_prediction_request(snapshot)
    assert request.state["legal_balls"] == 120
    assert request.state["runs_last_60"] <= request.state["runs"]
    assert default_checkpoint_label(snapshot) == "after_20_overs"


def test_snapshot_rejects_trailing_illegal_delivery() -> None:
    deliveries = _deliveries(6)
    deliveries.append(
        NormalizedLiveDelivery(
            sequence=deliveries[-1].sequence + 1,
            runs_total=1,
            runs_batter=0,
            is_legal=False,
        )
    )
    with pytest.raises(ValueError, match="end immediately after a legal delivery"):
        NormalizedLiveInningsSnapshot(
            provider="official-feed",
            provider_fixture_id="fixture-bad",
            format=CricketFormat.T20,
            match_date="2026-09-14",
            batting_team="A",
            bowling_team="B",
            deliveries=deliveries,
        )
