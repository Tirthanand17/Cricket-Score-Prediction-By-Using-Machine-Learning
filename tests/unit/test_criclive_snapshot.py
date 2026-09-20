from __future__ import annotations

from datetime import date

import pytest

from cricket_predictor.live_evaluation.live_state import build_unified_prediction_request
from cricket_predictor.live_feed.criclive_snapshot import (
    CricLiveSnapshotNotReady,
    build_criclive_odi_snapshot,
)


def _metric(legal_ball: int) -> float:
    over = (legal_ball - 1) // 6
    ball = (legal_ball - 1) % 6 + 1
    return float(f"{over}.{ball}")


def _cache_state(*, current_legal_balls: int = 223) -> dict[str, object]:
    start = current_legal_balls - 60
    records = [
        {
            "timestamp": 1_000_000 + index,
            "ball_metric": _metric(index),
            "innings_id": 1,
            "text": "Bowler to Batter, 1 run, pushed into the gap",
        }
        for index in range(start, current_legal_balls + 1)
    ]
    return {
        "latest_miniscore": {
            "innings_id": 1,
            "bat_team_id": 12,
            "bat_team_score": 184,
            "bat_team_wickets": 3,
            "overs": 37.1,
            "match_format": "ODI",
            "state": "In Progress",
            "striker": {"id": 9354, "name": "Sikandar Raza"},
            "non_striker": {"id": 6334, "name": "Craig Ervine"},
            "bowler_striker": {"id": 13143, "name": "Spencer Johnson"},
        },
        "latest_match_header": {
            "format": "ODI",
            "state": "In Progress",
            "team1": {"id": 12, "name": "Zimbabwe", "short": "ZIM"},
            "team2": {"id": 4, "name": "Australia", "short": "AUS"},
            "venue": "Harare Sports Club, Harare",
        },
        "records": records,
    }


def test_bridge_builds_exact_recent_window_with_authoritative_totals() -> None:
    snapshot = build_criclive_odi_snapshot(
        "criclive:152753",
        _cache_state(),
        match_date=date(2026, 9, 20),
    )
    request = build_unified_prediction_request(snapshot)
    state = request.state

    assert snapshot.provider_fixture_id == "152753"
    assert snapshot.batting_team == "Zimbabwe"
    assert snapshot.bowling_team == "Australia"
    assert snapshot.batter_id == "9354"
    assert snapshot.bowler_name == "Spencer Johnson"
    assert state["runs"] == 184
    assert state["wickets"] == 3
    assert state["legal_balls"] == 223
    assert state["runs_last_60"] == 60


def test_bridge_rejects_missing_consecutive_legal_endpoint() -> None:
    state = _cache_state()
    records = state["records"]
    assert isinstance(records, list)
    records.pop(20)

    with pytest.raises(CricLiveSnapshotNotReady) as exc_info:
        build_criclive_odi_snapshot("criclive:152753", state)

    assert exc_info.value.reason == "warming_up_live_history"


def test_bridge_rejects_unsupported_recent_delivery() -> None:
    state = _cache_state()
    records = state["records"]
    assert isinstance(records, list)
    records.append(
        {
            "timestamp": 1_000_190,
            "ball_metric": 31.5,
            "innings_id": 1,
            "text": "Bowler to Batter, no ball, overstepped",
        }
    )

    with pytest.raises(CricLiveSnapshotNotReady) as exc_info:
        build_criclive_odi_snapshot("criclive:152753", state)

    assert exc_info.value.reason == "unsupported_recent_delivery"


def test_bridge_rejects_illegal_event_after_latest_legal_endpoint() -> None:
    state = _cache_state()
    records = state["records"]
    assert isinstance(records, list)
    records.append(
        {
            "timestamp": 2_000_000,
            "ball_metric": 37.2,
            "innings_id": 1,
            "text": "Spencer Johnson to Sikandar Raza, wide, down leg",
        }
    )

    with pytest.raises(CricLiveSnapshotNotReady) as exc_info:
        build_criclive_odi_snapshot("criclive:152753", state)

    assert exc_info.value.reason == "not_legal_endpoint"
