import pytest
from pydantic import ValidationError

from cricket_predictor.domain.schemas import (
    ODIPredictionRequest,
    T20LiveState,
    TestPredictionRequest,
)


def test_valid_t20_state() -> None:
    state = T20LiveState(
        runs=85,
        wickets=2,
        legal_balls=60,
        batting_team="India",
        bowling_team="Australia",
    )
    assert state.runs == 85
    assert state.scheduled_overs == 20


def test_reduced_overs_state_is_supported() -> None:
    state = T20LiveState(
        runs=54,
        wickets=3,
        legal_balls=36,
        scheduled_overs=10,
        batting_team="Team A",
        bowling_team="Team B",
    )
    assert state.scheduled_overs == 10


def test_impossible_ball_count_is_rejected() -> None:
    with pytest.raises(ValidationError):
        T20LiveState(
            runs=200,
            wickets=5,
            legal_balls=121,
            batting_team="Team A",
            bowling_team="Team B",
        )


def test_valid_odi_prediction_request_requires_player_context() -> None:
    request = ODIPredictionRequest(
        runs=132,
        wickets=3,
        legal_balls=120,
        batting_team="India",
        bowling_team="Australia",
        runs_last_12=12,
        runs_last_30=28,
        runs_last_60=54,
        wickets_last_30=1,
        dot_rate_last_30=0.40,
        boundary_rate_last_30=0.13,
        match_date="2026-09-14",
        batter_id="batter-1",
        non_striker_id="batter-2",
        bowler_id="bowler-1",
    )
    assert request.format.value == "ODI"
    assert request.match_date.isoformat() == "2026-09-14"


def test_odi_prediction_request_rejects_missing_player_context() -> None:
    with pytest.raises(ValidationError):
        ODIPredictionRequest(
            runs=132,
            wickets=3,
            legal_balls=120,
            batting_team="India",
            bowling_team="Australia",
            runs_last_12=12,
            runs_last_30=28,
            runs_last_60=54,
            wickets_last_30=1,
            dot_rate_last_30=0.40,
            boundary_rate_last_30=0.13,
            match_date="2026-09-14",
        )


def test_test_prediction_accepts_only_frozen_checkpoints() -> None:
    request = TestPredictionRequest(
        runs=108,
        wickets=2,
        legal_balls=120,
        batting_team="India",
        bowling_team="Australia",
        runs_last_12=9,
        runs_last_30=24,
        runs_last_60=49,
        wickets_last_30=1,
        wickets_last_60=2,
        dot_rate_last_30=0.43,
        boundary_rate_last_30=0.10,
        match_date="2026-09-14",
    )
    assert request.legal_balls == 120

    with pytest.raises(ValidationError):
        TestPredictionRequest(
            runs=150,
            wickets=3,
            legal_balls=180,
            batting_team="India",
            bowling_team="Australia",
            runs_last_12=8,
            runs_last_30=20,
            runs_last_60=45,
            wickets_last_30=1,
            wickets_last_60=2,
            dot_rate_last_30=0.45,
            boundary_rate_last_30=0.10,
            match_date="2026-09-14",
        )


def test_test_prediction_rejects_limited_overs_fields() -> None:
    with pytest.raises(ValidationError):
        TestPredictionRequest(
            runs=108,
            wickets=2,
            legal_balls=120,
            scheduled_overs=50,
            batting_team="India",
            bowling_team="Australia",
            runs_last_12=9,
            runs_last_30=24,
            runs_last_60=49,
            wickets_last_30=1,
            wickets_last_60=2,
            dot_rate_last_30=0.43,
            boundary_rate_last_30=0.10,
            match_date="2026-09-14",
        )
