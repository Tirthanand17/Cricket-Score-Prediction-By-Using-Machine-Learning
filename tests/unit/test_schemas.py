import pytest
from pydantic import ValidationError

from cricket_predictor.domain.schemas import T20LiveState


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
