import pytest

from cricket_predictor.domain.formats import (
    CricketFormat,
    get_format_rules,
    limited_overs_balls_remaining,
)


def test_t20_default_rules() -> None:
    rules = get_format_rules(CricketFormat.T20)
    assert rules.limited_overs is True
    assert rules.default_scheduled_overs == 20
    assert rules.max_team_innings == 1


def test_odi_default_rules() -> None:
    rules = get_format_rules(CricketFormat.ODI)
    assert rules.limited_overs is True
    assert rules.default_scheduled_overs == 50


def test_test_cricket_is_not_limited_overs() -> None:
    rules = get_format_rules(CricketFormat.TEST)
    assert rules.limited_overs is False
    assert rules.default_scheduled_overs is None
    assert rules.max_team_innings == 2


def test_t20_balls_remaining() -> None:
    assert limited_overs_balls_remaining(legal_balls=60, scheduled_overs=20) == 60


def test_reduced_match_balls_remaining() -> None:
    assert limited_overs_balls_remaining(legal_balls=30, scheduled_overs=10) == 30


def test_legal_balls_cannot_exceed_schedule() -> None:
    with pytest.raises(ValueError):
        limited_overs_balls_remaining(legal_balls=121, scheduled_overs=20)
