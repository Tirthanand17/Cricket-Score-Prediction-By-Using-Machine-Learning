"""Format-aware rules used by feature engineering and serving."""

from dataclasses import dataclass
from enum import StrEnum


class CricketFormat(StrEnum):
    T20 = "T20"
    ODI = "ODI"
    TEST = "TEST"


@dataclass(frozen=True, slots=True)
class FormatRules:
    format: CricketFormat
    limited_overs: bool
    default_scheduled_overs: int | None
    max_team_innings: int
    default_balls_per_over: int = 6


FORMAT_RULES: dict[CricketFormat, FormatRules] = {
    CricketFormat.T20: FormatRules(
        format=CricketFormat.T20,
        limited_overs=True,
        default_scheduled_overs=20,
        max_team_innings=1,
    ),
    CricketFormat.ODI: FormatRules(
        format=CricketFormat.ODI,
        limited_overs=True,
        default_scheduled_overs=50,
        max_team_innings=1,
    ),
    CricketFormat.TEST: FormatRules(
        format=CricketFormat.TEST,
        limited_overs=False,
        default_scheduled_overs=None,
        max_team_innings=2,
    ),
}


def get_format_rules(format_: CricketFormat | str) -> FormatRules:
    """Return immutable rules for a supported cricket format."""
    return FORMAT_RULES[CricketFormat(format_)]


def limited_overs_balls_remaining(
    *,
    legal_balls: int,
    scheduled_overs: int,
    balls_per_over: int = 6,
) -> int:
    """Compute balls remaining for a limited-overs innings.

    Scheduled overs must come from match metadata because rain-reduced matches
    cannot safely use the format default.
    """
    if legal_balls < 0:
        raise ValueError("legal_balls cannot be negative")
    if scheduled_overs <= 0:
        raise ValueError("scheduled_overs must be positive")
    if balls_per_over <= 0:
        raise ValueError("balls_per_over must be positive")

    scheduled_balls = scheduled_overs * balls_per_over
    if legal_balls > scheduled_balls:
        raise ValueError("legal_balls cannot exceed the scheduled innings length")
    return scheduled_balls - legal_balls
