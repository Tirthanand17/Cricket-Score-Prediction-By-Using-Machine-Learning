import pandas as pd
import pytest

from cricket_predictor.validation.data_quality import DataQualityError, validate_normalized_frames


def _frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    matches = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "date": "2026-01-01",
                "format": "T20",
                "team_a": "A",
                "team_b": "B",
            }
        ]
    )
    innings = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "innings_no": 1,
                "final_runs": 160,
                "final_wickets": 6,
                "legal_balls": 120,
                "super_over": False,
            }
        ]
    )
    deliveries = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "innings_no": 1,
                "delivery_index": 1,
                "legal_ball_no": 1,
                "is_legal": True,
                "cumulative_runs": 1,
                "cumulative_wickets": 0,
            },
            {
                "match_id": "m1",
                "innings_no": 1,
                "delivery_index": 2,
                "legal_ball_no": 2,
                "is_legal": True,
                "cumulative_runs": 1,
                "cumulative_wickets": 0,
            },
        ]
    )
    return matches, innings, deliveries


def test_valid_frames_pass() -> None:
    matches, innings, deliveries = _frames()
    report = validate_normalized_frames(
        matches=matches, innings=innings, deliveries=deliveries
    )
    assert report.match_count == 1
    assert report.innings_count == 1
    assert report.delivery_count == 2


def test_duplicate_match_is_rejected() -> None:
    matches, innings, deliveries = _frames()
    matches = pd.concat([matches, matches], ignore_index=True)
    with pytest.raises(DataQualityError, match="duplicate match_id"):
        validate_normalized_frames(matches=matches, innings=innings, deliveries=deliveries)


def test_decreasing_score_is_rejected() -> None:
    matches, innings, deliveries = _frames()
    deliveries.loc[1, "cumulative_runs"] = 0
    with pytest.raises(DataQualityError, match="cumulative runs decreased"):
        validate_normalized_frames(matches=matches, innings=innings, deliveries=deliveries)
