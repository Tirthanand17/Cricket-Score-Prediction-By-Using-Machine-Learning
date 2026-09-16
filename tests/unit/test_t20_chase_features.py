from __future__ import annotations

import pandas as pd

from cricket_predictor.features.t20_chase import (
    T20_CHASE_NUMERIC_FEATURES,
    build_t20_second_innings_features,
)


def _matches() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "match_id": "m1",
                "date": "2025-01-01",
                "format": "T20",
                "venue": "Ground",
                "competition": "Series",
                "season": "2025",
                "scheduled_balls": 120,
                "balls_per_over": 6,
            }
        ]
    )


def _innings(*, target_balls: int = 120) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "match_id": "m1",
                "innings_no": 2,
                "batting_team": "Beta",
                "bowling_team": "Alpha",
                "target_runs": 11,
                "target_balls": target_balls,
                "final_runs": 11,
                "final_wickets": 1,
                "legal_balls": 6,
                "super_over": False,
                "forfeited": False,
            }
        ]
    )


def _deliveries() -> pd.DataFrame:
    cumulative = [1, 3, 4, 6, 8, 11]
    batter_runs = [1, 2, 1, 2, 2, 3]
    return pd.DataFrame(
        [
            {
                "match_id": "m1",
                "innings_no": 2,
                "delivery_index": index,
                "legal_ball_no": index,
                "is_legal": True,
                "batting_team": "Beta",
                "bowling_team": "Alpha",
                "runs_total": runs,
                "runs_batter": runs,
                "cumulative_runs": total,
                "cumulative_wickets": 1 if index >= 4 else 0,
            }
            for index, (total, runs) in enumerate(
                zip(cumulative, batter_runs, strict=True),
                start=1,
            )
        ]
    )


def test_t20_chase_features_are_target_aware_and_remove_terminal_state() -> None:
    frame = build_t20_second_innings_features(
        matches=_matches(),
        innings=_innings(),
        deliveries=_deliveries(),
    )

    assert len(frame) == 5
    assert frame.iloc[0]["target_runs"] == 11.0
    assert frame.iloc[0]["runs_required"] == 10.0
    assert frame.iloc[0]["balls_remaining"] == 119.0
    assert frame.iloc[-1]["current_runs"] == 8.0
    assert frame.iloc[-1]["final_score"] == 11.0
    assert not frame[T20_CHASE_NUMERIC_FEATURES].isna().any().any()


def test_t20_chase_features_exclude_revised_target_length_by_default() -> None:
    frame = build_t20_second_innings_features(
        matches=_matches(),
        innings=_innings(target_balls=60),
        deliveries=_deliveries(),
    )

    assert frame.empty


def test_t20_chase_features_can_include_revised_target_for_research() -> None:
    innings = _innings(target_balls=60).copy()
    innings.loc[0, "legal_balls"] = 60
    innings.loc[0, "final_runs"] = 9
    innings.loc[0, "final_wickets"] = 10

    frame = build_t20_second_innings_features(
        matches=_matches(),
        innings=innings,
        deliveries=_deliveries(),
        standard_target_only=False,
    )

    assert not frame.empty
    assert frame.iloc[0]["balls_remaining"] == 59.0
