import pandas as pd

from cricket_predictor.features.t20 import build_t20_first_innings_features


def test_t20_features_are_state_only_and_terminal_row_is_excluded() -> None:
    matches = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "date": "2026-01-01",
                "format": "T20",
                "venue": "Ground",
                "competition": "League",
                "season": "2026",
                "scheduled_balls": 120,
                "balls_per_over": 6,
            }
        ]
    )
    innings = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "innings_no": 1,
                "batting_team": "A",
                "bowling_team": "B",
                "final_runs": 180,
                "final_wickets": 6,
                "legal_balls": 120,
                "super_over": False,
                "forfeited": False,
            }
        ]
    )
    rows = []
    for ball in range(1, 121):
        rows.append(
            {
                "match_id": "m1",
                "innings_no": 1,
                "delivery_index": ball,
                "legal_ball_no": ball,
                "is_legal": True,
                "batting_team": "A",
                "bowling_team": "B",
                "cumulative_runs": ball,
                "cumulative_wickets": 0,
                "runs_total": 1,
                "runs_batter": 1,
            }
        )
    deliveries = pd.DataFrame(rows)

    features = build_t20_first_innings_features(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
    )

    assert len(features) == 119
    assert features.iloc[0]["balls_remaining"] == 119
    assert features.iloc[-1]["legal_balls"] == 119
    assert features.loc[features["legal_balls"] == 6, "runs_last_6"].iloc[0] == 6
    assert features.loc[features["legal_balls"] == 12, "runs_last_12"].iloc[0] == 12
    assert "final_score" in features.columns
