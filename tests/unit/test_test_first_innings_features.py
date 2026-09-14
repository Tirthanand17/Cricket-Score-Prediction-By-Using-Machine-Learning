import pandas as pd

from cricket_predictor.features.test_first_innings import (
    TEST_NUMERIC_FEATURES,
    build_test_first_innings_checkpoint_features,
)


def _matches() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "match_id": "old",
                "date": "2020-01-01",
                "format": "Test",
                "venue": "Ground A",
                "competition": "Series",
                "season": "2020",
                "balls_per_over": 6,
            },
            {
                "match_id": "current",
                "date": "2021-01-01",
                "format": "Test",
                "venue": "Ground A",
                "competition": "Series",
                "season": "2021",
                "balls_per_over": 6,
            },
        ]
    )


def _innings() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "match_id": "old",
                "innings_no": 1,
                "batting_team": "Team A",
                "bowling_team": "Team B",
                "final_runs": 300,
                "final_wickets": 10,
                "legal_balls": 180,
                "super_over": False,
                "forfeited": False,
                "declared": False,
            },
            {
                "match_id": "current",
                "innings_no": 1,
                "batting_team": "Team A",
                "bowling_team": "Team B",
                "final_runs": 420,
                "final_wickets": 6,
                "legal_balls": 250,
                "super_over": False,
                "forfeited": False,
                "declared": True,
            },
        ]
    )


def _deliveries() -> pd.DataFrame:
    rows = []
    for match_id, balls in (("old", 180), ("current", 250)):
        runs = 0
        wickets = 0
        for ball in range(1, balls + 1):
            score = 1 if ball % 3 else 4
            runs += score
            if ball in {50, 100, 150, 200}:
                wickets += 1
            rows.append(
                {
                    "match_id": match_id,
                    "innings_no": 1,
                    "delivery_index": ball,
                    "legal_ball_no": ball,
                    "is_legal": True,
                    "batting_team": "Team A",
                    "bowling_team": "Team B",
                    "cumulative_runs": runs,
                    "cumulative_wickets": wickets,
                    "runs_total": score,
                    "runs_batter": score,
                }
            )
    return pd.DataFrame(rows)


def test_test_features_use_only_non_terminal_fixed_checkpoints() -> None:
    frame = build_test_first_innings_checkpoint_features(
        matches=_matches(),
        innings=_innings(),
        deliveries=_deliveries(),
    )

    current = frame[frame["match_id"] == "current"]
    assert current["checkpoint"].tolist() == ["after_20_overs", "after_40_overs"]
    assert current["legal_balls"].tolist() == [120.0, 240.0]
    assert current["terminal_reason"].tolist() == ["declared", "declared"]
    assert current["final_score"].tolist() == [420.0, 420.0]


def test_test_feature_contract_has_no_future_terminal_or_fixed_length_predictors() -> None:
    forbidden = {"balls_remaining", "declared", "terminal_reason", "final_score"}
    assert forbidden.isdisjoint(TEST_NUMERIC_FEATURES)


def test_test_history_uses_only_prior_dates() -> None:
    frame = build_test_first_innings_checkpoint_features(
        matches=_matches(),
        innings=_innings(),
        deliveries=_deliveries(),
    )
    current = frame[frame["match_id"] == "current"].iloc[0]
    assert current["global_prior_score"] == 300.0
    assert current["batting_team_prior_matches"] == 1.0
