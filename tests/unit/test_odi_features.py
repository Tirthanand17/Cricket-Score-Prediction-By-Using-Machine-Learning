import pandas as pd

from cricket_predictor.features.odi import build_odi_first_innings_features


def _match(match_id: str = "m1", scheduled_balls: int = 300) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "match_id": match_id,
                "date": "2026-01-01",
                "format": "ODI",
                "venue": "Ground",
                "competition": "Series",
                "season": "2026",
                "scheduled_balls": scheduled_balls,
                "balls_per_over": 6,
            }
        ]
    )


def _innings(
    match_id: str = "m1",
    *,
    legal_balls: int = 300,
    final_wickets: int = 6,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "match_id": match_id,
                "innings_no": 1,
                "batting_team": "A",
                "bowling_team": "B",
                "final_runs": 280,
                "final_wickets": final_wickets,
                "legal_balls": legal_balls,
                "super_over": False,
                "forfeited": False,
                "declared": False,
            }
        ]
    )


def _deliveries(match_id: str = "m1", balls: int = 300) -> pd.DataFrame:
    rows = []
    for ball in range(1, balls + 1):
        rows.append(
            {
                "match_id": match_id,
                "innings_no": 1,
                "delivery_index": ball,
                "legal_ball_no": ball,
                "is_legal": True,
                "batting_team": "A",
                "bowling_team": "B",
                "batter": "A Batter",
                "batter_id": "bat-a",
                "non_striker": "A Non Striker",
                "non_striker_id": "bat-b",
                "bowler": "B Bowler",
                "bowler_id": "bowl-b",
                "cumulative_runs": ball,
                "cumulative_wickets": 0,
                "runs_total": 1,
                "runs_batter": 1,
                "wides": 0,
                "byes": 0,
                "legbyes": 0,
                "penalty": 0,
            }
        )
    return pd.DataFrame(rows)


def test_odi_features_use_50_over_state_and_exclude_terminal_row() -> None:
    features = build_odi_first_innings_features(
        matches=_match(),
        innings=_innings(),
        deliveries=_deliveries(),
    )

    assert len(features) == 299
    assert features.iloc[0]["balls_remaining"] == 299
    assert features.iloc[-1]["legal_balls"] == 299
    assert features.loc[features["legal_balls"] == 12, "runs_last_12"].iloc[0] == 12
    assert features.loc[features["legal_balls"] == 30, "runs_last_30"].iloc[0] == 30
    assert features.loc[features["legal_balls"] == 60, "runs_last_60"].iloc[0] == 60
    assert features.loc[features["legal_balls"] == 60, "phase_code"].iloc[0] == 0.0
    assert features.loc[features["legal_balls"] == 61, "phase_code"].iloc[0] == 1.0
    assert features.loc[features["legal_balls"] == 241, "phase_code"].iloc[0] == 2.0
    assert features.iloc[0]["batter_prior_matches"] == 0.0
    assert features.iloc[0]["bowler_prior_matches"] == 0.0
    assert "final_score" in features.columns


def test_odi_features_conservatively_exclude_ambiguous_short_innings() -> None:
    features = build_odi_first_innings_features(
        matches=_match(),
        innings=_innings(legal_balls=240, final_wickets=6),
        deliveries=_deliveries(balls=240),
    )
    assert features.empty


def test_odi_features_keep_short_all_out_innings() -> None:
    deliveries = _deliveries(balls=240)
    deliveries.loc[deliveries.index[-1], "cumulative_wickets"] = 10
    features = build_odi_first_innings_features(
        matches=_match(),
        innings=_innings(legal_balls=240, final_wickets=10),
        deliveries=deliveries,
    )
    assert not features.empty
    assert features["legal_balls"].max() == 239


def test_odi_features_drop_bounded_post_schedule_miscount_states() -> None:
    features = build_odi_first_innings_features(
        matches=_match(),
        innings=_innings(legal_balls=301),
        deliveries=_deliveries(balls=301),
    )
    assert len(features) == 299
    assert features["legal_balls"].max() == 299
    assert (features["balls_remaining"] > 0).all()


def test_odi_features_fail_on_more_than_one_over_of_schedule_overrun() -> None:
    try:
        build_odi_first_innings_features(
            matches=_match(),
            innings=_innings(legal_balls=307),
            deliveries=_deliveries(balls=307),
        )
    except ValueError as exc:
        assert "more than one over" in str(exc)
    else:
        raise AssertionError("large ODI schedule overruns must fail closed")
