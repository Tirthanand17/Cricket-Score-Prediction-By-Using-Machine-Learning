import pandas as pd

from cricket_predictor.features.odi_player_history import (
    build_odi_delivery_player_priors,
)


def _matches() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"match_id": "m1", "date": "2020-01-01", "format": "ODI"},
            {"match_id": "m2", "date": "2020-01-01", "format": "ODI"},
            {"match_id": "m3", "date": "2020-01-02", "format": "ODI"},
        ]
    )


def _innings() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "match_id": match_id,
                "innings_no": 1,
                "super_over": False,
                "forfeited": False,
            }
            for match_id in ("m1", "m2", "m3")
        ]
    )


def _deliveries() -> pd.DataFrame:
    rows = []
    for match_id, runs in (("m1", 4), ("m2", 0), ("m3", 1)):
        rows.append(
            {
                "match_id": match_id,
                "innings_no": 1,
                "delivery_index": 1,
                "batter": "Batter",
                "batter_id": "bat-1",
                "non_striker": "Partner",
                "non_striker_id": "bat-2",
                "bowler": "Bowler",
                "bowler_id": "bowl-1",
                "runs_batter": runs,
                "runs_total": runs,
                "wides": 0,
                "byes": 0,
                "legbyes": 0,
                "penalty": 0,
                "is_legal": True,
            }
        )
    return pd.DataFrame(rows)


def test_odi_player_priors_exclude_same_date_and_use_earlier_dates() -> None:
    priors = build_odi_delivery_player_priors(
        matches=_matches(),
        innings=_innings(),
        deliveries=_deliveries(),
        batting_prior_strength=0.0,
        bowling_prior_strength=0.0,
        cold_start_rate=0.75,
    ).set_index("match_id")

    assert priors.loc["m1", "batter_prior_matches"] == 0.0
    assert priors.loc["m2", "batter_prior_matches"] == 0.0
    assert priors.loc["m1", "batter_prior_runs_per_nonwide_delivery"] == 0.75
    assert priors.loc["m2", "batter_prior_runs_per_nonwide_delivery"] == 0.75

    assert priors.loc["m3", "batter_prior_matches"] == 2.0
    assert priors.loc["m3", "batter_prior_nonwide_deliveries"] == 2.0
    assert priors.loc["m3", "batter_prior_runs_per_nonwide_delivery"] == 2.0
    assert priors.loc["m3", "bowler_prior_matches"] == 2.0
    assert priors.loc["m3", "bowler_prior_legal_balls"] == 2.0
    assert priors.loc["m3", "bowler_prior_conceded_per_legal_ball"] == 2.0


def test_odi_player_priors_cold_start_unseen_non_striker_from_prior_global() -> None:
    priors = build_odi_delivery_player_priors(
        matches=_matches(),
        innings=_innings(),
        deliveries=_deliveries(),
        batting_prior_strength=0.0,
        bowling_prior_strength=0.0,
        cold_start_rate=0.75,
    ).set_index("match_id")

    assert priors.loc["m3", "non_striker_prior_matches"] == 0.0
    assert priors.loc["m3", "non_striker_prior_nonwide_deliveries"] == 0.0
    assert priors.loc["m3", "non_striker_prior_runs_per_nonwide_delivery"] == 2.0


def test_odi_non_striker_uses_earlier_history_without_batting_on_current_date() -> None:
    matches = pd.DataFrame(
        [
            {"match_id": "x1", "date": "2020-01-01", "format": "ODI"},
            {"match_id": "x2", "date": "2020-01-03", "format": "ODI"},
        ]
    )
    innings = pd.DataFrame(
        [
            {
                "match_id": match_id,
                "innings_no": 1,
                "super_over": False,
                "forfeited": False,
            }
            for match_id in ("x1", "x2")
        ]
    )
    deliveries = pd.DataFrame(
        [
            {
                "match_id": "x1",
                "innings_no": 1,
                "delivery_index": 1,
                "batter": "Partner",
                "batter_id": "bat-2",
                "non_striker": "Old Partner",
                "non_striker_id": "bat-9",
                "bowler": "Bowler One",
                "bowler_id": "bowl-1",
                "runs_batter": 6,
                "runs_total": 6,
                "wides": 0,
                "byes": 0,
                "legbyes": 0,
                "penalty": 0,
                "is_legal": True,
            },
            {
                "match_id": "x2",
                "innings_no": 1,
                "delivery_index": 1,
                "batter": "Other Batter",
                "batter_id": "bat-3",
                "non_striker": "Partner",
                "non_striker_id": "bat-2",
                "bowler": "Bowler Two",
                "bowler_id": "bowl-2",
                "runs_batter": 1,
                "runs_total": 1,
                "wides": 0,
                "byes": 0,
                "legbyes": 0,
                "penalty": 0,
                "is_legal": True,
            },
        ]
    )

    priors = build_odi_delivery_player_priors(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
        batting_prior_strength=0.0,
        bowling_prior_strength=0.0,
        cold_start_rate=0.75,
    ).set_index("match_id")

    assert priors.loc["x2", "non_striker_prior_matches"] == 1.0
    assert priors.loc["x2", "non_striker_prior_nonwide_deliveries"] == 1.0
    assert priors.loc["x2", "non_striker_prior_runs_per_nonwide_delivery"] == 6.0
