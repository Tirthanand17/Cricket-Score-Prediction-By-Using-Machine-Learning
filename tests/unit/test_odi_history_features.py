import pandas as pd

from cricket_predictor.features.history import build_first_innings_historical_priors


def test_odi_priors_ignore_t20_scores_and_use_odi_cold_start() -> None:
    matches = pd.DataFrame(
        [
            {"match_id": "odi1", "date": "2026-01-01", "format": "ODI", "venue": "V1"},
            {"match_id": "t20", "date": "2026-01-02", "format": "T20", "venue": "V1"},
            {"match_id": "odi2", "date": "2026-01-03", "format": "ODI", "venue": "V1"},
        ]
    )
    innings = pd.DataFrame(
        [
            {
                "match_id": "odi1",
                "innings_no": 1,
                "batting_team": "A",
                "bowling_team": "B",
                "final_runs": 250,
                "super_over": False,
                "forfeited": False,
            },
            {
                "match_id": "t20",
                "innings_no": 1,
                "batting_team": "A",
                "bowling_team": "B",
                "final_runs": 500,
                "super_over": False,
                "forfeited": False,
            },
            {
                "match_id": "odi2",
                "innings_no": 1,
                "batting_team": "A",
                "bowling_team": "C",
                "final_runs": 275,
                "super_over": False,
                "forfeited": False,
            },
        ]
    )

    priors = build_first_innings_historical_priors(
        matches=matches,
        innings=innings,
        allowed_formats=("ODI",),
        cold_start_score=250.0,
    )

    first = priors.loc[priors["match_id"] == "odi1"].iloc[0]
    second = priors.loc[priors["match_id"] == "odi2"].iloc[0]
    assert first["global_prior_score"] == 250.0
    assert second["global_prior_score"] == 250.0
    assert second["batting_team_prior_matches"] == 1
