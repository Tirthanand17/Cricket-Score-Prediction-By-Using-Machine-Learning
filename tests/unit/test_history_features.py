import pandas as pd

from cricket_predictor.features.history import build_first_innings_historical_priors


def _data() -> tuple[pd.DataFrame, pd.DataFrame]:
    matches = pd.DataFrame(
        [
            {"match_id": "m1", "date": "2026-01-01", "format": "T20", "venue": "V1"},
            {"match_id": "m2", "date": "2026-01-02", "format": "T20", "venue": "V1"},
            {"match_id": "m3", "date": "2026-01-03", "format": "T20", "venue": "V1"},
        ]
    )
    innings = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "innings_no": 1,
                "batting_team": "A",
                "bowling_team": "B",
                "final_runs": 140,
                "super_over": False,
                "forfeited": False,
            },
            {
                "match_id": "m2",
                "innings_no": 1,
                "batting_team": "A",
                "bowling_team": "C",
                "final_runs": 160,
                "super_over": False,
                "forfeited": False,
            },
            {
                "match_id": "m3",
                "innings_no": 1,
                "batting_team": "A",
                "bowling_team": "B",
                "final_runs": 220,
                "super_over": False,
                "forfeited": False,
            },
        ]
    )
    return matches, innings


def test_future_score_does_not_change_earlier_prior() -> None:
    matches, innings = _data()
    before = build_first_innings_historical_priors(matches=matches, innings=innings)
    m2_before = before.loc[before["match_id"] == "m2", "batting_team_prior_score"].iloc[0]

    innings.loc[innings["match_id"] == "m3", "final_runs"] = 400
    after = build_first_innings_historical_priors(matches=matches, innings=innings)
    m2_after = after.loc[after["match_id"] == "m2", "batting_team_prior_score"].iloc[0]

    assert m2_before == m2_after


def test_same_day_matches_do_not_leak_into_each_other() -> None:
    matches, innings = _data()
    same_day_match = pd.DataFrame(
        [{"match_id": "m4", "date": "2026-01-02", "format": "T20", "venue": "V1"}]
    )
    same_day_innings = pd.DataFrame(
        [
            {
                "match_id": "m4",
                "innings_no": 1,
                "batting_team": "A",
                "bowling_team": "D",
                "final_runs": 300,
                "super_over": False,
                "forfeited": False,
            }
        ]
    )
    matches = pd.concat([matches, same_day_match], ignore_index=True)
    innings = pd.concat([innings, same_day_innings], ignore_index=True)

    priors = build_first_innings_historical_priors(matches=matches, innings=innings)
    m2 = priors.loc[priors["match_id"] == "m2"].iloc[0]
    m4 = priors.loc[priors["match_id"] == "m4"].iloc[0]

    assert m2["batting_team_prior_matches"] == 1
    assert m4["batting_team_prior_matches"] == 1
    assert m2["batting_team_prior_score"] == m4["batting_team_prior_score"]
