from cricket_predictor.ingestion.cricsheet import CRICSHEET_ARCHIVES, parse_match


def _sample_match() -> dict:
    return {
        "meta": {"data_version": "1.1.0", "revision": 1},
        "info": {
            "balls_per_over": 6,
            "city": "Sample City",
            "dates": ["2026-01-01"],
            "event": {"name": "Sample T20"},
            "gender": "male",
            "match_type": "IT20",
            "overs": 20,
            "registry": {
                "people": {
                    "Batter A": "player-a",
                    "Batter B": "player-b",
                    "Bowler A": "player-c",
                }
            },
            "season": 2026,
            "team_type": "international",
            "teams": ["Team A", "Team B"],
            "toss": {"decision": "bat", "winner": "Team A"},
            "venue": "Sample Ground",
            "outcome": {"winner": "Team A"},
        },
        "innings": [
            {
                "team": "Team A",
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "actual_delivery": "0.1",
                                "batter": "Batter A",
                                "bowler": "Bowler A",
                                "non_striker": "Batter B",
                                "runs": {"batter": 1, "extras": 0, "total": 1},
                            },
                            {
                                "actual_delivery": "0.2",
                                "batter": "Batter B",
                                "bowler": "Bowler A",
                                "non_striker": "Batter A",
                                "extras": {"wides": 1},
                                "runs": {"batter": 0, "extras": 1, "total": 1},
                            },
                            {
                                "actual_delivery": "0.2",
                                "batter": "Batter B",
                                "bowler": "Bowler A",
                                "non_striker": "Batter A",
                                "runs": {"batter": 0, "extras": 0, "total": 0},
                                "wickets": [
                                    {"kind": "bowled", "player_out": "Batter B"}
                                ],
                            },
                        ],
                    }
                ],
            }
        ],
    }


def test_parser_normalizes_match_innings_and_deliveries() -> None:
    parsed = parse_match(_sample_match(), match_id="sample-1")

    assert parsed.match["format"] == "IT20"
    assert parsed.match["scheduled_balls"] == 120
    assert parsed.match["winner"] == "Team A"
    assert parsed.match["date"] == "2026-01-01"
    assert parsed.match["date_end"] == "2026-01-01"
    assert parsed.match["match_days_recorded"] == 1
    assert len(parsed.innings) == 1
    assert len(parsed.deliveries) == 3

    innings = parsed.innings[0]
    assert innings["final_runs"] == 2
    assert innings["final_wickets"] == 1
    assert innings["legal_balls"] == 2

    first, wide, wicket = parsed.deliveries
    assert first["batter_id"] == "player-a"
    assert first["is_legal"] is True
    assert wide["is_legal"] is False
    assert wide["legal_ball_no"] == 1
    assert wicket["is_legal"] is True
    assert wicket["legal_ball_no"] == 2
    assert wicket["wickets_on_delivery"] == 1


def test_parser_converts_revised_target_overs_to_balls() -> None:
    payload = _sample_match()
    payload["innings"].append(
        {
            "team": "Team B",
            "target": {"runs": 80, "overs": 10.3},
            "overs": [],
        }
    )
    parsed = parse_match(payload, match_id="reduced")
    assert parsed.innings[1]["target_balls"] == 63


def test_parser_normalizes_multiday_test_and_declared_innings() -> None:
    payload = _sample_match()
    payload["info"]["match_type"] = "Test"
    payload["info"]["event"]["name"] = "Sample Test"
    payload["info"]["dates"] = [
        "2026-01-01",
        "2026-01-02",
        "2026-01-03",
        "2026-01-04",
        "2026-01-05",
    ]
    payload["info"].pop("overs")
    payload["innings"][0]["declared"] = True

    parsed = parse_match(payload, match_id="sample-test")

    assert CRICSHEET_ARCHIVES["test"].endswith("/tests_json.zip")
    assert parsed.match["format"] == "Test"
    assert parsed.match["date"] == "2026-01-01"
    assert parsed.match["date_end"] == "2026-01-05"
    assert parsed.match["match_days_recorded"] == 5
    assert parsed.match["scheduled_overs"] is None
    assert parsed.match["scheduled_balls"] is None
    assert parsed.innings[0]["declared"] is True
