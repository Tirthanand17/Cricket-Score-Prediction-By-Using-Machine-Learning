from __future__ import annotations

import pytest

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.live_feed.sportmonks import (
    SportmonksClient,
    SportmonksProviderError,
)


def _fixture() -> dict[str, object]:
    return {
        "id": 77,
        "type": "T20I",
        "starting_at": "2026-09-16T14:00:00.000000Z",
        "localteam_id": 1,
        "visitorteam_id": 2,
        "localteam": {"id": 1, "name": "Alpha"},
        "visitorteam": {"id": 2, "name": "Beta"},
        "venue": {"id": 9, "name": "Central Ground"},
        "lineup": [
            {"id": 10, "fullname": "A Batter"},
            {"id": 11, "fullname": "B Batter"},
            {"id": 20, "fullname": "C Bowler"},
        ],
        "balls": [
            {
                "id": 1,
                "scoreboard": "S1",
                "team_id": 1,
                "batsman_id": 10,
                "bowler_id": 20,
                "batsman_one_on_creeze_id": 10,
                "batsman_two_on_creeze_id": 11,
                "score": {"name": "1 Run", "runs": 1, "is_wicket": False},
            },
            {
                "id": 2,
                "scoreboard": "S1",
                "team_id": 1,
                "batsman_id": 10,
                "bowler_id": 20,
                "score": {"name": "2 Wides", "runs": 2, "is_wicket": False},
            },
            {
                "id": 3,
                "scoreboard": "S1",
                "team_id": 1,
                "batsman_id": 10,
                "bowler_id": 20,
                "score": {
                    "name": "No Ball",
                    "runs": 2,
                    "noball": 1,
                    "is_wicket": False,
                },
            },
            {
                "id": 4,
                "scoreboard": "S1",
                "team_id": 1,
                "batsman_id": 10,
                "bowler_id": 20,
                "batsman_one_on_creeze_id": 10,
                "batsman_two_on_creeze_id": 11,
                "batsman": {"id": 10, "fullname": "A Batter"},
                "bowler": {"id": 20, "fullname": "C Bowler"},
                "score": {"name": "Wicket", "runs": 0, "is_wicket": True, "out": True},
            },
            {
                "id": 5,
                "scoreboard": "S1",
                "team_id": 1,
                "batsman_id": 10,
                "bowler_id": 20,
                "score": {"name": "1 Wide", "runs": 1, "is_wicket": False},
            },
        ],
    }


def test_normalizes_live_first_innings_and_trims_trailing_illegal_ball() -> None:
    client = SportmonksClient(token="test-token")
    snapshot = client.normalized_snapshot(_fixture())

    assert snapshot.format == CricketFormat.T20
    assert snapshot.provider_fixture_id == "77"
    assert snapshot.batting_team == "Alpha"
    assert snapshot.bowling_team == "Beta"
    assert snapshot.venue == "Central Ground"
    assert snapshot.scheduled_overs == 20
    assert len(snapshot.deliveries) == 4
    assert sum(item.is_legal for item in snapshot.deliveries) == 2
    assert sum(item.runs_total for item in snapshot.deliveries) == 5
    assert sum(item.wickets for item in snapshot.deliveries) == 1
    assert snapshot.batter_name == "A Batter"
    assert snapshot.non_striker_name == "B Batter"
    assert snapshot.bowler_name == "C Bowler"


def test_rejects_unsupported_live_match_format() -> None:
    fixture = _fixture()
    fixture["type"] = "T10"
    client = SportmonksClient(token="test-token")

    with pytest.raises(SportmonksProviderError, match="format"):
        client.normalized_snapshot(fixture)


def test_requires_server_side_api_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPORTMONKS_API_TOKEN", raising=False)
    with pytest.raises(SportmonksProviderError, match="SPORTMONKS_API_TOKEN"):
        SportmonksClient()
