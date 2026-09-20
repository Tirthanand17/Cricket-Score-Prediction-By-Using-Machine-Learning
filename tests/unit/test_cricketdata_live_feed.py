from __future__ import annotations

from typing import Any

import pytest

from cricket_predictor.live_feed.cricketdata import (
    CricketDataClient,
    CricketDataProviderError,
)


def _match(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": "match-1",
        "name": "Zimbabwe vs Australia",
        "matchType": "odi",
        "status": "Australia opt to bowl",
        "venue": "Harare Sports Club",
        "dateTimeGMT": "2026-09-20T07:30:00Z",
        "teams": ["Zimbabwe", "Australia"],
        "matchStarted": True,
        "matchEnded": False,
        "score": [{"r": 42, "w": 1, "o": 8.2, "inning": "Zimbabwe Inning 1"}],
    }
    payload.update(overrides)
    return payload


def test_live_discovery_normalizes_supported_match(monkeypatch: pytest.MonkeyPatch) -> None:
    client = CricketDataClient(api_key="test-key")
    monkeypatch.setattr(client, "current_matches", lambda: [_match()])

    matches = client.list_live_fixtures()

    assert len(matches) == 1
    assert matches[0]["fixture_id"] == "cricketdata:match-1"
    assert matches[0]["provider"] == "cricketdata"
    assert matches[0]["format"] == "ODI"
    assert matches[0]["local_team"] == "Zimbabwe"
    assert matches[0]["visitor_team"] == "Australia"
    assert client.last_live_diagnostics["reason"] == "ready"


def test_discovery_rejects_completed_match(monkeypatch: pytest.MonkeyPatch) -> None:
    client = CricketDataClient(api_key="test-key")
    monkeypatch.setattr(
        client,
        "current_matches",
        lambda: [_match(matchEnded=True, status="Australia won by 5 wickets")],
    )

    assert client.list_live_fixtures() == []
    assert client.last_live_diagnostics["live_candidate_count"] == 0


def test_discovery_skips_unsupported_format(monkeypatch: pytest.MonkeyPatch) -> None:
    client = CricketDataClient(api_key="test-key")
    monkeypatch.setattr(client, "current_matches", lambda: [_match(matchType="t10")])

    assert client.list_live_fixtures() == []
    assert client.last_live_diagnostics["unsupported_fixture_count"] == 1


def test_scorecard_uses_match_id(monkeypatch: pytest.MonkeyPatch) -> None:
    client = CricketDataClient(api_key="test-key")
    observed: dict[str, object] = {}

    def fake_request(path: str, *, params: dict[str, object] | None = None) -> object:
        observed["path"] = path
        observed["params"] = params
        return {"status": "success", "data": {"id": "match-1", "scorecard": []}}

    monkeypatch.setattr(client, "_request", fake_request)

    data = client.get_scorecard("cricketdata:match-1")

    assert data["id"] == "match-1"
    assert observed["path"] == "/match_scorecard"
    assert observed["params"] == {"id": "match-1", "offset": 0}


def test_missing_key_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CRICKETDATA_API_KEY", raising=False)
    with pytest.raises(CricketDataProviderError, match="CRICKETDATA_API_KEY"):
        CricketDataClient(api_key="")
