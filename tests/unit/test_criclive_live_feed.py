from __future__ import annotations

import pytest

from cricket_predictor.live_feed.criclive import CricLiveClient, CricLiveProviderError


def _live_match(*, match_id: str = "m1", format_: str = "ODI") -> dict[str, object]:
    return {
        "id": match_id,
        "format": format_,
        "status": "live",
        "team1": "Zimbabwe",
        "team2": "Australia",
        "venue": "Harare Sports Club",
    }


def test_criclive_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CRICLIVE_API_KEY", raising=False)
    with pytest.raises(CricLiveProviderError, match="CRICLIVE_API_KEY"):
        CricLiveClient()


def test_criclive_normalizes_supported_live_match(monkeypatch: pytest.MonkeyPatch) -> None:
    client = CricLiveClient(api_key="test")
    monkeypatch.setattr(client, "_request", lambda path: {"data": [_live_match()]})

    matches = client.list_live_fixtures()

    assert len(matches) == 1
    assert matches[0]["fixture_id"] == "criclive:m1"
    assert matches[0]["format"] == "ODI"
    assert matches[0]["local_team"] == "Zimbabwe"
    assert matches[0]["visitor_team"] == "Australia"
    assert client.last_live_diagnostics["reason"] == "ready"


def test_criclive_accepts_nested_matches_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    client = CricLiveClient(api_key="test")
    monkeypatch.setattr(
        client,
        "_request",
        lambda path: {"data": {"matches": [_live_match(format_="T20I")]}}
    )

    matches = client.list_live_fixtures()

    assert len(matches) == 1
    assert matches[0]["format"] == "T20"


def test_criclive_filters_terminal_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    client = CricLiveClient(api_key="test")
    ended = _live_match()
    ended["status"] = "Australia won by 4 wickets"
    monkeypatch.setattr(client, "_request", lambda path: {"data": [ended]})

    matches = client.list_live_fixtures()

    assert matches == []
    assert client.last_live_diagnostics["live_candidate_count"] == 0


def test_criclive_skips_unknown_format(monkeypatch: pytest.MonkeyPatch) -> None:
    client = CricLiveClient(api_key="test")
    monkeypatch.setattr(
        client,
        "_request",
        lambda path: {"data": [_live_match(format_="The Hundred")]},
    )

    matches = client.list_live_fixtures()

    assert matches == []
    assert client.last_live_diagnostics["unsupported_fixture_count"] == 1
