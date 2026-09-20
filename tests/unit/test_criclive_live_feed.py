from __future__ import annotations

import pytest

from cricket_predictor.live_feed.criclive import CricLiveClient, CricLiveProviderError


def _live_match(*, match_id: str = "m1", format_: str = "ODI") -> dict[str, object]:
    return {
        "id": match_id,
        "format": format_,
        "status": "In Progress",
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


@pytest.mark.parametrize(
    "terminal_status",
    [
        "Australia won by 4 wickets",
        "INDW won",
        "SLW won",
        "Match drawn",
        "No result",
    ],
)
def test_criclive_filters_terminal_matches(
    monkeypatch: pytest.MonkeyPatch,
    terminal_status: str,
) -> None:
    client = CricLiveClient(api_key="test")
    ended = _live_match()
    ended["status"] = terminal_status
    monkeypatch.setattr(client, "_request", lambda path: {"data": [ended]})

    matches = client.list_live_fixtures()

    assert matches == []
    assert client.last_live_diagnostics["live_candidate_count"] == 0


@pytest.mark.parametrize("future_status", ["Preview", "Scheduled", "Not Started"])
def test_criclive_filters_future_matches(
    monkeypatch: pytest.MonkeyPatch,
    future_status: str,
) -> None:
    client = CricLiveClient(api_key="test")
    future = _live_match()
    future["status"] = future_status
    monkeypatch.setattr(client, "_request", lambda path: {"data": [future]})

    assert client.list_live_fixtures() == []


def test_criclive_accepts_alternate_team_name_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = CricLiveClient(api_key="test")
    match = _live_match()
    match.pop("team1")
    match.pop("team2")
    match["team1_name"] = "Zimbabwe"
    match["team2_name"] = "Australia"
    monkeypatch.setattr(client, "_request", lambda path: {"data": [match]})

    matches = client.list_live_fixtures()

    assert matches[0]["local_team"] == "Zimbabwe"
    assert matches[0]["visitor_team"] == "Australia"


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


def test_criclive_detail_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    client = CricLiveClient(api_key="test")
    paths: list[str] = []

    def fake_request(path: str) -> object:
        paths.append(path)
        return {"ok": True}

    monkeypatch.setattr(client, "_request", fake_request)

    assert client.get_scorecard("criclive:152753") == {"ok": True}
    assert client.get_commentary("criclive:152753") == {"ok": True}
    assert paths == [
        "/api/v1/cricket/match/152753/scorecard",
        "/api/v1/cricket/match/152753/commentary",
    ]
