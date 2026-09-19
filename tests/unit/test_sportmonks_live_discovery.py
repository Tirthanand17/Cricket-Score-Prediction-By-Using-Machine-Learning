from __future__ import annotations

from typing import Any

import pytest

from cricket_predictor.live_feed.sportmonks import (
    SportmonksClient,
    SportmonksProviderError,
)


def _live_fixture(*, fixture_id: int = 1, type_: str | None = "T20I") -> dict[str, Any]:
    fixture: dict[str, Any] = {
        "id": fixture_id,
        "status": "1st Innings",
        "starting_at": "2026-09-17T14:00:00Z",
        "localteam": {"name": "India"},
        "visitorteam": {"name": "Afghanistan"},
        "venue": {"name": "Arun Jaitley Stadium"},
    }
    if type_ is not None:
        fixture["type"] = type_
    return fixture


def test_live_discovery_uses_in_play_endpoint_first(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SportmonksClient(token="test-token")
    calls: list[str] = []

    def fake_collection(path: str, *, include: str) -> tuple[list[dict[str, Any]], int]:
        calls.append(path)
        assert "league" in include
        return [_live_fixture()], 1

    monkeypatch.setattr(client, "_get_collection", fake_collection)

    matches = client.list_live_fixtures()

    assert calls == ["/livescores/now"]
    assert len(matches) == 1
    assert matches[0]["format"] == "T20"
    assert matches[0]["local_team"] == "India"
    assert client.last_live_diagnostics["reason"] == "ready"


def test_live_discovery_falls_back_to_daily_and_filters_not_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = SportmonksClient(token="test-token")
    calls: list[str] = []
    not_started = _live_fixture(fixture_id=10)
    not_started["status"] = "NS"
    live = _live_fixture(fixture_id=11)

    def fake_collection(path: str, *, include: str) -> tuple[list[dict[str, Any]], int]:
        calls.append(path)
        if path == "/livescores/now":
            return [], 1
        return [not_started, live], 1

    monkeypatch.setattr(client, "_get_collection", fake_collection)

    matches = client.list_live_fixtures()

    assert calls == ["/livescores/now", "/livescores"]
    assert [item["fixture_id"] for item in matches] == ["11"]
    assert client.last_live_diagnostics["raw_fixture_count"] == 2
    assert client.last_live_diagnostics["live_candidate_count"] == 1


def test_live_discovery_falls_back_when_now_endpoint_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = SportmonksClient(token="test-token")
    calls: list[str] = []

    def fake_collection(path: str, *, include: str) -> tuple[list[dict[str, Any]], int]:
        calls.append(path)
        if path == "/livescores/now":
            raise SportmonksProviderError("live provider returned HTTP 502")
        return [_live_fixture(fixture_id=21)], 1

    monkeypatch.setattr(client, "_get_collection", fake_collection)

    matches = client.list_live_fixtures()

    assert calls == ["/livescores/now", "/livescores"]
    assert [item["fixture_id"] for item in matches] == ["21"]
    assert client.last_live_diagnostics["reason"] == "ready"
    assert client.last_live_diagnostics["path_errors"] == {
        "/livescores/now": "live provider returned HTTP 502"
    }


def test_live_discovery_raises_only_after_all_endpoints_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = SportmonksClient(token="test-token")
    calls: list[str] = []

    def fake_collection(path: str, *, include: str) -> tuple[list[dict[str, Any]], int]:
        calls.append(path)
        raise SportmonksProviderError("live provider returned HTTP 502")

    monkeypatch.setattr(client, "_get_collection", fake_collection)

    with pytest.raises(
        SportmonksProviderError,
        match="live provider discovery failed for all endpoints",
    ):
        client.list_live_fixtures()

    assert calls == ["/livescores/now", "/livescores"]
    assert client.last_live_diagnostics["reason"] == "provider_request_failed"
    assert set(client.last_live_diagnostics["path_errors"]) == {
        "/livescores/now",
        "/livescores",
    }


def test_live_discovery_accepts_league_code_when_fixture_type_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = SportmonksClient(token="test-token")
    fixture = _live_fixture(type_=None)
    fixture["league"] = {"code": "T20I", "name": "Twenty20 International"}

    monkeypatch.setattr(
        client,
        "_get_collection",
        lambda path, *, include: ([fixture], 1),
    )

    matches = client.list_live_fixtures()

    assert len(matches) == 1
    assert matches[0]["format"] == "T20"


def test_live_collection_follows_provider_pagination(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SportmonksClient(token="test-token")
    pages: list[int | None] = []

    def fake_payload(path: str, *, include: str, page: int | None = None) -> object:
        pages.append(page)
        fixture = _live_fixture(fixture_id=page or 1)
        return {
            "data": [fixture],
            "meta": {
                "pagination": {
                    "current_page": page,
                    "total_pages": 2,
                }
            },
        }

    monkeypatch.setattr(client, "_request_payload", fake_payload)

    fixtures, pages_fetched = client._get_collection("/livescores/now", include="league")

    assert pages == [1, 2]
    assert pages_fetched == 2
    assert [item["id"] for item in fixtures] == [1, 2]
