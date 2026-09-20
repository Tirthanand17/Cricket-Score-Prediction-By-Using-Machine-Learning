from __future__ import annotations

from datetime import UTC, datetime, timedelta

from cricket_predictor.live_feed.criclive import CricLiveProviderError
from cricket_predictor.live_feed.criclive_discovery import CricLiveDiscoveryCache


class _FakeClient:
    def __init__(self) -> None:
        self.calls = 0

    def list_live_fixtures(self) -> list[dict[str, object]]:
        self.calls += 1
        return [
            {
                "fixture_id": "criclive:152753",
                "provider": "criclive",
                "provider_fixture_id": "152753",
                "format": "ODI",
                "local_team": "Zimbabwe",
                "visitor_team": "Australia",
                "status": "In Progress",
            }
        ]


class _RateLimitedClient:
    def __init__(self) -> None:
        self.calls = 0

    def list_live_fixtures(self) -> list[dict[str, object]]:
        self.calls += 1
        raise CricLiveProviderError("CricLive returned HTTP 429", status_code=429)


def test_discovery_cache_reuses_fresh_result(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CRICLIVE_DISCOVERY_TTL_SECONDS", "900")
    cache = CricLiveDiscoveryCache(tmp_path / "fixtures.json")
    client = _FakeClient()
    now = datetime(2026, 9, 20, 10, 0, tzinfo=UTC)

    first = cache.get(client, now=now)
    second = cache.get(client, now=now + timedelta(seconds=60))

    assert first["status"] == "updated"
    assert second["status"] == "cached"
    assert len(second["matches"]) == 1
    assert client.calls == 1


def test_discovery_refreshes_after_ttl(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CRICLIVE_DISCOVERY_TTL_SECONDS", "900")
    cache = CricLiveDiscoveryCache(tmp_path / "fixtures.json")
    client = _FakeClient()
    now = datetime(2026, 9, 20, 10, 0, tzinfo=UTC)

    cache.get(client, now=now)
    state = cache.get(client, now=now + timedelta(seconds=901))

    assert state["status"] == "updated"
    assert client.calls == 2


def test_discovery_429_sets_cooldown_and_prevents_repeat_call(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("CRICLIVE_429_COOLDOWN_SECONDS", "3600")
    cache = CricLiveDiscoveryCache(tmp_path / "fixtures.json")
    client = _RateLimitedClient()
    now = datetime(2026, 9, 20, 10, 0, tzinfo=UTC)

    first = cache.get(client, now=now)
    second = cache.get(client, now=now + timedelta(seconds=30))

    assert first["status"] == "rate_limited"
    assert second["status"] == "cooldown"
    assert client.calls == 1
