from __future__ import annotations

from datetime import UTC, datetime, timedelta

from cricket_predictor.live_feed.criclive import CricLiveProviderError
from cricket_predictor.live_feed.criclive_history import (
    CricLiveCommentaryCache,
    commentary_coverage,
    normalized_recent_deliveries,
    parse_commentary_delivery,
)


def _item(timestamp: int, metric: float, text: str, innings_id: int = 1) -> dict[str, object]:
    return {
        "timestamp": timestamp,
        "ball_metric": metric,
        "text": text,
        "innings_id": innings_id,
    }


def test_parser_skips_non_delivery_review() -> None:
    item = _item(1, 37.2, "<b>Review taken for a caught behind against Raza!</b>")
    assert parse_commentary_delivery(item, sequence=1) is None


def test_parser_handles_legal_run_and_wide() -> None:
    run = parse_commentary_delivery(
        _item(1, 37.1, "Spencer Johnson to Ervine, 1 run, clipped to point"),
        sequence=1,
    )
    wide = parse_commentary_delivery(
        _item(2, 37.2, "Spencer Johnson to Sikandar Raza, <b>wide</b>, down leg"),
        sequence=2,
    )

    assert run is not None
    assert run.runs_total == 1
    assert run.runs_batter == 1
    assert run.is_legal is True
    assert wide is not None
    assert wide.runs_total == 1
    assert wide.runs_batter == 0
    assert wide.is_legal is False


def test_recent_deliveries_are_chronological_and_deduplicated() -> None:
    records = [
        _item(3, 10.3, "Bowler to Batter, no run, defended"),
        _item(1, 10.1, "Bowler to Batter, FOUR, driven"),
        _item(2, 10.2, "Bowler to Batter, 1 run, nudged"),
        _item(2, 10.2, "Bowler to Batter, 1 run, nudged"),
    ]
    deliveries = normalized_recent_deliveries(records, innings_id=1)

    assert [item.runs_total for item in deliveries] == [4, 1, 0]
    assert [item.sequence for item in deliveries] == [1, 2, 3]


def test_coverage_requires_61_genuine_legal_endpoints() -> None:
    records = [
        _item(i, 10 + i / 10, "Bowler to Batter, 1 run, nudged")
        for i in range(1, 62)
    ]
    coverage = commentary_coverage(records, innings_id=1)
    assert coverage["legal_deliveries"] == 61
    assert coverage["required_legal_deliveries"] == 61
    assert coverage["odi_recent_window_ready"] is True


class _FakeClient:
    def __init__(self) -> None:
        self.calls = 0

    def get_commentary(self, fixture_id: str) -> object:
        self.calls += 1
        return {
            "data": {
                "miniscore": {
                    "innings_id": 1,
                    "bat_team_score": 184,
                    "bat_team_wickets": 3,
                    "overs": 37.1,
                },
                "match_header": {
                    "format": "ODI",
                    "team1": {"id": 12, "name": "Zimbabwe"},
                    "team2": {"id": 4, "name": "Australia"},
                },
                "commentary": [
                    _item(1, 1.1, "Bowler to Batter, no run, defended"),
                    _item(2, 1.2, "Bowler to Batter, 1 run, nudged"),
                ],
            }
        }


class _RateLimitedClient:
    def __init__(self) -> None:
        self.calls = 0

    def get_commentary(self, fixture_id: str) -> object:
        self.calls += 1
        raise CricLiveProviderError("CricLive returned HTTP 429", status_code=429)


def test_cache_throttles_repeat_collection_and_persists_metadata(tmp_path) -> None:
    cache = CricLiveCommentaryCache(tmp_path)
    client = _FakeClient()
    now = datetime(2026, 9, 20, 10, 0, tzinfo=UTC)

    first = cache.collect(client, "criclive:152753", now=now)
    second = cache.collect(client, "criclive:152753", now=now + timedelta(seconds=30))

    assert first["collection_status"] == "updated"
    assert second["collection_status"] == "cached"
    assert len(second["records"]) == 2
    assert second["latest_miniscore"]["bat_team_score"] == 184
    assert second["latest_match_header"]["format"] == "ODI"
    assert client.calls == 1


def test_cache_collects_again_after_poll_interval(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CRICLIVE_COMMENTARY_POLL_SECONDS", "300")
    cache = CricLiveCommentaryCache(tmp_path)
    client = _FakeClient()
    now = datetime(2026, 9, 20, 10, 0, tzinfo=UTC)

    cache.collect(client, "criclive:152753", now=now)
    state = cache.collect(
        client,
        "criclive:152753",
        now=now + timedelta(seconds=301),
    )

    assert state["collection_status"] == "updated"
    assert client.calls == 2


def test_429_sets_cooldown_and_prevents_repeat_call(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CRICLIVE_429_COOLDOWN_SECONDS", "3600")
    cache = CricLiveCommentaryCache(tmp_path)
    client = _RateLimitedClient()
    now = datetime(2026, 9, 20, 10, 0, tzinfo=UTC)

    first = cache.collect(client, "criclive:152753", now=now)
    second = cache.collect(client, "criclive:152753", now=now)

    assert first["collection_status"] == "rate_limited"
    assert second["collection_status"] == "cooldown"
    assert client.calls == 1
