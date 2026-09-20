from __future__ import annotations

from dataclasses import dataclass

from backend.app import live_evaluation
from cricket_predictor.live_feed.sportmonks import SportmonksProviderError


def _metric(legal_ball: int) -> float:
    over = (legal_ball - 1) // 6
    ball = (legal_ball - 1) % 6 + 1
    return float(f"{over}.{ball}")


def _ready_state() -> dict[str, object]:
    current_legal_balls = 223
    start = current_legal_balls - 60
    records = [
        {
            "timestamp": 1_000_000 + index,
            "ball_metric": _metric(index),
            "innings_id": 1,
            "text": "Bowler to Batter, 1 run, pushed into the gap",
        }
        for index in range(start, current_legal_balls + 1)
    ]
    return {
        "collection_status": "cached",
        "latest_miniscore": {
            "innings_id": 1,
            "bat_team_id": 12,
            "bat_team_score": 184,
            "bat_team_wickets": 3,
            "overs": 37.1,
            "target": None,
            "match_format": "ODI",
            "state": "In Progress",
            "striker": {"id": 9354, "name": "Sikandar Raza"},
            "non_striker": {"id": 6334, "name": "Craig Ervine"},
            "bowler_striker": {"id": 13143, "name": "Spencer Johnson"},
        },
        "latest_match_header": {
            "format": "ODI",
            "state": "In Progress",
            "team1": {"id": 12, "name": "Zimbabwe", "short": "ZIM"},
            "team2": {"id": 4, "name": "Australia", "short": "AUS"},
            "venue": "Harare Sports Club, Harare",
        },
        "records": records,
        "coverage": {
            "legal_deliveries": 61,
            "required_legal_deliveries": 61,
            "odi_recent_window_ready": True,
        },
        "last_provider_capture_at": "2026-09-20T10:00:00+00:00",
        "blocked_until": None,
    }


class _FakeCommentaryCache:
    def __init__(self, state: dict[str, object]) -> None:
        self.state = state
        self.calls = 0

    def collect(self, client, fixture_id: str) -> dict[str, object]:
        self.calls += 1
        assert fixture_id == "criclive:152753"
        return self.state


@dataclass
class _FakePrediction:
    point_prediction: float = 247.0

    def model_dump(self, *, mode: str) -> dict[str, object]:
        assert mode == "json"
        return {
            "format": "ODI",
            "point_prediction": self.point_prediction,
            "median": 246.0,
            "interval_50": {"lower": 235.0, "upper": 258.0},
            "interval_80": {"lower": 225.0, "upper": 269.0},
            "interval_90": {"lower": 217.0, "upper": 277.0},
            "model_version": "odi-test",
            "context_as_of": "2026-09-20",
        }


def test_criclive_ready_route_uses_authoritative_live_score(monkeypatch) -> None:
    monkeypatch.setenv("CRICLIVE_API_KEY", "configured")
    cache = _FakeCommentaryCache(_ready_state())
    monkeypatch.setattr(live_evaluation, "configured_criclive_provider", lambda: object())
    monkeypatch.setattr(
        live_evaluation,
        "configured_criclive_commentary_cache",
        lambda: cache,
    )

    from backend.app import main

    captured: dict[str, object] = {}

    def fake_predict(request):
        captured["request"] = request
        return _FakePrediction()

    monkeypatch.setattr(main, "predict_unified_innings_total", fake_predict)

    payload = live_evaluation.live_match_prediction("criclive:152753")

    assert payload["provider"] == "criclive"
    assert payload["prediction_status"] == "ready"
    assert payload["score"]["runs"] == 184
    assert payload["score"]["wickets"] == 3
    assert payload["score"]["legal_balls"] == 223
    assert payload["batting_team"] == "Zimbabwe"
    assert payload["bowling_team"] == "Australia"
    assert payload["prediction"]["model_version"] == "odi-test"
    request = captured["request"]
    assert request.state["runs"] == 184
    assert request.state["legal_balls"] == 223
    assert request.state["runs_last_60"] == 60
    assert cache.calls == 1


def test_criclive_route_reports_warming_history_without_model_call(monkeypatch) -> None:
    monkeypatch.setenv("CRICLIVE_API_KEY", "configured")
    state = _ready_state()
    records = state["records"]
    assert isinstance(records, list)
    state["records"] = records[-20:]
    cache = _FakeCommentaryCache(state)
    monkeypatch.setattr(live_evaluation, "configured_criclive_provider", lambda: object())
    monkeypatch.setattr(
        live_evaluation,
        "configured_criclive_commentary_cache",
        lambda: cache,
    )

    payload = live_evaluation.live_match_prediction("criclive:152753")

    assert payload["prediction_status"] == "warming_up_live_history"
    assert payload["prediction"] is None
    assert payload["score"]["runs"] == 184


def test_criclive_route_stops_at_rate_limit_without_model_call(monkeypatch) -> None:
    monkeypatch.setenv("CRICLIVE_API_KEY", "configured")
    state = _ready_state()
    state["collection_status"] = "cooldown"
    state["blocked_until"] = "2026-09-20T16:00:00+00:00"
    cache = _FakeCommentaryCache(state)
    monkeypatch.setattr(live_evaluation, "configured_criclive_provider", lambda: object())
    monkeypatch.setattr(
        live_evaluation,
        "configured_criclive_commentary_cache",
        lambda: cache,
    )

    payload = live_evaluation.live_match_prediction("criclive:152753")

    assert payload["prediction_status"] == "provider_rate_limited"
    assert payload["prediction"] is None
    assert payload["cache"]["blocked_until"] == "2026-09-20T16:00:00+00:00"


class _BrokenSportmonks:
    def list_live_fixtures(self):
        raise SportmonksProviderError("Sportmonks unavailable")


class _FakeDiscovery:
    def get(self, client):
        return {
            "status": "cached",
            "fetched_at": "2026-09-20T10:00:00+00:00",
            "blocked_until": None,
            "matches": [
                {
                    "fixture_id": "criclive:152753",
                    "provider": "criclive",
                    "provider_fixture_id": "152753",
                    "format": "ODI",
                    "local_team": "Zimbabwe",
                    "visitor_team": "Australia",
                    "status": "In Progress",
                }
            ],
        }


def test_match_list_falls_back_to_cached_criclive_when_sportmonks_fails(
    monkeypatch,
) -> None:
    monkeypatch.setenv("SPORTMONKS_API_TOKEN", "configured")
    monkeypatch.setenv("CRICLIVE_API_KEY", "configured")
    monkeypatch.setattr(
        live_evaluation,
        "configured_live_provider",
        lambda: _BrokenSportmonks(),
    )
    monkeypatch.setattr(live_evaluation, "configured_criclive_provider", lambda: object())
    monkeypatch.setattr(
        live_evaluation,
        "configured_criclive_discovery_cache",
        lambda: _FakeDiscovery(),
    )

    payload = live_evaluation.list_live_prediction_matches()

    assert payload["provider"] == "multi"
    assert payload["count"] == 1
    assert payload["matches"][0]["fixture_id"] == "criclive:152753"
    assert payload["providers"]["sportmonks"]["status"] == "error"
    assert payload["providers"]["criclive"]["status"] == "cached"
