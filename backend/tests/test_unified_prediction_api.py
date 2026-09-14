from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app import main
from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.domain.schemas import (
    InningsTotalPrediction,
    ODIInningsTotalPrediction,
    PredictionInterval,
    TestInningsTotalPrediction,
)

client = TestClient(main.app)


def _interval(lower: float, upper: float) -> PredictionInterval:
    return PredictionInterval(lower=lower, upper=upper)


def test_unified_route_dispatches_t20(monkeypatch) -> None:
    def fake_t20(request):
        assert request.format == CricketFormat.T20
        return InningsTotalPrediction(
            format=CricketFormat.T20,
            point_prediction=168.0,
            median=167.0,
            interval_50=_interval(155.0, 181.0),
            interval_80=_interval(145.0, 191.0),
            interval_90=_interval(138.0, 198.0),
            model_version="t20-unified-test",
            context_as_of="2026-09-14",
        )

    monkeypatch.setattr(main, "predict_t20_total", fake_t20)
    response = client.post(
        "/v1/predict/innings-total",
        json={
            "format": "T20",
            "state": {
                "runs": 82,
                "wickets": 2,
                "legal_balls": 60,
                "scheduled_overs": 20,
                "balls_per_over": 6,
                "batting_team": "Team A",
                "bowling_team": "Team B",
                "venue": "Ground",
                "runs_last_6": 8,
                "runs_last_12": 17,
                "runs_last_18": 26,
                "wickets_last_12": 1,
                "dot_rate_last_12": 0.42,
                "boundary_rate_last_12": 0.17,
            },
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["format"] == "T20"
    assert payload["model_version"] == "t20-unified-test"


def test_unified_route_dispatches_odi(monkeypatch) -> None:
    def fake_odi(request):
        assert request.format == CricketFormat.ODI
        return ODIInningsTotalPrediction(
            format=CricketFormat.ODI,
            point_prediction=286.0,
            interval_50=None,
            interval_80=None,
            interval_90=None,
            uncertainty_status="point_only_between_checkpoints",
            uncertainty_checkpoint=None,
            model_version="odi-unified-test",
            context_before="2026-09-14",
        )

    monkeypatch.setattr(main, "predict_odi_total", fake_odi)
    response = client.post(
        "/v1/predict/innings-total",
        json={
            "format": "ODI",
            "state": {
                "runs": 120,
                "wickets": 3,
                "legal_balls": 150,
                "scheduled_overs": 50,
                "balls_per_over": 6,
                "batting_team": "Team A",
                "bowling_team": "Team B",
                "venue": "Ground",
                "runs_last_12": 12,
                "runs_last_30": 31,
                "runs_last_60": 63,
                "wickets_last_30": 1,
                "dot_rate_last_30": 0.4,
                "boundary_rate_last_30": 0.2,
                "match_date": "2026-09-14",
                "batter_name": "Batter A",
                "non_striker_name": "Batter B",
                "bowler_name": "Bowler A",
            },
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["format"] == "ODI"
    assert payload["model_version"] == "odi-unified-test"


def test_unified_route_dispatches_test(monkeypatch) -> None:
    def fake_test(request):
        assert request.format == CricketFormat.TEST
        assert request.legal_balls == 120
        return TestInningsTotalPrediction(
            format=CricketFormat.TEST,
            point_prediction=342.0,
            interval_50=_interval(260.0, 430.0),
            interval_80=_interval(220.0, 470.0),
            interval_90=_interval(180.0, 510.0),
            checkpoint="after_20_overs",
            model_version="test-unified-test",
            context_before="2026-09-14",
        )

    monkeypatch.setattr(main, "predict_test_total", fake_test)
    response = client.post(
        "/v1/predict/innings-total",
        json={
            "format": "TEST",
            "state": {
                "runs": 110,
                "wickets": 2,
                "legal_balls": 120,
                "balls_per_over": 6,
                "batting_team": "Team A",
                "bowling_team": "Team B",
                "venue": "Ground",
                "runs_last_12": 11,
                "runs_last_30": 28,
                "runs_last_60": 57,
                "wickets_last_30": 1,
                "wickets_last_60": 1,
                "dot_rate_last_30": 0.43,
                "boundary_rate_last_30": 0.17,
                "match_date": "2026-09-14",
            },
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["format"] == "TEST"
    assert payload["checkpoint"] == "after_20_overs"


def test_unified_route_preserves_test_checkpoint_validation() -> None:
    response = client.post(
        "/v1/predict/innings-total",
        json={
            "format": "TEST",
            "state": {
                "runs": 115,
                "wickets": 2,
                "legal_balls": 126,
                "balls_per_over": 6,
                "batting_team": "Team A",
                "bowling_team": "Team B",
                "runs_last_12": 10,
                "runs_last_30": 27,
                "runs_last_60": 55,
                "wickets_last_30": 1,
                "wickets_last_60": 1,
                "dot_rate_last_30": 0.4,
                "boundary_rate_last_30": 0.2,
                "match_date": "2026-09-14",
            },
        },
    )

    assert response.status_code == 422
    assert "only validated" in response.json()["detail"]


def test_unified_route_preserves_odi_player_identity_requirement() -> None:
    response = client.post(
        "/v1/predict/innings-total",
        json={
            "format": "ODI",
            "state": {
                "runs": 120,
                "wickets": 3,
                "legal_balls": 150,
                "batting_team": "Team A",
                "bowling_team": "Team B",
                "runs_last_12": 12,
                "runs_last_30": 31,
                "runs_last_60": 63,
                "wickets_last_30": 1,
                "dot_rate_last_30": 0.4,
                "boundary_rate_last_30": 0.2,
                "match_date": "2026-09-14"
            },
        },
    )

    assert response.status_code == 422
    assert "requires an id or name" in response.json()["detail"]


def test_unified_envelope_rejects_conflicting_embedded_format() -> None:
    response = client.post(
        "/v1/predict/innings-total",
        json={
            "format": "T20",
            "state": {
                "format": "ODI"
            },
        },
    )

    assert response.status_code == 422
    assert "state.format must match" in response.text
