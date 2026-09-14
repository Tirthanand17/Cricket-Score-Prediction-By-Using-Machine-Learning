from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import backend.app.main as main
from backend.app.live_evaluation import configured_live_evaluation_store
from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.domain.schemas import InningsTotalPrediction, PredictionInterval


def test_capture_normalized_derives_state_and_journals_prediction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIVE_EVALUATION_DB_PATH", str(tmp_path / "normalized.sqlite3"))
    configured_live_evaluation_store.cache_clear()

    observed: dict[str, object] = {}
    prediction = InningsTotalPrediction(
        format=CricketFormat.T20,
        point_prediction=42.0,
        median=41.0,
        interval_50=PredictionInterval(lower=36.0, upper=47.0),
        interval_80=PredictionInterval(lower=31.0, upper=52.0),
        interval_90=PredictionInterval(lower=27.0, upper=57.0),
        model_version="normalized-api-test",
        context_as_of="2026-09-14",
    )

    def fake_predict(request):
        observed.update(request.model_dump(mode="json"))
        return prediction

    monkeypatch.setattr(main, "predict_unified_innings_total", fake_predict)
    client = TestClient(main.app)

    payload = {
        "snapshot": {
            "provider": "official-live-feed",
            "provider_fixture_id": "normalized-fixture-1",
            "format": "T20",
            "match_date": "2026-09-14",
            "batting_team": "Team A",
            "bowling_team": "Team B",
            "scheduled_overs": 20,
            "deliveries": [
                {
                    "sequence": 1,
                    "runs_total": 1,
                    "runs_batter": 1,
                    "is_legal": True,
                    "wickets": 0,
                },
                {
                    "sequence": 2,
                    "runs_total": 1,
                    "runs_batter": 0,
                    "is_legal": False,
                    "wickets": 0,
                },
                {
                    "sequence": 3,
                    "runs_total": 4,
                    "runs_batter": 4,
                    "is_legal": True,
                    "wickets": 0,
                },
                {
                    "sequence": 4,
                    "runs_total": 0,
                    "runs_batter": 0,
                    "is_legal": True,
                    "wickets": 1,
                },
            ],
            "batter_id": "batter-a",
            "non_striker_id": "batter-b",
            "bowler_id": "bowler-a",
            "provider_identity_status": "model_native_ids",
        },
        "raw_provider_snapshot": {"saved_before_outcome": True},
    }

    response = client.post("/v1/live-evaluation/capture-normalized", json=payload)
    assert response.status_code == 201
    record = response.json()

    assert record["checkpoint_label"] == "after_3_legal_balls"
    assert record["current_runs"] == 6
    assert record["current_wickets"] == 1
    assert record["legal_balls"] == 3
    assert record["actual_total"] is None
    assert len(record["prediction_sha256"]) == 64

    state = observed["state"]
    assert isinstance(state, dict)
    assert state["runs"] == 6
    assert state["legal_balls"] == 3
    assert state["runs_last_6"] == 6
    assert state["runs_last_12"] == 6
    assert state["runs_last_18"] == 6
    assert state["wickets_last_12"] == 1
    assert state["dot_rate_last_12"] == pytest.approx(1 / 3)
    assert state["boundary_rate_last_12"] == pytest.approx(1 / 3)

    configured_live_evaluation_store.cache_clear()
