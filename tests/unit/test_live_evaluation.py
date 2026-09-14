from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import backend.app.main as main
from backend.app.live_evaluation import configured_live_evaluation_store
from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.domain.schemas import InningsTotalPrediction, PredictionInterval
from cricket_predictor.live_evaluation.metrics import summarize_resolved_predictions
from cricket_predictor.live_evaluation.store import LiveEvaluationStore


def _request_payload() -> dict[str, object]:
    return {
        "format": "T20",
        "state": {
            "runs": 158,
            "wickets": 5,
            "legal_balls": 108,
            "scheduled_overs": 20,
            "balls_per_over": 6,
            "batting_team": "Team A",
            "bowling_team": "Team B",
            "venue": "Ground",
            "runs_last_6": 10,
            "runs_last_12": 20,
            "runs_last_18": 31,
            "wickets_last_12": 1,
            "dot_rate_last_12": 0.33,
            "boundary_rate_last_12": 0.17,
            "match_date": "2026-09-14",
            "batter_id": "batter-a",
            "non_striker_id": "batter-b",
            "bowler_id": "bowler-a",
        },
    }


def _response_payload(point: float = 181.0) -> dict[str, object]:
    return {
        "format": "T20",
        "point_prediction": point,
        "median": 180.0,
        "interval_50": {"lower": 174.0, "upper": 187.0},
        "interval_80": {"lower": 168.0, "upper": 194.0},
        "interval_90": {"lower": 162.0, "upper": 201.0},
        "model_version": "live-test-model",
        "context_as_of": "2026-09-14",
    }


def test_store_capture_is_immutable_and_outcome_is_one_time(tmp_path: Path) -> None:
    store = LiveEvaluationStore(tmp_path / "live.sqlite3")
    captured = store.capture(
        provider="official-score-feed",
        provider_fixture_id="fixture-1",
        cricket_format="T20",
        checkpoint_label="after_18_overs",
        request_payload=_request_payload(),
        response_payload=_response_payload(),
        raw_live_snapshot={"live": True, "score": "158/5"},
        provider_identity_status="model_native_ids",
        notes="prospective test",
    )

    assert captured["actual_total"] is None
    assert len(captured["prediction_sha256"]) == 64
    assert len(captured["provider_snapshot_sha256"]) == 64

    with pytest.raises(ValueError, match="already been captured"):
        store.capture(
            provider="official-score-feed",
            provider_fixture_id="fixture-1",
            cricket_format="T20",
            checkpoint_label="after_18_overs",
            request_payload=_request_payload(),
            response_payload=_response_payload(point=999.0),
            raw_live_snapshot={"live": True, "score": "158/5"},
            provider_identity_status="model_native_ids",
            notes=None,
        )

    original_hash = captured["prediction_sha256"]
    resolved = store.resolve(
        captured["id"],
        actual_final_total=184,
        outcome_source="official-scorecard",
        outcome_reference="fixture-1-final",
        raw_outcome_snapshot={"final_total": 184},
    )
    assert resolved["prediction_sha256"] == original_hash
    assert resolved["actual_total"] == 184
    assert len(resolved["outcome_sha256"]) == 64

    with pytest.raises(ValueError, match="already attached"):
        store.resolve(
            captured["id"],
            actual_final_total=185,
            outcome_source="other",
            outcome_reference="changed",
            raw_outcome_snapshot=None,
        )


def test_live_summary_reports_regression_metrics_not_generic_accuracy() -> None:
    rows = [
        {
            "point_prediction": 180.0,
            "actual_total": 184,
            "interval_50_lower": 175.0,
            "interval_50_upper": 186.0,
            "interval_80_lower": 170.0,
            "interval_80_upper": 192.0,
            "interval_90_lower": 165.0,
            "interval_90_upper": 198.0,
        },
        {
            "point_prediction": 220.0,
            "actual_total": 200,
            "interval_50_lower": 210.0,
            "interval_50_upper": 228.0,
            "interval_80_lower": 202.0,
            "interval_80_upper": 236.0,
            "interval_90_lower": 195.0,
            "interval_90_upper": 244.0,
        },
    ]
    summary = summarize_resolved_predictions(rows)

    assert summary["resolved_predictions"] == 2
    assert summary["mae"] == pytest.approx(12.0)
    assert summary["rmse"] == pytest.approx((416.0 / 2.0) ** 0.5)
    assert summary["within_10_runs"] == pytest.approx(0.5)
    assert summary["within_20_runs"] == pytest.approx(1.0)
    assert summary["interval_50_coverage"] == pytest.approx(0.5)
    assert summary["interval_90_coverage"] == pytest.approx(1.0)
    assert summary["claim_status"] == "insufficient_live_evidence"
    assert "accuracy" not in summary


def test_live_evaluation_api_capture_resolve_and_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIVE_EVALUATION_DB_PATH", str(tmp_path / "api-live.sqlite3"))
    configured_live_evaluation_store.cache_clear()

    prediction = InningsTotalPrediction(
        format=CricketFormat.T20,
        point_prediction=181.0,
        median=180.0,
        interval_50=PredictionInterval(lower=174.0, upper=187.0),
        interval_80=PredictionInterval(lower=168.0, upper=194.0),
        interval_90=PredictionInterval(lower=162.0, upper=201.0),
        model_version="api-live-test-model",
        context_as_of="2026-09-14",
    )
    monkeypatch.setattr(main, "predict_unified_innings_total", lambda request: prediction)

    client = TestClient(main.app)
    payload = {
        "provider": "official-score-feed",
        "provider_fixture_id": "fixture-api-1",
        "checkpoint_label": "after_18_overs",
        "prediction_request": _request_payload(),
        "raw_live_snapshot": {"live": True, "score": "158/5"},
        "provider_identity_status": "model_native_ids",
    }

    captured_response = client.post("/v1/live-evaluation/capture", json=payload)
    assert captured_response.status_code == 201
    captured = captured_response.json()
    assert captured["point_prediction"] == pytest.approx(181.0)
    assert captured["actual_total"] is None

    duplicate = client.post("/v1/live-evaluation/capture", json=payload)
    assert duplicate.status_code == 409

    resolved_response = client.post(
        f"/v1/live-evaluation/{captured['id']}/resolve",
        json={
            "actual_final_total": 184,
            "outcome_source": "official-scorecard",
            "outcome_reference": "fixture-api-1-final",
            "raw_outcome_snapshot": {"final_total": 184},
        },
    )
    assert resolved_response.status_code == 200
    assert resolved_response.json()["actual_total"] == 184

    summary_response = client.get(
        "/v1/live-evaluation/summary",
        params={"cricket_format": "T20", "checkpoint_label": "after_18_overs"},
    )
    assert summary_response.status_code == 200
    summary = summary_response.json()
    assert summary["captured_predictions"] == 1
    assert summary["resolved_predictions"] == 1
    assert summary["mae"] == pytest.approx(3.0)
    assert summary["within_10_runs"] == pytest.approx(1.0)

    configured_live_evaluation_store.cache_clear()
