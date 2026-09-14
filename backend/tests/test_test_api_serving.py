from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.app import main
from cricket_predictor.features.test_context_store import (
    TestServingContextStore,
    save_test_serving_context_store,
)
from cricket_predictor.features.test_first_innings import TEST_NUMERIC_FEATURES
from cricket_predictor.modeling.test_serving import TestModelBundle, save_test_bundle

client = TestClient(main.app)


class _RemainingRunsModel:
    def predict(self, frame) -> np.ndarray:
        return np.full(len(frame), 100.0, dtype=float)


def _write_artifacts(
    tmp_path: Path,
    *,
    before_date: str = "2026-09-14",
) -> tuple[Path, Path]:
    model_path = tmp_path / "test-model.joblib"
    context_path = tmp_path / "test-context.joblib"
    corrections = {
        "after_20_overs": {"50": 50.0, "80": 100.0, "90": 150.0},
        "after_40_overs": {"50": 40.0, "80": 80.0, "90": 120.0},
        "after_60_overs": {"50": 30.0, "80": 60.0, "90": 90.0},
        "after_80_overs": {"50": 25.0, "80": 50.0, "90": 75.0},
        "after_100_overs": {"50": 20.0, "80": 40.0, "90": 60.0},
    }
    bundle = TestModelBundle(
        version="test-api-test",
        features=list(TEST_NUMERIC_FEATURES),
        point_model=_RemainingRunsModel(),
        checkpoint_corrections=corrections,
        source_archive_sha256="b" * 64,
    )
    context = TestServingContextStore(
        before_date=before_date,
        global_score=300.0,
        prior_strength=8.0,
        batting={},
        bowling={},
        venues={},
    )
    save_test_bundle(bundle, model_path)
    save_test_serving_context_store(context, context_path)
    return model_path, context_path


def _configure(monkeypatch, model_path: Path, context_path: Path) -> None:
    main.load_configured_test_model.cache_clear()
    main.load_configured_test_context.cache_clear()
    monkeypatch.setenv("TEST_MODEL_PATH", str(model_path))
    monkeypatch.setenv("TEST_CONTEXT_PATH", str(context_path))


def _request(*, legal_balls: int = 120) -> dict[str, object]:
    return {
        "runs": 150,
        "wickets": 3,
        "legal_balls": legal_balls,
        "batting_team": "Team A",
        "bowling_team": "Team B",
        "venue": "Ground A",
        "runs_last_12": 12,
        "runs_last_30": 30,
        "runs_last_60": 60,
        "wickets_last_30": 1,
        "wickets_last_60": 2,
        "dot_rate_last_30": 0.40,
        "boundary_rate_last_30": 0.20,
        "match_date": "2026-09-14",
    }


def test_current_test_model_exposes_checkpoint_contract(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path, context_path = _write_artifacts(tmp_path)
    _configure(monkeypatch, model_path, context_path)

    response = client.get("/v1/models/test/current")

    assert response.status_code == 200
    payload = response.json()
    assert payload["format"] == "TEST"
    assert payload["model_version"] == "test-api-test"
    assert payload["feature_count"] == "20"
    assert payload["context_before"] == "2026-09-14"
    assert payload["checkpoint_only_predictions"] is True


def test_test_prediction_endpoint_returns_calibrated_intervals(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path, context_path = _write_artifacts(tmp_path)
    _configure(monkeypatch, model_path, context_path)

    response = client.post("/v1/predict/test/innings-total", json=_request())

    assert response.status_code == 200
    payload = response.json()
    assert payload["point_prediction"] == 250.0
    assert payload["checkpoint"] == "after_20_overs"
    assert payload["interval_50"] == {"lower": 200.0, "upper": 300.0}
    assert payload["interval_90"] == {"lower": 150.0, "upper": 400.0}


def test_test_prediction_rejects_non_checkpoint_state(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path, context_path = _write_artifacts(tmp_path)
    _configure(monkeypatch, model_path, context_path)

    response = client.post(
        "/v1/predict/test/innings-total",
        json=_request(legal_balls=126),
    )

    assert response.status_code == 422
    assert "only validated" in response.text


def test_test_prediction_rejects_context_date_mismatch(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path, context_path = _write_artifacts(
        tmp_path,
        before_date="2026-09-13",
    )
    _configure(monkeypatch, model_path, context_path)

    response = client.post("/v1/predict/test/innings-total", json=_request())

    assert response.status_code == 422
    assert "context date mismatch" in response.json()["detail"]
