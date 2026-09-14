from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.app import main
from cricket_predictor.features.odi import ODI_AUGMENTED_NUMERIC_FEATURES
from cricket_predictor.features.odi_context_store import (
    ODIServingContextStore,
    save_odi_serving_context_store,
)
from cricket_predictor.modeling.odi_serving import ODIModelBundle, save_odi_bundle

client = TestClient(main.app)


class _RemainingRunsModel:
    def predict(self, frame) -> np.ndarray:
        return np.full(len(frame), 100.0, dtype=float)


def _write_artifacts(
    tmp_path: Path,
    *,
    before_date: str = "2026-09-14",
) -> tuple[Path, Path]:
    model_path = tmp_path / "odi-model.joblib"
    context_path = tmp_path / "odi-context.joblib"
    corrections = {
        "after_10_overs": {"50": 10.0, "80": 20.0, "90": 30.0},
        "after_20_overs": {"50": 9.0, "80": 18.0, "90": 27.0},
        "after_30_overs": {"50": 8.0, "80": 16.0, "90": 24.0},
        "after_40_overs": {"50": 7.0, "80": 14.0, "90": 21.0},
        "after_45_overs": {"50": 6.0, "80": 12.0, "90": 18.0},
    }
    bundle = ODIModelBundle(
        version="odi-api-test",
        features=list(ODI_AUGMENTED_NUMERIC_FEATURES),
        point_model=_RemainingRunsModel(),
        checkpoint_corrections=corrections,
        source_archive_sha256="a" * 64,
    )
    context = ODIServingContextStore(
        before_date=before_date,
        global_score=250.0,
        prior_strength=8.0,
        global_batting_rate=0.75,
        global_bowling_rate=0.75,
        batting_prior_strength=30.0,
        bowling_prior_strength=60.0,
        batting_teams={},
        bowling_teams={},
        venues={},
        batting_players={},
        bowling_players={},
    )
    save_odi_bundle(bundle, model_path)
    save_odi_serving_context_store(context, context_path)
    return model_path, context_path


def _configure(monkeypatch, model_path: Path, context_path: Path) -> None:
    main.load_configured_odi_model.cache_clear()
    main.load_configured_odi_context.cache_clear()
    monkeypatch.setenv("ODI_MODEL_PATH", str(model_path))
    monkeypatch.setenv("ODI_CONTEXT_PATH", str(context_path))


def _request(*, legal_balls: int = 60) -> dict[str, object]:
    return {
        "runs": 70,
        "wickets": 2,
        "legal_balls": legal_balls,
        "batting_team": "Team A",
        "bowling_team": "Team B",
        "venue": "Ground A",
        "runs_last_12": 16,
        "runs_last_30": 35,
        "runs_last_60": 70,
        "wickets_last_30": 1,
        "dot_rate_last_30": 0.40,
        "boundary_rate_last_30": 0.20,
        "match_date": "2026-09-14",
        "batter_id": "b1",
        "non_striker_id": "b2",
        "bowler_id": "q1",
    }


def test_current_odi_model_exposes_context_and_feature_count(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path, context_path = _write_artifacts(tmp_path)
    _configure(monkeypatch, model_path, context_path)

    response = client.get("/v1/models/odi/current")

    assert response.status_code == 200
    payload = response.json()
    assert payload["format"] == "ODI"
    assert payload["model_version"] == "odi-api-test"
    assert payload["feature_count"] == "31"
    assert payload["context_before"] == "2026-09-14"
    assert payload["checkpoint_only_intervals"] is True


def test_odi_prediction_endpoint_returns_checkpoint_intervals(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path, context_path = _write_artifacts(tmp_path)
    _configure(monkeypatch, model_path, context_path)

    response = client.post("/v1/predict/odi/innings-total", json=_request())

    assert response.status_code == 200
    payload = response.json()
    assert payload["point_prediction"] == 170.0
    assert payload["uncertainty_status"] == "calibrated_checkpoint"
    assert payload["uncertainty_checkpoint"] == "after_10_overs"
    assert payload["interval_50"] == {"lower": 160.0, "upper": 180.0}
    assert payload["interval_90"] == {"lower": 140.0, "upper": 200.0}


def test_odi_prediction_between_checkpoints_is_point_only(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path, context_path = _write_artifacts(tmp_path)
    _configure(monkeypatch, model_path, context_path)

    response = client.post(
        "/v1/predict/odi/innings-total",
        json=_request(legal_balls=61),
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["uncertainty_status"] == "point_only_between_calibrated_checkpoints"
    assert payload["interval_50"] is None
    assert payload["interval_80"] is None
    assert payload["interval_90"] is None


def test_odi_prediction_rejects_context_date_mismatch(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path, context_path = _write_artifacts(
        tmp_path,
        before_date="2026-09-13",
    )
    _configure(monkeypatch, model_path, context_path)

    response = client.post("/v1/predict/odi/innings-total", json=_request())

    assert response.status_code == 422
    assert "context date mismatch" in response.json()["detail"]
