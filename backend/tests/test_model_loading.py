from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import main
from cricket_predictor.features.context_store import T20HistoricalContextStore
from cricket_predictor.features.player_context_io import save_t20_player_context_store
from cricket_predictor.features.player_history import T20PlayerContextStore
from cricket_predictor.features.t20 import T20_PLAYER_LIVE_FEATURES
from cricket_predictor.modeling.t20 import T20ModelBundle, save_t20_bundle

client = TestClient(main.app)


def _write_player_aware_artifacts(tmp_path: Path) -> tuple[Path, Path]:
    model_path = tmp_path / "model.joblib"
    context_path = tmp_path / "player-context.joblib"

    bundle = T20ModelBundle(
        version="player-aware-test",
        features=list(T20_PLAYER_LIVE_FEATURES),
        point_models={},
        ensemble_weights={},
        quantile_models={},
        context_store=T20HistoricalContextStore(
            as_of_date="2026-09-12",
            global_score=160.0,
            prior_strength=8.0,
            batting={},
            bowling={},
            venues={},
        ),
    )
    save_t20_bundle(bundle, model_path)
    save_t20_player_context_store(
        T20PlayerContextStore(
            before_date="2026-09-13",
            batting={},
            bowling={},
        ),
        context_path,
    )
    return model_path, context_path


def _configure(
    monkeypatch,
    *,
    model_path: Path,
    context_path: Path,
) -> None:
    main.load_configured_t20_model.cache_clear()
    monkeypatch.setenv("T20_MODEL_PATH", str(model_path))
    monkeypatch.setenv("T20_PLAYER_CONTEXT_PATH", str(context_path))


def test_player_aware_model_loads_external_context(tmp_path: Path, monkeypatch) -> None:
    model_path, context_path = _write_player_aware_artifacts(tmp_path)
    _configure(monkeypatch, model_path=model_path, context_path=context_path)

    bundle = main.load_configured_t20_model()

    assert bundle.player_context_store is not None
    assert bundle.player_context_store.before_date == "2026-09-13"
    main.load_configured_t20_model.cache_clear()


def test_current_model_exposes_player_context_requirement(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path, context_path = _write_player_aware_artifacts(tmp_path)
    _configure(monkeypatch, model_path=model_path, context_path=context_path)

    response = client.get("/v1/models/current")

    assert response.status_code == 200
    payload = response.json()
    assert payload["requires_player_context"] is True
    assert payload["player_context_before"] == "2026-09-13"
    main.load_configured_t20_model.cache_clear()


def test_missing_player_ids_return_422_for_player_aware_model(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path, context_path = _write_player_aware_artifacts(tmp_path)
    _configure(monkeypatch, model_path=model_path, context_path=context_path)

    response = client.post(
        "/v1/predict/t20/innings-total",
        json={
            "runs": 82,
            "wickets": 2,
            "legal_balls": 60,
            "batting_team": "Team A",
            "bowling_team": "Team B",
            "venue": "Ground A",
            "runs_last_6": 9,
            "runs_last_12": 18,
            "runs_last_18": 26,
            "wickets_last_12": 1,
            "dot_rate_last_12": 0.33,
            "boundary_rate_last_12": 0.25,
            "match_date": "2026-09-13"
        },
    )

    assert response.status_code == 422
    assert "batter_id" in response.json()["detail"]
    main.load_configured_t20_model.cache_clear()
