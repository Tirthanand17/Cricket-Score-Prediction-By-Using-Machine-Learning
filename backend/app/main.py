"""HTTP entry point for the cricket prediction service."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from cricket_predictor.domain.schemas import InningsTotalPrediction, T20PredictionRequest
from cricket_predictor.modeling.t20 import T20ModelBundle, load_t20_bundle
from cricket_predictor.service.predictor import PredictionInputError, predict_live_t20

app = FastAPI(
    title="Cricket Score Prediction API",
    version="0.1.0",
    description="Format-aware cricket innings score forecasting service.",
)

frontend_origin = os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_origin],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@lru_cache(maxsize=1)
def load_configured_t20_model() -> T20ModelBundle:
    configured = os.getenv("T20_MODEL_PATH")
    if not configured:
        raise RuntimeError("T20_MODEL_PATH is not configured")
    model_path = Path(configured)
    if not model_path.is_file():
        raise RuntimeError(f"configured T20 model does not exist: {model_path}")
    bundle = load_t20_bundle(model_path)
    if bundle.context_store is None:
        raise RuntimeError("configured T20 model has no serving context store")
    return bundle


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok", "service": "cricket-score-prediction"}


@app.get("/v1/models/current", tags=["models"])
def current_model() -> dict[str, str]:
    try:
        bundle = load_configured_t20_model()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    return {
        "format": "T20",
        "model_version": bundle.version,
        "context_as_of": bundle.context_store.as_of_date,
    }


@app.post(
    "/v1/predict/t20/innings-total",
    response_model=InningsTotalPrediction,
    tags=["predictions"],
)
def predict_t20_total(request: T20PredictionRequest) -> InningsTotalPrediction:
    try:
        bundle = load_configured_t20_model()
        return predict_live_t20(request, bundle)
    except PredictionInputError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
