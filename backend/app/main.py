"""HTTP entry point for the cricket prediction service."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from backend.app.live_evaluation import router as live_evaluation_router
from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.domain.schemas import (
    InningsTotalPrediction,
    ODIInningsTotalPrediction,
    ODIPredictionRequest,
    T20PredictionRequest,
    TestInningsTotalPrediction,
    TestPredictionRequest,
    UnifiedPredictionRequest,
)
from cricket_predictor.features.odi_context_store import (
    ODIServingContextStore,
    load_odi_serving_context_store,
)
from cricket_predictor.features.player_context_io import load_t20_player_context_store
from cricket_predictor.features.test_context_store import (
    TestServingContextStore,
    load_test_serving_context_store,
)
from cricket_predictor.modeling.odi_serving import ODIModelBundle, load_odi_bundle
from cricket_predictor.modeling.portable import load_t20_portable_serving_bundle
from cricket_predictor.modeling.t20 import T20ModelBundle, load_t20_bundle
from cricket_predictor.modeling.test_serving import TestModelBundle, load_test_bundle
from cricket_predictor.service.model_registry import production_model_registry
from cricket_predictor.service.odi_predictor import predict_live_odi
from cricket_predictor.service.predictor import (
    PredictionInputError,
    model_requires_historical_context,
    model_requires_player_context,
    predict_live_t20,
)
from cricket_predictor.service.test_predictor import predict_live_test

app = FastAPI(
    title="Cricket Score Prediction API",
    version="0.7.0",
    description="Format-aware cricket innings score forecasting service.",
)

frontend_origin = os.getenv("FRONTEND_ORIGIN")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_origin] if frontend_origin else [
        "http://localhost:3000", "http://127.0.0.1:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.include_router(live_evaluation_router)


@lru_cache(maxsize=1)
def load_configured_t20_model() -> T20ModelBundle:
    configured = os.getenv("T20_MODEL_PATH")
    if not configured:
        raise RuntimeError("T20_MODEL_PATH is not configured")
    model_path = Path(configured)
    try:
        if model_path.is_dir():
            bundle = load_t20_portable_serving_bundle(model_path)
        elif model_path.is_file():
            bundle = load_t20_bundle(model_path)
        else:
            raise RuntimeError(f"configured T20 model does not exist: {model_path}")
    except RuntimeError:
        raise
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError("failed to load configured T20 model") from exc

    if model_requires_historical_context(bundle) and bundle.context_store is None:
        raise RuntimeError("configured T20 model has no serving historical context store")

    if model_requires_player_context(bundle):
        configured_player_context = os.getenv("T20_PLAYER_CONTEXT_PATH")
        if configured_player_context:
            player_context_path = Path(configured_player_context)
            if not player_context_path.is_file():
                raise RuntimeError(
                    "configured T20 player context does not exist: "
                    f"{player_context_path}"
                )
            try:
                bundle.player_context_store = load_t20_player_context_store(
                    player_context_path
                )
            except (OSError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"failed to load T20 player context: {player_context_path}"
                ) from exc

        if bundle.player_context_store is None:
            raise RuntimeError(
                "player-aware T20 model requires T20_PLAYER_CONTEXT_PATH "
                "or a bundled player context store"
            )
    return bundle


@lru_cache(maxsize=1)
def load_configured_odi_model() -> ODIModelBundle:
    configured = os.getenv("ODI_MODEL_PATH")
    if not configured:
        raise RuntimeError("ODI_MODEL_PATH is not configured")
    model_path = Path(configured)
    if not model_path.is_file():
        raise RuntimeError(f"configured ODI model does not exist: {model_path}")
    try:
        return load_odi_bundle(model_path)
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError(f"failed to load ODI model: {model_path}") from exc


@lru_cache(maxsize=1)
def load_configured_odi_context() -> ODIServingContextStore:
    configured = os.getenv("ODI_CONTEXT_PATH")
    if not configured:
        raise RuntimeError("ODI_CONTEXT_PATH is not configured")
    context_path = Path(configured)
    if not context_path.is_file():
        raise RuntimeError(f"configured ODI context does not exist: {context_path}")
    try:
        return load_odi_serving_context_store(context_path)
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError(f"failed to load ODI context: {context_path}") from exc


@lru_cache(maxsize=1)
def load_configured_test_model() -> TestModelBundle:
    configured = os.getenv("TEST_MODEL_PATH")
    if not configured:
        raise RuntimeError("TEST_MODEL_PATH is not configured")
    model_path = Path(configured)
    if not model_path.is_file():
        raise RuntimeError(f"configured Test model does not exist: {model_path}")
    try:
        return load_test_bundle(model_path)
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError(f"failed to load Test model: {model_path}") from exc


@lru_cache(maxsize=1)
def load_configured_test_context() -> TestServingContextStore:
    configured = os.getenv("TEST_CONTEXT_PATH")
    if not configured:
        raise RuntimeError("TEST_CONTEXT_PATH is not configured")
    context_path = Path(configured)
    if not context_path.is_file():
        raise RuntimeError(f"configured Test context does not exist: {context_path}")
    try:
        return load_test_serving_context_store(context_path)
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError(f"failed to load Test context: {context_path}") from exc


def _safe_runtime_reason(exc: RuntimeError) -> str:
    """Map loader failures to stable reason codes without leaking local paths."""
    message = str(exc).lower()
    if "not configured" in message:
        return "artifact_not_configured"
    if "does not exist" in message:
        return "artifact_unavailable"
    if "requires" in message or "has no serving" in message:
        return "required_context_unavailable"
    if "failed to load" in message:
        return "artifact_load_failed"
    return "runtime_unavailable"


def _t20_runtime_status() -> dict[str, object]:
    try:
        bundle = load_configured_t20_model()
    except RuntimeError as exc:
        return {
            "format": "T20",
            "ready": False,
            "reason": _safe_runtime_reason(exc),
            "prediction_endpoint": "/v1/predict/t20/innings-total",
            "prediction_policy": "validated live T20 innings-total contract",
        }
    result: dict[str, object] = {
        "format": "T20",
        "ready": True,
        "reason": "ready",
        "model_version": bundle.version,
        "prediction_endpoint": "/v1/predict/t20/innings-total",
        "prediction_policy": "validated live T20 innings-total contract",
    }
    if bundle.player_context_store is not None:
        result["context_before"] = bundle.player_context_store.before_date
    elif bundle.context_store is not None:
        result["context_as_of"] = bundle.context_store.as_of_date
    return result


def _odi_runtime_status() -> dict[str, object]:
    try:
        bundle = load_configured_odi_model()
        context = load_configured_odi_context()
    except RuntimeError as exc:
        return {
            "format": "ODI",
            "ready": False,
            "reason": _safe_runtime_reason(exc),
            "prediction_endpoint": "/v1/predict/odi/innings-total",
            "prediction_policy": (
                "point prediction at legal-ball states; calibrated intervals only "
                "at exact locked ODI checkpoints"
            ),
        }
    return {
        "format": "ODI",
        "ready": True,
        "reason": "ready",
        "model_version": bundle.version,
        "feature_count": len(bundle.features),
        "context_before": context.before_date,
        "prediction_endpoint": "/v1/predict/odi/innings-total",
        "prediction_policy": (
            "point prediction at legal-ball states; calibrated intervals only "
            "at exact locked ODI checkpoints"
        ),
    }


def _test_runtime_status() -> dict[str, object]:
    try:
        bundle = load_configured_test_model()
        context = load_configured_test_context()
    except RuntimeError as exc:
        return {
            "format": "TEST",
            "ready": False,
            "reason": _safe_runtime_reason(exc),
            "prediction_endpoint": "/v1/predict/test/innings-total",
            "prediction_policy": (
                "point prediction and frozen intervals only at exact "
                "20/40/60/80/100-over checkpoints"
            ),
        }
    return {
        "format": "TEST",
        "ready": True,
        "reason": "ready",
        "model_version": bundle.version,
        "feature_count": len(bundle.features),
        "context_before": context.before_date,
        "prediction_endpoint": "/v1/predict/test/innings-total",
        "prediction_policy": (
            "point prediction and frozen intervals only at exact "
            "20/40/60/80/100-over checkpoints"
        ),
    }


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok", "service": "cricket-score-prediction"}


@app.get("/v1/runtime/readiness", tags=["system"])
def runtime_readiness() -> dict[str, object]:
    """Probe all configured artifacts while keeping per-format failures isolated."""
    formats = [_t20_runtime_status(), _odi_runtime_status(), _test_runtime_status()]
    all_ready = all(bool(item["ready"]) for item in formats)
    return {
        "status": "ready" if all_ready else "degraded",
        "all_formats_ready": all_ready,
        "formats": formats,
        "policy": (
            "runtime readiness verifies deployable artifact loading; historical "
            "research performance is reported separately"
        ),
    }


@app.get("/v1/models", tags=["models"])
def model_registry() -> dict[str, object]:
    """Expose research and serving readiness independently for every format."""
    registry = production_model_registry()
    return {
        "formats": [registry[format_].as_dict() for format_ in registry],
        "production_policy": (
            "research validation does not imply serving readiness; a format must "
            "have a frozen deployable artifact and live feature contract"
        ),
    }


@app.get("/v1/models/current", tags=["models"])
def current_model() -> dict[str, str | bool]:
    """Backward-compatible T20 current-model endpoint."""
    try:
        bundle = load_configured_t20_model()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    requires_player_context = model_requires_player_context(bundle)
    requires_historical_context = model_requires_historical_context(bundle)
    response: dict[str, str | bool] = {
        "format": "T20",
        "model_version": bundle.version,
        "requires_player_context": requires_player_context,
        "requires_historical_context": requires_historical_context,
    }
    if bundle.context_store is not None:
        response["context_as_of"] = bundle.context_store.as_of_date
    if requires_player_context and bundle.player_context_store is not None:
        response["player_context_before"] = bundle.player_context_store.before_date
    return response


@app.get("/v1/models/odi/current", tags=["models"])
def current_odi_model() -> dict[str, str | bool]:
    try:
        bundle = load_configured_odi_model()
        context = load_configured_odi_context()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    return {
        "format": "ODI",
        "model_version": bundle.version,
        "feature_count": str(len(bundle.features)),
        "context_before": context.before_date,
        "checkpoint_only_intervals": True,
    }


@app.get("/v1/models/test/current", tags=["models"])
def current_test_model() -> dict[str, str | bool]:
    try:
        bundle = load_configured_test_model()
        context = load_configured_test_context()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    return {
        "format": "TEST",
        "model_version": bundle.version,
        "feature_count": str(len(bundle.features)),
        "context_before": context.before_date,
        "checkpoint_only_predictions": True,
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


@app.post(
    "/v1/predict/odi/innings-total",
    response_model=ODIInningsTotalPrediction,
    tags=["predictions"],
)
def predict_odi_total(request: ODIPredictionRequest) -> ODIInningsTotalPrediction:
    try:
        bundle = load_configured_odi_model()
        context = load_configured_odi_context()
        return predict_live_odi(request, bundle, context)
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


@app.post(
    "/v1/predict/test/innings-total",
    response_model=TestInningsTotalPrediction,
    tags=["predictions"],
)
def predict_test_total(request: TestPredictionRequest) -> TestInningsTotalPrediction:
    try:
        bundle = load_configured_test_model()
        context = load_configured_test_context()
        return predict_live_test(request, bundle, context)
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


@app.post(
    "/v1/predict/innings-total",
    response_model=(
        InningsTotalPrediction | ODIInningsTotalPrediction | TestInningsTotalPrediction
    ),
    tags=["predictions"],
)
def predict_unified_innings_total(
    request: UnifiedPredictionRequest,
) -> InningsTotalPrediction | ODIInningsTotalPrediction | TestInningsTotalPrediction:
    """Dispatch to the existing validated handler selected by cricket format."""
    payload = request.format_payload()
    try:
        if request.format == CricketFormat.T20:
            return predict_t20_total(T20PredictionRequest.model_validate(payload))
        if request.format == CricketFormat.ODI:
            return predict_odi_total(ODIPredictionRequest.model_validate(payload))
        if request.format == CricketFormat.TEST:
            return predict_test_total(TestPredictionRequest.model_validate(payload))
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail="unsupported cricket format",
    )
