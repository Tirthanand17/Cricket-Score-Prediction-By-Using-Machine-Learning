"""Fail-closed routing for production cricket prediction requests."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.domain.schemas import (
    LivePredictionRequest,
    ODIPredictionRequest,
    T20PredictionRequest,
    TestPredictionRequest,
)
from cricket_predictor.service.production_registry import (
    ProductionModelRecord,
    ProductionModelRegistry,
)


class PredictionRoutingError(ValueError):
    """A payload cannot be safely routed to a validated format contract."""


class ModelNotPromotedError(RuntimeError):
    """The research-validated model has not passed production promotion gates."""


REQUEST_MODELS = {
    CricketFormat.T20: T20PredictionRequest,
    CricketFormat.ODI: ODIPredictionRequest,
    CricketFormat.TEST: TestPredictionRequest,
}


def parse_live_prediction_request(payload: Mapping[str, Any]) -> LivePredictionRequest:
    """Parse one request using the schema associated with its explicit format."""
    raw_format = payload.get("format")
    if raw_format is None:
        raise PredictionRoutingError("prediction request must include format")
    try:
        format_ = CricketFormat(str(raw_format))
    except ValueError as exc:
        raise PredictionRoutingError(f"unsupported prediction format: {raw_format}") from exc
    model = REQUEST_MODELS[format_]
    return model.model_validate(dict(payload))


def resolve_production_model(
    request: LivePredictionRequest,
    registry: ProductionModelRegistry,
) -> ProductionModelRecord:
    """Resolve a request to a promoted model record or fail closed.

    T20 and ODI models are live-state models; their registry checkpoints are
    evaluation anchors, not serving restrictions. The Test model itself is
    checkpoint-only, which is enforced by ``TestPredictionRequest``.
    """
    record = registry.record_for(request.format)
    expected_contract = type(request).__name__
    if record.request_contract != expected_contract:
        raise PredictionRoutingError(
            f"registry contract mismatch for {request.format.value}: "
            f"expected {record.request_contract}, got {expected_contract}"
        )
    if not record.promotable:
        blockers = "; ".join(record.deployment_blockers) or "serving is disabled"
        raise ModelNotPromotedError(
            f"{request.format.value} model is not promoted for production traffic: {blockers}"
        )
    return record
