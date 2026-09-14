"""Prospective live-evaluation HTTP routes.

These routes record predictions before an innings finishes and attach the terminal
score later. Historical model research remains separate from this live journal.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, status

from cricket_predictor.live_evaluation.live_state import (
    NormalizedLiveCaptureRequest,
    build_unified_prediction_request,
    default_checkpoint_label,
)
from cricket_predictor.live_evaluation.schemas import (
    LiveEvaluationCaptureRequest,
    LiveEvaluationOutcomeRequest,
    LiveEvaluationRecord,
    LiveEvaluationSummary,
)
from cricket_predictor.live_evaluation.store import LiveEvaluationStore

router = APIRouter(prefix="/v1/live-evaluation", tags=["live-evaluation"])


@lru_cache(maxsize=1)
def configured_live_evaluation_store() -> LiveEvaluationStore:
    path = Path(os.getenv("LIVE_EVALUATION_DB_PATH", "data/live/live_evaluation.sqlite3"))
    return LiveEvaluationStore(path)


def _public_record(row: dict[str, object]) -> LiveEvaluationRecord:
    fields = LiveEvaluationRecord.model_fields
    payload = {key: value for key, value in row.items() if key in fields}
    return LiveEvaluationRecord.model_validate(payload)


def _capture(
    request: LiveEvaluationCaptureRequest,
) -> LiveEvaluationRecord:
    # Lazy import avoids a module cycle while reusing the exact production handler.
    from backend.app.main import predict_unified_innings_total

    prediction = predict_unified_innings_total(request.prediction_request)
    request_payload = request.prediction_request.model_dump(mode="json")
    response_payload = prediction.model_dump(mode="json")
    try:
        row = configured_live_evaluation_store().capture(
            provider=request.provider,
            provider_fixture_id=request.provider_fixture_id,
            cricket_format=request.prediction_request.format.value,
            checkpoint_label=request.checkpoint_label,
            request_payload=request_payload,
            response_payload=response_payload,
            raw_live_snapshot=request.raw_live_snapshot,
            provider_identity_status=request.provider_identity_status,
            notes=request.notes,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return _public_record(row)


@router.post(
    "/capture",
    response_model=LiveEvaluationRecord,
    status_code=status.HTTP_201_CREATED,
)
def capture_live_prediction(request: LiveEvaluationCaptureRequest) -> LiveEvaluationRecord:
    """Run and immutably capture one genuinely prospective prediction."""
    return _capture(request)


@router.post(
    "/capture-normalized",
    response_model=LiveEvaluationRecord,
    status_code=status.HTTP_201_CREATED,
)
def capture_normalized_live_prediction(
    request: NormalizedLiveCaptureRequest,
) -> LiveEvaluationRecord:
    """Derive model inputs from chronological deliveries, then capture prediction."""
    try:
        prediction_request = build_unified_prediction_request(request.snapshot)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    checkpoint = request.checkpoint_label or default_checkpoint_label(request.snapshot)
    evidence = request.raw_provider_snapshot or request.snapshot.model_dump(mode="json")
    capture_request = LiveEvaluationCaptureRequest(
        provider=request.snapshot.provider,
        provider_fixture_id=request.snapshot.provider_fixture_id,
        checkpoint_label=checkpoint,
        prediction_request=prediction_request,
        raw_live_snapshot=evidence,
        provider_identity_status=request.snapshot.provider_identity_status,
        notes=request.notes,
    )
    return _capture(capture_request)


@router.post("/{record_id}/resolve", response_model=LiveEvaluationRecord)
def resolve_live_prediction(
    record_id: str,
    request: LiveEvaluationOutcomeRequest,
) -> LiveEvaluationRecord:
    """Attach the terminal innings score once; existing predictions cannot be edited."""
    try:
        row = configured_live_evaluation_store().resolve(
            record_id,
            actual_final_total=request.actual_final_total,
            outcome_source=request.outcome_source,
            outcome_reference=request.outcome_reference,
            raw_outcome_snapshot=request.raw_outcome_snapshot,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="live evaluation record not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _public_record(row)


@router.get("/records", response_model=list[LiveEvaluationRecord])
def list_live_predictions(
    cricket_format: Literal["T20", "ODI", "TEST"] | None = None,
    checkpoint_label: str | None = None,
    limit: int = Query(default=200, ge=1, le=2000),
) -> list[LiveEvaluationRecord]:
    rows = configured_live_evaluation_store().list_records(
        cricket_format=cricket_format,
        checkpoint_label=checkpoint_label,
        limit=limit,
    )
    return [_public_record(row) for row in rows]


@router.get("/summary", response_model=LiveEvaluationSummary)
def live_evaluation_summary(
    cricket_format: Literal["T20", "ODI", "TEST"] | None = None,
    checkpoint_label: str | None = None,
) -> LiveEvaluationSummary:
    summary = configured_live_evaluation_store().summary(
        cricket_format=cricket_format,
        checkpoint_label=checkpoint_label,
    )
    return LiveEvaluationSummary.model_validate(summary)
