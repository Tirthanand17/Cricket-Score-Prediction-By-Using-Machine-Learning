"""Prospective evaluation and integrated live-prediction HTTP routes."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, status

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.live_evaluation.live_state import (
    NormalizedLiveCaptureRequest,
    NormalizedLiveInningsSnapshot,
    build_t20_chase_prediction_request,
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
from cricket_predictor.live_feed.sportmonks import (
    SportmonksClient,
    SportmonksProviderError,
)
from cricket_predictor.modeling.t20_chase import (
    T20ChaseModelBundle,
    load_t20_chase_bundle,
)
from cricket_predictor.service.t20_chase_predictor import predict_live_t20_chase

router = APIRouter()
evaluation_router = APIRouter(prefix="/v1/live-evaluation", tags=["live-evaluation"])
live_prediction_router = APIRouter(prefix="/v1/live-prediction", tags=["live-prediction"])


@lru_cache(maxsize=1)
def configured_live_evaluation_store() -> LiveEvaluationStore:
    path = Path(os.getenv("LIVE_EVALUATION_DB_PATH", "data/live/live_evaluation.sqlite3"))
    return LiveEvaluationStore(path)


@lru_cache(maxsize=1)
def configured_live_provider() -> SportmonksClient:
    return SportmonksClient()


@lru_cache(maxsize=1)
def configured_t20_chase_model() -> T20ChaseModelBundle:
    configured = os.getenv("T20_CHASE_MODEL_PATH", "").strip()
    if not configured:
        raise RuntimeError("T20_CHASE_MODEL_PATH is not configured")
    path = Path(configured)
    if not path.is_file():
        raise RuntimeError("configured T20 chase model is unavailable")
    try:
        return load_t20_chase_bundle(path)
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError("failed to load configured T20 chase model") from exc


def _public_record(row: dict[str, object]) -> LiveEvaluationRecord:
    fields = LiveEvaluationRecord.model_fields
    payload = {key: value for key, value in row.items() if key in fields}
    return LiveEvaluationRecord.model_validate(payload)


def _capture(request: LiveEvaluationCaptureRequest) -> LiveEvaluationRecord:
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
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return _public_record(row)


@evaluation_router.post(
    "/capture",
    response_model=LiveEvaluationRecord,
    status_code=status.HTTP_201_CREATED,
)
def capture_live_prediction(request: LiveEvaluationCaptureRequest) -> LiveEvaluationRecord:
    return _capture(request)


@evaluation_router.post(
    "/capture-normalized",
    response_model=LiveEvaluationRecord,
    status_code=status.HTTP_201_CREATED,
)
def capture_normalized_live_prediction(
    request: NormalizedLiveCaptureRequest,
) -> LiveEvaluationRecord:
    try:
        prediction_request = build_unified_prediction_request(request.snapshot)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    checkpoint = request.checkpoint_label or default_checkpoint_label(request.snapshot)
    evidence = request.raw_provider_snapshot or request.snapshot.model_dump(mode="json")
    return _capture(
        LiveEvaluationCaptureRequest(
            provider=request.snapshot.provider,
            provider_fixture_id=request.snapshot.provider_fixture_id,
            checkpoint_label=checkpoint,
            prediction_request=prediction_request,
            raw_live_snapshot=evidence,
            provider_identity_status=request.snapshot.provider_identity_status,
            notes=request.notes,
        )
    )


@evaluation_router.post("/{record_id}/resolve", response_model=LiveEvaluationRecord)
def resolve_live_prediction(
    record_id: str,
    request: LiveEvaluationOutcomeRequest,
) -> LiveEvaluationRecord:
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


@evaluation_router.get("/records", response_model=list[LiveEvaluationRecord])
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


@evaluation_router.get("/summary", response_model=LiveEvaluationSummary)
def live_evaluation_summary(
    cricket_format: Literal["T20", "ODI", "TEST"] | None = None,
    checkpoint_label: str | None = None,
) -> LiveEvaluationSummary:
    summary = configured_live_evaluation_store().summary(
        cricket_format=cricket_format,
        checkpoint_label=checkpoint_label,
    )
    return LiveEvaluationSummary.model_validate(summary)


def _provider_or_503() -> SportmonksClient:
    try:
        return configured_live_provider()
    except SportmonksProviderError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _provider_failure(exc: SportmonksProviderError) -> HTTPException:
    return HTTPException(status_code=502, detail=str(exc))


@live_prediction_router.get("/status")
def live_prediction_status() -> dict[str, object]:
    chase_path = os.getenv("T20_CHASE_MODEL_PATH", "").strip()
    return {
        "provider": "sportmonks",
        "configured": bool(os.getenv("SPORTMONKS_API_TOKEN", "").strip()),
        "mode": "live_score_and_ball_by_ball",
        "prediction_scope": "first-innings analytics plus validated T20 second innings",
        "t20_second_innings_model_configured": bool(
            chase_path and Path(chase_path).is_file()
        ),
        "credentials_exposed_to_frontend": False,
    }


@live_prediction_router.get("/matches")
def list_live_prediction_matches() -> dict[str, object]:
    client = _provider_or_503()
    try:
        matches = client.list_live_fixtures()
    except SportmonksProviderError as exc:
        raise _provider_failure(exc) from exc
    return {"provider": "sportmonks", "matches": matches, "count": len(matches)}


def _test_checkpoint(legal_balls: int) -> tuple[bool, int | None]:
    checkpoints = (120, 240, 360, 480, 600)
    if legal_balls in checkpoints:
        return True, legal_balls
    return False, next((value for value in checkpoints if value > legal_balls), None)


def _score_state(snapshot: NormalizedLiveInningsSnapshot) -> tuple[int, int, int]:
    runs = sum(item.runs_total for item in snapshot.deliveries)
    wickets = sum(item.wickets for item in snapshot.deliveries)
    legal_balls = sum(item.is_legal for item in snapshot.deliveries)
    return runs, wickets, legal_balls


def _limited_overs_innings_complete(
    snapshot: NormalizedLiveInningsSnapshot,
    *,
    wickets: int,
    legal_balls: int,
    fixture_status: object,
    runs: int = 0,
) -> bool:
    if snapshot.format not in (CricketFormat.T20, CricketFormat.ODI):
        return False
    status_text = str(fixture_status or "").strip().lower()
    if "innings break" in status_text:
        return True
    if wickets >= 10:
        return True
    if (
        snapshot.innings_no == 2
        and snapshot.target_runs is not None
        and runs >= snapshot.target_runs
    ):
        return True
    if snapshot.scheduled_overs is None:
        return False
    return legal_balls >= snapshot.scheduled_overs * snapshot.balls_per_over


def _t20_second_innings_prediction(
    snapshot: NormalizedLiveInningsSnapshot,
    base: dict[str, object],
) -> dict[str, object]:
    if snapshot.revised_target:
        base.update(
            {
                "prediction_status": "revised_target_not_supported",
                "prediction": None,
                "detail": (
                    "This frozen T20 second-innings model excludes DLS/revised-target chases."
                ),
            }
        )
        return base

    try:
        request = build_t20_chase_prediction_request(snapshot)
    except ValueError as exc:
        base.update(
            {
                "prediction_status": "input_not_ready",
                "prediction": None,
                "detail": str(exc),
            }
        )
        return base

    try:
        bundle = configured_t20_chase_model()
        prediction = predict_live_t20_chase(request, bundle)
    except RuntimeError:
        base.update(
            {
                "prediction_status": "runtime_unavailable",
                "prediction": None,
                "detail": "T20 second-innings production artifact is unavailable.",
            }
        )
        return base

    base.update(
        {
            "prediction_status": "ready",
            "prediction": prediction.model_dump(mode="json"),
            "prediction_request": request.model_dump(mode="json"),
        }
    )
    return base


@live_prediction_router.get("/matches/{fixture_id}")
def live_match_prediction(fixture_id: str) -> dict[str, object]:
    client = _provider_or_503()
    try:
        fixture = client.get_fixture(fixture_id)
        snapshot = client.normalized_snapshot(fixture)
    except SportmonksProviderError as exc:
        raise _provider_failure(exc) from exc

    runs, wickets, legal_balls = _score_state(snapshot)
    overs = (
        f"{legal_balls // snapshot.balls_per_over}."
        f"{legal_balls % snapshot.balls_per_over}"
    )
    runs_required = (
        max(snapshot.target_runs - runs, 0) if snapshot.target_runs is not None else None
    )
    base: dict[str, object] = {
        "provider": "sportmonks",
        "fixture_id": snapshot.provider_fixture_id,
        "format": snapshot.format.value,
        "innings_no": snapshot.innings_no,
        "status": fixture.get("status"),
        "starting_at": fixture.get("starting_at"),
        "match_date": snapshot.match_date.isoformat(),
        "batting_team": snapshot.batting_team,
        "bowling_team": snapshot.bowling_team,
        "venue": snapshot.venue,
        "target_runs": snapshot.target_runs,
        "runs_required": runs_required,
        "revised_target": snapshot.revised_target,
        "score": {
            "runs": runs,
            "wickets": wickets,
            "legal_balls": legal_balls,
            "overs": overs,
            "balls_per_over": snapshot.balls_per_over,
        },
        "players": {
            "batter": snapshot.batter_name,
            "non_striker": snapshot.non_striker_name,
            "bowler": snapshot.bowler_name,
            "identity_status": snapshot.provider_identity_status,
        },
    }

    if _limited_overs_innings_complete(
        snapshot,
        wickets=wickets,
        legal_balls=legal_balls,
        fixture_status=fixture.get("status"),
        runs=runs,
    ):
        if snapshot.innings_no == 1:
            detail = (
                f"Innings 1 is complete at {runs}/{wickets}. Waiting for innings 2 to begin; "
                "the T20 chase model will activate after the first legal delivery for a "
                "standard target."
            )
            prediction_status = "innings_complete_waiting_for_next"
        else:
            detail = f"Innings {snapshot.innings_no} is complete at {runs}/{wickets}."
            prediction_status = "innings_complete"
        base.update(
            {
                "prediction_status": prediction_status,
                "prediction": None,
                "detail": detail,
            }
        )
        return base

    if snapshot.format == CricketFormat.T20 and snapshot.innings_no == 2:
        return _t20_second_innings_prediction(snapshot, base)

    if snapshot.innings_no != 1:
        base.update(
            {
                "prediction_status": "innings_model_unavailable",
                "prediction": None,
                "detail": (
                    "Automatic later-innings prediction is currently validated for "
                    "T20 innings 2 only."
                ),
            }
        )
        return base

    if snapshot.format == CricketFormat.TEST:
        at_checkpoint, next_checkpoint = _test_checkpoint(legal_balls)
        if not at_checkpoint:
            base.update(
                {
                    "prediction_status": "waiting_for_validated_checkpoint",
                    "prediction": None,
                    "next_checkpoint_legal_balls": next_checkpoint,
                    "next_checkpoint_overs": (
                        next_checkpoint // snapshot.balls_per_over
                        if next_checkpoint is not None
                        else None
                    ),
                }
            )
            return base

    try:
        prediction_request = build_unified_prediction_request(snapshot)
    except ValueError as exc:
        base.update(
            {
                "prediction_status": "input_not_ready",
                "prediction": None,
                "detail": str(exc),
            }
        )
        return base

    from backend.app.main import predict_unified_innings_total

    try:
        prediction = predict_unified_innings_total(prediction_request)
    except HTTPException as exc:
        detail = str(exc.detail)
        lower = detail.lower()
        if "context date mismatch" in lower or "player context date mismatch" in lower:
            reason = "context_refresh_required"
        elif exc.status_code == 503:
            reason = "runtime_unavailable"
        else:
            reason = "input_not_ready"
        base.update(
            {
                "prediction_status": reason,
                "prediction": None,
                "detail": detail,
            }
        )
        return base

    base.update(
        {
            "prediction_status": "ready",
            "prediction": prediction.model_dump(mode="json"),
            "prediction_request": prediction_request.model_dump(mode="json"),
        }
    )
    return base


router.include_router(evaluation_router)
router.include_router(live_prediction_router)
