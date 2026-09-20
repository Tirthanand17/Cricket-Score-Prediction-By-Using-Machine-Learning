"""Prospective evaluation and integrated live-prediction HTTP routes."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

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
from cricket_predictor.live_feed.criclive import CricLiveClient, CricLiveProviderError
from cricket_predictor.live_feed.criclive_discovery import CricLiveDiscoveryCache
from cricket_predictor.live_feed.criclive_history import CricLiveCommentaryCache
from cricket_predictor.live_feed.criclive_snapshot import (
    CricLiveSnapshotNotReady,
    build_criclive_odi_snapshot,
)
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
def configured_criclive_provider() -> CricLiveClient:
    return CricLiveClient()


@lru_cache(maxsize=1)
def configured_criclive_discovery_cache() -> CricLiveDiscoveryCache:
    return CricLiveDiscoveryCache()


@lru_cache(maxsize=1)
def configured_criclive_commentary_cache() -> CricLiveCommentaryCache:
    return CricLiveCommentaryCache()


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


def _criclive_configured() -> bool:
    return bool(os.getenv("CRICLIVE_API_KEY", "").strip())


def _sportmonks_configured() -> bool:
    return bool(os.getenv("SPORTMONKS_API_TOKEN", "").strip())


@live_prediction_router.get("/status")
def live_prediction_status() -> dict[str, object]:
    chase_path = os.getenv("T20_CHASE_MODEL_PATH", "").strip()
    sportmonks_ready = _sportmonks_configured()
    criclive_ready = _criclive_configured()
    return {
        "provider": "sportmonks",
        "configured": sportmonks_ready,
        "mode": "multi_provider_live_score_and_ball_by_ball",
        "prediction_scope": "first-innings analytics plus validated T20 second innings",
        "providers": {
            "sportmonks": {
                "configured": sportmonks_ready,
                "role": "primary",
                "prediction_support": ["T20", "ODI", "TEST", "T20_chase"],
            },
            "criclive": {
                "configured": criclive_ready,
                "role": "coverage_fallback",
                "prediction_support": ["ODI_first_innings"],
                "quota_aware_cache": True,
            },
        },
        "t20_second_innings_model_configured": bool(
            chase_path and Path(chase_path).is_file()
        ),
        "credentials_exposed_to_frontend": False,
    }


def _append_unique_matches(
    destination: list[dict[str, object]],
    incoming: list[dict[str, object]],
) -> None:
    known = {str(item.get("fixture_id") or "") for item in destination}
    for match in incoming:
        fixture_id = str(match.get("fixture_id") or "")
        if not fixture_id or fixture_id in known:
            continue
        known.add(fixture_id)
        destination.append(match)


@live_prediction_router.get("/matches")
def list_live_prediction_matches() -> dict[str, object]:
    if not _sportmonks_configured() and not _criclive_configured():
        raise HTTPException(status_code=503, detail="no live cricket provider is configured")

    matches: list[dict[str, object]] = []
    providers: dict[str, object] = {}

    if _sportmonks_configured():
        try:
            sportmonks = configured_live_provider()
            sportmonks_matches = sportmonks.list_live_fixtures()
            _append_unique_matches(matches, sportmonks_matches)
            providers["sportmonks"] = {
                "status": "ok",
                "count": len(sportmonks_matches),
                "diagnostics": sportmonks.last_live_diagnostics,
            }
        except SportmonksProviderError as exc:
            providers["sportmonks"] = {"status": "error", "detail": str(exc)}
    else:
        providers["sportmonks"] = {"status": "not_configured"}

    if _criclive_configured():
        try:
            criclive = configured_criclive_provider()
            discovery = configured_criclive_discovery_cache().get(criclive)
            criclive_matches = [
                item for item in discovery.get("matches", []) if isinstance(item, dict)
            ]
            _append_unique_matches(matches, criclive_matches)
            providers["criclive"] = {
                "status": discovery.get("status"),
                "count": len(criclive_matches),
                "blocked_until": discovery.get("blocked_until"),
                "fetched_at": discovery.get("fetched_at"),
            }
        except CricLiveProviderError as exc:
            providers["criclive"] = {"status": "error", "detail": str(exc)}
    else:
        providers["criclive"] = {"status": "not_configured"}

    return {
        "provider": "multi",
        "providers": providers,
        "matches": matches,
        "count": len(matches),
    }


def _test_checkpoint(legal_balls: int) -> tuple[bool, int | None]:
    checkpoints = (120, 240, 360, 480, 600)
    if legal_balls in checkpoints:
        return True, legal_balls
    return False, next((value for value in checkpoints if value > legal_balls), None)


def _score_state(snapshot: NormalizedLiveInningsSnapshot) -> tuple[int, int, int]:
    if (
        snapshot.current_runs is not None
        and snapshot.current_wickets is not None
        and snapshot.current_legal_balls is not None
    ):
        return (
            snapshot.current_runs,
            snapshot.current_wickets,
            snapshot.current_legal_balls,
        )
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


def _prediction_exception_status(exc: HTTPException) -> str:
    detail = str(exc.detail).lower()
    if "context date mismatch" in detail or "player context date mismatch" in detail:
        return "context_refresh_required"
    if exc.status_code == 503:
        return "runtime_unavailable"
    return "input_not_ready"


def _criclive_cached_base(
    fixture_id: str,
    state: dict[str, Any],
) -> dict[str, object]:
    miniscore = state.get("latest_miniscore")
    header = state.get("latest_match_header")
    miniscore = miniscore if isinstance(miniscore, dict) else {}
    header = header if isinstance(header, dict) else {}
    innings_id = miniscore.get("innings_id")
    batting_id = miniscore.get("bat_team_id")
    team1 = header.get("team1") if isinstance(header.get("team1"), dict) else {}
    team2 = header.get("team2") if isinstance(header.get("team2"), dict) else {}
    if batting_id == team1.get("id"):
        batting, bowling = team1, team2
    elif batting_id == team2.get("id"):
        batting, bowling = team2, team1
    else:
        batting, bowling = {}, {}

    score: dict[str, object] = {
        "runs": miniscore.get("bat_team_score"),
        "wickets": miniscore.get("bat_team_wickets"),
        "overs": miniscore.get("overs"),
        "legal_balls": None,
        "balls_per_over": 6,
    }
    return {
        "provider": "criclive",
        "fixture_id": fixture_id,
        "format": miniscore.get("match_format") or header.get("format"),
        "innings_no": innings_id,
        "status": miniscore.get("state") or header.get("state"),
        "starting_at": header.get("start_time_gmt"),
        "match_date": None,
        "batting_team": batting.get("name"),
        "bowling_team": bowling.get("name"),
        "venue": header.get("venue"),
        "target_runs": miniscore.get("target"),
        "runs_required": None,
        "revised_target": False,
        "score": score,
        "players": {
            "batter": (
                miniscore.get("striker", {}).get("name")
                if isinstance(miniscore.get("striker"), dict)
                else None
            ),
            "non_striker": (
                miniscore.get("non_striker", {}).get("name")
                if isinstance(miniscore.get("non_striker"), dict)
                else None
            ),
            "bowler": (
                miniscore.get("bowler_striker", {}).get("name")
                if isinstance(miniscore.get("bowler_striker"), dict)
                else None
            ),
            "identity_status": "provider_native_ids",
        },
        "cache": {
            "collection_status": state.get("collection_status"),
            "coverage": state.get("coverage"),
            "last_provider_capture_at": state.get("last_provider_capture_at"),
            "blocked_until": state.get("blocked_until"),
        },
    }


def _criclive_match_prediction(fixture_id: str) -> dict[str, object]:
    if not _criclive_configured():
        raise HTTPException(status_code=503, detail="CricLive is not configured")

    try:
        client = configured_criclive_provider()
        cache = configured_criclive_commentary_cache()
        state = cache.collect(client, fixture_id)
    except CricLiveProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    base = _criclive_cached_base(fixture_id, state)
    collection_status = str(state.get("collection_status") or "")
    if collection_status in {"rate_limited", "cooldown"}:
        base.update(
            {
                "prediction_status": "provider_rate_limited",
                "prediction": None,
                "detail": (
                    "CricLive quota is temporarily limited; cached live evidence is "
                    "preserved and no additional provider call will be made during cooldown."
                ),
            }
        )
        return base

    try:
        snapshot = build_criclive_odi_snapshot(fixture_id, state)
    except CricLiveSnapshotNotReady as exc:
        base.update(
            {
                "prediction_status": exc.reason,
                "prediction": None,
                "detail": str(exc),
            }
        )
        return base

    runs, wickets, legal_balls = _score_state(snapshot)
    overs = (
        f"{legal_balls // snapshot.balls_per_over}."
        f"{legal_balls % snapshot.balls_per_over}"
    )
    base.update(
        {
            "format": snapshot.format.value,
            "innings_no": snapshot.innings_no,
            "match_date": snapshot.match_date.isoformat(),
            "batting_team": snapshot.batting_team,
            "bowling_team": snapshot.bowling_team,
            "venue": snapshot.venue,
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
    )

    if _limited_overs_innings_complete(
        snapshot,
        wickets=wickets,
        legal_balls=legal_balls,
        fixture_status=base.get("status"),
        runs=runs,
    ):
        base.update(
            {
                "prediction_status": "innings_complete",
                "prediction": None,
                "detail": f"Innings 1 is complete at {runs}/{wickets}.",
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
        base.update(
            {
                "prediction_status": _prediction_exception_status(exc),
                "prediction": None,
                "detail": str(exc.detail),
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


@live_prediction_router.get("/matches/{fixture_id}")
def live_match_prediction(fixture_id: str) -> dict[str, object]:
    if fixture_id.startswith("criclive:"):
        return _criclive_match_prediction(fixture_id)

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
            if snapshot.format == CricketFormat.T20:
                detail = (
                    f"Innings 1 is complete at {runs}/{wickets}. Waiting for innings 2 "
                    "to begin; the T20 chase model will activate after the first legal "
                    "delivery for a standard target."
                )
            else:
                detail = f"Innings 1 is complete at {runs}/{wickets}."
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
        base.update(
            {
                "prediction_status": _prediction_exception_status(exc),
                "prediction": None,
                "detail": str(exc.detail),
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
