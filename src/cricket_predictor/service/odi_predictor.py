"""ODI live feature construction and serving orchestration."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.domain.schemas import (
    ODIInningsTotalPrediction,
    ODIPredictionRequest,
    PredictionInterval,
)
from cricket_predictor.features.odi_context_store import ODIServingContextStore
from cricket_predictor.modeling.odi_serving import (
    ODIModelBundle,
    calibrated_odi_intervals,
    predict_odi_bundle,
)
from cricket_predictor.service.predictor import PredictionInputError


def build_live_odi_feature_frame(
    request: ODIPredictionRequest,
    bundle: ODIModelBundle,
    context: ODIServingContextStore,
) -> pd.DataFrame:
    """Build the exact validated 31-feature ODI numeric frame."""
    request_date = request.match_date.isoformat()
    if context.before_date != request_date:
        raise PredictionInputError(
            "ODI context date mismatch: "
            f"context is strictly before {context.before_date}, "
            f"request match_date is {request_date}"
        )

    scheduled_balls = request.scheduled_overs * request.balls_per_over
    balls_remaining = scheduled_balls - request.legal_balls
    progress_fraction = request.legal_balls / scheduled_balls
    current_run_rate = request.runs * request.balls_per_over / request.legal_balls
    projected_score_current_rr = request.runs * scheduled_balls / request.legal_balls
    phase_code = 0.0 if progress_fraction <= 0.20 else (
        1.0 if progress_fraction <= 0.80 else 2.0
    )

    features: dict[str, float] = {
        "current_runs": float(request.runs),
        "current_wickets": float(request.wickets),
        "wickets_in_hand": float(10 - request.wickets),
        "legal_balls": float(request.legal_balls),
        "balls_remaining": float(balls_remaining),
        "progress_fraction": float(progress_fraction),
        "current_run_rate": float(current_run_rate),
        "projected_score_current_rr": float(projected_score_current_rr),
        "runs_last_12": float(request.runs_last_12),
        "runs_last_30": float(request.runs_last_30),
        "runs_last_60": float(request.runs_last_60),
        "wickets_last_30": float(request.wickets_last_30),
        "dot_rate_last_30": float(request.dot_rate_last_30),
        "boundary_rate_last_30": float(request.boundary_rate_last_30),
        "phase_code": phase_code,
    }
    features.update(
        context.features(
            batting_team=request.batting_team,
            bowling_team=request.bowling_team,
            venue=request.venue,
            batter_id=request.batter_id,
            batter_name=request.batter_name,
            non_striker_id=request.non_striker_id,
            non_striker_name=request.non_striker_name,
            bowler_id=request.bowler_id,
            bowler_name=request.bowler_name,
        )
    )

    frame = pd.DataFrame([features])
    missing = [feature for feature in bundle.features if feature not in frame.columns]
    if missing:
        raise RuntimeError(f"ODI serving feature parity failure: missing {missing}")
    numeric = frame[bundle.features].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise RuntimeError("ODI serving feature frame contains non-finite values")
    return frame[bundle.features].copy()


def predict_live_odi(
    request: ODIPredictionRequest,
    bundle: ODIModelBundle,
    context: ODIServingContextStore,
) -> ODIInningsTotalPrediction:
    """Predict ODI total without inventing uncertainty between calibrated checkpoints."""
    frame = build_live_odi_feature_frame(request, bundle, context)
    point = float(predict_odi_bundle(bundle, frame)[0])
    calibrated = calibrated_odi_intervals(
        bundle,
        point_prediction=point,
        current_runs=float(request.runs),
        legal_balls=request.legal_balls,
    )

    if calibrated is None:
        return ODIInningsTotalPrediction(
            format=CricketFormat.ODI,
            point_prediction=point,
            uncertainty_status="point_only_between_calibrated_checkpoints",
            uncertainty_checkpoint=None,
            model_version=bundle.version,
            context_before=context.before_date,
        )

    label, intervals = calibrated
    return ODIInningsTotalPrediction(
        format=CricketFormat.ODI,
        point_prediction=point,
        interval_50=PredictionInterval(
            lower=intervals[50][0], upper=intervals[50][1]
        ),
        interval_80=PredictionInterval(
            lower=intervals[80][0], upper=intervals[80][1]
        ),
        interval_90=PredictionInterval(
            lower=intervals[90][0], upper=intervals[90][1]
        ),
        uncertainty_status="calibrated_checkpoint",
        uncertainty_checkpoint=label,
        model_version=bundle.version,
        context_before=context.before_date,
    )
