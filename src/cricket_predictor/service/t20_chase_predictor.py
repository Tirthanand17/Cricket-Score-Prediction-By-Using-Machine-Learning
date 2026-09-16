"""Serving feature construction for T20 second-innings terminal-score models."""

from __future__ import annotations

import pandas as pd

from cricket_predictor.domain.chase_schemas import T20ChasePredictionRequest
from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.domain.schemas import InningsTotalPrediction, PredictionInterval
from cricket_predictor.modeling.t20_chase import (
    T20ChaseModelBundle,
    predict_t20_chase,
)


def build_live_t20_chase_feature_frame(
    request: T20ChasePredictionRequest,
    bundle: T20ChaseModelBundle,
) -> pd.DataFrame:
    """Build exactly the target-aware numeric contract used during chase training."""
    scheduled_balls = request.scheduled_overs * request.balls_per_over
    balls_remaining = scheduled_balls - request.legal_balls
    current_run_rate = request.runs * request.balls_per_over / request.legal_balls
    projected_score_current_rr = request.runs * scheduled_balls / request.legal_balls
    progress_fraction = request.legal_balls / scheduled_balls
    runs_required = request.target_runs - request.runs
    required_run_rate = runs_required * request.balls_per_over / balls_remaining
    phase_code = 0.0 if progress_fraction <= 0.30 else (1.0 if progress_fraction <= 0.75 else 2.0)

    features: dict[str, float] = {
        "current_runs": float(request.runs),
        "current_wickets": float(request.wickets),
        "wickets_in_hand": float(10 - request.wickets),
        "legal_balls": float(request.legal_balls),
        "balls_remaining": float(balls_remaining),
        "progress_fraction": float(progress_fraction),
        "current_run_rate": float(current_run_rate),
        "projected_score_current_rr": float(projected_score_current_rr),
        "target_runs": float(request.target_runs),
        "runs_required": float(runs_required),
        "required_run_rate": float(required_run_rate),
        "target_progress_fraction": float(request.runs / request.target_runs),
        "required_rate_gap": float(required_run_rate - current_run_rate),
        "runs_last_6": float(request.runs_last_6),
        "runs_last_12": float(request.runs_last_12),
        "runs_last_18": float(request.runs_last_18),
        "wickets_last_12": float(request.wickets_last_12),
        "dot_rate_last_12": float(request.dot_rate_last_12),
        "boundary_rate_last_12": float(request.boundary_rate_last_12),
        "phase_code": phase_code,
    }

    missing = [feature for feature in bundle.features if feature not in features]
    if missing:
        raise RuntimeError(f"chase serving feature parity failure: missing {missing}")
    return pd.DataFrame([{feature: features[feature] for feature in bundle.features}])


def predict_live_t20_chase(
    request: T20ChasePredictionRequest,
    bundle: T20ChaseModelBundle,
) -> InningsTotalPrediction:
    """Predict the terminal second-innings score with calibrated uncertainty."""
    frame = build_live_t20_chase_feature_frame(request, bundle)
    prediction = predict_t20_chase(bundle, frame).iloc[0]
    return InningsTotalPrediction(
        format=CricketFormat.T20,
        point_prediction=float(prediction["point_prediction"]),
        median=float(prediction["q50"]),
        interval_50=PredictionInterval(
            lower=float(prediction["q25"]),
            upper=float(prediction["q75"]),
        ),
        interval_80=PredictionInterval(
            lower=float(prediction["q10"]),
            upper=float(prediction["q90"]),
        ),
        interval_90=PredictionInterval(
            lower=float(prediction["q05"]),
            upper=float(prediction["q95"]),
        ),
        model_version=bundle.version,
        context_as_of="request-only-chase-v1",
    )
