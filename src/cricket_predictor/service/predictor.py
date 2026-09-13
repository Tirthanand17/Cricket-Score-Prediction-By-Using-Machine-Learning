"""Model-serving feature construction and prediction orchestration."""

from __future__ import annotations

import pandas as pd

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.domain.schemas import (
    InningsTotalPrediction,
    PredictionInterval,
    T20PredictionRequest,
)
from cricket_predictor.features.derived import add_t20_derived_features
from cricket_predictor.features.t20 import T20_NUMERIC_FEATURES
from cricket_predictor.modeling.t20 import T20ModelBundle, predict_t20


def build_live_t20_feature_frame(
    request: T20PredictionRequest,
    bundle: T20ModelBundle,
) -> pd.DataFrame:
    """Build the exact numeric feature contract expected by the T20 model."""
    context = bundle.context_store
    if context is None:
        raise RuntimeError("model bundle has no historical context store")

    scheduled_balls = request.scheduled_overs * request.balls_per_over
    balls_remaining = scheduled_balls - request.legal_balls
    current_run_rate = request.runs * request.balls_per_over / request.legal_balls
    projected_score_current_rr = request.runs * scheduled_balls / request.legal_balls
    phase_code = 0.0 if request.legal_balls <= 36 else (1.0 if request.legal_balls <= 90 else 2.0)

    features: dict[str, float] = {
        "current_runs": float(request.runs),
        "current_wickets": float(request.wickets),
        "wickets_in_hand": float(10 - request.wickets),
        "legal_balls": float(request.legal_balls),
        "balls_remaining": float(balls_remaining),
        "progress_fraction": request.legal_balls / scheduled_balls,
        "current_run_rate": float(current_run_rate),
        "projected_score_current_rr": float(projected_score_current_rr),
        "runs_last_6": float(request.runs_last_6),
        "runs_last_12": float(request.runs_last_12),
        "runs_last_18": float(request.runs_last_18),
        "wickets_last_12": float(request.wickets_last_12),
        "dot_rate_last_12": float(request.dot_rate_last_12),
        "boundary_rate_last_12": float(request.boundary_rate_last_12),
        "phase_code": phase_code,
    }
    features.update(
        context.features(
            batting_team=request.batting_team,
            bowling_team=request.bowling_team,
            venue=request.venue,
        )
    )

    frame = add_t20_derived_features(pd.DataFrame([features]))
    missing = [feature for feature in T20_NUMERIC_FEATURES if feature not in frame.columns]
    if missing:
        raise RuntimeError(f"serving feature parity failure: missing {missing}")
    return frame[T20_NUMERIC_FEATURES].copy()


def predict_live_t20(
    request: T20PredictionRequest,
    bundle: T20ModelBundle,
) -> InningsTotalPrediction:
    """Predict a first-innings total with calibrated uncertainty outputs."""
    if bundle.context_store is None:
        raise RuntimeError("model bundle has no historical context store")

    frame = build_live_t20_feature_frame(request, bundle)
    prediction = predict_t20(bundle, frame).iloc[0]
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
        context_as_of=bundle.context_store.as_of_date,
    )
