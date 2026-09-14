"""Model-serving feature construction and prediction orchestration."""

from __future__ import annotations

import pandas as pd

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.domain.schemas import (
    InningsTotalPrediction,
    PredictionInterval,
    T20PredictionRequest,
)
from cricket_predictor.features.derived import (
    T20_LIVE_DERIVED_FEATURES,
    T20_PRIOR_DERIVED_FEATURES,
    add_t20_live_derived_features,
    add_t20_prior_derived_features,
)
from cricket_predictor.features.history import HISTORICAL_NUMERIC_FEATURES
from cricket_predictor.features.player_history import PLAYER_NUMERIC_FEATURES
from cricket_predictor.modeling.portable import predict_t20_portable_streaming
from cricket_predictor.modeling.t20 import T20ModelBundle, predict_t20


class PredictionInputError(ValueError):
    """The live request cannot satisfy the configured model feature contract."""


def model_requires_historical_context(bundle: T20ModelBundle) -> bool:
    """Return whether serving the bundle needs team/venue historical priors."""
    required = set(HISTORICAL_NUMERIC_FEATURES) | set(T20_PRIOR_DERIVED_FEATURES)
    return any(feature in required for feature in bundle.features)


def model_requires_player_context(bundle: T20ModelBundle) -> bool:
    """Return whether serving the bundle needs date-scoped player priors."""
    return any(feature in PLAYER_NUMERIC_FEATURES for feature in bundle.features)


def build_live_t20_feature_frame(
    request: T20PredictionRequest,
    bundle: T20ModelBundle,
) -> pd.DataFrame:
    """Build the exact numeric feature contract expected by the T20 model."""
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

    if model_requires_historical_context(bundle):
        context = bundle.context_store
        if context is None:
            raise RuntimeError("model bundle has no historical context store")
        features.update(
            context.features(
                batting_team=request.batting_team,
                bowling_team=request.bowling_team,
                venue=request.venue,
            )
        )

    required_player_features = [
        feature for feature in PLAYER_NUMERIC_FEATURES if feature in bundle.features
    ]
    if required_player_features:
        player_context = bundle.player_context_store
        if player_context is None:
            raise RuntimeError(
                "player-aware model bundle has no deployable player context store"
            )

        missing_fields: list[str] = []
        if request.match_date is None:
            missing_fields.append("match_date")
        if any(feature.startswith("batter_prior_") for feature in required_player_features):
            if request.batter_id is None:
                missing_fields.append("batter_id")
        if any(
            feature.startswith("non_striker_prior_") for feature in required_player_features
        ):
            if request.non_striker_id is None:
                missing_fields.append("non_striker_id")
        if any(feature.startswith("bowler_prior_") for feature in required_player_features):
            if request.bowler_id is None:
                missing_fields.append("bowler_id")
        if missing_fields:
            raise PredictionInputError(
                "player-aware model requires request fields: "
                + ", ".join(missing_fields)
            )

        match_date = request.match_date.isoformat()
        if player_context.before_date != match_date:
            raise PredictionInputError(
                "player context date mismatch: "
                f"context is strictly before {player_context.before_date}, "
                f"request match_date is {match_date}"
            )

        features.update(
            player_context.features(
                batter_id=request.batter_id,
                non_striker_id=request.non_striker_id,
                bowler_id=request.bowler_id,
            )
        )

    frame = pd.DataFrame([features])
    if any(feature in T20_LIVE_DERIVED_FEATURES for feature in bundle.features):
        frame = add_t20_live_derived_features(frame)
    if any(feature in T20_PRIOR_DERIVED_FEATURES for feature in bundle.features):
        frame = add_t20_prior_derived_features(frame)

    missing = [feature for feature in bundle.features if feature not in frame.columns]
    if missing:
        raise RuntimeError(f"serving feature parity failure: missing {missing}")
    return frame[bundle.features].copy()


def predict_live_t20(
    request: T20PredictionRequest,
    bundle: T20ModelBundle,
) -> InningsTotalPrediction:
    """Predict a first-innings total with calibrated uncertainty outputs."""
    frame = build_live_t20_feature_frame(request, bundle)
    portable_root = getattr(bundle, "portable_root", None)
    if portable_root is None:
        prediction = predict_t20(bundle, frame).iloc[0]
    else:
        prediction = predict_t20_portable_streaming(
            portable_root,
            frame,
            verify=False,
        ).iloc[0]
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
        context_as_of=_serving_context_as_of(bundle),
    )


def _serving_context_as_of(bundle: T20ModelBundle) -> str:
    if model_requires_player_context(bundle) and bundle.player_context_store is not None:
        return bundle.player_context_store.before_date
    if model_requires_historical_context(bundle) and bundle.context_store is not None:
        return bundle.context_store.as_of_date
    return "request-only"
