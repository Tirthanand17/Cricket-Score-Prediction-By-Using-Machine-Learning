"""Test first-innings checkpoint feature construction and serving."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.domain.schemas import (
    PredictionInterval,
    TestInningsTotalPrediction,
    TestPredictionRequest,
)
from cricket_predictor.features.test_context_store import TestServingContextStore
from cricket_predictor.features.test_first_innings import TEST_CHECKPOINTS
from cricket_predictor.modeling.test_serving import (
    TestModelBundle,
    calibrated_test_intervals,
    predict_test_bundle,
    validated_test_checkpoint_label,
)
from cricket_predictor.service.predictor import PredictionInputError


def build_live_test_feature_frame(
    request: TestPredictionRequest,
    bundle: TestModelBundle,
    context: TestServingContextStore,
) -> pd.DataFrame:
    """Build the exact validated 20-feature Test checkpoint frame."""
    request_date = request.match_date.isoformat()
    if context.before_date != request_date:
        raise PredictionInputError(
            "Test context date mismatch: "
            f"context is strictly before {context.before_date}, "
            f"request match_date is {request_date}"
        )

    checkpoint = validated_test_checkpoint_label(request.legal_balls)
    if checkpoint is None:
        raise PredictionInputError("Test prediction requires an exact validated checkpoint")
    checkpoint_code_by_label = {
        label: float(index) for index, label in enumerate(TEST_CHECKPOINTS)
    }

    features: dict[str, float] = {
        "current_runs": float(request.runs),
        "current_wickets": float(request.wickets),
        "wickets_in_hand": float(10 - request.wickets),
        "legal_balls": float(request.legal_balls),
        "current_run_rate": float(
            request.runs * request.balls_per_over / request.legal_balls
        ),
        "runs_last_12": float(request.runs_last_12),
        "runs_last_30": float(request.runs_last_30),
        "runs_last_60": float(request.runs_last_60),
        "wickets_last_30": float(request.wickets_last_30),
        "wickets_last_60": float(request.wickets_last_60),
        "dot_rate_last_30": float(request.dot_rate_last_30),
        "boundary_rate_last_30": float(request.boundary_rate_last_30),
        "checkpoint_code": checkpoint_code_by_label[checkpoint],
    }
    features.update(
        context.features(
            batting_team=request.batting_team,
            bowling_team=request.bowling_team,
            venue=request.venue,
        )
    )

    frame = pd.DataFrame([features])
    missing = [feature for feature in bundle.features if feature not in frame.columns]
    if missing:
        raise RuntimeError(f"Test serving feature parity failure: missing {missing}")
    numeric = frame[bundle.features].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise RuntimeError("Test serving feature frame contains non-finite values")
    return frame[bundle.features].copy()


def predict_live_test(
    request: TestPredictionRequest,
    bundle: TestModelBundle,
    context: TestServingContextStore,
) -> TestInningsTotalPrediction:
    """Predict the observed terminal first-innings total at a frozen checkpoint."""
    frame = build_live_test_feature_frame(request, bundle, context)
    point = float(predict_test_bundle(bundle, frame)[0])
    checkpoint, intervals = calibrated_test_intervals(
        bundle,
        point_prediction=point,
        current_runs=float(request.runs),
        legal_balls=request.legal_balls,
    )
    return TestInningsTotalPrediction(
        format=CricketFormat.TEST,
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
        checkpoint=checkpoint,
        model_version=bundle.version,
        context_before=context.before_date,
    )
