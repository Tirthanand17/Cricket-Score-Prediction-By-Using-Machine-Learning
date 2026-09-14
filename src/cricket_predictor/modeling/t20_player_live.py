"""Frozen production-candidate trainer selected by T20 tuning and calibration gates."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from xgboost import XGBRegressor

from cricket_predictor.features.t20 import T20_PLAYER_LIVE_FEATURES
from cricket_predictor.modeling.ensemble import STAGES, build_training_sample_weights
from cricket_predictor.modeling.t20 import QUANTILES, T20ModelBundle

FROZEN_POINT_MODEL_NAME = "extra_trees"
FROZEN_HALF_LIFE_DAYS = 730.0
FROZEN_TRAINING_JOBS = 1


def frozen_point_model() -> ExtraTreesRegressor:
    """Return the exact Extra Trees point architecture selected by research.

    Single-thread fitting is an execution-level reproducibility constraint, not a
    model-selection change. The previous all-core setting reproduced slightly
    different calibration predictions on independent hosted runners even with the
    same random seed, so the final pre-holdout artifact is built deterministically.
    """
    return ExtraTreesRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        max_features=0.85,
        bootstrap=False,
        random_state=43,
        n_jobs=FROZEN_TRAINING_JOBS,
    )


def frozen_quantile_model(alpha: float) -> XGBRegressor:
    """Return one fixed quantile model used only for calibrated uncertainty."""
    if alpha not in QUANTILES:
        raise ValueError(f"unsupported frozen T20 quantile: {alpha}")
    return XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=alpha,
        n_estimators=650,
        learning_rate=0.03,
        max_depth=7,
        min_child_weight=5,
        subsample=0.88,
        colsample_bytree=0.90,
        reg_alpha=0.08,
        reg_lambda=1.8,
        random_state=42,
        n_jobs=FROZEN_TRAINING_JOBS,
        tree_method="hist",
    )


def train_frozen_t20_player_live_candidate(
    train: pd.DataFrame,
    *,
    half_life_days: float = FROZEN_HALF_LIFE_DAYS,
) -> T20ModelBundle:
    """Train the frozen state + live + player candidate without model selection.

    Hyperparameters and the feature contract are fixed from the completed tuning
    gate. This function must not inspect the final holdout or tune from its output.
    """
    features = list(T20_PLAYER_LIVE_FEATURES)
    _validate_candidate_frame(train, features)

    target = (
        train["final_score"].to_numpy(dtype=float)
        - train["current_runs"].to_numpy(dtype=float)
    )
    if np.any(target < 0):
        raise ValueError("final score cannot be below current score")

    sample_weight = build_training_sample_weights(
        train,
        half_life_days=half_life_days,
    )
    x_train = train[features]

    point_model = frozen_point_model()
    point_model.fit(x_train, target, sample_weight=sample_weight)

    quantile_models: dict[float, XGBRegressor] = {}
    for alpha in QUANTILES:
        model = frozen_quantile_model(alpha)
        model.fit(x_train, target, sample_weight=sample_weight)
        quantile_models[alpha] = model

    one_model = {FROZEN_POINT_MODEL_NAME: 1.0}
    weights = {"global": dict(one_model)}
    weights.update({stage: dict(one_model) for stage in STAGES})

    version = datetime.now(UTC).strftime("t20-player-live-frozen-%Y%m%dT%H%M%SZ")
    return T20ModelBundle(
        version=version,
        features=features,
        point_models={FROZEN_POINT_MODEL_NAME: point_model},
        ensemble_weights=weights,
        quantile_models=quantile_models,
        context_store=None,
        player_context_store=None,
    )


def _validate_candidate_frame(frame: pd.DataFrame, features: list[str]) -> None:
    required = set(features) | {"final_score", "current_runs", "match_id", "date"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"candidate training frame missing columns: {missing}")
    if frame.empty:
        raise ValueError("candidate training frame is empty")
    if frame[features + ["final_score"]].isna().any().any():
        raise ValueError("candidate training frame contains missing numeric values")
