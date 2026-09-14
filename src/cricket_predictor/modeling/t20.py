"""Advanced T20 innings-total point and uncertainty models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor

from cricket_predictor.features.context_store import T20HistoricalContextStore
from cricket_predictor.features.player_history import T20PlayerContextStore
from cricket_predictor.features.t20 import T20_NUMERIC_FEATURES
from cricket_predictor.modeling.calibration import (
    IntervalCalibration,
    apply_interval_calibration,
    fit_interval_calibration,
)
from cricket_predictor.modeling.ensemble import (
    STAGES,
    build_training_sample_weights,
    ensemble_prediction,
    tune_stage_weights,
)

QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
POINT_MODEL_NAMES = ("xgboost", "extra_trees", "hist_gradient_boosting")


@dataclass(slots=True)
class T20ModelBundle:
    version: str
    features: list[str]
    point_models: dict[str, Any]
    ensemble_weights: dict[str, dict[str, float]]
    quantile_models: dict[float, XGBRegressor]
    calibration: IntervalCalibration | None = None
    context_store: T20HistoricalContextStore | None = None
    player_context_store: T20PlayerContextStore | None = None
    target_name: str = "remaining_runs"
    portable_root: Path | None = None


def train_t20_models(
    train: pd.DataFrame,
    *,
    context_store: T20HistoricalContextStore | None = None,
    half_life_days: float = 730.0,
) -> T20ModelBundle:
    """Train diverse residual models on a leakage-safe chronological partition."""
    _validate_training_frame(train)
    features = list(T20_NUMERIC_FEATURES)
    x_train = train[features]
    y_remaining = (
        train["final_score"].to_numpy(dtype=float)
        - train["current_runs"].to_numpy(dtype=float)
    )
    if np.any(y_remaining < 0):
        raise ValueError("final score cannot be below current score")

    sample_weight = build_training_sample_weights(
        train,
        half_life_days=half_life_days,
    )

    xgboost = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=900,
        learning_rate=0.025,
        max_depth=7,
        min_child_weight=5,
        subsample=0.88,
        colsample_bytree=0.90,
        reg_alpha=0.08,
        reg_lambda=1.8,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    extra_trees = ExtraTreesRegressor(
        n_estimators=700,
        min_samples_leaf=2,
        max_features=0.85,
        bootstrap=False,
        random_state=43,
        n_jobs=-1,
    )
    hist_gradient_boosting = HistGradientBoostingRegressor(
        learning_rate=0.04,
        max_iter=500,
        max_leaf_nodes=31,
        min_samples_leaf=25,
        l2_regularization=1.5,
        random_state=44,
    )

    point_models: dict[str, Any] = {
        "xgboost": xgboost,
        "extra_trees": extra_trees,
        "hist_gradient_boosting": hist_gradient_boosting,
    }
    for model in point_models.values():
        model.fit(x_train, y_remaining, sample_weight=sample_weight)

    quantile_models: dict[float, XGBRegressor] = {}
    for alpha in QUANTILES:
        model = XGBRegressor(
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
            n_jobs=-1,
            tree_method="hist",
        )
        model.fit(x_train, y_remaining, sample_weight=sample_weight)
        quantile_models[alpha] = model

    equal = {name: 1.0 / len(POINT_MODEL_NAMES) for name in POINT_MODEL_NAMES}
    ensemble_weights = {"global": dict(equal)}
    ensemble_weights.update({stage: dict(equal) for stage in STAGES})

    version = datetime.now(UTC).strftime("t20-ensemble-%Y%m%dT%H%M%SZ")
    return T20ModelBundle(
        version=version,
        features=features,
        point_models=point_models,
        ensemble_weights=ensemble_weights,
        quantile_models=quantile_models,
        context_store=context_store,
    )


def tune_t20_ensemble(
    bundle: T20ModelBundle,
    tuning: pd.DataFrame,
    *,
    step: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Tune stage-specific blend weights on later, unseen chronological matches."""
    _validate_training_frame(tuning, features=bundle.features)
    predictions = point_model_predictions(bundle, tuning)
    bundle.ensemble_weights = tune_stage_weights(
        frame=tuning,
        model_predictions=predictions,
        step=step,
    )
    return bundle.ensemble_weights


def calibrate_t20_intervals(
    bundle: T20ModelBundle,
    calibration: pd.DataFrame,
) -> IntervalCalibration:
    """Fit conformal interval corrections on a partition unused for weight tuning."""
    _validate_training_frame(calibration, features=bundle.features)
    raw = predict_t20(bundle, calibration, apply_calibration=False)
    fitted = fit_interval_calibration(
        truth=calibration["final_score"].to_numpy(dtype=float),
        predictions=raw,
    )
    bundle.calibration = fitted
    return fitted


def point_model_predictions(
    bundle: T20ModelBundle,
    frame: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Return each point model's total-score forecast before ensembling."""
    x = frame[bundle.features]
    current = frame["current_runs"].to_numpy(dtype=float)
    output: dict[str, np.ndarray] = {}
    for name, model in bundle.point_models.items():
        remaining = np.asarray(model.predict(x), dtype=float)
        remaining = np.maximum(remaining, 0.0)
        output[name] = current + remaining
    return output


def predict_t20(
    bundle: T20ModelBundle,
    frame: pd.DataFrame,
    *,
    apply_calibration: bool = True,
) -> pd.DataFrame:
    """Return stage-ensemble point forecasts and ordered quantile intervals."""
    x = frame[bundle.features]
    current_runs = frame["current_runs"].to_numpy(dtype=float)

    model_predictions = point_model_predictions(bundle, frame)
    point = ensemble_prediction(
        frame=frame,
        model_predictions=model_predictions,
        weights=bundle.ensemble_weights,
    )
    point = np.maximum(point, current_runs)

    ordered_alphas = sorted(bundle.quantile_models)
    raw_remaining_quantiles = np.column_stack(
        [bundle.quantile_models[alpha].predict(x) for alpha in ordered_alphas]
    ).astype(float)
    raw_remaining_quantiles = np.maximum(raw_remaining_quantiles, 0.0)
    raw_totals = current_runs[:, None] + raw_remaining_quantiles
    ordered_quantiles = np.sort(raw_totals, axis=1)

    output = pd.DataFrame(
        {
            "current_runs": current_runs,
            "point_prediction": point,
        },
        index=frame.index,
    )
    for column_index, alpha in enumerate(ordered_alphas):
        output[f"q{int(alpha * 100):02d}"] = ordered_quantiles[:, column_index]

    if apply_calibration:
        output = apply_interval_calibration(output, bundle.calibration)
    return output


def save_t20_bundle(bundle: T20ModelBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_t20_bundle(path: Path) -> T20ModelBundle:
    bundle = joblib.load(path)
    if not isinstance(bundle, T20ModelBundle):
        raise TypeError("model artifact is not a T20ModelBundle")
    return bundle


def _validate_training_frame(
    frame: pd.DataFrame,
    *,
    features: list[str] | None = None,
) -> None:
    required_features = list(T20_NUMERIC_FEATURES if features is None else features)
    required = set(required_features) | {"final_score", "match_id", "date"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"training frame missing columns: {missing}")
    if frame.empty:
        raise ValueError("training frame is empty")
    if frame[required_features + ["final_score"]].isna().any().any():
        raise ValueError("training frame contains missing numeric values")
