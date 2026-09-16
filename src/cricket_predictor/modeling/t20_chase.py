"""T20 second-innings terminal-score point and uncertainty models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor

from cricket_predictor.features.t20_chase import T20_CHASE_NUMERIC_FEATURES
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
ResourceProfile = Literal["standard", "codespace"]


@dataclass(slots=True)
class T20ChaseModelBundle:
    """Frozen T20 second-innings terminal-score model bundle."""

    version: str
    features: list[str]
    point_models: dict[str, Any]
    ensemble_weights: dict[str, dict[str, float]]
    quantile_models: dict[float, XGBRegressor]
    calibration: IntervalCalibration | None = None
    target_name: str = "remaining_terminal_runs"


def train_t20_chase_models(
    train: pd.DataFrame,
    *,
    half_life_days: float = 730.0,
    resource_profile: ResourceProfile = "standard",
) -> T20ChaseModelBundle:
    """Train a target-aware model family on chronological second-innings rows.

    ``codespace`` deliberately caps parallelism and tree complexity so the research
    pipeline can run on a normal Codespaces VM without changing the feature contract
    or exposing the locked chronological holdout.
    """
    _validate_training_frame(train)
    if resource_profile == "standard":
        workers = -1
        xgb_estimators = 900
        xgb_depth = 7
        extra_estimators = 700
        extra_depth: int | None = None
        extra_leaf = 2
        extra_bootstrap = False
        hgb_iterations = 500
        hgb_leaf_nodes = 31
        hgb_min_leaf = 25
        quantile_estimators = 650
        quantile_depth = 7
    elif resource_profile == "codespace":
        workers = 2
        xgb_estimators = 320
        xgb_depth = 5
        extra_estimators = 220
        extra_depth = 18
        extra_leaf = 6
        extra_bootstrap = True
        hgb_iterations = 300
        hgb_leaf_nodes = 23
        hgb_min_leaf = 35
        quantile_estimators = 180
        quantile_depth = 4
    else:
        raise ValueError(f"unsupported T20 chase resource profile: {resource_profile}")

    features = list(T20_CHASE_NUMERIC_FEATURES)
    # Tree learners do not need float64 here; keeping the matrix in float32 materially
    # lowers peak resident memory on the Codespaces research runner.
    x_train = train[features].astype(np.float32, copy=False)
    y_remaining = (
        train["final_score"].to_numpy(dtype=np.float32)
        - train["current_runs"].to_numpy(dtype=np.float32)
    )
    if np.any(y_remaining < 0):
        raise ValueError("final score cannot be below current score")

    sample_weight = np.asarray(
        build_training_sample_weights(
            train,
            half_life_days=half_life_days,
        ),
        dtype=np.float32,
    )

    extra_kwargs: dict[str, object] = {}
    if extra_bootstrap:
        extra_kwargs.update({"bootstrap": True, "max_samples": 0.75})
    else:
        extra_kwargs["bootstrap"] = False

    point_models: dict[str, Any] = {
        "xgboost": XGBRegressor(
            objective="reg:squarederror",
            n_estimators=xgb_estimators,
            learning_rate=0.025 if resource_profile == "standard" else 0.04,
            max_depth=xgb_depth,
            min_child_weight=5,
            subsample=0.88,
            colsample_bytree=0.90,
            reg_alpha=0.08,
            reg_lambda=1.8,
            random_state=52,
            n_jobs=workers,
            tree_method="hist",
            max_bin=192 if resource_profile == "codespace" else 256,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=extra_estimators,
            min_samples_leaf=extra_leaf,
            max_depth=extra_depth,
            max_features=0.80 if resource_profile == "codespace" else 0.85,
            random_state=53,
            n_jobs=workers,
            **extra_kwargs,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            learning_rate=0.04,
            max_iter=hgb_iterations,
            max_leaf_nodes=hgb_leaf_nodes,
            min_samples_leaf=hgb_min_leaf,
            l2_regularization=1.5,
            random_state=54,
        ),
    }
    for name, model in point_models.items():
        print(f"Training T20 chase point model: {name}", flush=True)
        model.fit(x_train, y_remaining, sample_weight=sample_weight)

    quantile_models: dict[float, XGBRegressor] = {}
    for alpha in QUANTILES:
        print(f"Training T20 chase quantile model: q{int(alpha * 100):02d}", flush=True)
        model = XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=alpha,
            n_estimators=quantile_estimators,
            learning_rate=0.03 if resource_profile == "standard" else 0.05,
            max_depth=quantile_depth,
            min_child_weight=5,
            subsample=0.88,
            colsample_bytree=0.90,
            reg_alpha=0.08,
            reg_lambda=1.8,
            random_state=52,
            n_jobs=workers,
            tree_method="hist",
            max_bin=192 if resource_profile == "codespace" else 256,
        )
        model.fit(x_train, y_remaining, sample_weight=sample_weight)
        quantile_models[alpha] = model

    equal = {name: 1.0 / len(POINT_MODEL_NAMES) for name in POINT_MODEL_NAMES}
    ensemble_weights = {"global": dict(equal)}
    ensemble_weights.update({stage: dict(equal) for stage in STAGES})

    version = datetime.now(UTC).strftime("t20-chase-ensemble-%Y%m%dT%H%M%SZ")
    return T20ChaseModelBundle(
        version=version,
        features=features,
        point_models=point_models,
        ensemble_weights=ensemble_weights,
        quantile_models=quantile_models,
    )


def tune_t20_chase_ensemble(
    bundle: T20ChaseModelBundle,
    tuning: pd.DataFrame,
    *,
    step: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Tune stage-specific point-model weights on later unseen matches."""
    _validate_training_frame(tuning, features=bundle.features)
    predictions = point_model_predictions(bundle, tuning)
    bundle.ensemble_weights = tune_stage_weights(
        frame=tuning,
        model_predictions=predictions,
        step=step,
    )
    return bundle.ensemble_weights


def calibrate_t20_chase_intervals(
    bundle: T20ChaseModelBundle,
    calibration: pd.DataFrame,
) -> IntervalCalibration:
    """Fit interval corrections on a partition unused for weight tuning."""
    _validate_training_frame(calibration, features=bundle.features)
    raw = predict_t20_chase(bundle, calibration, apply_calibration=False)
    fitted = fit_interval_calibration(
        truth=calibration["final_score"].to_numpy(dtype=float),
        predictions=raw,
    )
    bundle.calibration = fitted
    return fitted


def point_model_predictions(
    bundle: T20ChaseModelBundle,
    frame: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Return each point model's second-innings terminal-total forecast."""
    x = frame[bundle.features].astype(np.float32, copy=False)
    current = frame["current_runs"].to_numpy(dtype=float)
    output: dict[str, np.ndarray] = {}
    for name, model in bundle.point_models.items():
        remaining = np.asarray(model.predict(x), dtype=float)
        output[name] = current + np.maximum(remaining, 0.0)
    return output


def predict_t20_chase(
    bundle: T20ChaseModelBundle,
    frame: pd.DataFrame,
    *,
    apply_calibration: bool = True,
) -> pd.DataFrame:
    """Return target-aware terminal-score forecasts and ordered intervals."""
    _validate_prediction_frame(frame, bundle.features)
    x = frame[bundle.features].astype(np.float32, copy=False)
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
        {"current_runs": current_runs, "point_prediction": point},
        index=frame.index,
    )
    for column_index, alpha in enumerate(ordered_alphas):
        output[f"q{int(alpha * 100):02d}"] = ordered_quantiles[:, column_index]

    if apply_calibration:
        output = apply_interval_calibration(output, bundle.calibration)
    return output


def save_t20_chase_bundle(bundle: T20ChaseModelBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_t20_chase_bundle(path: Path) -> T20ChaseModelBundle:
    bundle = joblib.load(path)
    if not isinstance(bundle, T20ChaseModelBundle):
        raise TypeError("model artifact is not a T20ChaseModelBundle")
    return bundle


def _validate_prediction_frame(frame: pd.DataFrame, features: list[str]) -> None:
    missing = sorted(set(features) - set(frame.columns))
    if missing:
        raise ValueError(f"prediction frame missing columns: {missing}")
    if frame.empty:
        raise ValueError("prediction frame is empty")
    if frame[features].isna().any().any():
        raise ValueError("prediction frame contains missing numeric values")


def _validate_training_frame(
    frame: pd.DataFrame,
    *,
    features: list[str] | None = None,
) -> None:
    required_features = list(
        T20_CHASE_NUMERIC_FEATURES if features is None else features
    )
    required = set(required_features) | {"final_score", "match_id", "date"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"training frame missing columns: {missing}")
    if frame.empty:
        raise ValueError("training frame is empty")
    if frame[required_features + ["final_score"]].isna().any().any():
        raise ValueError("training frame contains missing numeric values")
