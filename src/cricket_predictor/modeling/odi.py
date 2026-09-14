"""Deterministic point-model helpers for pre-final historical ODI research."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor

from cricket_predictor.features.odi import ODI_NUMERIC_FEATURES
from cricket_predictor.modeling.ensemble import build_training_sample_weights

ODI_POINT_MODEL_NAMES = ("xgboost", "extra_trees", "hist_gradient_boosting")


def select_odi_training_rows(
    frame: pd.DataFrame,
    *,
    stride_balls: int = 6,
) -> pd.DataFrame:
    """Deterministically keep over-end states for resource-bounded training.

    Tuning and later evaluation remain unsampled. The training stride is fixed
    before tuning so it cannot be adapted to tuning performance.
    """
    if stride_balls <= 0:
        raise ValueError("stride_balls must be positive")
    if "legal_balls" not in frame:
        raise ValueError("training frame must contain legal_balls")

    legal_balls = frame["legal_balls"].to_numpy(dtype=float)
    if not np.all(np.isclose(legal_balls, np.round(legal_balls))):
        raise ValueError("legal_balls must be integer-valued")
    selected = frame.loc[(np.round(legal_balls).astype(int) % stride_balls) == 0].copy()
    if selected.empty:
        raise ValueError("ODI training stride produced no rows")
    return selected.reset_index(drop=True)


def make_odi_extra_trees_model() -> ExtraTreesRegressor:
    """Return the frozen Extra Trees configuration selected on ODI tuning."""
    return ExtraTreesRegressor(
        n_estimators=300,
        min_samples_leaf=5,
        max_depth=24,
        max_features=0.85,
        bootstrap=False,
        random_state=43,
        n_jobs=1,
    )


def fit_odi_extra_trees(
    train: pd.DataFrame,
    *,
    feature_columns: Sequence[str] = ODI_NUMERIC_FEATURES,
    half_life_days: float = 1095.0,
) -> ExtraTreesRegressor:
    """Fit the frozen Extra Trees candidate against remaining-runs target."""
    columns = list(feature_columns)
    _validate_odi_frame(train, feature_columns=columns)
    current = train["current_runs"].to_numpy(dtype=float)
    target = train["final_score"].to_numpy(dtype=float) - current
    if np.any(target < 0):
        raise ValueError("final ODI score cannot be below current score")

    weights = build_training_sample_weights(train, half_life_days=half_life_days)
    model = make_odi_extra_trees_model()
    model.fit(train[columns], target, sample_weight=weights)
    return model


def train_odi_point_models(
    train: pd.DataFrame,
    *,
    half_life_days: float = 1095.0,
) -> dict[str, Any]:
    """Train deterministic candidate regressors for remaining ODI runs."""
    _validate_odi_frame(train)
    x_train = train[ODI_NUMERIC_FEATURES]
    current = train["current_runs"].to_numpy(dtype=float)
    target = train["final_score"].to_numpy(dtype=float) - current
    if np.any(target < 0):
        raise ValueError("final ODI score cannot be below current score")

    weights = build_training_sample_weights(train, half_life_days=half_life_days)
    models: dict[str, Any] = {
        "xgboost": XGBRegressor(
            objective="reg:squarederror",
            n_estimators=500,
            learning_rate=0.03,
            max_depth=6,
            min_child_weight=5,
            subsample=0.88,
            colsample_bytree=0.90,
            reg_alpha=0.08,
            reg_lambda=1.8,
            random_state=42,
            n_jobs=1,
            tree_method="hist",
        ),
        "extra_trees": make_odi_extra_trees_model(),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            learning_rate=0.04,
            max_iter=300,
            max_leaf_nodes=31,
            min_samples_leaf=25,
            l2_regularization=1.5,
            random_state=44,
        ),
    }
    for model in models.values():
        model.fit(x_train, target, sample_weight=weights)
    return models


def predict_odi_feature_model(
    model: Any,
    frame: pd.DataFrame,
    *,
    feature_columns: Sequence[str] = ODI_NUMERIC_FEATURES,
) -> np.ndarray:
    """Predict final ODI total with an explicit numeric feature contract."""
    columns = list(feature_columns)
    _validate_odi_frame(frame, require_target=False, feature_columns=columns)
    current = frame["current_runs"].to_numpy(dtype=float)
    remaining = np.asarray(model.predict(frame[columns]), dtype=float)
    if remaining.shape != current.shape:
        raise ValueError("ODI point model returned an unexpected prediction shape")
    return current + np.maximum(remaining, 0.0)


def predict_odi_point_model(model: Any, frame: pd.DataFrame) -> np.ndarray:
    """Predict final total using the frozen baseline ODI feature contract."""
    return predict_odi_feature_model(
        model,
        frame,
        feature_columns=ODI_NUMERIC_FEATURES,
    )


def odi_current_rr_baseline(frame: pd.DataFrame) -> np.ndarray:
    """Return the transparent current-run-rate baseline for comparison."""
    required = {"current_runs", "projected_score_current_rr"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"ODI baseline frame missing columns: {missing}")
    current = frame["current_runs"].to_numpy(dtype=float)
    projected = frame["projected_score_current_rr"].to_numpy(dtype=float)
    return np.maximum(projected, current)


def choose_odi_point_candidate(candidate_reports: dict[str, dict[str, Any]]) -> str:
    """Choose by fixed-checkpoint MAE, then overall MAE/RMSE, then name."""
    if not candidate_reports:
        raise ValueError("candidate reports cannot be empty")

    def ranking(item: tuple[str, dict[str, Any]]) -> tuple[float, float, float, str]:
        name, report = item
        return (
            float(report["mean_checkpoint_mae"]),
            float(report["overall"]["mae"]),
            float(report["overall"]["rmse"]),
            name,
        )

    return min(candidate_reports.items(), key=ranking)[0]


def _validate_odi_frame(
    frame: pd.DataFrame,
    *,
    require_target: bool = True,
    feature_columns: Sequence[str] = ODI_NUMERIC_FEATURES,
) -> None:
    columns = list(feature_columns)
    required = set(columns) | {"match_id", "date", "current_runs"}
    if require_target:
        required.add("final_score")
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"ODI model frame missing columns: {missing}")
    if frame.empty:
        raise ValueError("ODI model frame is empty")

    numeric_columns = list(columns)
    if require_target:
        numeric_columns.append("final_score")
    numeric = frame[numeric_columns].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("ODI model frame contains non-finite numeric values")
