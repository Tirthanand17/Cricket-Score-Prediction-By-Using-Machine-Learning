"""T20 innings-total point and uncertainty models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from cricket_predictor.features.context_store import T20HistoricalContextStore
from cricket_predictor.features.t20 import T20_NUMERIC_FEATURES

QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


@dataclass(slots=True)
class T20ModelBundle:
    version: str
    features: list[str]
    point_model: XGBRegressor
    quantile_models: dict[float, XGBRegressor]
    context_store: T20HistoricalContextStore | None = None


def train_t20_models(
    train: pd.DataFrame,
    *,
    context_store: T20HistoricalContextStore | None = None,
) -> T20ModelBundle:
    """Train point and quantile models on a leakage-safe T20 training partition."""
    _validate_training_frame(train)
    features = list(T20_NUMERIC_FEATURES)
    x_train = train[features]
    y_train = train["final_score"]

    point_model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=700,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=5,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1.5,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    point_model.fit(x_train, y_train)

    quantile_models: dict[float, XGBRegressor] = {}
    for alpha in QUANTILES:
        model = XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=alpha,
            n_estimators=500,
            learning_rate=0.035,
            max_depth=6,
            min_child_weight=5,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.5,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        )
        model.fit(x_train, y_train)
        quantile_models[alpha] = model

    version = datetime.now(UTC).strftime("t20-total-%Y%m%dT%H%M%SZ")
    return T20ModelBundle(
        version=version,
        features=features,
        point_model=point_model,
        quantile_models=quantile_models,
        context_store=context_store,
    )


def predict_t20(bundle: T20ModelBundle, frame: pd.DataFrame) -> pd.DataFrame:
    """Return point and ordered quantile predictions for feature rows."""
    x = frame[bundle.features]
    current_runs = frame["current_runs"].to_numpy(dtype=float)

    point = np.asarray(bundle.point_model.predict(x), dtype=float)
    point = np.maximum(point, current_runs)

    ordered_alphas = sorted(bundle.quantile_models)
    raw_quantiles = np.column_stack(
        [bundle.quantile_models[alpha].predict(x) for alpha in ordered_alphas]
    ).astype(float)
    raw_quantiles = np.maximum(raw_quantiles, current_runs[:, None])
    # Independently trained quantiles may cross. Sorting preserves valid intervals
    # until a later calibration layer is fitted on independent validation data.
    ordered_quantiles = np.sort(raw_quantiles, axis=1)

    output = pd.DataFrame({"point_prediction": point}, index=frame.index)
    for column_index, alpha in enumerate(ordered_alphas):
        output[f"q{int(alpha * 100):02d}"] = ordered_quantiles[:, column_index]
    return output


def save_t20_bundle(bundle: T20ModelBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_t20_bundle(path: Path) -> T20ModelBundle:
    bundle = joblib.load(path)
    if not isinstance(bundle, T20ModelBundle):
        raise TypeError("model artifact is not a T20ModelBundle")
    return bundle


def _validate_training_frame(frame: pd.DataFrame) -> None:
    required = set(T20_NUMERIC_FEATURES) | {"final_score", "match_id", "date"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"training frame missing columns: {missing}")
    if frame.empty:
        raise ValueError("training frame is empty")
    if frame[list(T20_NUMERIC_FEATURES) + ["final_score"]].isna().any().any():
        raise ValueError("training frame contains missing numeric values")
