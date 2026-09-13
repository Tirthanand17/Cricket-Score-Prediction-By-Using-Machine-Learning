"""Compare T20 feature groups on chronological historical tuning data only."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from cricket_predictor.features.derived import T20_DERIVED_FEATURES
from cricket_predictor.features.history import HISTORICAL_NUMERIC_FEATURES
from cricket_predictor.features.t20 import T20_STATE_FEATURES, build_t20_first_innings_features
from cricket_predictor.modeling.ensemble import build_training_sample_weights
from cricket_predictor.modeling.evaluate import checkpoint_metrics, regression_metrics
from cricket_predictor.modeling.split import chronological_split, split_tuning_calibration
from cricket_predictor.validation.data_quality import validate_normalized_frames


def _fit_predict(
    train: pd.DataFrame,
    tuning: pd.DataFrame,
    feature_names: list[str],
    *,
    half_life_days: float,
) -> np.ndarray:
    target = (
        train["final_score"].to_numpy(dtype=float)
        - train["current_runs"].to_numpy(dtype=float)
    )
    weights = build_training_sample_weights(train, half_life_days=half_life_days)

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=650,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=5,
        subsample=0.88,
        colsample_bytree=0.90,
        reg_alpha=0.08,
        reg_lambda=1.8,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    model.fit(train[feature_names], target, sample_weight=weights)
    remaining = np.maximum(model.predict(tuning[feature_names]), 0.0)
    return tuning["current_runs"].to_numpy(dtype=float) + remaining


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/t20_feature_ablation.json"),
    )
    parser.add_argument("--half-life-days", type=float, default=730.0)
    args = parser.parse_args()

    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    innings = pd.read_parquet(args.data_dir / "innings.parquet")
    deliveries = pd.read_parquet(args.data_dir / "deliveries.parquet")
    validate_normalized_frames(matches=matches, innings=innings, deliveries=deliveries)

    features = build_t20_first_innings_features(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
    )
    split = chronological_split(features)
    selection = split_tuning_calibration(split.validation)

    candidates = {
        "state_only": list(T20_STATE_FEATURES),
        "state_plus_history": [*T20_STATE_FEATURES, *HISTORICAL_NUMERIC_FEATURES],
        "full_engineered": [
            *T20_STATE_FEATURES,
            *HISTORICAL_NUMERIC_FEATURES,
            *T20_DERIVED_FEATURES,
        ],
    }

    results: dict[str, object] = {}
    for name, feature_names in candidates.items():
        prediction = _fit_predict(
            split.train,
            selection.tuning,
            feature_names,
            half_life_days=args.half_life_days,
        )
        results[name] = {
            "feature_count": len(feature_names),
            "point": regression_metrics(
                selection.tuning["final_score"].to_numpy(dtype=float),
                prediction,
            ),
            "at_fixed_checkpoints": checkpoint_metrics(selection.tuning, prediction),
        }

    ranking = sorted(
        results,
        key=lambda name: float(results[name]["point"]["mae"]),
    )
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": "archived historical tuning data only; final holdout untouched",
        "train_matches": int(split.train["match_id"].nunique()),
        "tuning_matches": int(selection.tuning["match_id"].nunique()),
        "ranking_by_mae": ranking,
        "results": results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
