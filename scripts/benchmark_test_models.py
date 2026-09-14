"""Benchmark frozen Test point-model candidates on the tuning partition only."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor

from cricket_predictor.features.test_first_innings import TEST_NUMERIC_FEATURES
from cricket_predictor.modeling.test_evaluate import evaluate_test_checkpoints


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _match_balanced_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby("match_id")["match_id"].transform("size").to_numpy(dtype=float)
    weights = 1.0 / counts
    return weights * (len(weights) / weights.sum())


def _candidate_models(policy: dict) -> dict[str, object]:
    specs = policy["candidate_models"]
    extra = specs["extra_trees"]
    hist = specs["hist_gradient_boosting"]
    xgb = specs["xgboost"]
    return {
        "extra_trees": ExtraTreesRegressor(**extra),
        "hist_gradient_boosting": HistGradientBoostingRegressor(**hist),
        "xgboost": XGBRegressor(**xgb),
    }


def _predict_total(model: object, frame: pd.DataFrame) -> np.ndarray:
    raw = np.asarray(model.predict(frame[TEST_NUMERIC_FEATURES]), dtype=float)
    remaining = np.maximum(raw, 0.0)
    return frame["current_runs"].to_numpy(dtype=float) + remaining


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--design-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    design = _load(args.design_lock)
    policy = design["model_selection_policy"]
    if policy["training_partition"] != "train" or policy["selection_partition"] != "tuning":
        raise ValueError("unexpected Test model selection partitions")
    if policy["calibration_partition_may_select_point_model"] is not False:
        raise ValueError("calibration cannot select the Test point model")
    if policy["training_weight_policy"] != "equal_total_weight_per_match":
        raise ValueError("unsupported Test training weight policy")

    train = pd.read_parquet(args.feature_dir / "train.parquet")
    tuning = pd.read_parquet(args.feature_dir / "tuning.parquet")
    if train.empty or tuning.empty:
        raise ValueError("Test train/tuning feature partitions cannot be empty")

    x_train = train[TEST_NUMERIC_FEATURES]
    y_train = (
        train["final_score"].to_numpy(dtype=float)
        - train["current_runs"].to_numpy(dtype=float)
    )
    if np.any(y_train < 0):
        raise ValueError("Test remaining-runs target cannot be negative")
    weights = _match_balanced_weights(train)

    candidates = _candidate_models(policy)
    results: dict[str, object] = {}
    ranking: list[tuple[float, float, str]] = []
    for name, model in candidates.items():
        model.fit(x_train, y_train, sample_weight=weights)
        predictions = _predict_total(model, tuning)
        metrics = evaluate_test_checkpoints(tuning, predictions)
        results[name] = metrics
        ranking.append(
            (
                float(metrics["macro_checkpoint_mae"]),
                float(metrics["macro_checkpoint_rmse"]),
                name,
            )
        )

    ranking.sort()
    winner = ranking[0][2]
    report = {
        "protocol": "test-point-model-selection-v1",
        "scope": "historical Test first-innings train-to-tuning model selection",
        "feature_count": len(TEST_NUMERIC_FEATURES),
        "training_rows": int(len(train)),
        "training_matches": int(train["match_id"].nunique()),
        "tuning_rows": int(len(tuning)),
        "tuning_matches": int(tuning["match_id"].nunique()),
        "calibration_metrics_inspected": False,
        "final_holdout_opened": False,
        "final_holdout_metrics_inspected": False,
        "selected_model": winner,
        "ranking": [
            {
                "model": name,
                "macro_checkpoint_mae": mae,
                "macro_checkpoint_rmse": rmse,
            }
            for mae, rmse, name in ranking
        ],
        "candidate_results": results,
        "generic_accuracy_claim_allowed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"report={args.output}")


if __name__ == "__main__":
    main()
