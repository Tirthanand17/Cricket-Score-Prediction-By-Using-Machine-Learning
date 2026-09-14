"""Benchmark ODI v2 challengers on locked development partitions only.

This script deliberately refuses to run when a final-holdout parquet is present.
Its output is development-only evidence and cannot replace the frozen ODI model
without a separately locked future holdout.
"""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from cricket_predictor.modeling.challenger import evaluate_blend_grid
from cricket_predictor.modeling.odi import (
    ODI_POINT_MODEL_NAMES,
    predict_odi_point_model,
    select_odi_training_rows,
    train_odi_point_models,
)

TRAINING_STRIDE_BALLS = 6
WEIGHT_HALF_LIFE_DAYS = 1095.0
ALLOWED_BLEND_WEIGHTS = (0.25, 0.5, 0.75)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _metrics(y_true: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    error = predictions - y_true
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
    }


def _assert_development_only(
    *,
    train: pd.DataFrame,
    tuning: pd.DataFrame,
    feature_dir: Path,
    split_lock: dict,
    v2_lock: dict,
) -> None:
    if (feature_dir / "final_holdout.parquet").exists():
        raise ValueError("spent ODI final holdout must not be materialized for v2 selection")
    if v2_lock["protocol"] != "accuracy-research-v2-governance-lock-v1":
        raise ValueError("unexpected v2 governance protocol")
    legacy = v2_lock["legacy_final_evidence"]["ODI"]
    if legacy["spent"] is not True:
        raise ValueError("ODI legacy final evidence must be marked spent")
    if legacy["may_be_used_for_model_selection"] is not False:
        raise ValueError("ODI legacy final evidence cannot select v2 challengers")
    if legacy["may_be_used_for_hyperparameter_tuning"] is not False:
        raise ValueError("ODI legacy final evidence cannot tune v2 challengers")

    final_spec = split_lock["splits"]["final_holdout"]
    final_start = pd.Timestamp(final_spec["date_start"])
    train_dates = pd.to_datetime(train["date"], errors="raise").dt.normalize()
    tuning_dates = pd.to_datetime(tuning["date"], errors="raise").dt.normalize()
    if (train_dates >= final_start).any() or (tuning_dates >= final_start).any():
        raise ValueError("ODI spent final-holdout dates leaked into v2 development data")
    if set(train["match_id"].astype(str)) & set(tuning["match_id"].astype(str)):
        raise ValueError("ODI train and tuning match IDs overlap")


def benchmark(
    *,
    train: pd.DataFrame,
    tuning: pd.DataFrame,
    feature_dir: Path,
    split_lock: dict,
    v2_lock: dict,
) -> dict[str, object]:
    _assert_development_only(
        train=train,
        tuning=tuning,
        feature_dir=feature_dir,
        split_lock=split_lock,
        v2_lock=v2_lock,
    )
    sampled_train = select_odi_training_rows(train, stride_balls=TRAINING_STRIDE_BALLS)
    models = train_odi_point_models(sampled_train, half_life_days=WEIGHT_HALF_LIFE_DAYS)

    y_true = tuning["final_score"].to_numpy(dtype=float)
    predictions = {
        name: predict_odi_point_model(model, tuning)
        for name, model in models.items()
    }
    reports: dict[str, dict[str, object]] = {
        name: {
            "candidate_type": "single_model",
            **_metrics(y_true, model_predictions),
        }
        for name, model_predictions in predictions.items()
    }

    incumbent_name = "extra_trees"
    incumbent_predictions = predictions[incumbent_name]
    for challenger_name in ODI_POINT_MODEL_NAMES:
        if challenger_name == incumbent_name:
            continue
        blend_results = evaluate_blend_grid(
            y_true,
            incumbent_predictions,
            predictions[challenger_name],
            allowed_weights=ALLOWED_BLEND_WEIGHTS,
        )
        for result in blend_results:
            name = f"blend_{incumbent_name}_{challenger_name}_{result.challenger_weight:.2f}"
            reports[name] = {
                "candidate_type": "convex_blend",
                "incumbent": incumbent_name,
                "challenger": challenger_name,
                "challenger_weight": result.challenger_weight,
                "mae": result.mae,
                "rmse": result.rmse,
            }

    selected_name, selected_report = min(
        reports.items(),
        key=lambda item: (
            float(item[1]["mae"]),
            float(item[1]["rmse"]),
            float(item[1].get("challenger_weight", 0.0)),
            item[0],
        ),
    )
    incumbent_report = reports[incumbent_name]
    absolute_mae_delta = float(incumbent_report["mae"]) - float(selected_report["mae"])
    relative_mae_improvement = (
        absolute_mae_delta / float(incumbent_report["mae"])
        if float(incumbent_report["mae"]) > 0
        else 0.0
    )

    return {
        "protocol": "odi-accuracy-research-v2-development-benchmark-v1",
        "evidence_status": "development_only_not_final",
        "selection_partition": "legacy_tuning_only",
        "legacy_final_holdout_used": False,
        "calibration_partition_used_for_point_model_selection": False,
        "production_replacement_authorized": False,
        "training_matches": int(train["match_id"].nunique()),
        "training_rows_full": int(len(train)),
        "training_rows_sampled": int(len(sampled_train)),
        "tuning_matches": int(tuning["match_id"].nunique()),
        "tuning_rows": int(len(tuning)),
        "incumbent_candidate": incumbent_name,
        "selected_development_candidate": selected_name,
        "incumbent_mae": float(incumbent_report["mae"]),
        "selected_mae": float(selected_report["mae"]),
        "absolute_mae_improvement": absolute_mae_delta,
        "relative_mae_improvement": relative_mae_improvement,
        "allowed_blend_weights": list(ALLOWED_BLEND_WEIGHTS),
        "candidates": reports,
        "generic_accuracy_claim_allowed": False,
        "fresh_future_holdout_required_before_accuracy_claim": True,
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, default=Path("config/odi_split_lock.json"))
    parser.add_argument(
        "--v2-lock",
        type=Path,
        default=Path("config/accuracy_research_v2_lock.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train = pd.read_parquet(args.feature_dir / "train.parquet")
    tuning = pd.read_parquet(args.feature_dir / "tuning.parquet")
    report = benchmark(
        train=train,
        tuning=tuning,
        feature_dir=args.feature_dir,
        split_lock=_load_json(args.split_lock),
        v2_lock=_load_json(args.v2_lock),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"report={args.output}")


if __name__ == "__main__":
    main()
