"""Compare ODI baseline vs player-prior features on locked tuning only."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from cricket_predictor.features.odi import (
    ODI_AUGMENTED_NUMERIC_FEATURES,
    ODI_NUMERIC_FEATURES,
)
from cricket_predictor.features.odi_player_history import (
    ODI_PLAYER_HISTORY_NUMERIC_FEATURES,
)
from cricket_predictor.modeling.odi import (
    fit_odi_extra_trees,
    predict_odi_feature_model,
    select_odi_training_rows,
)
from cricket_predictor.modeling.odi_evaluate import (
    mean_checkpoint_mae,
    odi_checkpoint_metrics,
    odi_regression_metrics,
    odi_stage_metrics,
)

TRAINING_STRIDE_BALLS = 6
WEIGHT_HALF_LIFE_DAYS = 1095.0
MIN_MEAN_CHECKPOINT_MAE_IMPROVEMENT = 0.5
MAX_SINGLE_CHECKPOINT_MAE_DEGRADATION = 1.0
MAX_OVERALL_MAE_DEGRADATION = 0.5


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_governance(
    *,
    train: pd.DataFrame,
    tuning: pd.DataFrame,
    feature_dir: Path,
    split_lock: dict,
) -> None:
    final_spec = split_lock["splits"]["final_holdout"]
    if final_spec.get("opened") is not False:
        raise ValueError("ODI final holdout is not closed")
    if final_spec.get("model_predictions_generated") is not False:
        raise ValueError("ODI final holdout predictions already exist")
    if (feature_dir / "final_holdout.parquet").exists():
        raise ValueError("final ODI holdout must not be materialized")

    train_ids = set(train["match_id"].astype(str))
    tuning_ids = set(tuning["match_id"].astype(str))
    if train_ids & tuning_ids:
        raise ValueError("ODI train and tuning match IDs overlap")

    tuning_dates = pd.to_datetime(tuning["date"], errors="raise").dt.normalize()
    final_start = pd.Timestamp(final_spec["date_start"])
    if (tuning_dates >= final_start).any():
        raise ValueError("ODI final holdout leaked into tuning")

    missing_player = sorted(
        set(ODI_PLAYER_HISTORY_NUMERIC_FEATURES) - set(train.columns)
    )
    if missing_player:
        raise ValueError(f"ODI train player features missing: {missing_player}")
    missing_player = sorted(
        set(ODI_PLAYER_HISTORY_NUMERIC_FEATURES) - set(tuning.columns)
    )
    if missing_player:
        raise ValueError(f"ODI tuning player features missing: {missing_player}")


def _report(tuning: pd.DataFrame, predictions) -> dict[str, object]:
    checkpoints = odi_checkpoint_metrics(tuning, predictions)
    return {
        "mean_checkpoint_mae": mean_checkpoint_mae(checkpoints),
        "overall": odi_regression_metrics(
            tuning["final_score"].to_numpy(dtype=float),
            predictions,
        ),
        "checkpoints": checkpoints,
        "stages": odi_stage_metrics(tuning, predictions),
    }


def _checkpoint_deltas(
    baseline: dict[str, object],
    augmented: dict[str, object],
) -> dict[str, float]:
    baseline_checkpoints = baseline["checkpoints"]
    augmented_checkpoints = augmented["checkpoints"]
    assert isinstance(baseline_checkpoints, dict)
    assert isinstance(augmented_checkpoints, dict)
    deltas: dict[str, float] = {}
    for name, base_metrics in baseline_checkpoints.items():
        aug_metrics = augmented_checkpoints[name]
        deltas[name] = float(aug_metrics["mae"]) - float(base_metrics["mae"])
    return deltas


def benchmark_player_features(
    *,
    train: pd.DataFrame,
    tuning: pd.DataFrame,
    feature_dir: Path,
    split_lock: dict,
) -> dict[str, object]:
    _assert_governance(
        train=train,
        tuning=tuning,
        feature_dir=feature_dir,
        split_lock=split_lock,
    )
    sampled_train = select_odi_training_rows(
        train,
        stride_balls=TRAINING_STRIDE_BALLS,
    )

    baseline_model = fit_odi_extra_trees(
        sampled_train,
        feature_columns=ODI_NUMERIC_FEATURES,
        half_life_days=WEIGHT_HALF_LIFE_DAYS,
    )
    baseline_predictions = predict_odi_feature_model(
        baseline_model,
        tuning,
        feature_columns=ODI_NUMERIC_FEATURES,
    )
    baseline_report = _report(tuning, baseline_predictions)

    augmented_model = fit_odi_extra_trees(
        sampled_train,
        feature_columns=ODI_AUGMENTED_NUMERIC_FEATURES,
        half_life_days=WEIGHT_HALF_LIFE_DAYS,
    )
    augmented_predictions = predict_odi_feature_model(
        augmented_model,
        tuning,
        feature_columns=ODI_AUGMENTED_NUMERIC_FEATURES,
    )
    augmented_report = _report(tuning, augmented_predictions)

    mean_improvement = float(baseline_report["mean_checkpoint_mae"]) - float(
        augmented_report["mean_checkpoint_mae"]
    )
    checkpoint_deltas = _checkpoint_deltas(baseline_report, augmented_report)
    worst_checkpoint_degradation = max(checkpoint_deltas.values())
    baseline_overall = baseline_report["overall"]
    augmented_overall = augmented_report["overall"]
    assert isinstance(baseline_overall, dict)
    assert isinstance(augmented_overall, dict)
    overall_mae_delta = float(augmented_overall["mae"]) - float(
        baseline_overall["mae"]
    )

    accepted = (
        mean_improvement >= MIN_MEAN_CHECKPOINT_MAE_IMPROVEMENT
        and worst_checkpoint_degradation <= MAX_SINGLE_CHECKPOINT_MAE_DEGRADATION
        and overall_mae_delta <= MAX_OVERALL_MAE_DEGRADATION
    )

    importances = sorted(
        zip(
            ODI_AUGMENTED_NUMERIC_FEATURES,
            augmented_model.feature_importances_.tolist(),
            strict=True,
        ),
        key=lambda item: (-item[1], item[0]),
    )

    return {
        "protocol": "odi-player-feature-gate-v1",
        "scope": "historical ODI train+tuning feature experiment only",
        "model_family": "extra_trees",
        "hyperparameters_changed": False,
        "selection_partition": "tuning",
        "training_stride_balls": TRAINING_STRIDE_BALLS,
        "weight_half_life_days": WEIGHT_HALF_LIFE_DAYS,
        "training_rows_full": int(len(train)),
        "training_rows_sampled": int(len(sampled_train)),
        "training_matches": int(train["match_id"].nunique()),
        "tuning_rows": int(len(tuning)),
        "tuning_matches": int(tuning["match_id"].nunique()),
        "baseline_feature_count": len(ODI_NUMERIC_FEATURES),
        "augmented_feature_count": len(ODI_AUGMENTED_NUMERIC_FEATURES),
        "player_features": list(ODI_PLAYER_HISTORY_NUMERIC_FEATURES),
        "acceptance_gate": {
            "minimum_mean_checkpoint_mae_improvement": (
                MIN_MEAN_CHECKPOINT_MAE_IMPROVEMENT
            ),
            "maximum_single_checkpoint_mae_degradation": (
                MAX_SINGLE_CHECKPOINT_MAE_DEGRADATION
            ),
            "maximum_overall_mae_degradation": MAX_OVERALL_MAE_DEGRADATION,
        },
        "baseline": baseline_report,
        "player_augmented": augmented_report,
        "mean_checkpoint_mae_improvement": mean_improvement,
        "checkpoint_mae_delta_augmented_minus_baseline": checkpoint_deltas,
        "worst_checkpoint_mae_degradation": worst_checkpoint_degradation,
        "overall_mae_delta_augmented_minus_baseline": overall_mae_delta,
        "player_feature_gate_passed": accepted,
        "selected_feature_contract": (
            "baseline_plus_player_priors" if accepted else "baseline_22"
        ),
        "augmented_feature_importance": [
            {"feature": feature, "importance": float(importance)}
            for feature, importance in importances
        ],
        "calibration_partition_used_for_selection": False,
        "final_holdout_opened": False,
        "final_holdout_predictions_generated": False,
        "generic_accuracy_claim_allowed": False,
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train = pd.read_parquet(args.feature_dir / "train.parquet")
    tuning = pd.read_parquet(args.feature_dir / "tuning.parquet")
    split_lock = _load_json(args.split_lock)
    report = benchmark_player_features(
        train=train,
        tuning=tuning,
        feature_dir=args.feature_dir,
        split_lock=split_lock,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"report={args.output}")


if __name__ == "__main__":
    main()
