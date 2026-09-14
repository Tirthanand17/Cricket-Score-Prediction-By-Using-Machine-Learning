"""Select an ODI point-model candidate using train and tuning partitions only."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from cricket_predictor.modeling.odi import (
    choose_odi_point_candidate,
    odi_current_rr_baseline,
    predict_odi_point_model,
    select_odi_training_rows,
    train_odi_point_models,
)
from cricket_predictor.modeling.odi_evaluate import (
    mean_checkpoint_mae,
    odi_checkpoint_metrics,
    odi_regression_metrics,
    odi_stage_metrics,
)

TRAINING_STRIDE_BALLS = 6
WEIGHT_HALF_LIFE_DAYS = 1095.0


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_partition_contract(
    *,
    train: pd.DataFrame,
    tuning: pd.DataFrame,
    split_lock: dict,
    feature_dir: Path,
) -> None:
    if (feature_dir / "final_holdout.parquet").exists():
        raise ValueError("final ODI holdout must not be materialized in feature directory")

    train_dates = pd.to_datetime(train["date"], errors="raise").dt.normalize()
    tuning_dates = pd.to_datetime(tuning["date"], errors="raise").dt.normalize()
    train_spec = split_lock["splits"]["train"]
    tuning_spec = split_lock["splits"]["tuning"]
    final_spec = split_lock["splits"]["final_holdout"]

    if train_dates.min() < pd.Timestamp(train_spec["date_start"]):
        raise ValueError("ODI train partition begins before locked train start")
    if train_dates.max() > pd.Timestamp(train_spec["date_end"]):
        raise ValueError("ODI train partition exceeds locked train end")
    if tuning_dates.min() < pd.Timestamp(tuning_spec["date_start"]):
        raise ValueError("ODI tuning partition begins before locked tuning start")
    if tuning_dates.max() > pd.Timestamp(tuning_spec["date_end"]):
        raise ValueError("ODI tuning partition exceeds locked tuning end")

    if set(train["match_id"].astype(str)) & set(tuning["match_id"].astype(str)):
        raise ValueError("ODI train and tuning match IDs overlap")
    if (tuning_dates >= pd.Timestamp(final_spec["date_start"])).any():
        raise ValueError("ODI final holdout leaked into tuning data")
    if final_spec.get("opened") is not False:
        raise ValueError("ODI final holdout is not closed")
    if final_spec.get("model_predictions_generated") is not False:
        raise ValueError("ODI final holdout predictions already exist")


def _candidate_report(
    *,
    tuning: pd.DataFrame,
    predictions,
) -> dict[str, object]:
    overall = odi_regression_metrics(
        tuning["final_score"].to_numpy(dtype=float),
        predictions,
    )
    checkpoints = odi_checkpoint_metrics(tuning, predictions)
    stages = odi_stage_metrics(tuning, predictions)
    return {
        "mean_checkpoint_mae": mean_checkpoint_mae(checkpoints),
        "overall": overall,
        "checkpoints": checkpoints,
        "stages": stages,
    }


def benchmark_point_models(
    *,
    train: pd.DataFrame,
    tuning: pd.DataFrame,
    split_lock: dict,
    feature_dir: Path,
) -> dict[str, object]:
    _assert_partition_contract(
        train=train,
        tuning=tuning,
        split_lock=split_lock,
        feature_dir=feature_dir,
    )

    sampled_train = select_odi_training_rows(
        train,
        stride_balls=TRAINING_STRIDE_BALLS,
    )
    reports: dict[str, dict] = {}

    baseline = odi_current_rr_baseline(tuning)
    reports["current_rr_baseline"] = _candidate_report(
        tuning=tuning,
        predictions=baseline,
    )

    models = train_odi_point_models(
        sampled_train,
        half_life_days=WEIGHT_HALF_LIFE_DAYS,
    )
    for name, model in models.items():
        predictions = predict_odi_point_model(model, tuning)
        reports[name] = _candidate_report(
            tuning=tuning,
            predictions=predictions,
        )

    selected = choose_odi_point_candidate(reports)
    return {
        "protocol": "odi-point-model-selection-v1",
        "scope": "historical ODI train+tuning model selection only",
        "selection_partition": "tuning",
        "selection_rule": (
            "minimum unweighted mean MAE across fixed 10/20/30/40/45-over "
            "checkpoints; tie-break overall MAE, then RMSE, then model name"
        ),
        "training_stride_balls": TRAINING_STRIDE_BALLS,
        "training_rows_full": int(len(train)),
        "training_rows_sampled": int(len(sampled_train)),
        "training_matches": int(train["match_id"].nunique()),
        "tuning_rows": int(len(tuning)),
        "tuning_matches": int(tuning["match_id"].nunique()),
        "weight_half_life_days": WEIGHT_HALF_LIFE_DAYS,
        "selected_candidate": selected,
        "candidates": reports,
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
    report = benchmark_point_models(
        train=train,
        tuning=tuning,
        split_lock=split_lock,
        feature_dir=args.feature_dir,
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
