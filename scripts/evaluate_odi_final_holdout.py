"""Run the preregistered one-shot historical ODI final holdout evaluation."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from cricket_predictor.features.odi import ODI_AUGMENTED_NUMERIC_FEATURES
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
from cricket_predictor.modeling.odi_final import (
    build_final_checkpoint_predictions,
    evaluate_final_gate,
    interval_metrics,
    intervals_are_nested,
    macro_interval_metrics,
)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _point_report(frame: pd.DataFrame, predictions) -> dict[str, object]:
    checkpoints = odi_checkpoint_metrics(frame, predictions)
    return {
        "mean_checkpoint_mae": mean_checkpoint_mae(checkpoints),
        "overall": odi_regression_metrics(
            frame["final_score"].to_numpy(dtype=float),
            predictions,
        ),
        "checkpoints": checkpoints,
        "stages": odi_stage_metrics(frame, predictions),
    }


def evaluate_final(
    *,
    train: pd.DataFrame,
    tuning: pd.DataFrame,
    final: pd.DataFrame,
    research_manifest: dict,
    final_manifest: dict,
    split_lock: dict,
    design_lock: dict,
    preregistration: dict,
    workflow_run_id: str,
) -> tuple[dict[str, object], pd.DataFrame]:
    if preregistration.get("protocol") != "odi-final-evaluation-preregistration-v1":
        raise ValueError("wrong ODI final preregistration protocol")
    if design_lock.get("protocol") != "odi-selected-design-v1":
        raise ValueError("wrong ODI design protocol")
    if final_manifest.get("protocol") != "odi-final-holdout-feature-build-v1":
        raise ValueError("wrong ODI final feature-build protocol")
    if final_manifest.get("final_holdout_opened") is not True:
        raise ValueError("ODI final holdout was not explicitly opened")
    if final_manifest.get("final_holdout_predictions_generated") is not False:
        raise ValueError("ODI final predictions already existed before evaluation")
    if research_manifest.get("final_holdout_opened") is not False:
        raise ValueError("ODI pre-final research manifest unexpectedly opened holdout")

    expected_features = list(ODI_AUGMENTED_NUMERIC_FEATURES)
    if int(preregistration["point_model"]["numeric_feature_count"]) != len(expected_features):
        raise ValueError("ODI final feature count does not match preregistration")
    for name, frame in (("train", train), ("tuning", tuning), ("final", final)):
        missing = sorted(set(expected_features) - set(frame.columns))
        if missing:
            raise ValueError(f"ODI {name} augmented features missing: {missing}")

    final_spec = split_lock["splits"]["final_holdout"]
    final_dates = pd.to_datetime(final["date"], errors="raise").dt.normalize()
    start = pd.Timestamp(final_spec["date_start"])
    end = pd.Timestamp(final_spec["date_end"])
    if (final_dates < start).any() or (final_dates > end).any():
        raise ValueError("ODI final rows escaped the locked final date range")
    prefinal_ids = set(train["match_id"].astype(str)) | set(tuning["match_id"].astype(str))
    final_ids = set(final["match_id"].astype(str))
    if prefinal_ids & final_ids:
        raise ValueError("ODI final match IDs overlap train/tuning")

    point_lock = preregistration["point_model"]
    training = pd.concat([train, tuning], ignore_index=True)
    sampled = select_odi_training_rows(
        training,
        stride_balls=int(point_lock["training_stride_balls"]),
    )
    model = fit_odi_extra_trees(
        sampled,
        feature_columns=expected_features,
        half_life_days=float(point_lock["weight_half_life_days"]),
    )
    predictions = predict_odi_feature_model(
        model,
        final,
        feature_columns=expected_features,
    )
    point = _point_report(final, predictions)

    corrections = preregistration["calibration"]["checkpoint_corrections"]
    checkpoint_predictions = build_final_checkpoint_predictions(
        final,
        predictions,
        corrections=corrections,
    )
    intervals = interval_metrics(checkpoint_predictions)
    macro = macro_interval_metrics(intervals)
    nested = intervals_are_nested(checkpoint_predictions)
    gate = evaluate_final_gate(
        mean_checkpoint_mae=float(point["mean_checkpoint_mae"]),
        checkpoint_metrics=point["checkpoints"],
        interval_by_checkpoint=intervals,
        interval_macro=macro,
        preregistration=preregistration,
        nested_intervals=nested,
    )

    report: dict[str, object] = {
        "protocol": "odi-final-holdout-evaluation-v1",
        "scope": "one-shot historical ODI first-innings final holdout evaluation",
        "workflow_run_id": str(workflow_run_id),
        "preregistration_protocol": preregistration["protocol"],
        "design_protocol": design_lock["protocol"],
        "split_protocol": split_lock["protocol"],
        "source_archive_sha256": preregistration["source"]["archive_sha256"],
        "point_model_family": point_lock["family"],
        "feature_contract": point_lock["feature_contract"],
        "feature_count": len(expected_features),
        "training_partitions": list(point_lock["training_partitions"]),
        "training_matches": int(training["match_id"].nunique()),
        "training_rows_full": int(len(training)),
        "training_rows_sampled": int(len(sampled)),
        "training_stride_balls": int(point_lock["training_stride_balls"]),
        "weight_half_life_days": float(point_lock["weight_half_life_days"]),
        "calibration_corrections_changed": False,
        "point_model_hyperparameters_changed": False,
        "point_model_feature_contract_changed": False,
        "final_holdout_opened": True,
        "final_holdout_predictions_generated": True,
        "locked_source_matches": int(final_spec["matches"]),
        "eligible_final_matches": int(final["match_id"].nunique()),
        "final_rows": int(len(final)),
        "final_date_start": final_dates.min().date().isoformat(),
        "final_date_end": final_dates.max().date().isoformat(),
        "sequential_history_policy": preregistration["final_holdout"][
            "sequential_history_policy"
        ],
        "point_metrics": point,
        "interval_check": intervals,
        "interval_macro": macro,
        "final_gate": gate,
        "generic_accuracy_claim_allowed": False,
        "results_must_be_reported_even_if_gate_fails": True,
        "reruns_after_results_are_visible_are_valid_new_final_evidence": False,
    }
    return report, checkpoint_predictions


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--research-feature-dir", type=Path, required=True)
    parser.add_argument("--final-feature-dir", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--design-lock", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions-output", type=Path, required=True)
    parser.add_argument("--workflow-run-id", default="unknown")
    args = parser.parse_args()

    train = pd.read_parquet(args.research_feature_dir / "train.parquet")
    tuning = pd.read_parquet(args.research_feature_dir / "tuning.parquet")
    final = pd.read_parquet(args.final_feature_dir / "final_holdout.parquet")
    research_manifest = _load(args.research_feature_dir / "feature_manifest.json")
    final_manifest = _load(args.final_feature_dir / "final_feature_manifest.json")

    report, checkpoint_predictions = evaluate_final(
        train=train,
        tuning=tuning,
        final=final,
        research_manifest=research_manifest,
        final_manifest=final_manifest,
        split_lock=_load(args.split_lock),
        design_lock=_load(args.design_lock),
        preregistration=_load(args.preregistration),
        workflow_run_id=args.workflow_run_id,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_predictions.to_csv(args.predictions_output, index=False)
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"report={args.output}")
    print(f"checkpoint_predictions={args.predictions_output}")


if __name__ == "__main__":
    main()
