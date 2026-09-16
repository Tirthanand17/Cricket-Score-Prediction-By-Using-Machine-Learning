"""Build the already-evaluated T20 chase candidate without reusing holdout labels."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from cricket_predictor.features.t20_chase import build_t20_second_innings_features
from cricket_predictor.modeling.split import chronological_split, split_tuning_calibration
from cricket_predictor.modeling.t20_chase import (
    calibrate_t20_chase_intervals,
    save_t20_chase_bundle,
    train_t20_chase_models,
)
from cricket_predictor.validation.data_quality import validate_normalized_frames


def _load_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _require_holdout_pass(report: dict[str, object]) -> dict[str, object]:
    if report.get("final_test_exposed") is not True:
        raise ValueError("final holdout report does not record an exposed test")
    test = report.get("test")
    if not isinstance(test, dict):
        raise ValueError("final holdout report has no test metrics")
    point = test.get("point")
    interval = test.get("interval_90")
    checkpoints = test.get("at_fixed_checkpoints")
    if not isinstance(point, dict) or not isinstance(interval, dict):
        raise ValueError("final holdout report is missing point/interval metrics")
    if not isinstance(checkpoints, dict):
        raise ValueError("final holdout report is missing checkpoint metrics")

    gates = [
        float(point["mae"]) <= 14.0,
        float(point["rmse"]) <= 22.0,
        float(point["within_20_runs"]) >= 0.75,
        0.88 <= float(interval["coverage"]) <= 0.98,
    ]
    checkpoint_limits = {
        "after_6_overs": 16.0,
        "after_10_overs": 14.0,
        "after_15_overs": 10.0,
        "after_18_overs": 7.0,
    }
    for label, limit in checkpoint_limits.items():
        metrics = checkpoints.get(label)
        if isinstance(metrics, dict):
            gates.append(float(metrics["mae"]) <= limit)
    if not all(gates):
        raise ValueError("frozen T20 chase candidate did not pass the pre-declared holdout gates")
    return test


def _split_metadata(split: object, selection: object) -> dict[str, object]:
    return {
        "train_end_date": str(split.train_end_date.date()),
        "tuning_end_date": str(selection.tuning_end_date.date()),
        "validation_end_date": str(split.validation_end_date.date()),
        "train_matches": int(split.train["match_id"].nunique()),
        "tuning_matches": int(selection.tuning["match_id"].nunique()),
        "calibration_matches": int(selection.calibration["match_id"].nunique()),
        "test_matches": int(split.test["match_id"].nunique()),
    }


def _validate_frozen_selection(
    selection_report: dict[str, object],
    *,
    feature_rows: int,
    feature_matches: int,
    split_metadata: dict[str, object],
    resource_profile: str,
) -> dict[str, dict[str, float]]:
    if selection_report.get("standard_target_only") is not True:
        raise ValueError("selection report is not the standard-target-only candidate")
    if selection_report.get("resource_profile") != resource_profile:
        raise ValueError("selection report resource profile differs from production build")
    if int(selection_report.get("feature_rows", -1)) != feature_rows:
        raise ValueError("selection feature row count changed")
    if int(selection_report.get("feature_matches", -1)) != feature_matches:
        raise ValueError("selection feature match count changed")
    if selection_report.get("split") != split_metadata:
        raise ValueError("chronological split metadata changed since model freeze")
    weights = selection_report.get("ensemble_weights")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("frozen ensemble weights are missing")
    return {
        str(stage): {str(name): float(value) for name, value in stage_weights.items()}
        for stage, stage_weights in weights.items()
        if isinstance(stage_weights, dict)
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--selection-report", type=Path, required=True)
    parser.add_argument("--holdout-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--resource-profile",
        choices=("standard", "codespace"),
        default="codespace",
    )
    parser.add_argument("--tuning-fraction", type=float, default=0.60)
    parser.add_argument("--half-life-days", type=float, default=730.0)
    args = parser.parse_args()

    print("Loading normalized T20 data...", flush=True)
    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    innings = pd.read_parquet(args.data_dir / "innings.parquet")
    deliveries = pd.read_parquet(args.data_dir / "deliveries.parquet")
    quality = validate_normalized_frames(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
    )

    print("Rebuilding frozen standard-target chase feature contract...", flush=True)
    features = build_t20_second_innings_features(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
        standard_target_only=True,
    )
    split = chronological_split(features)
    selection = split_tuning_calibration(
        split.validation,
        tuning_fraction=args.tuning_fraction,
    )
    split_info = _split_metadata(split, selection)

    frozen_selection = _load_json(args.selection_report)
    holdout = _load_json(args.holdout_report)
    holdout_test = _require_holdout_pass(holdout)
    weights = _validate_frozen_selection(
        frozen_selection,
        feature_rows=len(features),
        feature_matches=int(features["match_id"].nunique()),
        split_metadata=split_info,
        resource_profile=args.resource_profile,
    )

    print("Holdout gates: PASS (metrics are not used for fitting).", flush=True)
    final_training = pd.concat([split.train, selection.tuning], ignore_index=True)
    print(
        f"Training frozen production candidate on {len(final_training):,} allowed rows...",
        flush=True,
    )
    bundle = train_t20_chase_models(
        final_training,
        half_life_days=args.half_life_days,
        resource_profile=args.resource_profile,
    )
    bundle.ensemble_weights = {
        stage: dict(stage_weights) for stage, stage_weights in weights.items()
    }
    print("Applying the frozen calibration partition...", flush=True)
    calibrate_t20_chase_intervals(bundle, selection.calibration)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "t20_chase_model.joblib"
    save_t20_chase_bundle(bundle, model_path)

    test_point = holdout_test["point"]
    manifest = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "model_version": bundle.version,
        "model_path": str(model_path.resolve()),
        "candidate": "frozen T20 second-innings standard-target terminal-score model",
        "resource_profile": args.resource_profile,
        "feature_rows": len(features),
        "feature_matches": int(features["match_id"].nunique()),
        "training_rows": len(final_training),
        "calibration_rows": len(selection.calibration),
        "split": split_info,
        "quality": {
            "matches": quality.match_count,
            "innings": quality.innings_count,
            "deliveries": quality.delivery_count,
        },
        "fitting_policy": (
            "point models fit on chronological train+tuning only; frozen ensemble weights "
            "come from tuning; interval calibration uses calibration only; final test labels "
            "are not used in this production build"
        ),
        "holdout_gate_status": "PASS",
        "holdout_reference": {
            "mae": float(test_point["mae"]),
            "rmse": float(test_point["rmse"]),
            "within_20_runs": float(test_point["within_20_runs"]),
            "interval_90_coverage": float(holdout_test["interval_90"]["coverage"]),
        },
    }
    (args.output_dir / "production_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print("=== T20 CHASE PRODUCTION ARTIFACT READY ===")
    print(f"model:    {model_path}")
    print(f"version:  {bundle.version}")
    print("holdout:  PASS (not used for fitting)")


if __name__ == "__main__":
    main()
