"""Calibrate the frozen historical ODI model without opening final holdout."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cricket_predictor.features.odi import ODI_AUGMENTED_NUMERIC_FEATURES
from cricket_predictor.modeling.odi import (
    fit_odi_extra_trees,
    predict_odi_feature_model,
    select_odi_training_rows,
)
from cricket_predictor.modeling.odi_calibration import (
    fit_odi_checkpoint_conformal,
    odi_checkpoint_interval_metrics,
    odi_macro_interval_metrics,
    split_odi_calibration_partition,
)
from cricket_predictor.modeling.odi_evaluate import (
    ODI_CHECKPOINTS,
    mean_checkpoint_mae,
    odi_checkpoint_metrics,
    odi_regression_metrics,
    odi_stage_metrics,
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _point_report(frame: pd.DataFrame, predictions: np.ndarray) -> dict[str, Any]:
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


def _verify_locks(
    *,
    feature_dir: Path,
    split_lock: dict[str, Any],
    design_lock: dict[str, Any],
) -> None:
    if split_lock.get("protocol") != "odi-chronological-split-v1":
        raise ValueError("unexpected ODI split protocol")
    final_spec = split_lock["splits"]["final_holdout"]
    if final_spec.get("opened") is not False:
        raise ValueError("ODI final holdout is marked open")
    if final_spec.get("model_predictions_generated") is not False:
        raise ValueError("ODI final holdout predictions already exist")
    if (feature_dir / "final_holdout.parquet").exists():
        raise ValueError("ODI final holdout must not be materialized")

    if design_lock.get("protocol") != "odi-selected-design-v1":
        raise ValueError("unexpected ODI design-lock protocol")
    if design_lock.get("created_before_calibration_target_evaluation") is not True:
        raise ValueError("ODI design was not locked before calibration evaluation")
    if design_lock.get("created_before_final_holdout_open") is not True:
        raise ValueError("ODI design was not locked before final holdout")
    if design_lock["source"]["archive_sha256"] != split_lock["source"]["archive_sha256"]:
        raise ValueError("ODI design/source checksum does not match split lock")
    if design_lock["source"]["split_protocol"] != split_lock["protocol"]:
        raise ValueError("ODI design lock references the wrong split protocol")

    point = design_lock["point_model"]
    if point["family"] != "extra_trees":
        raise ValueError("ODI frozen point model is not Extra Trees")
    if int(point["training_stride_balls"]) != 6:
        raise ValueError("ODI frozen training stride changed")
    if float(point["weight_half_life_days"]) != 1095.0:
        raise ValueError("ODI frozen sample-weight half-life changed")

    feature_contract = design_lock["feature_contract"]
    if feature_contract["name"] != "baseline_plus_player_priors":
        raise ValueError("ODI frozen feature contract changed")
    if int(feature_contract["numeric_feature_count"]) != len(
        ODI_AUGMENTED_NUMERIC_FEATURES
    ):
        raise ValueError("ODI frozen feature count changed")

    calibration = design_lock["calibration_protocol"]
    if float(calibration["fit_fraction"]) != 0.60:
        raise ValueError("ODI calibration fit fraction changed")
    if list(calibration["checkpoint_overs"]) != [10, 20, 30, 40, 45]:
        raise ValueError("ODI calibration checkpoints changed")
    if list(calibration["interval_levels"]) != [0.50, 0.80, 0.90]:
        raise ValueError("ODI calibration interval levels changed")


def _readiness_report(
    *,
    design_lock: dict[str, Any],
    point_check: dict[str, Any],
    interval_metrics: dict[str, dict[str, dict[str, float]]],
    macro_intervals: dict[str, dict[str, float]],
) -> dict[str, Any]:
    readiness = design_lock["calibration_check_readiness"]
    evidence = design_lock["selection_evidence"]

    mean_mae_limit = float(readiness["point_mean_checkpoint_mae_max"])
    mean_mae_pass = float(point_check["mean_checkpoint_mae"]) <= mean_mae_limit

    relative_limit = float(readiness["point_checkpoint_mae_max_relative_to_tuning"])
    tuning_checkpoint = evidence["tuning_checkpoint_mae"]
    relative_checks: dict[str, dict[str, float | bool]] = {}
    relative_pass = True
    for label in ODI_CHECKPOINTS:
        observed = float(point_check["checkpoints"][label]["mae"])
        tuning = float(tuning_checkpoint[label])
        limit = tuning * relative_limit
        passed = observed <= limit
        relative_checks[label] = {
            "calibration_check_mae": observed,
            "tuning_mae": tuning,
            "maximum_allowed_mae": limit,
            "passed": passed,
        }
        relative_pass = relative_pass and passed

    macro_90 = float(macro_intervals["90"]["macro_coverage"])
    macro_min = float(readiness["coverage_90_macro_min"])
    macro_max = float(readiness["coverage_90_macro_max"])
    macro_pass = macro_min <= macro_90 <= macro_max

    each_min = float(readiness["coverage_90_each_checkpoint_min"])
    each_max = float(readiness["coverage_90_each_checkpoint_max"])
    coverage_checks: dict[str, dict[str, float | bool]] = {}
    each_pass = True
    for label in ODI_CHECKPOINTS:
        coverage = float(interval_metrics[label]["90"]["coverage"])
        passed = each_min <= coverage <= each_max
        coverage_checks[label] = {
            "coverage": coverage,
            "minimum": each_min,
            "maximum": each_max,
            "passed": passed,
        }
        each_pass = each_pass and passed

    nested = True
    for label in ODI_CHECKPOINTS:
        widths = [
            float(interval_metrics[label][str(level)]["mean_width"])
            for level in (50, 80, 90)
        ]
        nested = nested and widths[0] <= widths[1] <= widths[2]

    ready = mean_mae_pass and relative_pass and macro_pass and each_pass and nested
    return {
        "ready_for_final_preregistration": ready,
        "point_mean_checkpoint_mae": {
            "value": float(point_check["mean_checkpoint_mae"]),
            "maximum": mean_mae_limit,
            "passed": mean_mae_pass,
        },
        "point_checkpoint_relative_to_tuning": {
            "maximum_multiplier": relative_limit,
            "passed": relative_pass,
            "checkpoints": relative_checks,
        },
        "coverage_90_macro": {
            "value": macro_90,
            "minimum": macro_min,
            "maximum": macro_max,
            "passed": macro_pass,
        },
        "coverage_90_each_checkpoint": {
            "passed": each_pass,
            "checkpoints": coverage_checks,
        },
        "nested_intervals": {
            "required": bool(readiness["require_nested_intervals"]),
            "passed": nested,
        },
    }


def calibrate_selected_odi_model(
    *,
    feature_dir: Path,
    split_lock: dict[str, Any],
    design_lock: dict[str, Any],
) -> dict[str, Any]:
    _verify_locks(
        feature_dir=feature_dir,
        split_lock=split_lock,
        design_lock=design_lock,
    )

    train = pd.read_parquet(feature_dir / "train.parquet")
    tuning = pd.read_parquet(feature_dir / "tuning.parquet")
    calibration = pd.read_parquet(feature_dir / "calibration.parquet")

    train_ids = set(train["match_id"].astype(str))
    tuning_ids = set(tuning["match_id"].astype(str))
    calibration_ids = set(calibration["match_id"].astype(str))
    if train_ids & tuning_ids or train_ids & calibration_ids or tuning_ids & calibration_ids:
        raise AssertionError("ODI research partitions overlap by match ID")

    calibration_policy = design_lock["calibration_protocol"]
    split = split_odi_calibration_partition(
        calibration,
        fit_fraction=float(calibration_policy["fit_fraction"]),
    )

    model_training = pd.concat([train, tuning], ignore_index=True)
    sampled_training = select_odi_training_rows(
        model_training,
        stride_balls=int(design_lock["point_model"]["training_stride_balls"]),
    )
    model = fit_odi_extra_trees(
        sampled_training,
        feature_columns=ODI_AUGMENTED_NUMERIC_FEATURES,
        half_life_days=float(design_lock["point_model"]["weight_half_life_days"]),
    )

    fit_predictions = predict_odi_feature_model(
        model,
        split.fit,
        feature_columns=ODI_AUGMENTED_NUMERIC_FEATURES,
    )
    check_predictions = predict_odi_feature_model(
        model,
        split.check,
        feature_columns=ODI_AUGMENTED_NUMERIC_FEATURES,
    )

    point_fit = _point_report(split.fit, fit_predictions)
    point_check = _point_report(split.check, check_predictions)

    interval_levels = tuple(
        int(round(float(level) * 100))
        for level in calibration_policy["interval_levels"]
    )
    interval_calibration = fit_odi_checkpoint_conformal(
        frame=split.fit,
        predictions=fit_predictions,
        levels=interval_levels,
        minimum_examples=int(calibration_policy["minimum_fit_examples_per_checkpoint"]),
    )
    interval_check = odi_checkpoint_interval_metrics(
        frame=split.check,
        predictions=check_predictions,
        calibration=interval_calibration,
    )
    macro_intervals = odi_macro_interval_metrics(
        interval_check,
        levels=interval_levels,
    )
    readiness = _readiness_report(
        design_lock=design_lock,
        point_check=point_check,
        interval_metrics=interval_check,
        macro_intervals=macro_intervals,
    )

    fit_dates = pd.to_datetime(split.fit["date"], errors="raise")
    check_dates = pd.to_datetime(split.check["date"], errors="raise")
    return {
        "protocol": "odi-calibration-gate-v1",
        "scope": "historical ODI calibration only; final holdout remains closed",
        "design_protocol": design_lock["protocol"],
        "feature_contract": design_lock["feature_contract"]["name"],
        "feature_count": len(ODI_AUGMENTED_NUMERIC_FEATURES),
        "point_model_family": "extra_trees",
        "point_model_hyperparameters_changed": False,
        "point_model_feature_contract_changed": False,
        "training_matches": int(model_training["match_id"].nunique()),
        "training_rows_full": int(len(model_training)),
        "training_rows_sampled": int(len(sampled_training)),
        "calibration_split": {
            "boundary_date": split.boundary_date,
            "fit_fraction_policy": float(calibration_policy["fit_fraction"]),
            "boundary_inputs": ["match_id", "date"],
            "target_values_used_to_choose_boundary": False,
            "fit_matches": split.fit_matches,
            "fit_rows": int(len(split.fit)),
            "fit_date_start": fit_dates.min().date().isoformat(),
            "fit_date_end": fit_dates.max().date().isoformat(),
            "check_matches": split.check_matches,
            "check_rows": int(len(split.check)),
            "check_date_start": check_dates.min().date().isoformat(),
            "check_date_end": check_dates.max().date().isoformat(),
        },
        "point_metrics": {
            "calibration_fit": point_fit,
            "calibration_check": point_check,
        },
        "interval_calibration": {
            "method": calibration_policy["interval_method"],
            "levels": list(interval_levels),
            "fit_examples": interval_calibration.fit_examples,
            "checkpoint_corrections": interval_calibration.corrections,
        },
        "interval_check": interval_check,
        "interval_macro": macro_intervals,
        "readiness": readiness,
        "calibration_used_to_change_point_model": False,
        "final_holdout_opened": False,
        "final_holdout_predictions_generated": False,
        "generic_accuracy_claim_allowed": False,
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--design-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = calibrate_selected_odi_model(
        feature_dir=args.feature_dir,
        split_lock=_load_json(args.split_lock),
        design_lock=_load_json(args.design_lock),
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
