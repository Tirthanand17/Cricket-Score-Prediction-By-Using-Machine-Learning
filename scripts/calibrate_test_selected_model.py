"""Calibrate the frozen historical Test model without opening final holdout."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from cricket_predictor.features.test_first_innings import TEST_NUMERIC_FEATURES
from cricket_predictor.modeling.test_calibration import (
    fit_test_checkpoint_conformal,
    split_test_calibration_partition,
    test_checkpoint_interval_metrics,
    test_macro_interval_metrics,
)
from cricket_predictor.modeling.test_evaluate import (
    TEST_CHECKPOINTS,
    evaluate_test_checkpoints,
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _match_balanced_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby("match_id")["match_id"].transform("size").to_numpy(dtype=float)
    weights = 1.0 / counts
    return weights * (len(weights) / weights.sum())


def _predict_total(model: ExtraTreesRegressor, frame: pd.DataFrame) -> np.ndarray:
    raw = np.asarray(model.predict(frame[TEST_NUMERIC_FEATURES]), dtype=float)
    remaining = np.maximum(raw, 0.0)
    return frame["current_runs"].to_numpy(dtype=float) + remaining


def _verify_locks(
    *,
    feature_dir: Path,
    split_lock: dict[str, Any],
    design_lock: dict[str, Any],
    point_lock: dict[str, Any],
    calibration_lock: dict[str, Any],
) -> None:
    if split_lock.get("protocol") != "test-chronological-split-v1":
        raise ValueError("unexpected Test split protocol")
    final_split = split_lock["splits"]["final_holdout"]
    if final_split.get("opened") is not False:
        raise ValueError("Test final holdout is marked open")
    if final_split.get("score_labels_inspected") is not False:
        raise ValueError("Test final holdout score labels were inspected")
    if final_split.get("model_predictions_generated") is not False:
        raise ValueError("Test final holdout predictions already exist")
    if (feature_dir / "final_holdout.parquet").exists():
        raise ValueError("Test final holdout must not be materialized")

    if design_lock.get("protocol") != "test-target-design-v1":
        raise ValueError("unexpected Test target design protocol")
    final_design = design_lock["final_holdout"]
    if final_design.get("opened") is not False:
        raise ValueError("Test target design marks final holdout open")
    if final_design.get("score_labels_inspected") is not False:
        raise ValueError("Test target design marks final score labels inspected")
    if final_design.get("predictions_generated") is not False:
        raise ValueError("Test target design marks final predictions generated")

    source_hash = split_lock["source"]["archive_sha256"]
    if design_lock["source"]["archive_sha256"] != source_hash:
        raise ValueError("Test design/source checksum does not match split lock")

    if point_lock.get("protocol") != "test-point-model-lock-v1":
        raise ValueError("unexpected Test point-model lock protocol")
    if point_lock.get("created_before_calibration_residual_inspection") is not True:
        raise ValueError("Test point model was not frozen before calibration inspection")
    if point_lock.get("created_before_final_holdout_open") is not True:
        raise ValueError("Test point model was not frozen before final holdout")
    if point_lock["source"]["archive_sha256"] != source_hash:
        raise ValueError("Test point-model source checksum does not match")
    if point_lock["selection_evidence"]["calibration_metrics_inspected"] is not False:
        raise ValueError("calibration metrics influenced Test point-model selection")
    if point_lock["selection_evidence"]["final_holdout_opened"] is not False:
        raise ValueError("final holdout influenced Test point-model selection")
    if point_lock["point_model"]["family"] != "extra_trees":
        raise ValueError("frozen Test point model is not Extra Trees")
    selected_params = point_lock["point_model"]["hyperparameters"]
    design_params = design_lock["model_selection_policy"]["candidate_models"]["extra_trees"]
    if selected_params != design_params:
        raise ValueError("frozen Extra Trees hyperparameters drifted from target design")
    if point_lock["feature_contract"]["numeric_feature_count"] != len(TEST_NUMERIC_FEATURES):
        raise ValueError("frozen Test feature count changed")

    if calibration_lock.get("protocol") != "test-calibration-policy-v1":
        raise ValueError("unexpected Test calibration policy")
    if calibration_lock.get("created_before_calibration_residual_inspection") is not True:
        raise ValueError("Test calibration policy was not preregistered")
    if calibration_lock.get("created_before_final_holdout_open") is not True:
        raise ValueError("Test calibration policy was not frozen before final holdout")
    if calibration_lock["point_model_lock_protocol"] != point_lock["protocol"]:
        raise ValueError("Test calibration policy references wrong point-model lock")
    if calibration_lock["target_design_protocol"] != design_lock["protocol"]:
        raise ValueError("Test calibration policy references wrong target design")
    if calibration_lock["split_protocol"] != split_lock["protocol"]:
        raise ValueError("Test calibration policy references wrong split protocol")

    policy = calibration_lock["calibration_split"]
    if float(policy["fit_fraction"]) != 0.60:
        raise ValueError("Test calibration fit fraction changed")
    if policy["boundary_inputs"] != ["match_id", "date"]:
        raise ValueError("Test calibration boundary inputs changed")
    if policy["target_values_used_to_choose_boundary"] is not False:
        raise ValueError("Test calibration boundary must remain target-blind")

    interval = calibration_lock["interval_calibration"]
    if interval["interval_levels"] != [50, 80, 90]:
        raise ValueError("Test interval levels changed")
    if int(interval["minimum_fit_examples_per_checkpoint"]) != 20:
        raise ValueError("Test conformal minimum-fit rule changed")


def _readiness_report(
    *,
    point_lock: dict[str, Any],
    calibration_lock: dict[str, Any],
    point_check: dict[str, Any],
    interval_metrics: dict[str, dict[str, dict[str, float]]],
    macro_intervals: dict[str, dict[str, float]],
) -> dict[str, Any]:
    rules = calibration_lock["calibration_check"]
    tuning_macro = float(
        point_lock["selection_evidence"]["ranking"][0]["macro_checkpoint_mae"]
    )
    multiplier = float(rules["point_macro_checkpoint_mae_max_relative_to_tuning"])
    observed_macro = float(point_check["macro_checkpoint_mae"])
    maximum_macro = tuning_macro * multiplier
    point_pass = observed_macro <= maximum_macro

    minimum_check = int(rules["minimum_check_examples_per_checkpoint"])
    sample_checks: dict[str, dict[str, int | bool]] = {}
    samples_pass = True
    for label in TEST_CHECKPOINTS:
        observed = int(interval_metrics[label]["90"]["matches"])
        passed = observed >= minimum_check
        sample_checks[label] = {
            "observed": observed,
            "minimum": minimum_check,
            "passed": passed,
        }
        samples_pass = samples_pass and passed

    macro_90 = float(macro_intervals["90"]["macro_coverage"])
    macro_min = float(rules["coverage_90_macro_min"])
    macro_pass = macro_90 >= macro_min

    each_min = float(rules["coverage_90_each_checkpoint_min"])
    coverage_checks: dict[str, dict[str, float | bool]] = {}
    each_pass = True
    for label in TEST_CHECKPOINTS:
        coverage = float(interval_metrics[label]["90"]["coverage"])
        passed = coverage >= each_min
        coverage_checks[label] = {
            "coverage": coverage,
            "minimum": each_min,
            "passed": passed,
        }
        each_pass = each_pass and passed

    nested = True
    for label in TEST_CHECKPOINTS:
        widths = [
            float(interval_metrics[label][str(level)]["mean_width"])
            for level in (50, 80, 90)
        ]
        nested = nested and widths[0] <= widths[1] <= widths[2]

    ready = point_pass and samples_pass and macro_pass and each_pass and nested
    return {
        "ready_for_final_preregistration": ready,
        "point_macro_checkpoint_mae": {
            "value": observed_macro,
            "tuning_reference": tuning_macro,
            "maximum_multiplier": multiplier,
            "maximum": maximum_macro,
            "passed": point_pass,
        },
        "minimum_check_examples": {
            "passed": samples_pass,
            "checkpoints": sample_checks,
        },
        "coverage_90_macro": {
            "value": macro_90,
            "minimum": macro_min,
            "passed": macro_pass,
        },
        "coverage_90_each_checkpoint": {
            "passed": each_pass,
            "checkpoints": coverage_checks,
        },
        "nested_intervals": {
            "required": bool(rules["require_nested_intervals"]),
            "passed": nested,
        },
    }


def calibrate_selected_test_model(
    *,
    feature_dir: Path,
    split_lock: dict[str, Any],
    design_lock: dict[str, Any],
    point_lock: dict[str, Any],
    calibration_lock: dict[str, Any],
) -> dict[str, Any]:
    _verify_locks(
        feature_dir=feature_dir,
        split_lock=split_lock,
        design_lock=design_lock,
        point_lock=point_lock,
        calibration_lock=calibration_lock,
    )

    train = pd.read_parquet(feature_dir / "train.parquet")
    tuning = pd.read_parquet(feature_dir / "tuning.parquet")
    calibration = pd.read_parquet(feature_dir / "calibration.parquet")

    train_ids = set(train["match_id"].astype(str))
    tuning_ids = set(tuning["match_id"].astype(str))
    calibration_ids = set(calibration["match_id"].astype(str))
    if train_ids & tuning_ids or train_ids & calibration_ids or tuning_ids & calibration_ids:
        raise AssertionError("Test research partitions overlap by match ID")

    split_policy = calibration_lock["calibration_split"]
    split = split_test_calibration_partition(
        calibration,
        fit_fraction=float(split_policy["fit_fraction"]),
    )

    model_training = pd.concat([train, tuning], ignore_index=True)
    y_train = (
        model_training["final_score"].to_numpy(dtype=float)
        - model_training["current_runs"].to_numpy(dtype=float)
    )
    if np.any(y_train < 0):
        raise ValueError("Test remaining-runs target cannot be negative")
    weights = _match_balanced_weights(model_training)
    params = point_lock["point_model"]["hyperparameters"]
    model = ExtraTreesRegressor(**params)
    model.fit(model_training[TEST_NUMERIC_FEATURES], y_train, sample_weight=weights)

    fit_predictions = _predict_total(model, split.fit)
    check_predictions = _predict_total(model, split.check)
    point_fit = evaluate_test_checkpoints(split.fit, fit_predictions)
    point_check = evaluate_test_checkpoints(split.check, check_predictions)

    interval_policy = calibration_lock["interval_calibration"]
    levels = tuple(int(level) for level in interval_policy["interval_levels"])
    interval_calibration = fit_test_checkpoint_conformal(
        frame=split.fit,
        predictions=fit_predictions,
        levels=levels,
        minimum_examples=int(interval_policy["minimum_fit_examples_per_checkpoint"]),
    )
    interval_check = test_checkpoint_interval_metrics(
        frame=split.check,
        predictions=check_predictions,
        calibration=interval_calibration,
    )
    macro_intervals = test_macro_interval_metrics(
        interval_check,
        levels=levels,
    )
    readiness = _readiness_report(
        point_lock=point_lock,
        calibration_lock=calibration_lock,
        point_check=point_check,
        interval_metrics=interval_check,
        macro_intervals=macro_intervals,
    )

    fit_dates = pd.to_datetime(split.fit["date"], errors="raise")
    check_dates = pd.to_datetime(split.check["date"], errors="raise")
    return {
        "protocol": "test-calibration-gate-v1",
        "scope": "historical Test first-innings calibration only; final holdout remains closed",
        "design_protocol": design_lock["protocol"],
        "point_model_lock_protocol": point_lock["protocol"],
        "calibration_policy_protocol": calibration_lock["protocol"],
        "feature_count": len(TEST_NUMERIC_FEATURES),
        "point_model_family": "extra_trees",
        "point_model_hyperparameters_changed": False,
        "point_model_feature_contract_changed": False,
        "point_model_target_changed": False,
        "training_matches": int(model_training["match_id"].nunique()),
        "training_rows": int(len(model_training)),
        "calibration_split": {
            "boundary_date": split.boundary_date,
            "fit_fraction_policy": float(split_policy["fit_fraction"]),
            "boundary_inputs": list(split_policy["boundary_inputs"]),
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
            "method": interval_policy["method"],
            "levels": list(levels),
            "fit_examples": interval_calibration.fit_examples,
            "checkpoint_corrections": interval_calibration.corrections,
        },
        "interval_check": interval_check,
        "interval_macro": macro_intervals,
        "readiness": readiness,
        "calibration_used_to_change_point_model": False,
        "final_holdout_opened": False,
        "final_holdout_score_labels_inspected": False,
        "final_holdout_predictions_generated": False,
        "generic_accuracy_claim_allowed": False,
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--design-lock", type=Path, required=True)
    parser.add_argument("--point-lock", type=Path, required=True)
    parser.add_argument("--calibration-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = calibrate_selected_test_model(
        feature_dir=args.feature_dir,
        split_lock=_load_json(args.split_lock),
        design_lock=_load_json(args.design_lock),
        point_lock=_load_json(args.point_lock),
        calibration_lock=_load_json(args.calibration_lock),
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
