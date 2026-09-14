"""Verify immutable ODI final-evaluation locks before opening the holdout."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

EXPECTED_POINT_HYPERPARAMETERS = {
    "n_estimators": 300,
    "min_samples_leaf": 5,
    "max_depth": 24,
    "max_features": 0.85,
    "bootstrap": False,
    "random_state": 43,
    "n_jobs": 1,
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify(*, split_lock: dict, design_lock: dict, preregistration: dict) -> None:
    if split_lock.get("protocol") != "odi-chronological-split-v1":
        raise ValueError("wrong ODI split protocol")
    if design_lock.get("protocol") != "odi-selected-design-v1":
        raise ValueError("wrong ODI design protocol")
    if preregistration.get("protocol") != "odi-final-evaluation-preregistration-v1":
        raise ValueError("wrong ODI final preregistration protocol")
    if preregistration.get("created_before_final_holdout_open") is not True:
        raise ValueError("ODI final preregistration was not created before holdout open")
    if preregistration.get("created_before_final_holdout_predictions") is not True:
        raise ValueError("ODI final predictions were not preregistered")
    if preregistration.get("single_use_evaluation") is not True:
        raise ValueError("ODI final evaluation is not marked single-use")

    source_sha = split_lock["source"]["archive_sha256"]
    if design_lock["source"]["archive_sha256"] != source_sha:
        raise ValueError("ODI design source digest drifted")
    if preregistration["source"]["archive_sha256"] != source_sha:
        raise ValueError("ODI preregistration source digest drifted")

    final_split = split_lock["splits"]["final_holdout"]
    registered_final = preregistration["final_holdout"]
    if final_split.get("opened") is not False:
        raise ValueError("ODI final split lock must still be closed before evaluation")
    if final_split.get("model_predictions_generated") is not False:
        raise ValueError("ODI final predictions already exist in the split lock")
    for key in ("date_start", "date_end"):
        if final_split[key] != registered_final[key]:
            raise ValueError(f"ODI final {key} drifted")
    if int(final_split["matches"]) != int(registered_final["locked_source_matches"]):
        raise ValueError("ODI final match count drifted")

    design_point = design_lock["point_model"]
    prereg_point = preregistration["point_model"]
    if design_point["family"] != prereg_point["family"] or design_point["family"] != "extra_trees":
        raise ValueError("ODI final point-model family drifted")
    if design_point["hyperparameters"] != EXPECTED_POINT_HYPERPARAMETERS:
        raise ValueError("ODI design-lock hyperparameters differ from frozen implementation")
    if prereg_point["hyperparameters"] != EXPECTED_POINT_HYPERPARAMETERS:
        raise ValueError("ODI preregistered hyperparameters drifted")
    if design_point["training_stride_balls"] != prereg_point["training_stride_balls"]:
        raise ValueError("ODI final training stride drifted")
    if design_point["weight_half_life_days"] != prereg_point["weight_half_life_days"]:
        raise ValueError("ODI final recency weighting drifted")

    design_features = design_lock["feature_contract"]
    if prereg_point["feature_contract"] != design_features["name"]:
        raise ValueError("ODI final feature contract drifted")
    if int(prereg_point["numeric_feature_count"]) != int(design_features["numeric_feature_count"]):
        raise ValueError("ODI final feature count drifted")

    calibration = preregistration["calibration"]
    if calibration.get("readiness_passed") is not True:
        raise ValueError("ODI calibration readiness did not pass")
    if calibration.get("evidence_workflow_run_id") != 34810686968:
        raise ValueError("ODI calibration evidence run drifted")
    if calibration.get("evidence_artifact_id") != 10333829634:
        raise ValueError("ODI calibration artifact drifted")
    if not calibration.get("checkpoint_corrections"):
        raise ValueError("ODI final interval corrections are missing")

    governance = preregistration["governance"]
    required_true = (
        "final_results_must_be_reported_even_if_gate_fails",
        "final_holdout_may_not_be_used_for_model_selection",
        "final_holdout_may_not_be_used_for_hyperparameter_tuning",
        "final_holdout_may_not_be_used_for_feature_selection",
        "final_holdout_may_not_be_used_for_interval_recalibration",
        "reruns_after_results_are_visible_are_not_valid_new_final_evidence",
    )
    for key in required_true:
        if governance.get(key) is not True:
            raise ValueError(f"ODI final governance lock missing: {key}")


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--design-lock", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    args = parser.parse_args()

    verify(
        split_lock=_load(args.split_lock),
        design_lock=_load(args.design_lock),
        preregistration=_load(args.preregistration),
    )
    print("odi_final_preregistration=passed")
    print("final_holdout_opened=false")
    print("final_holdout_predictions_generated=false")
    print("single_use_evaluation=true")


if __name__ == "__main__":
    main()
