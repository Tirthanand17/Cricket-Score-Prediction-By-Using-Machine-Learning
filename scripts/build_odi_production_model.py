"""Build the deployable ODI bundle without using calibration/final rows for fitting."""

from __future__ import annotations

import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import pandas as pd

from cricket_predictor.features.odi import ODI_AUGMENTED_NUMERIC_FEATURES
from cricket_predictor.modeling.odi import (
    fit_odi_extra_trees,
    select_odi_training_rows,
)
from cricket_predictor.modeling.odi_serving import ODIModelBundle, save_odi_bundle

MODEL_VERSION = "odi-extra-trees-validated-v1"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_governance(
    *,
    design: dict[str, Any],
    preregistration: dict[str, Any],
    final_result: dict[str, Any],
) -> None:
    if design.get("protocol") != "odi-selected-design-v1":
        raise ValueError("unexpected ODI design protocol")
    if preregistration.get("protocol") != "odi-final-evaluation-preregistration-v1":
        raise ValueError("unexpected ODI final preregistration protocol")
    if final_result.get("protocol") != "odi-final-evaluation-result-v1":
        raise ValueError("unexpected ODI final result protocol")
    if final_result.get("status") != "consumed_final_holdout":
        raise ValueError("ODI final result does not mark the holdout consumed")
    if final_result.get("final_gate_passed") is not True:
        raise ValueError("ODI validated final gate did not pass")

    source_hashes = {
        str(design["source"]["archive_sha256"]),
        str(preregistration["source"]["archive_sha256"]),
        str(final_result["source"]["archive_sha256"]),
    }
    if len(source_hashes) != 1:
        raise ValueError("ODI production evidence references different source snapshots")

    feature_contract = design["feature_contract"]
    if feature_contract["name"] != "baseline_plus_player_priors":
        raise ValueError("ODI validated feature contract changed")
    if int(feature_contract["numeric_feature_count"]) != len(
        ODI_AUGMENTED_NUMERIC_FEATURES
    ):
        raise ValueError("ODI validated feature count changed")

    point = design["point_model"]
    if point["family"] != "extra_trees":
        raise ValueError("ODI validated point-model family changed")
    frozen = final_result["frozen_design"]
    if frozen["point_model_family"] != "extra_trees":
        raise ValueError("ODI final evidence references a different model family")
    if frozen["feature_contract"] != feature_contract["name"]:
        raise ValueError("ODI final evidence references a different feature contract")
    if list(frozen["training_partitions"]) != ["train", "tuning"]:
        raise ValueError("ODI final evidence authorizes unexpected training partitions")
    if frozen["point_model_hyperparameters_changed"] is not False:
        raise ValueError("ODI final evidence says point-model hyperparameters changed")
    if frozen["point_model_feature_contract_changed"] is not False:
        raise ValueError("ODI final evidence says the feature contract changed")
    if frozen["calibration_corrections_changed"] is not False:
        raise ValueError("ODI final evidence says calibration corrections changed")

    calibration = preregistration["calibration"]
    if calibration["readiness_passed"] is not True:
        raise ValueError("ODI calibration readiness did not pass")
    if set(calibration["checkpoint_corrections"]) != {
        "after_10_overs",
        "after_20_overs",
        "after_30_overs",
        "after_40_overs",
        "after_45_overs",
    }:
        raise ValueError("ODI calibration checkpoint corrections changed")


def build_odi_production_model(
    *,
    feature_dir: Path,
    design: dict[str, Any],
    preregistration: dict[str, Any],
    final_result: dict[str, Any],
    output_model: Path,
) -> dict[str, Any]:
    """Fit the frozen estimator on train+tuning and package frozen intervals."""
    _verify_governance(
        design=design,
        preregistration=preregistration,
        final_result=final_result,
    )

    train = pd.read_parquet(feature_dir / "train.parquet")
    tuning = pd.read_parquet(feature_dir / "tuning.parquet")
    train_ids = set(train["match_id"].astype(str))
    tuning_ids = set(tuning["match_id"].astype(str))
    if train_ids & tuning_ids:
        raise AssertionError("ODI production train/tuning match IDs overlap")

    training = pd.concat([train, tuning], ignore_index=True)
    point_lock = design["point_model"]
    stride = int(point_lock["training_stride_balls"])
    sampled = select_odi_training_rows(training, stride_balls=stride)

    frozen = final_result["frozen_design"]
    observed_counts = {
        "training_matches": int(training["match_id"].nunique()),
        "training_rows_full": int(len(training)),
        "training_rows_sampled": int(len(sampled)),
    }
    for key, observed in observed_counts.items():
        expected = int(frozen[key])
        if observed != expected:
            raise ValueError(
                f"ODI production reconstruction mismatch for {key}: "
                f"observed={observed}, expected={expected}"
            )

    model = fit_odi_extra_trees(
        sampled,
        feature_columns=ODI_AUGMENTED_NUMERIC_FEATURES,
        half_life_days=float(point_lock["weight_half_life_days"]),
    )
    model_params = model.get_params()
    for name, expected in point_lock["hyperparameters"].items():
        if model_params.get(name) != expected:
            raise ValueError(
                f"ODI fitted model parameter mismatch for {name}: "
                f"observed={model_params.get(name)!r}, expected={expected!r}"
            )

    source_sha256 = str(design["source"]["archive_sha256"])
    corrections = preregistration["calibration"]["checkpoint_corrections"]
    bundle = ODIModelBundle(
        version=MODEL_VERSION,
        features=list(ODI_AUGMENTED_NUMERIC_FEATURES),
        point_model=model,
        checkpoint_corrections={
            str(label): {str(level): float(value) for level, value in values.items()}
            for label, values in corrections.items()
        },
        source_archive_sha256=source_sha256,
    )
    save_odi_bundle(bundle, output_model)

    return {
        "protocol": "odi-production-model-artifact-v1",
        "model_version": MODEL_VERSION,
        "model_path": str(output_model),
        "model_sha256": _sha256(output_model),
        "source_archive_sha256": source_sha256,
        "design_protocol": design["protocol"],
        "feature_contract": design["feature_contract"]["name"],
        "feature_count": len(ODI_AUGMENTED_NUMERIC_FEATURES),
        "point_model_family": "extra_trees",
        "point_model_hyperparameters": dict(point_lock["hyperparameters"]),
        "training_partitions_used": ["train", "tuning"],
        **observed_counts,
        "training_stride_balls": stride,
        "weight_half_life_days": float(point_lock["weight_half_life_days"]),
        "calibration_rows_loaded_for_fitting": False,
        "final_holdout_rows_loaded_for_fitting": False,
        "final_holdout_used_for_selection_or_tuning": False,
        "interval_source": "frozen preregistered calibration corrections",
        "calibration_evidence_workflow_run_id": int(
            preregistration["calibration"]["evidence_workflow_run_id"]
        ),
        "final_evidence_workflow_run_id": int(final_result["evidence"]["workflow_run_id"]),
        "final_holdout_status": "consumed; not reusable as fresh final evidence",
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--design-lock", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--final-result", type=Path, required=True)
    parser.add_argument("--output-model", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()

    manifest = build_odi_production_model(
        feature_dir=args.feature_dir,
        design=_load_json(args.design_lock),
        preregistration=_load_json(args.preregistration),
        final_result=_load_json(args.final_result),
        output_model=args.output_model,
    )
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"model={args.output_model}")
    print(f"manifest={args.output_manifest}")


if __name__ == "__main__":
    main()
