"""Prepare the frozen Test point model and intervals before final holdout open."""

from __future__ import annotations

import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from cricket_predictor.features.test_first_innings import TEST_NUMERIC_FEATURES
from cricket_predictor.modeling.test_calibration import fit_test_checkpoint_conformal


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _match_balanced_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby("match_id")["match_id"].transform("size").to_numpy(dtype=float)
    weights = 1.0 / counts
    return weights * (len(weights) / weights.sum())


def _predict_total(model: ExtraTreesRegressor, frame: pd.DataFrame) -> np.ndarray:
    remaining = np.maximum(
        np.asarray(model.predict(frame[TEST_NUMERIC_FEATURES]), dtype=float),
        0.0,
    )
    return frame["current_runs"].to_numpy(dtype=float) + remaining


def _verify_preopen_contract(
    *,
    feature_dir: Path,
    split_lock: dict[str, Any],
    design_lock: dict[str, Any],
    point_lock: dict[str, Any],
    calibration_lock: dict[str, Any],
    final_lock: dict[str, Any],
) -> None:
    expected = {
        "split": "test-chronological-split-v1",
        "design": "test-target-design-v1",
        "point": "test-point-model-lock-v1",
        "calibration": "test-calibration-policy-v1",
        "final": "test-final-evaluation-preregistration-v1",
    }
    observed = {
        "split": split_lock.get("protocol"),
        "design": design_lock.get("protocol"),
        "point": point_lock.get("protocol"),
        "calibration": calibration_lock.get("protocol"),
        "final": final_lock.get("protocol"),
    }
    if observed != expected:
        raise ValueError(f"Test final protocol mismatch: {observed}")

    hashes = {
        split_lock["source"]["archive_sha256"],
        design_lock["source"]["archive_sha256"],
        point_lock["source"]["archive_sha256"],
        final_lock["source"]["archive_sha256"],
    }
    if len(hashes) != 1:
        raise ValueError("Test final source checksum drifted across locks")

    final_split = split_lock["splits"]["final_holdout"]
    final_design = design_lock["final_holdout"]
    for name, record in (("split", final_split), ("design", final_design)):
        if record.get("opened") is not False:
            raise ValueError(f"Test final holdout already open in {name} lock")
        if record.get("score_labels_inspected") is not False:
            raise ValueError(f"Test final labels already inspected in {name} lock")
    if final_split.get("model_predictions_generated") is not False:
        raise ValueError("Test final predictions already generated in split lock")
    if final_design.get("predictions_generated") is not False:
        raise ValueError("Test final predictions already generated in design lock")

    evidence = final_lock["calibration_gate_evidence"]
    if evidence.get("ready_for_final_preregistration") is not True:
        raise ValueError("Test calibration gate did not authorize final preregistration")
    if evidence.get("final_holdout_opened") is not False:
        raise ValueError("Test calibration evidence says final holdout was opened")
    if evidence.get("final_holdout_score_labels_inspected") is not False:
        raise ValueError("Test calibration evidence says final labels were inspected")
    if evidence.get("final_holdout_predictions_generated") is not False:
        raise ValueError("Test calibration evidence says final predictions already exist")

    prereg = final_lock["final_holdout"]
    if prereg.get("authorized_one_shot_open") is not True:
        raise ValueError("Test final one-shot open is not authorized")
    if final_lock.get("created_before_final_holdout_open") is not True:
        raise ValueError("Test final preregistration was not frozen before open")
    if final_lock.get("created_before_final_predictions") is not True:
        raise ValueError("Test final preregistration was not frozen before predictions")

    final_point = final_lock["point_model"]
    if final_point["family"] != "extra_trees":
        raise ValueError("Test final point model must remain Extra Trees")
    if final_point["fit_partitions"] != ["train", "tuning"]:
        raise ValueError("Test final point-model fit partitions changed")
    if final_point["hyperparameters"] != point_lock["point_model"]["hyperparameters"]:
        raise ValueError("Test final point-model parameters drifted")
    if final_lock["feature_contract"]["numeric_feature_count"] != len(TEST_NUMERIC_FEATURES):
        raise ValueError("Test final feature count drifted")

    interval = final_lock["interval_model"]
    if interval["levels"] != [50, 80, 90]:
        raise ValueError("Test final interval levels drifted")
    if interval["fit_partition"] != "all calibration rows":
        raise ValueError("Test final conformal fit partition drifted")
    if int(interval["minimum_examples_per_checkpoint"]) != 20:
        raise ValueError("Test final conformal minimum sample rule drifted")

    if (feature_dir / "final_holdout.parquet").exists():
        raise ValueError("Test final holdout must not exist before preopen artifact")


def prepare(
    *,
    feature_dir: Path,
    split_lock: dict[str, Any],
    design_lock: dict[str, Any],
    point_lock: dict[str, Any],
    calibration_lock: dict[str, Any],
    final_lock: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    _verify_preopen_contract(
        feature_dir=feature_dir,
        split_lock=split_lock,
        design_lock=design_lock,
        point_lock=point_lock,
        calibration_lock=calibration_lock,
        final_lock=final_lock,
    )

    train = pd.read_parquet(feature_dir / "train.parquet")
    tuning = pd.read_parquet(feature_dir / "tuning.parquet")
    calibration = pd.read_parquet(feature_dir / "calibration.parquet")
    ids = {
        "train": set(train["match_id"].astype(str)),
        "tuning": set(tuning["match_id"].astype(str)),
        "calibration": set(calibration["match_id"].astype(str)),
    }
    if ids["train"] & ids["tuning"] or ids["train"] & ids["calibration"]:
        raise AssertionError("Test pre-final partitions overlap")
    if ids["tuning"] & ids["calibration"]:
        raise AssertionError("Test tuning and calibration partitions overlap")

    fit = pd.concat([train, tuning], ignore_index=True)
    y_fit = (
        fit["final_score"].to_numpy(dtype=float)
        - fit["current_runs"].to_numpy(dtype=float)
    )
    if np.any(y_fit < 0):
        raise ValueError("Test remaining-runs target cannot be negative")

    params = final_lock["point_model"]["hyperparameters"]
    model = ExtraTreesRegressor(**params)
    model.fit(
        fit[TEST_NUMERIC_FEATURES],
        y_fit,
        sample_weight=_match_balanced_weights(fit),
    )

    calibration_predictions = _predict_total(model, calibration)
    interval_policy = final_lock["interval_model"]
    levels = tuple(int(value) for value in interval_policy["levels"])
    conformal = fit_test_checkpoint_conformal(
        frame=calibration,
        predictions=calibration_predictions,
        levels=levels,
        minimum_examples=int(interval_policy["minimum_examples_per_checkpoint"]),
    )

    output_dir.mkdir(parents=True, exist_ok=False)
    model_path = output_dir / "test_final_point_model.joblib"
    joblib.dump(model, model_path, compress=3)

    manifest = {
        "protocol": "test-final-preopen-artifact-v1",
        "final_preregistration_protocol": final_lock["protocol"],
        "source_archive_sha256": final_lock["source"]["archive_sha256"],
        "feature_names": TEST_NUMERIC_FEATURES,
        "feature_count": len(TEST_NUMERIC_FEATURES),
        "point_model": {
            "family": "extra_trees",
            "hyperparameters": params,
            "fit_partitions": ["train", "tuning"],
            "fit_matches": int(fit["match_id"].nunique()),
            "fit_rows": int(len(fit)),
            "model_file": model_path.name,
            "model_sha256": _sha256(model_path),
        },
        "interval_calibration": {
            "method": interval_policy["method"],
            "levels": list(levels),
            "fit_partition": "calibration",
            "fit_matches": int(calibration["match_id"].nunique()),
            "fit_rows": int(len(calibration)),
            "fit_examples": conformal.fit_examples,
            "checkpoint_corrections": conformal.corrections,
        },
        "calibration_used_to_change_point_model": False,
        "final_holdout_opened": False,
        "final_holdout_score_labels_inspected": False,
        "final_holdout_predictions_generated": False,
    }
    manifest_path = output_dir / "test_final_preopen_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"artifact_dir={output_dir}")
    return manifest


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--design-lock", type=Path, required=True)
    parser.add_argument("--point-lock", type=Path, required=True)
    parser.add_argument("--calibration-lock", type=Path, required=True)
    parser.add_argument("--final-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    prepare(
        feature_dir=args.feature_dir,
        split_lock=_load(args.split_lock),
        design_lock=_load(args.design_lock),
        point_lock=_load(args.point_lock),
        calibration_lock=_load(args.calibration_lock),
        final_lock=_load(args.final_lock),
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
