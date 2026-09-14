"""Execute the preregistered one-shot historical Test final evaluation."""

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
from cricket_predictor.modeling.test_calibration import (
    TestCheckpointCalibration,
    test_checkpoint_interval_metrics,
    test_macro_interval_metrics,
)
from cricket_predictor.modeling.test_evaluate import evaluate_test_checkpoints


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _predict_total(model: ExtraTreesRegressor, frame: pd.DataFrame) -> np.ndarray:
    remaining = np.maximum(
        np.asarray(model.predict(frame[TEST_NUMERIC_FEATURES]), dtype=float),
        0.0,
    )
    return frame["current_runs"].to_numpy(dtype=float) + remaining


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--final-features", type=Path, required=True)
    parser.add_argument("--final-feature-manifest", type=Path, required=True)
    parser.add_argument("--preopen-dir", type=Path, required=True)
    parser.add_argument("--final-lock", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()

    final_lock = _load(args.final_lock)
    feature_manifest = _load(args.final_feature_manifest)
    preopen_manifest = _load(args.preopen_dir / "test_final_preopen_manifest.json")

    if final_lock.get("protocol") != "test-final-evaluation-preregistration-v1":
        raise ValueError("unexpected Test final preregistration protocol")
    if preopen_manifest.get("protocol") != "test-final-preopen-artifact-v1":
        raise ValueError("unexpected Test final preopen artifact protocol")
    if feature_manifest.get("protocol") != "test-final-feature-open-v1":
        raise ValueError("unexpected Test final feature-open protocol")
    if feature_manifest.get("final_holdout_opened") is not True:
        raise ValueError("Test final features were not opened through the authorized gate")
    if feature_manifest.get("predictions_generated") is not False:
        raise ValueError("Test final predictions appear to have been generated already")
    if preopen_manifest.get("final_holdout_opened") is not False:
        raise ValueError("Test preopen model artifact was prepared after final opening")

    source_hashes = {
        final_lock["source"]["archive_sha256"],
        preopen_manifest["source_archive_sha256"],
        feature_manifest["source_archive_sha256"],
    }
    if len(source_hashes) != 1:
        raise ValueError("Test final source checksum drifted")
    if preopen_manifest["feature_names"] != TEST_NUMERIC_FEATURES:
        raise ValueError("Test final feature names drifted")

    model_path = args.preopen_dir / preopen_manifest["point_model"]["model_file"]
    expected_model_hash = preopen_manifest["point_model"]["model_sha256"]
    if _sha256(model_path) != expected_model_hash:
        raise ValueError("Test final point-model artifact checksum mismatch")
    model = joblib.load(model_path)
    if not isinstance(model, ExtraTreesRegressor):
        raise TypeError("Test final point-model artifact is not ExtraTreesRegressor")
    if model.get_params() != ExtraTreesRegressor(
        **final_lock["point_model"]["hyperparameters"]
    ).get_params():
        raise ValueError("Test final point-model runtime parameters drifted")

    frame = pd.read_parquet(args.final_features)
    if int(frame["match_id"].nunique()) != int(feature_manifest["eligible_feature_matches"]):
        raise ValueError("Test final eligible match count does not match feature manifest")
    if len(frame) != int(feature_manifest["rows"]):
        raise ValueError("Test final row count does not match feature manifest")

    predictions = _predict_total(model, frame)
    point = evaluate_test_checkpoints(frame, predictions)

    interval = preopen_manifest["interval_calibration"]
    calibration = TestCheckpointCalibration(
        corrections={
            str(label): {int(level): float(value) for level, value in levels.items()}
            for label, levels in interval["checkpoint_corrections"].items()
        },
        fit_examples={str(label): int(value) for label, value in interval["fit_examples"].items()},
        levels=tuple(int(value) for value in interval["levels"]),
    )
    interval_metrics = test_checkpoint_interval_metrics(
        frame=frame,
        predictions=predictions,
        calibration=calibration,
    )
    interval_macro = test_macro_interval_metrics(
        interval_metrics,
        levels=calibration.levels,
    )

    prediction_frame = frame[
        [
            "match_id",
            "date",
            "batting_team",
            "bowling_team",
            "venue",
            "checkpoint",
            "terminal_reason",
            "current_runs",
            "current_wickets",
            "final_score",
        ]
    ].copy()
    prediction_frame["prediction"] = predictions
    prediction_frame["error"] = predictions - prediction_frame["final_score"].to_numpy(dtype=float)
    prediction_frame["absolute_error"] = np.abs(prediction_frame["error"])
    for level in calibration.levels:
        lower_values: list[float] = []
        upper_values: list[float] = []
        for row_index, row in prediction_frame.iterrows():
            correction = calibration.corrections[str(row["checkpoint"])][level]
            point_value = float(predictions[row_index])
            current = float(row["current_runs"])
            lower_values.append(max(current, point_value - correction))
            upper_values.append(point_value + correction)
        prediction_frame[f"lower_{level}"] = lower_values
        prediction_frame[f"upper_{level}"] = upper_values
        prediction_frame[f"covered_{level}"] = (
            (prediction_frame["final_score"] >= prediction_frame[f"lower_{level}"])
            & (prediction_frame["final_score"] <= prediction_frame[f"upper_{level}"])
        )

    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    prediction_frame.to_parquet(args.predictions, index=False)

    report = {
        "protocol": "test-final-one-shot-evaluation-v1",
        "preregistration_protocol": final_lock["protocol"],
        "source_archive_sha256": final_lock["source"]["archive_sha256"],
        "point_model": {
            "family": "extra_trees",
            "fit_partitions": preopen_manifest["point_model"]["fit_partitions"],
            "fit_matches": preopen_manifest["point_model"]["fit_matches"],
            "fit_rows": preopen_manifest["point_model"]["fit_rows"],
            "hyperparameters_changed_after_preregistration": False,
        },
        "interval_calibration": interval,
        "final_holdout": {
            "source_matches": int(feature_manifest["source_matches"]),
            "eligible_feature_matches": int(feature_manifest["eligible_feature_matches"]),
            "rows": int(feature_manifest["rows"]),
            "date_start": feature_manifest["date_start"],
            "date_end": feature_manifest["date_end"],
            "checkpoint_rows": feature_manifest["checkpoint_rows"],
            "opened": True,
            "score_labels_inspected_by_evaluation": True,
            "predictions_generated": True,
        },
        "point_metrics": point,
        "interval_metrics": interval_metrics,
        "interval_macro": interval_macro,
        "governance": {
            "model_selection_performed_on_final": False,
            "hyperparameter_tuning_performed_on_final": False,
            "feature_selection_performed_on_final": False,
            "target_selection_performed_on_final": False,
            "checkpoint_selection_performed_on_final": False,
            "interval_method_selection_performed_on_final": False,
            "generic_accuracy_claim_allowed": False,
            "final_results_are_reporting_only": True,
            "post_final_repair_on_this_holdout_allowed": False,
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"report={args.report}")
    print(f"predictions={args.predictions}")


if __name__ == "__main__":
    main()
