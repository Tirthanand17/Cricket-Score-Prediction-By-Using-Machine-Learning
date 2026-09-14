"""Validate portable streaming inference on calibration data only.

This script never predicts the final chronological holdout. It rebuilds the frozen
feature frame, selects the calibration partition, runs the low-memory portable
predictor, and proves that key calibration metrics match the frozen in-memory report.
"""

from __future__ import annotations

import json
import math
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from cricket_predictor.features.t20 import build_t20_first_innings_features
from cricket_predictor.modeling.evaluate import (
    checkpoint_metrics,
    interval_metrics,
    regression_metrics,
)
from cricket_predictor.modeling.portable import predict_t20_portable_streaming
from cricket_predictor.modeling.split import chronological_split, split_tuning_calibration
from cricket_predictor.validation.data_quality import validate_normalized_frames


def _assert_close(name: str, observed: float, expected: float) -> None:
    if not math.isclose(observed, expected, rel_tol=1e-9, abs_tol=1e-8):
        raise SystemExit(
            f"portable streaming calibration drift for {name}: "
            f"expected={expected} observed={observed}"
        )


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--portable-model-dir", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/t20_portable_streaming_parity.json"),
    )
    args = parser.parse_args()

    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    innings = pd.read_parquet(args.data_dir / "innings.parquet")
    deliveries = pd.read_parquet(args.data_dir / "deliveries.parquet")
    validate_normalized_frames(matches=matches, innings=innings, deliveries=deliveries)

    frame = build_t20_first_innings_features(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
        include_player_priors=True,
    )
    split = chronological_split(frame)
    selection = split_tuning_calibration(split.validation)
    calibration = selection.calibration.sort_values(
        ["date", "match_id", "delivery_index"]
    ).reset_index(drop=True)

    prediction = predict_t20_portable_streaming(
        args.portable_model_dir,
        calibration,
    )
    truth = calibration["final_score"].to_numpy(dtype=float)
    point_values = prediction["point_prediction"].to_numpy(dtype=float)
    point = regression_metrics(truth, point_values)
    checkpoints = checkpoint_metrics(calibration, point_values)
    interval_90 = interval_metrics(
        truth,
        prediction["q05"].to_numpy(dtype=float),
        prediction["q95"].to_numpy(dtype=float),
    )

    reference = json.loads(args.reference_report.read_text(encoding="utf-8"))
    expected_point = reference["point_calibration_diagnostics"]["point"]
    expected_checkpoints = reference["point_calibration_diagnostics"]["at_fixed_checkpoints"]
    expected_interval = reference["interval_calibration_fit"]["interval_90"]

    comparisons = {
        "mae": (float(point["mae"]), float(expected_point["mae"])),
        "rmse": (float(point["rmse"]), float(expected_point["rmse"])),
        "within_20_runs": (
            float(point["within_20_runs"]),
            float(expected_point["within_20_runs"]),
        ),
        "after_6_mae": (
            float(checkpoints["after_6_overs"]["mae"]),
            float(expected_checkpoints["after_6_overs"]["mae"]),
        ),
        "after_10_mae": (
            float(checkpoints["after_10_overs"]["mae"]),
            float(expected_checkpoints["after_10_overs"]["mae"]),
        ),
        "after_15_mae": (
            float(checkpoints["after_15_overs"]["mae"]),
            float(expected_checkpoints["after_15_overs"]["mae"]),
        ),
        "after_18_mae": (
            float(checkpoints["after_18_overs"]["mae"]),
            float(expected_checkpoints["after_18_overs"]["mae"]),
        ),
        "interval_90_coverage": (
            float(interval_90["coverage"]),
            float(expected_interval["coverage"]),
        ),
    }
    for name, (observed, expected) in comparisons.items():
        _assert_close(name, observed, expected)

    output = {
        "status": "passed",
        "scope": "calibration only; final chronological holdout not predicted",
        "calibration_matches": int(calibration["match_id"].nunique()),
        "calibration_rows": int(len(calibration)),
        "hidden_final_test_matches": int(split.test["match_id"].nunique()),
        "final_holdout_predictions_generated": False,
        "comparisons": {
            name: {"observed": observed, "expected": expected}
            for name, (observed, expected) in comparisons.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
