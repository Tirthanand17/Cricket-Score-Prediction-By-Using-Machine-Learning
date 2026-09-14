"""Utilities for the preregistered one-shot historical ODI final evaluation."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from cricket_predictor.modeling.odi_evaluate import ODI_CHECKPOINTS

INTERVAL_LEVELS = (50, 80, 90)


def build_final_checkpoint_predictions(
    frame: pd.DataFrame,
    predictions: np.ndarray,
    *,
    corrections: Mapping[str, Mapping[str, float]],
) -> pd.DataFrame:
    """Materialize one prediction row per eligible match and fixed checkpoint."""
    if len(frame) != len(predictions):
        raise ValueError("frame and predictions must have the same length")
    required = {"match_id", "date", "legal_balls", "current_runs", "final_score"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"ODI final frame missing columns: {missing}")

    rows: list[pd.DataFrame] = []
    prediction_array = np.asarray(predictions, dtype=float)
    for label, legal_balls in ODI_CHECKPOINTS.items():
        if label not in corrections:
            raise ValueError(f"missing interval corrections for {label}")
        checkpoint = frame.loc[
            frame["legal_balls"].to_numpy(dtype=float) == float(legal_balls),
            ["match_id", "date", "current_runs", "final_score"],
        ].copy()
        if checkpoint.empty:
            raise ValueError(f"ODI final checkpoint {label} has no rows")
        if checkpoint["match_id"].duplicated().any():
            raise AssertionError(f"duplicate ODI match rows at checkpoint {legal_balls}")

        mask = frame["legal_balls"].to_numpy(dtype=float) == float(legal_balls)
        checkpoint["point_prediction"] = prediction_array[mask]
        checkpoint["checkpoint"] = label
        current = checkpoint["current_runs"].to_numpy(dtype=float)
        point = checkpoint["point_prediction"].to_numpy(dtype=float)

        previous = -np.inf
        for level in INTERVAL_LEVELS:
            correction = float(corrections[label][str(level)])
            if correction < previous:
                raise ValueError(f"interval corrections are not nested for {label}")
            previous = correction
            checkpoint[f"lower_{level}"] = np.maximum(point - correction, current)
            checkpoint[f"upper_{level}"] = point + correction
        rows.append(checkpoint)

    output = pd.concat(rows, ignore_index=True)
    if not intervals_are_nested(output):
        raise AssertionError("final ODI intervals are not nested")
    return output


def interval_metrics(
    checkpoint_predictions: pd.DataFrame,
) -> dict[str, dict[str, dict[str, float]]]:
    """Return coverage and width by checkpoint and nominal interval level."""
    required = {"checkpoint", "final_score"}
    for level in INTERVAL_LEVELS:
        required.update({f"lower_{level}", f"upper_{level}"})
    missing = sorted(required - set(checkpoint_predictions.columns))
    if missing:
        raise ValueError(f"checkpoint predictions missing columns: {missing}")

    results: dict[str, dict[str, dict[str, float]]] = {}
    for label in ODI_CHECKPOINTS:
        group = checkpoint_predictions[checkpoint_predictions["checkpoint"] == label]
        if group.empty:
            raise ValueError(f"missing final interval rows for {label}")
        truth = group["final_score"].to_numpy(dtype=float)
        level_metrics: dict[str, dict[str, float]] = {}
        for level in INTERVAL_LEVELS:
            lower = group[f"lower_{level}"].to_numpy(dtype=float)
            upper = group[f"upper_{level}"].to_numpy(dtype=float)
            width = upper - lower
            level_metrics[str(level)] = {
                "coverage": float(np.mean((truth >= lower) & (truth <= upper))),
                "mean_width": float(np.mean(width)),
                "median_width": float(np.median(width)),
                "matches": float(len(group)),
            }
        results[label] = level_metrics
    return results


def macro_interval_metrics(
    by_checkpoint: Mapping[str, Mapping[str, Mapping[str, float]]],
) -> dict[str, dict[str, float]]:
    """Compute unweighted macro interval coverage and width across checkpoints."""
    output: dict[str, dict[str, float]] = {}
    for level in INTERVAL_LEVELS:
        key = str(level)
        coverage = [float(by_checkpoint[label][key]["coverage"]) for label in ODI_CHECKPOINTS]
        width = [float(by_checkpoint[label][key]["mean_width"]) for label in ODI_CHECKPOINTS]
        output[key] = {
            "macro_coverage": float(np.mean(coverage)),
            "macro_mean_width": float(np.mean(width)),
        }
    return output


def intervals_are_nested(frame: pd.DataFrame) -> bool:
    """Check lower/upper nesting for the 50%, 80%, and 90% intervals."""
    required = {
        "point_prediction",
        "lower_50",
        "upper_50",
        "lower_80",
        "upper_80",
        "lower_90",
        "upper_90",
    }
    if not required.issubset(frame.columns):
        return False
    point = frame["point_prediction"].to_numpy(dtype=float)
    return bool(
        np.all(
            frame["lower_90"].to_numpy(dtype=float)
            <= frame["lower_80"].to_numpy(dtype=float)
        )
        and np.all(
            frame["lower_80"].to_numpy(dtype=float)
            <= frame["lower_50"].to_numpy(dtype=float)
        )
        and np.all(frame["lower_50"].to_numpy(dtype=float) <= point)
        and np.all(point <= frame["upper_50"].to_numpy(dtype=float))
        and np.all(
            frame["upper_50"].to_numpy(dtype=float)
            <= frame["upper_80"].to_numpy(dtype=float)
        )
        and np.all(
            frame["upper_80"].to_numpy(dtype=float)
            <= frame["upper_90"].to_numpy(dtype=float)
        )
    )


def evaluate_final_gate(
    *,
    mean_checkpoint_mae: float,
    checkpoint_metrics: Mapping[str, Mapping[str, float]],
    interval_by_checkpoint: Mapping[str, Mapping[str, Mapping[str, float]]],
    interval_macro: Mapping[str, Mapping[str, float]],
    preregistration: Mapping[str, object],
    nested_intervals: bool,
) -> dict[str, object]:
    """Evaluate only the thresholds frozen in the preregistration file."""
    gate = preregistration["predeclared_final_gate"]
    if not isinstance(gate, Mapping):
        raise ValueError("invalid preregistered final gate")
    calibration = preregistration["calibration"]
    if not isinstance(calibration, Mapping):
        raise ValueError("invalid preregistered calibration evidence")
    reference = calibration["reference_check_checkpoint_mae"]
    if not isinstance(reference, Mapping):
        raise ValueError("missing calibration-check checkpoint references")

    mean_limit = float(gate["point_mean_checkpoint_mae_max"])
    relative_limit = float(gate["point_checkpoint_mae_max_relative_to_calibration_check"])
    checkpoint_results: dict[str, dict[str, float | bool]] = {}
    for label in ODI_CHECKPOINTS:
        final_mae = float(checkpoint_metrics[label]["mae"])
        reference_mae = float(reference[label])
        maximum = reference_mae * relative_limit
        checkpoint_results[label] = {
            "final_mae": final_mae,
            "calibration_check_mae": reference_mae,
            "maximum_allowed_mae": maximum,
            "passed": final_mae <= maximum,
        }

    min_macro = float(gate["coverage_90_macro_min"])
    max_macro = float(gate["coverage_90_macro_max"])
    macro_90 = float(interval_macro["90"]["macro_coverage"])
    min_checkpoint = float(gate["coverage_90_each_checkpoint_min"])
    max_checkpoint = float(gate["coverage_90_each_checkpoint_max"])
    checkpoint_coverage: dict[str, dict[str, float | bool]] = {}
    for label in ODI_CHECKPOINTS:
        value = float(interval_by_checkpoint[label]["90"]["coverage"])
        checkpoint_coverage[label] = {
            "coverage": value,
            "minimum": min_checkpoint,
            "maximum": max_checkpoint,
            "passed": min_checkpoint <= value <= max_checkpoint,
        }

    mean_passed = float(mean_checkpoint_mae) <= mean_limit
    relative_passed = all(bool(value["passed"]) for value in checkpoint_results.values())
    macro_passed = min_macro <= macro_90 <= max_macro
    coverage_passed = all(bool(value["passed"]) for value in checkpoint_coverage.values())
    nested_required = bool(gate["require_nested_intervals"])
    nested_passed = bool(nested_intervals) if nested_required else True
    passed = mean_passed and relative_passed and macro_passed and coverage_passed and nested_passed

    return {
        "point_mean_checkpoint_mae": {
            "value": float(mean_checkpoint_mae),
            "maximum": mean_limit,
            "passed": mean_passed,
        },
        "point_checkpoint_relative_to_calibration_check": {
            "maximum_multiplier": relative_limit,
            "checkpoints": checkpoint_results,
            "passed": relative_passed,
        },
        "coverage_90_macro": {
            "value": macro_90,
            "minimum": min_macro,
            "maximum": max_macro,
            "passed": macro_passed,
        },
        "coverage_90_each_checkpoint": {
            "checkpoints": checkpoint_coverage,
            "passed": coverage_passed,
        },
        "nested_intervals": {
            "required": nested_required,
            "passed": nested_passed,
        },
        "final_gate_passed": passed,
    }
