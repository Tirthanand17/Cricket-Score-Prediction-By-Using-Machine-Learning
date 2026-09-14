import numpy as np
import pandas as pd

from cricket_predictor.modeling.odi_final import (
    build_final_checkpoint_predictions,
    evaluate_final_gate,
    interval_metrics,
    intervals_are_nested,
    macro_interval_metrics,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": ["m10", "m20", "m30", "m40", "m45"],
            "date": pd.to_datetime(["2025-01-01"] * 5),
            "legal_balls": [60.0, 120.0, 180.0, 240.0, 270.0],
            "current_runs": [50.0, 100.0, 150.0, 210.0, 245.0],
            "final_score": [280.0, 280.0, 280.0, 280.0, 280.0],
        }
    )


def _corrections() -> dict[str, dict[str, float]]:
    return {
        label: {"50": 10.0, "80": 20.0, "90": 30.0}
        for label in (
            "after_10_overs",
            "after_20_overs",
            "after_30_overs",
            "after_40_overs",
            "after_45_overs",
        )
    }


def test_final_checkpoint_intervals_are_nested_and_clamped() -> None:
    predictions = np.array([260.0, 270.0, 275.0, 280.0, 282.0])
    output = build_final_checkpoint_predictions(
        _frame(),
        predictions,
        corrections=_corrections(),
    )

    assert len(output) == 5
    assert intervals_are_nested(output)
    assert (output["lower_90"] >= output["current_runs"]).all()
    assert set(output["checkpoint"]) == {
        "after_10_overs",
        "after_20_overs",
        "after_30_overs",
        "after_40_overs",
        "after_45_overs",
    }


def test_final_interval_metrics_and_macro_are_finite() -> None:
    predictions = np.array([260.0, 270.0, 275.0, 280.0, 282.0])
    output = build_final_checkpoint_predictions(
        _frame(),
        predictions,
        corrections=_corrections(),
    )
    by_checkpoint = interval_metrics(output)
    macro = macro_interval_metrics(by_checkpoint)

    assert set(macro) == {"50", "80", "90"}
    assert 0.0 <= macro["90"]["macro_coverage"] <= 1.0
    assert macro["90"]["macro_mean_width"] >= macro["80"]["macro_mean_width"]


def test_final_gate_uses_only_preregistered_thresholds() -> None:
    labels = (
        "after_10_overs",
        "after_20_overs",
        "after_30_overs",
        "after_40_overs",
        "after_45_overs",
    )
    checkpoints = {label: {"mae": 20.0} for label in labels}
    intervals = {
        label: {"90": {"coverage": 0.90}}
        for label in labels
    }
    macro = {"90": {"macro_coverage": 0.90}}
    preregistration = {
        "predeclared_final_gate": {
            "point_mean_checkpoint_mae_max": 30.0,
            "point_checkpoint_mae_max_relative_to_calibration_check": 1.25,
            "coverage_90_macro_min": 0.85,
            "coverage_90_macro_max": 0.96,
            "coverage_90_each_checkpoint_min": 0.80,
            "coverage_90_each_checkpoint_max": 0.99,
            "require_nested_intervals": True,
        },
        "calibration": {
            "reference_check_checkpoint_mae": {
                label: 20.0 for label in labels
            }
        },
    }

    result = evaluate_final_gate(
        mean_checkpoint_mae=20.0,
        checkpoint_metrics=checkpoints,
        interval_by_checkpoint=intervals,
        interval_macro=macro,
        preregistration=preregistration,
        nested_intervals=True,
    )
    assert result["final_gate_passed"] is True


def test_final_gate_fails_when_macro_coverage_is_outside_lock() -> None:
    labels = (
        "after_10_overs",
        "after_20_overs",
        "after_30_overs",
        "after_40_overs",
        "after_45_overs",
    )
    checkpoints = {label: {"mae": 20.0} for label in labels}
    intervals = {
        label: {"90": {"coverage": 0.90}}
        for label in labels
    }
    preregistration = {
        "predeclared_final_gate": {
            "point_mean_checkpoint_mae_max": 30.0,
            "point_checkpoint_mae_max_relative_to_calibration_check": 1.25,
            "coverage_90_macro_min": 0.85,
            "coverage_90_macro_max": 0.96,
            "coverage_90_each_checkpoint_min": 0.80,
            "coverage_90_each_checkpoint_max": 0.99,
            "require_nested_intervals": True,
        },
        "calibration": {
            "reference_check_checkpoint_mae": {
                label: 20.0 for label in labels
            }
        },
    }

    result = evaluate_final_gate(
        mean_checkpoint_mae=20.0,
        checkpoint_metrics=checkpoints,
        interval_by_checkpoint=intervals,
        interval_macro={"90": {"macro_coverage": 0.99}},
        preregistration=preregistration,
        nested_intervals=True,
    )
    assert result["coverage_90_macro"]["passed"] is False
    assert result["final_gate_passed"] is False
