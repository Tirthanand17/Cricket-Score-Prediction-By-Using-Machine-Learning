"""Evaluation helpers for historical ODI innings-total research."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cricket_predictor.modeling.evaluate import regression_metrics

ODI_CHECKPOINTS = {
    "after_10_overs": 60,
    "after_20_overs": 120,
    "after_30_overs": 180,
    "after_40_overs": 240,
    "after_45_overs": 270,
}


def odi_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    metrics = regression_metrics(y_true, y_pred)
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    error = np.abs(truth - pred)
    metrics["within_40_runs"] = float(np.mean(error <= 40))
    metrics["within_50_runs"] = float(np.mean(error <= 50))
    return metrics


def odi_stage_metrics(
    frame: pd.DataFrame,
    predictions: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Evaluate opening, middle, and death phases using innings progress."""
    if len(frame) != len(predictions):
        raise ValueError("frame and predictions must have the same length")

    output = frame[["match_id", "progress_fraction", "final_score"]].copy()
    output["prediction"] = np.asarray(predictions, dtype=float)
    output["stage"] = pd.cut(
        output["progress_fraction"],
        bins=[0.0, 0.20, 0.80, 1.0],
        labels=["opening", "middle", "death"],
        include_lowest=True,
    )

    results: dict[str, dict[str, float]] = {}
    for stage, group in output.groupby("stage", observed=True):
        if group.empty:
            continue
        metrics = odi_regression_metrics(
            group["final_score"].to_numpy(),
            group["prediction"].to_numpy(),
        )
        metrics["rows"] = float(len(group))
        metrics["matches"] = float(group["match_id"].nunique())
        results[str(stage)] = metrics
    return results


def odi_checkpoint_metrics(
    frame: pd.DataFrame,
    predictions: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Evaluate one forecast per eligible match at fixed ODI checkpoints."""
    if len(frame) != len(predictions):
        raise ValueError("frame and predictions must have the same length")

    output = frame[["match_id", "legal_balls", "final_score"]].copy()
    output["prediction"] = np.asarray(predictions, dtype=float)

    results: dict[str, dict[str, float]] = {}
    for label, legal_balls in ODI_CHECKPOINTS.items():
        checkpoint = output[output["legal_balls"] == legal_balls].copy()
        if checkpoint.empty:
            continue
        if checkpoint["match_id"].duplicated().any():
            raise AssertionError(f"duplicate ODI match rows at checkpoint {legal_balls}")
        metrics = odi_regression_metrics(
            checkpoint["final_score"].to_numpy(),
            checkpoint["prediction"].to_numpy(),
        )
        metrics["matches"] = float(checkpoint["match_id"].nunique())
        results[label] = metrics
    return results


def mean_checkpoint_mae(checkpoints: dict[str, dict[str, float]]) -> float:
    """Primary model-selection score: unweighted mean MAE across fixed checkpoints."""
    missing = [label for label in ODI_CHECKPOINTS if label not in checkpoints]
    if missing:
        raise ValueError(f"missing ODI checkpoint metrics: {missing}")
    return float(np.mean([checkpoints[label]["mae"] for label in ODI_CHECKPOINTS]))
