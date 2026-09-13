"""Evaluation metrics for continuous innings-total forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    error = np.abs(truth - pred)
    return {
        "mae": float(mean_absolute_error(truth, pred)),
        "rmse": float(mean_squared_error(truth, pred) ** 0.5),
        "median_absolute_error": float(median_absolute_error(truth, pred)),
        "within_5_runs": float(np.mean(error <= 5)),
        "within_10_runs": float(np.mean(error <= 10)),
        "within_15_runs": float(np.mean(error <= 15)),
        "within_20_runs": float(np.mean(error <= 20)),
    }


def interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=float)
    low = np.asarray(lower, dtype=float)
    high = np.asarray(upper, dtype=float)
    if np.any(low > high):
        raise ValueError("interval lower bound exceeds upper bound")
    return {
        "coverage": float(np.mean((truth >= low) & (truth <= high))),
        "mean_width": float(np.mean(high - low)),
        "median_width": float(np.median(high - low)),
    }


def stage_metrics(
    frame: pd.DataFrame,
    predictions: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Evaluate point predictions by four five-over T20 stages."""
    if len(frame) != len(predictions):
        raise ValueError("frame and predictions must have the same length")

    output = frame[["legal_balls", "final_score"]].copy()
    output["prediction"] = np.asarray(predictions, dtype=float)
    output["stage"] = pd.cut(
        output["legal_balls"],
        bins=[0, 30, 60, 90, 120],
        labels=["overs_1_5", "overs_6_10", "overs_11_15", "overs_16_20"],
        include_lowest=True,
    )

    results: dict[str, dict[str, float]] = {}
    for stage, group in output.groupby("stage", observed=True):
        if group.empty:
            continue
        metrics = regression_metrics(
            group["final_score"].to_numpy(), group["prediction"].to_numpy()
        )
        metrics["rows"] = float(len(group))
        results[str(stage)] = metrics
    return results
