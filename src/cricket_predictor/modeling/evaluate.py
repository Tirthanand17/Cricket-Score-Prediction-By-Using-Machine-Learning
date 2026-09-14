"""Evaluation metrics for continuous innings-total forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

T20_CHECKPOINTS = {
    "after_6_overs": 36,
    "after_10_overs": 60,
    "after_15_overs": 90,
    "after_18_overs": 108,
}


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if len(truth) != len(pred):
        raise ValueError("truth and predictions must have the same length")
    if len(truth) == 0:
        raise ValueError("cannot evaluate an empty prediction set")

    error = np.abs(truth - pred)
    return {
        "mae": float(mean_absolute_error(truth, pred)),
        "rmse": float(mean_squared_error(truth, pred) ** 0.5),
        "r2": float(r2_score(truth, pred)) if len(truth) >= 2 else float("nan"),
        "median_absolute_error": float(median_absolute_error(truth, pred)),
        "within_5_runs": float(np.mean(error <= 5)),
        "within_10_runs": float(np.mean(error <= 10)),
        "within_15_runs": float(np.mean(error <= 15)),
        "within_20_runs": float(np.mean(error <= 20)),
        "within_25_runs": float(np.mean(error <= 25)),
        "within_30_runs": float(np.mean(error <= 30)),
        "p90_absolute_error": float(np.quantile(error, 0.90)),
        "p95_absolute_error": float(np.quantile(error, 0.95)),
    }


def interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=float)
    low = np.asarray(lower, dtype=float)
    high = np.asarray(upper, dtype=float)
    if not (len(truth) == len(low) == len(high)):
        raise ValueError("truth and interval arrays must have the same length")
    if len(truth) == 0:
        raise ValueError("cannot evaluate an empty interval set")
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
    """Evaluate point predictions in cricket-relevant T20 phases."""
    if len(frame) != len(predictions):
        raise ValueError("frame and predictions must have the same length")

    output = frame[["match_id", "legal_balls", "final_score"]].copy()
    output["prediction"] = np.asarray(predictions, dtype=float)
    output["stage"] = pd.cut(
        output["legal_balls"],
        bins=[0, 36, 90, 120],
        labels=["powerplay", "middle", "death"],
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
        metrics["matches"] = float(group["match_id"].nunique())
        results[str(stage)] = metrics
    return results


def checkpoint_metrics(
    frame: pd.DataFrame,
    predictions: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Evaluate one forecast per match at fixed overs to prevent late-state inflation."""
    if len(frame) != len(predictions):
        raise ValueError("frame and predictions must have the same length")

    output = frame[["match_id", "legal_balls", "final_score"]].copy()
    output["prediction"] = np.asarray(predictions, dtype=float)

    results: dict[str, dict[str, float]] = {}
    for label, legal_balls in T20_CHECKPOINTS.items():
        checkpoint = output[output["legal_balls"] == legal_balls].copy()
        if checkpoint.empty:
            continue
        if checkpoint["match_id"].duplicated().any():
            raise AssertionError(f"duplicate match rows at checkpoint {legal_balls}")
        metrics = regression_metrics(
            checkpoint["final_score"].to_numpy(),
            checkpoint["prediction"].to_numpy(),
        )
        metrics["matches"] = float(checkpoint["match_id"].nunique())
        results[label] = metrics
    return results
