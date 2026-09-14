"""Evaluation helpers for historical Test first-innings checkpoint forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

TEST_CHECKPOINTS = (
    "after_20_overs",
    "after_40_overs",
    "after_60_overs",
    "after_80_overs",
    "after_100_overs",
)


def test_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if len(truth) != len(pred):
        raise ValueError("truth and predictions must have the same length")
    if len(truth) == 0:
        raise ValueError("cannot evaluate an empty Test prediction set")
    error = np.abs(truth - pred)
    return {
        "mae": float(mean_absolute_error(truth, pred)),
        "rmse": float(mean_squared_error(truth, pred) ** 0.5),
        "r2": float(r2_score(truth, pred)) if len(truth) >= 2 else float("nan"),
        "median_absolute_error": float(median_absolute_error(truth, pred)),
        "within_20_runs": float(np.mean(error <= 20)),
        "within_30_runs": float(np.mean(error <= 30)),
        "within_40_runs": float(np.mean(error <= 40)),
        "within_50_runs": float(np.mean(error <= 50)),
        "within_75_runs": float(np.mean(error <= 75)),
        "p90_absolute_error": float(np.quantile(error, 0.90)),
        "p95_absolute_error": float(np.quantile(error, 0.95)),
    }


def evaluate_test_checkpoints(
    frame: pd.DataFrame,
    predictions: np.ndarray,
) -> dict[str, object]:
    if len(frame) != len(predictions):
        raise ValueError("frame and predictions must have the same length")
    required = {"match_id", "checkpoint", "terminal_reason", "final_score"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Test evaluation frame missing columns: {missing}")

    work = frame[list(required)].copy()
    work["prediction"] = np.asarray(predictions, dtype=float)
    if work.duplicated(["match_id", "checkpoint"]).any():
        raise AssertionError("duplicate Test match/checkpoint predictions")

    checkpoint_results: dict[str, dict[str, float]] = {}
    maes: list[float] = []
    rmses: list[float] = []
    for label in TEST_CHECKPOINTS:
        group = work[work["checkpoint"] == label]
        if group.empty:
            continue
        metrics = test_regression_metrics(
            group["final_score"].to_numpy(),
            group["prediction"].to_numpy(),
        )
        metrics["matches"] = float(group["match_id"].nunique())
        checkpoint_results[label] = metrics
        maes.append(metrics["mae"])
        rmses.append(metrics["rmse"])
    if not checkpoint_results:
        raise ValueError("no frozen Test checkpoints were available for evaluation")

    terminal: dict[str, dict[str, float]] = {}
    for reason, group in work.groupby("terminal_reason", sort=True):
        metrics = test_regression_metrics(
            group["final_score"].to_numpy(),
            group["prediction"].to_numpy(),
        )
        metrics["rows"] = float(len(group))
        metrics["matches"] = float(group["match_id"].nunique())
        terminal[str(reason)] = metrics

    return {
        "macro_checkpoint_mae": float(np.mean(maes)),
        "macro_checkpoint_rmse": float(np.mean(rmses)),
        "checkpoints": checkpoint_results,
        "terminal_reason_diagnostics": terminal,
        "overall": test_regression_metrics(
            work["final_score"].to_numpy(), work["prediction"].to_numpy()
        ),
    }
