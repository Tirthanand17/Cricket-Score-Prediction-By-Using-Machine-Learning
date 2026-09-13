"""Validation-tuned ensemble helpers for T20 innings-total models."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

STAGES = ("powerplay", "middle", "death")


def stage_labels(legal_balls: pd.Series | np.ndarray) -> np.ndarray:
    balls = np.asarray(legal_balls, dtype=float)
    return np.where(balls <= 36, "powerplay", np.where(balls <= 90, "middle", "death"))


def build_training_sample_weights(
    frame: pd.DataFrame,
    *,
    half_life_days: float = 730.0,
) -> np.ndarray:
    """Balance matches while smoothly emphasizing recent cricket.

    Every match receives approximately equal total influence regardless of how
    many delivery rows it contributes. A two-year half-life then lets newer
    scoring conditions matter more without discarding older examples.
    """
    if frame.empty:
        raise ValueError("cannot weight an empty training frame")
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")

    dates = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    newest = dates.max()
    age_days = (newest - dates).dt.days.to_numpy(dtype=float)
    recency = np.power(0.5, age_days / half_life_days)

    rows_per_match = frame.groupby("match_id")["match_id"].transform("size").to_numpy(dtype=float)
    weights = recency / rows_per_match
    mean_weight = float(np.mean(weights))
    if mean_weight <= 0 or not np.isfinite(mean_weight):
        raise ValueError("invalid training sample weights")
    return weights / mean_weight


def tune_stage_weights(
    *,
    frame: pd.DataFrame,
    model_predictions: Mapping[str, np.ndarray],
    step: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Find non-negative convex ensemble weights on chronological tuning data.

    We optimize MAE first and RMSE second. Stage-specific weights are learned for
    powerplay, middle overs, and death overs; a global fallback is always fitted.
    """
    if not model_predictions:
        raise ValueError("at least one model prediction is required")
    if not 0 < step <= 0.5:
        raise ValueError("step must be in (0, 0.5]")

    model_names = tuple(model_predictions)
    if len(model_names) != 3:
        raise ValueError("current grid optimizer expects exactly three point models")

    truth = frame["final_score"].to_numpy(dtype=float)
    n_rows = len(frame)
    predictions = {
        name: np.asarray(values, dtype=float) for name, values in model_predictions.items()
    }
    if any(len(values) != n_rows for values in predictions.values()):
        raise ValueError("prediction lengths must match tuning frame")

    labels = stage_labels(frame["legal_balls"])
    output = {
        "global": _best_weights(truth, predictions, model_names, step=step),
    }
    for stage in STAGES:
        mask = labels == stage
        if int(mask.sum()) < 30:
            output[stage] = dict(output["global"])
            continue
        stage_predictions = {name: values[mask] for name, values in predictions.items()}
        output[stage] = _best_weights(
            truth[mask],
            stage_predictions,
            model_names,
            step=step,
        )
    return output


def ensemble_prediction(
    *,
    frame: pd.DataFrame,
    model_predictions: Mapping[str, np.ndarray],
    weights: Mapping[str, Mapping[str, float]],
) -> np.ndarray:
    """Blend point-model predictions using the tuned weights for each match stage."""
    if "global" not in weights:
        raise ValueError("ensemble weights require a global fallback")

    labels = stage_labels(frame["legal_balls"])
    result = np.zeros(len(frame), dtype=float)
    for row_index, stage in enumerate(labels):
        stage_weights = weights.get(str(stage), weights["global"])
        result[row_index] = sum(
            float(stage_weights.get(name, 0.0)) * float(values[row_index])
            for name, values in model_predictions.items()
        )
    return result


def _best_weights(
    truth: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    model_names: tuple[str, ...],
    *,
    step: float,
) -> dict[str, float]:
    units = int(round(1.0 / step))
    if not np.isclose(units * step, 1.0):
        raise ValueError("step must evenly divide 1.0")

    best_score: tuple[float, float] | None = None
    best_weights: tuple[float, float, float] | None = None
    first, second, third = model_names

    for first_units in range(units + 1):
        for second_units in range(units - first_units + 1):
            third_units = units - first_units - second_units
            candidate = (
                first_units / units,
                second_units / units,
                third_units / units,
            )
            blended = (
                candidate[0] * predictions[first]
                + candidate[1] * predictions[second]
                + candidate[2] * predictions[third]
            )
            score = (
                float(mean_absolute_error(truth, blended)),
                float(mean_squared_error(truth, blended) ** 0.5),
            )
            if best_score is None or score < best_score:
                best_score = score
                best_weights = candidate

    if best_weights is None:
        raise RuntimeError("failed to optimize ensemble weights")
    return dict(zip(model_names, best_weights, strict=True))
