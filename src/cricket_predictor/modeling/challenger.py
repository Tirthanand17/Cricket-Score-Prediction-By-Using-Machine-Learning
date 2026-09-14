"""Leakage-safe helpers for accuracy-research challenger experiments.

These helpers are development-only. They do not modify or replace any frozen
production model and must not be evaluated against spent final holdouts for
selection or tuning.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BlendCandidateResult:
    """Metrics for one deterministic convex blend candidate."""

    challenger_weight: float
    mae: float
    rmse: float


def _as_finite_vector(values: Iterable[float], *, name: str) -> np.ndarray:
    vector = np.asarray(list(values), dtype=float)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if vector.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} contains non-finite values")
    return vector


def convex_blend(
    incumbent_predictions: Iterable[float],
    challenger_predictions: Iterable[float],
    *,
    challenger_weight: float,
) -> np.ndarray:
    """Blend two prediction vectors with a preregistered challenger weight."""
    if not 0.0 <= challenger_weight <= 1.0:
        raise ValueError("challenger_weight must be between 0 and 1")

    incumbent = _as_finite_vector(incumbent_predictions, name="incumbent_predictions")
    challenger = _as_finite_vector(challenger_predictions, name="challenger_predictions")
    if incumbent.shape != challenger.shape:
        raise ValueError("prediction vectors must have identical shape")

    return (1.0 - challenger_weight) * incumbent + challenger_weight * challenger


def evaluate_blend_grid(
    y_true: Iterable[float],
    incumbent_predictions: Iterable[float],
    challenger_predictions: Iterable[float],
    *,
    allowed_weights: tuple[float, ...] = (0.25, 0.5, 0.75),
) -> tuple[BlendCandidateResult, ...]:
    """Evaluate a fixed blend grid using MAE/RMSE on development data only."""
    truth = _as_finite_vector(y_true, name="y_true")
    incumbent = _as_finite_vector(incumbent_predictions, name="incumbent_predictions")
    challenger = _as_finite_vector(challenger_predictions, name="challenger_predictions")
    if truth.shape != incumbent.shape or truth.shape != challenger.shape:
        raise ValueError("truth and prediction vectors must have identical shape")
    if not allowed_weights:
        raise ValueError("allowed_weights must not be empty")

    normalized_weights = tuple(float(weight) for weight in allowed_weights)
    if len(set(normalized_weights)) != len(normalized_weights):
        raise ValueError("allowed_weights must be unique")
    for weight in normalized_weights:
        if not 0.0 < weight < 1.0:
            raise ValueError("blend weights must be strictly between 0 and 1")

    results: list[BlendCandidateResult] = []
    for weight in normalized_weights:
        blended = convex_blend(
            incumbent,
            challenger,
            challenger_weight=weight,
        )
        error = blended - truth
        results.append(
            BlendCandidateResult(
                challenger_weight=weight,
                mae=float(np.mean(np.abs(error))),
                rmse=float(np.sqrt(np.mean(np.square(error)))),
            )
        )
    return tuple(results)


def choose_blend_candidate(
    results: Iterable[BlendCandidateResult],
) -> BlendCandidateResult:
    """Choose minimum MAE, then RMSE, then lower challenger weight."""
    candidates = tuple(results)
    if not candidates:
        raise ValueError("results must not be empty")
    return min(
        candidates,
        key=lambda item: (item.mae, item.rmse, item.challenger_weight),
    )
