"""Deployable bundle contract for the validated ODI point model and intervals."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from cricket_predictor.features.odi import ODI_AUGMENTED_NUMERIC_FEATURES
from cricket_predictor.modeling.odi import predict_odi_feature_model
from cricket_predictor.modeling.odi_evaluate import ODI_CHECKPOINTS

ODI_INTERVAL_LEVELS = (50, 80, 90)


@dataclass(slots=True)
class ODIModelBundle:
    version: str
    features: list[str]
    point_model: Any
    checkpoint_corrections: dict[str, dict[str, float]]
    source_archive_sha256: str
    design_protocol: str = "odi-selected-design-v1"
    target_name: str = "remaining_runs"


def validate_odi_serving_bundle(bundle: ODIModelBundle) -> None:
    """Fail closed if a serving artifact differs from the validated ODI contract."""
    if bundle.features != list(ODI_AUGMENTED_NUMERIC_FEATURES):
        raise ValueError("ODI serving bundle feature contract does not match validated design")
    if bundle.design_protocol != "odi-selected-design-v1":
        raise ValueError("ODI serving bundle references an unexpected design protocol")
    if bundle.target_name != "remaining_runs":
        raise ValueError("ODI serving bundle target contract changed")
    if not bundle.source_archive_sha256:
        raise ValueError("ODI serving bundle is missing source provenance")

    missing_checkpoints = sorted(set(ODI_CHECKPOINTS) - set(bundle.checkpoint_corrections))
    extra_checkpoints = sorted(set(bundle.checkpoint_corrections) - set(ODI_CHECKPOINTS))
    if missing_checkpoints or extra_checkpoints:
        raise ValueError(
            "ODI interval checkpoint contract changed: "
            f"missing={missing_checkpoints}, extra={extra_checkpoints}"
        )

    for label in ODI_CHECKPOINTS:
        corrections = bundle.checkpoint_corrections[label]
        expected_levels = {str(level) for level in ODI_INTERVAL_LEVELS}
        if set(corrections) != expected_levels:
            raise ValueError(f"ODI interval levels changed for {label}")
        values = [float(corrections[str(level)]) for level in ODI_INTERVAL_LEVELS]
        if not np.isfinite(values).all() or any(value < 0 for value in values):
            raise ValueError(f"ODI interval corrections are invalid for {label}")
        if values != sorted(values):
            raise ValueError(f"ODI interval corrections are not nested for {label}")


def predict_odi_bundle(bundle: ODIModelBundle, frame: pd.DataFrame) -> np.ndarray:
    """Return final-score point predictions under the frozen 31-feature contract."""
    validate_odi_serving_bundle(bundle)
    return predict_odi_feature_model(
        bundle.point_model,
        frame,
        feature_columns=bundle.features,
    )


def odi_checkpoint_label(legal_balls: int) -> str | None:
    for label, checkpoint_balls in ODI_CHECKPOINTS.items():
        if legal_balls == checkpoint_balls:
            return label
    return None


def calibrated_odi_intervals(
    bundle: ODIModelBundle,
    *,
    point_prediction: float,
    current_runs: float,
    legal_balls: int,
) -> tuple[str, dict[int, tuple[float, float]]] | None:
    """Return intervals only at checkpoints that were actually calibrated."""
    validate_odi_serving_bundle(bundle)
    label = odi_checkpoint_label(legal_balls)
    if label is None:
        return None

    point = max(float(point_prediction), float(current_runs))
    intervals: dict[int, tuple[float, float]] = {}
    for level in ODI_INTERVAL_LEVELS:
        correction = float(bundle.checkpoint_corrections[label][str(level)])
        intervals[level] = (
            max(point - correction, float(current_runs)),
            point + correction,
        )
    return label, intervals


def save_odi_bundle(bundle: ODIModelBundle, path: Path) -> None:
    validate_odi_serving_bundle(bundle)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_odi_bundle(path: Path) -> ODIModelBundle:
    bundle = joblib.load(path)
    if not isinstance(bundle, ODIModelBundle):
        raise TypeError("model artifact is not an ODIModelBundle")
    validate_odi_serving_bundle(bundle)
    return bundle
