"""Deployable bundle contract for the validated Test checkpoint model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from cricket_predictor.features.test_first_innings import (
    TEST_CHECKPOINTS,
    TEST_NUMERIC_FEATURES,
)

TEST_INTERVAL_LEVELS = (50, 80, 90)


@dataclass(slots=True)
class TestModelBundle:
    version: str
    features: list[str]
    point_model: Any
    checkpoint_corrections: dict[str, dict[str, float]]
    source_archive_sha256: str
    design_protocol: str = "test-target-design-v1"
    point_model_protocol: str = "test-point-model-lock-v1"
    target_name: str = "remaining_runs"


def validate_test_serving_bundle(bundle: TestModelBundle) -> None:
    """Fail closed if a Test serving artifact drifts from the frozen design."""
    if bundle.features != list(TEST_NUMERIC_FEATURES):
        raise ValueError("Test serving bundle feature contract does not match validated design")
    if bundle.design_protocol != "test-target-design-v1":
        raise ValueError("Test serving bundle references an unexpected target design")
    if bundle.point_model_protocol != "test-point-model-lock-v1":
        raise ValueError("Test serving bundle references an unexpected point-model lock")
    if bundle.target_name != "remaining_runs":
        raise ValueError("Test serving target contract changed")
    if not bundle.source_archive_sha256:
        raise ValueError("Test serving bundle is missing source provenance")

    expected_checkpoints = set(TEST_CHECKPOINTS)
    observed_checkpoints = set(bundle.checkpoint_corrections)
    if observed_checkpoints != expected_checkpoints:
        raise ValueError("Test interval checkpoint contract changed")

    expected_levels = {str(level) for level in TEST_INTERVAL_LEVELS}
    for label in TEST_CHECKPOINTS:
        corrections = bundle.checkpoint_corrections[label]
        if set(corrections) != expected_levels:
            raise ValueError(f"Test interval levels changed for {label}")
        values = [float(corrections[str(level)]) for level in TEST_INTERVAL_LEVELS]
        if not np.isfinite(values).all() or any(value < 0 for value in values):
            raise ValueError(f"Test interval corrections are invalid for {label}")
        if values != sorted(values):
            raise ValueError(f"Test interval corrections are not nested for {label}")


def validated_test_checkpoint_label(legal_balls: int) -> str | None:
    for label, checkpoint_balls in TEST_CHECKPOINTS.items():
        if legal_balls == checkpoint_balls:
            return label
    return None


def predict_test_bundle(bundle: TestModelBundle, frame: pd.DataFrame) -> np.ndarray:
    """Predict terminal first-innings totals at validated Test checkpoints."""
    validate_test_serving_bundle(bundle)
    missing = [feature for feature in bundle.features if feature not in frame.columns]
    if missing:
        raise ValueError(f"Test serving frame missing features: {missing}")
    if frame.empty:
        raise ValueError("Test serving frame is empty")

    numeric = frame[bundle.features].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Test serving frame contains non-finite feature values")

    current = frame["current_runs"].to_numpy(dtype=float)
    remaining = np.asarray(bundle.point_model.predict(frame[bundle.features]), dtype=float)
    if remaining.shape != current.shape:
        raise ValueError("Test serving model returned an unexpected prediction shape")
    return current + np.maximum(remaining, 0.0)


def calibrated_test_intervals(
    bundle: TestModelBundle,
    *,
    point_prediction: float,
    current_runs: float,
    legal_balls: int,
) -> tuple[str, dict[int, tuple[float, float]]]:
    """Return frozen conformal intervals for an exact validated checkpoint."""
    validate_test_serving_bundle(bundle)
    label = validated_test_checkpoint_label(legal_balls)
    if label is None:
        raise ValueError("Test uncertainty is only defined at validated checkpoints")

    point = max(float(point_prediction), float(current_runs))
    intervals: dict[int, tuple[float, float]] = {}
    for level in TEST_INTERVAL_LEVELS:
        correction = float(bundle.checkpoint_corrections[label][str(level)])
        intervals[level] = (
            max(point - correction, float(current_runs)),
            point + correction,
        )
    return label, intervals


def save_test_bundle(bundle: TestModelBundle, path: Path) -> None:
    validate_test_serving_bundle(bundle)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)


def load_test_bundle(path: Path) -> TestModelBundle:
    bundle = joblib.load(path)
    if not isinstance(bundle, TestModelBundle):
        raise TypeError("model artifact is not a TestModelBundle")
    validate_test_serving_bundle(bundle)
    return bundle
