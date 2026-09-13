"""Split-conformal calibration for T20 prediction intervals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(slots=True)
class IntervalCalibration:
    offsets: dict[int, float]
    calibration_rows: int


def fit_interval_calibration(
    *,
    truth: np.ndarray,
    predictions: pd.DataFrame,
) -> IntervalCalibration:
    """Fit symmetric conformal corrections for 50%, 80%, and 90% intervals."""
    y = np.asarray(truth, dtype=float)
    if len(y) != len(predictions):
        raise ValueError("truth and predictions must have the same length")
    if len(y) < 30:
        raise ValueError("at least 30 calibration rows are required")

    specs = {
        50: ("q25", "q75", 0.50),
        80: ("q10", "q90", 0.20),
        90: ("q05", "q95", 0.10),
    }
    offsets: dict[int, float] = {}
    for level, (lower_name, upper_name, alpha) in specs.items():
        lower = predictions[lower_name].to_numpy(dtype=float)
        upper = predictions[upper_name].to_numpy(dtype=float)
        nonconformity = np.maximum.reduce([lower - y, y - upper, np.zeros_like(y)])
        quantile_level = min(1.0, np.ceil((len(y) + 1) * (1 - alpha)) / len(y))
        offsets[level] = float(np.quantile(nonconformity, quantile_level, method="higher"))

    return IntervalCalibration(offsets=offsets, calibration_rows=len(y))


def apply_interval_calibration(
    predictions: pd.DataFrame,
    calibration: IntervalCalibration | None,
) -> pd.DataFrame:
    """Expand raw quantile intervals using fitted conformal corrections."""
    if calibration is None:
        return predictions

    output = predictions.copy()
    specs = {
        50: ("q25", "q75"),
        80: ("q10", "q90"),
        90: ("q05", "q95"),
    }
    for level, (lower_name, upper_name) in specs.items():
        offset = float(calibration.offsets.get(level, 0.0))
        output[lower_name] = output[lower_name] - offset
        output[upper_name] = output[upper_name] + offset

    if "current_runs" in output:
        current = output["current_runs"].to_numpy(dtype=float)
        for lower_name in ("q05", "q10", "q25", "q50", "q75", "q90", "q95"):
            if lower_name in output:
                output[lower_name] = np.maximum(output[lower_name].to_numpy(dtype=float), current)
    return output
