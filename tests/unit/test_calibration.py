import numpy as np
import pandas as pd

from cricket_predictor.modeling.calibration import (
    apply_interval_calibration,
    fit_interval_calibration,
)


def test_conformal_calibration_expands_undercovered_intervals() -> None:
    truth = np.linspace(120.0, 220.0, 60)
    predictions = pd.DataFrame(
        {
            "current_runs": np.zeros(60),
            "q05": truth - 2,
            "q10": truth - 1,
            "q25": truth - 0.5,
            "q50": truth,
            "q75": truth + 0.5,
            "q90": truth + 1,
            "q95": truth + 2,
        }
    )
    # Shift part of the truth outside the raw intervals to force a non-zero correction.
    calibration_truth = truth.copy()
    calibration_truth[::3] += 8.0

    fitted = fit_interval_calibration(
        truth=calibration_truth,
        predictions=predictions,
    )
    calibrated = apply_interval_calibration(predictions, fitted)

    assert fitted.calibration_rows == 60
    assert fitted.offsets[90] >= 0.0
    assert (calibrated["q05"] <= predictions["q05"]).all()
    assert (calibrated["q95"] >= predictions["q95"]).all()
    raw_coverage = np.mean(
        (calibration_truth >= predictions["q05"])
        & (calibration_truth <= predictions["q95"])
    )
    calibrated_coverage = np.mean(
        (calibration_truth >= calibrated["q05"])
        & (calibration_truth <= calibrated["q95"])
    )
    assert calibrated_coverage >= raw_coverage
