import numpy as np
import pandas as pd

from cricket_predictor.modeling.evaluate import checkpoint_metrics, regression_metrics


def test_regression_metrics_include_fixed_accuracy_bands() -> None:
    truth = np.array([100.0, 120.0, 140.0, 160.0])
    prediction = np.array([100.0, 130.0, 155.0, 190.0])

    metrics = regression_metrics(truth, prediction)

    assert metrics["within_5_runs"] == 0.25
    assert metrics["within_10_runs"] == 0.5
    assert metrics["within_15_runs"] == 0.75
    assert metrics["within_30_runs"] == 1.0
    assert "r2" in metrics
    assert "p90_absolute_error" in metrics
    assert "p95_absolute_error" in metrics


def test_checkpoint_metrics_use_one_row_per_match_at_fixed_overs() -> None:
    frame = pd.DataFrame(
        [
            {"match_id": "m1", "legal_balls": 36, "final_score": 180},
            {"match_id": "m1", "legal_balls": 60, "final_score": 180},
            {"match_id": "m2", "legal_balls": 36, "final_score": 160},
            {"match_id": "m2", "legal_balls": 60, "final_score": 160},
        ]
    )
    predictions = np.array([175.0, 178.0, 150.0, 163.0])

    result = checkpoint_metrics(frame, predictions)

    assert result["after_6_overs"]["matches"] == 2.0
    assert result["after_10_overs"]["matches"] == 2.0
    assert result["after_6_overs"]["within_10_runs"] == 1.0
    assert result["after_10_overs"]["within_5_runs"] == 1.0
