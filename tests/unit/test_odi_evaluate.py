import numpy as np
import pandas as pd

from cricket_predictor.modeling.odi_evaluate import (
    ODI_CHECKPOINTS,
    mean_checkpoint_mae,
    odi_checkpoint_metrics,
    odi_regression_metrics,
)


def test_odi_regression_metrics_add_wider_tolerances() -> None:
    truth = np.array([200.0, 300.0])
    pred = np.array([210.0, 345.0])
    metrics = odi_regression_metrics(truth, pred)
    assert metrics["within_40_runs"] == 0.5
    assert metrics["within_50_runs"] == 1.0


def test_odi_checkpoint_metrics_use_one_row_per_match() -> None:
    rows = []
    predictions = []
    for match_id, final_score in (("m1", 250.0), ("m2", 300.0)):
        for legal_balls in ODI_CHECKPOINTS.values():
            rows.append(
                {
                    "match_id": match_id,
                    "legal_balls": legal_balls,
                    "final_score": final_score,
                }
            )
            predictions.append(final_score - 10.0)
    frame = pd.DataFrame(rows)
    metrics = odi_checkpoint_metrics(frame, np.asarray(predictions))
    assert set(metrics) == set(ODI_CHECKPOINTS)
    assert all(values["matches"] == 2.0 for values in metrics.values())
    assert mean_checkpoint_mae(metrics) == 10.0
