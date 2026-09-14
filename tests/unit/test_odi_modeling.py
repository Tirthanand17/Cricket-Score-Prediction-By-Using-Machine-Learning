import numpy as np
import pandas as pd

from cricket_predictor.modeling.odi import (
    choose_odi_point_candidate,
    odi_current_rr_baseline,
    select_odi_training_rows,
)


def test_odi_training_stride_keeps_over_end_rows_only() -> None:
    frame = pd.DataFrame(
        {
            "legal_balls": np.arange(1, 19, dtype=float),
            "match_id": ["m1"] * 18,
        }
    )
    selected = select_odi_training_rows(frame, stride_balls=6)
    assert selected["legal_balls"].tolist() == [6.0, 12.0, 18.0]


def test_odi_baseline_never_projects_below_current_runs() -> None:
    frame = pd.DataFrame(
        {
            "current_runs": [100.0, 150.0],
            "projected_score_current_rr": [90.0, 260.0],
        }
    )
    pred = odi_current_rr_baseline(frame)
    assert pred.tolist() == [100.0, 260.0]


def test_odi_candidate_selection_prioritizes_checkpoint_mae() -> None:
    reports = {
        "alpha": {
            "mean_checkpoint_mae": 20.0,
            "overall": {"mae": 10.0, "rmse": 12.0},
        },
        "beta": {
            "mean_checkpoint_mae": 19.0,
            "overall": {"mae": 12.0, "rmse": 15.0},
        },
    }
    assert choose_odi_point_candidate(reports) == "beta"


def test_odi_candidate_selection_uses_deterministic_tie_breaks() -> None:
    reports = {
        "alpha": {
            "mean_checkpoint_mae": 19.0,
            "overall": {"mae": 11.0, "rmse": 14.0},
        },
        "beta": {
            "mean_checkpoint_mae": 19.0,
            "overall": {"mae": 10.0, "rmse": 15.0},
        },
    }
    assert choose_odi_point_candidate(reports) == "beta"
