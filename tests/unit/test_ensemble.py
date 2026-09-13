import numpy as np
import pandas as pd

from cricket_predictor.modeling.ensemble import (
    build_training_sample_weights,
    ensemble_prediction,
    tune_stage_weights,
)


def test_training_weights_balance_rows_and_prefer_recent_matches() -> None:
    frame = pd.DataFrame(
        [
            {"match_id": "old", "date": "2020-01-01"},
            {"match_id": "old", "date": "2020-01-01"},
            {"match_id": "recent", "date": "2024-01-01"},
        ]
    )
    weights = build_training_sample_weights(frame, half_life_days=365.0)

    assert np.isclose(weights.mean(), 1.0)
    assert weights[2] > weights[0]
    assert np.isclose(weights[0], weights[1])


def test_stage_weight_tuning_uses_different_models_by_phase() -> None:
    rows = []
    truth = []
    legal_balls = [12] * 40 + [60] * 40 + [102] * 40
    for index, balls in enumerate(legal_balls):
        final = 160.0 + (index % 5)
        rows.append(
            {
                "match_id": f"m{index}",
                "date": "2026-01-01",
                "legal_balls": balls,
                "final_score": final,
            }
        )
        truth.append(final)

    frame = pd.DataFrame(rows)
    y = np.asarray(truth)
    predictions = {
        "xgboost": y + np.where(frame["legal_balls"].to_numpy() <= 36, 0.0, 15.0),
        "extra_trees": y + np.where(
            (frame["legal_balls"].to_numpy() > 36)
            & (frame["legal_balls"].to_numpy() <= 90),
            0.0,
            15.0,
        ),
        "hist_gradient_boosting": y + np.where(
            frame["legal_balls"].to_numpy() > 90,
            0.0,
            15.0,
        ),
    }

    weights = tune_stage_weights(
        frame=frame,
        model_predictions=predictions,
        step=0.1,
    )
    blended = ensemble_prediction(
        frame=frame,
        model_predictions=predictions,
        weights=weights,
    )

    assert weights["powerplay"]["xgboost"] == 1.0
    assert weights["middle"]["extra_trees"] == 1.0
    assert weights["death"]["hist_gradient_boosting"] == 1.0
    assert np.allclose(blended, y)
