import numpy as np
import pandas as pd

from cricket_predictor.modeling.test_evaluate import evaluate_test_checkpoints


def test_test_checkpoint_metrics_macro_and_terminal_diagnostics() -> None:
    frame = pd.DataFrame(
        [
            {
                "match_id": "a",
                "checkpoint": "after_20_overs",
                "terminal_reason": "all_out",
                "final_score": 300.0,
            },
            {
                "match_id": "b",
                "checkpoint": "after_20_overs",
                "terminal_reason": "declared",
                "final_score": 400.0,
            },
            {
                "match_id": "a",
                "checkpoint": "after_40_overs",
                "terminal_reason": "all_out",
                "final_score": 300.0,
            },
            {
                "match_id": "b",
                "checkpoint": "after_40_overs",
                "terminal_reason": "declared",
                "final_score": 400.0,
            },
        ]
    )
    predictions = np.array([290.0, 420.0, 295.0, 410.0])
    result = evaluate_test_checkpoints(frame, predictions)

    assert result["checkpoints"]["after_20_overs"]["mae"] == 15.0
    assert result["checkpoints"]["after_40_overs"]["mae"] == 7.5
    assert result["macro_checkpoint_mae"] == 11.25
    assert set(result["terminal_reason_diagnostics"]) == {"all_out", "declared"}
