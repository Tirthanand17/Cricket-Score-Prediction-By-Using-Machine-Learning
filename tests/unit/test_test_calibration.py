import numpy as np
import pandas as pd

from cricket_predictor.modeling.test_calibration import (
    fit_test_checkpoint_conformal,
    split_test_calibration_partition,
    test_checkpoint_interval_metrics as checkpoint_interval_metrics,
    test_macro_interval_metrics as macro_interval_metrics,
)
from cricket_predictor.modeling.test_evaluate import TEST_CHECKPOINTS


def test_calibration_split_is_same_date_grouped_and_target_blind() -> None:
    rows = []
    for day, match_ids in (
        ("2024-01-01", ("a", "b")),
        ("2024-01-02", ("c", "d")),
        ("2024-01-03", ("e", "f")),
        ("2024-01-04", ("g", "h")),
    ):
        for match_id in match_ids:
            rows.append(
                {
                    "match_id": match_id,
                    "date": day,
                    "final_score": 250.0 + len(rows),
                }
            )
    frame = pd.DataFrame(rows)

    original = split_test_calibration_partition(frame, fit_fraction=0.60)
    changed = frame.copy()
    changed["final_score"] = np.arange(len(changed), dtype=float) * 1000.0
    repeated = split_test_calibration_partition(changed, fit_fraction=0.60)

    assert original.boundary_date == "2024-01-02"
    assert original.fit_matches == 4
    assert original.check_matches == 4
    assert set(original.fit["match_id"]) == set(repeated.fit["match_id"])
    assert set(original.check["match_id"]) == set(repeated.check["match_id"])
    assert not (set(original.fit["match_id"]) & set(original.check["match_id"]))


def _checkpoint_frame(matches_per_checkpoint: int = 30) -> tuple[pd.DataFrame, np.ndarray]:
    rows = []
    predictions = []
    for checkpoint_index, label in enumerate(TEST_CHECKPOINTS):
        for match_index in range(matches_per_checkpoint):
            point = 260.0 + checkpoint_index * 20.0
            residual = float((match_index % 15) + 1)
            rows.append(
                {
                    "match_id": f"m-{checkpoint_index}-{match_index}",
                    "checkpoint": label,
                    "current_runs": 80.0 + checkpoint_index * 25.0,
                    "final_score": point + residual,
                }
            )
            predictions.append(point)
    return pd.DataFrame(rows), np.asarray(predictions, dtype=float)


def test_checkpoint_conformal_produces_nested_intervals_and_macro_metrics() -> None:
    frame, predictions = _checkpoint_frame()
    calibration = fit_test_checkpoint_conformal(
        frame=frame,
        predictions=predictions,
        minimum_examples=20,
    )

    for label in TEST_CHECKPOINTS:
        corrections = calibration.corrections[label]
        assert corrections[50] <= corrections[80] <= corrections[90]
        assert calibration.fit_examples[label] == 30

    metrics = checkpoint_interval_metrics(
        frame=frame,
        predictions=predictions,
        calibration=calibration,
    )
    macro = macro_interval_metrics(metrics)

    for label in TEST_CHECKPOINTS:
        assert metrics[label]["50"]["coverage"] <= metrics[label]["80"]["coverage"]
        assert metrics[label]["80"]["coverage"] <= metrics[label]["90"]["coverage"]
        assert metrics[label]["50"]["mean_width"] <= metrics[label]["80"]["mean_width"]
        assert metrics[label]["80"]["mean_width"] <= metrics[label]["90"]["mean_width"]
    assert 0.0 <= macro["90"]["macro_coverage"] <= 1.0
    assert macro["90"]["macro_mean_width"] > 0.0


def test_checkpoint_conformal_requires_preregistered_minimum_sample() -> None:
    frame, predictions = _checkpoint_frame(matches_per_checkpoint=19)
    try:
        fit_test_checkpoint_conformal(
            frame=frame,
            predictions=predictions,
            minimum_examples=20,
        )
    except ValueError as exc:
        assert "minimum is 20" in str(exc)
    else:
        raise AssertionError("Test conformal calibration must enforce sample minimum")
