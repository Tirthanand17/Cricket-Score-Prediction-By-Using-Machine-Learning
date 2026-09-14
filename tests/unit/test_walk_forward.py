from __future__ import annotations

import pandas as pd
import pytest

from cricket_predictor.modeling.walk_forward import (
    assert_no_spent_holdout_dates,
    expanding_walk_forward_folds,
    filter_historical_development,
    rank_walk_forward_candidates,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [
                "m1",
                "m2",
                "m3",
                "m4",
                "m5",
                "m6",
                "m7",
                "m8",
                "m9",
                "m10",
            ],
            "date": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-02",
                "2024-01-03",
                "2024-01-04",
                "2024-01-04",
                "2024-01-05",
                "2024-01-06",
                "2024-01-07",
                "2024-01-08",
            ],
        }
    )


def test_walk_forward_keeps_same_date_groups_and_expands_history() -> None:
    frame = _frame()
    folds = expanding_walk_forward_folds(
        frame,
        min_train_matches=4,
        validation_matches=2,
        min_validation_matches=2,
    )

    assert len(folds) >= 2
    first = folds[0]
    second = folds[1]
    assert first.train_end_date < first.validation_start_date
    assert second.train_matches > first.train_matches

    first_train_matches = set(frame.iloc[list(first.train_positions)]["match_id"])
    first_validation_matches = set(
        frame.iloc[list(first.validation_positions)]["match_id"]
    )
    assert first_train_matches.isdisjoint(first_validation_matches)

    # m5 and m6 share one date and therefore must remain on the same side.
    m5_in_train = "m5" in first_train_matches
    m6_in_train = "m6" in first_train_matches
    m5_in_validation = "m5" in first_validation_matches
    m6_in_validation = "m6" in first_validation_matches
    assert m5_in_train == m6_in_train
    assert m5_in_validation == m6_in_validation


def test_walk_forward_rejects_one_match_spanning_multiple_dates() -> None:
    frame = pd.DataFrame(
        {
            "match_id": ["m1", "m1", "m2", "m3"],
            "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
        }
    )
    with pytest.raises(ValueError, match="exactly one normalized match date"):
        expanding_walk_forward_folds(
            frame,
            min_train_matches=1,
            validation_matches=1,
        )


def test_development_filter_and_spent_holdout_guard() -> None:
    frame = pd.DataFrame(
        {
            "match_id": ["safe", "spent", "later"],
            "date": ["2025-08-02", "2025-08-03", "2026-09-10"],
        }
    )
    safe = filter_historical_development(frame, max_date="2025-08-02")
    assert safe["match_id"].tolist() == ["safe"]
    assert_no_spent_holdout_dates(
        safe,
        spent_start="2025-08-03",
        spent_end="2026-09-09",
    )

    with pytest.raises(ValueError, match="overlaps consumed final-holdout dates"):
        assert_no_spent_holdout_dates(
            frame,
            spent_start="2025-08-03",
            spent_end="2026-09-09",
        )


def test_candidate_ranking_rewards_mean_then_worst_fold() -> None:
    ranking = rank_walk_forward_candidates(
        {
            "stable": [
                {"mae": 10.0, "rmse": 14.0},
                {"mae": 10.0, "rmse": 14.0},
            ],
            "volatile": [
                {"mae": 8.0, "rmse": 13.0},
                {"mae": 12.0, "rmse": 13.0},
            ],
            "worse_mean": [
                {"mae": 10.5, "rmse": 12.0},
                {"mae": 10.5, "rmse": 12.0},
            ],
        }
    )
    assert [row["candidate"] for row in ranking] == [
        "stable",
        "volatile",
        "worse_mean",
    ]
