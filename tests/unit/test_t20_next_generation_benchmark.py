from __future__ import annotations

import pandas as pd

from scripts.benchmark_t20_walk_forward import (
    _candidate_specs,
    _historical_normalized_cut,
    _training_stride,
)


def test_historical_normalized_cut_removes_post_cutoff_matches_before_features() -> None:
    matches = pd.DataFrame(
        {
            "match_id": ["safe", "spent"],
            "date": ["2025-08-02", "2025-08-03"],
        }
    )
    innings = pd.DataFrame({"match_id": ["safe", "spent"], "innings_no": [1, 1]})
    deliveries = pd.DataFrame(
        {
            "match_id": ["safe", "safe", "spent"],
            "legal_ball": [True, True, True],
        }
    )

    safe_matches, safe_innings, safe_deliveries = _historical_normalized_cut(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
        development_end="2025-08-02",
    )

    assert safe_matches["match_id"].tolist() == ["safe"]
    assert safe_innings["match_id"].tolist() == ["safe"]
    assert safe_deliveries["match_id"].tolist() == ["safe", "safe"]


def test_training_stride_is_deterministic() -> None:
    frame = pd.DataFrame(
        {
            "legal_balls": [1, 6, 7, 12, 18],
            "match_id": ["m1"] * 5,
        }
    )
    selected = _training_stride(frame, stride_balls=6)
    assert selected["legal_balls"].tolist() == [6, 12, 18]


def test_frozen_like_candidate_keeps_original_extra_trees_configuration() -> None:
    spec = _candidate_specs()["extra_trees_frozen_like_730d"]
    assert spec["family"] == "extra_trees"
    assert spec["half_life_days"] == 730.0
    assert spec["params"] == {
        "n_estimators": 400,
        "min_samples_leaf": 2,
        "max_features": 0.85,
        "bootstrap": False,
        "random_state": 43,
        "n_jobs": -1,
    }
