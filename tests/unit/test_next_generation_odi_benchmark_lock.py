from __future__ import annotations

import json
from pathlib import Path

from scripts.verify_next_generation_odi_benchmark_lock import verify


ROOT = Path(__file__).resolve().parents[2]


def test_next_generation_odi_benchmark_lock_verifies() -> None:
    result = verify()
    assert result["status"] == "passed"
    assert result["candidate_count"] == 9
    assert result["historical_development_end"] == "2024-12-08"
    assert result["spent_final_holdout_allowed"] is False
    assert result["production_replacement_allowed"] is False


def test_next_generation_odi_candidate_grid_is_fixed() -> None:
    lock = json.loads(
        (ROOT / "config" / "next_generation_odi_benchmark_lock.json").read_text(
            encoding="utf-8"
        )
    )
    assert lock["walk_forward"] == {
        "method": "expanding whole-match same-date-grouped chronological validation",
        "min_train_matches": 1500,
        "validation_matches": 300,
        "min_validation_matches": 200,
        "training_stride_balls": 6,
        "weight_half_life_days": 1095.0,
    }
    weights = [
        float(spec["right_weight"])
        for spec in lock["candidate_models"]["fixed_blends"]
    ]
    assert weights == [0.25, 0.5, 0.75, 0.25, 0.5, 0.75]
    assert lock["selection"]["incumbent_reference"] == "extra_trees"
