from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cricket_predictor.modeling.challenger import (
    choose_blend_candidate,
    convex_blend,
    evaluate_blend_grid,
)
from scripts.verify_accuracy_research_v2_lock import verify


ROOT = Path(__file__).resolve().parents[2]


def test_accuracy_research_v2_lock_verifies() -> None:
    result = verify()
    assert result["status"] == "passed"
    assert result["formats"] == ["ODI", "T20", "TEST"]
    assert result["production_replacement_allowed"] is False
    assert result["generic_accuracy_claim_allowed"] is False


def test_accuracy_research_v2_never_reopens_spent_holdouts() -> None:
    lock = json.loads(
        (ROOT / "config" / "accuracy_research_v2_lock.json").read_text(encoding="utf-8")
    )
    for format_name in ("T20", "ODI", "TEST"):
        spec = lock["legacy_final_evidence"][format_name]
        assert spec["spent"] is True
        assert spec["may_be_used_for_model_selection"] is False
        assert spec["may_be_used_for_hyperparameter_tuning"] is False
        assert spec["may_be_reused_as_fresh_final_evidence"] is False


def test_convex_blend_and_grid_choose_lower_mae() -> None:
    truth = np.array([100.0, 120.0, 140.0, 160.0])
    incumbent = np.array([90.0, 110.0, 130.0, 150.0])
    challenger = np.array([104.0, 124.0, 144.0, 164.0])

    blended = convex_blend(incumbent, challenger, challenger_weight=0.75)
    assert blended.shape == truth.shape

    results = evaluate_blend_grid(truth, incumbent, challenger)
    selected = choose_blend_candidate(results)
    assert selected.challenger_weight == 0.75
    assert selected.mae < np.mean(np.abs(incumbent - truth))


def test_blend_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        convex_blend([1.0], [2.0], challenger_weight=1.5)
    with pytest.raises(ValueError, match="identical shape"):
        convex_blend([1.0, 2.0], [3.0], challenger_weight=0.5)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        evaluate_blend_grid([1.0], [1.0], [1.0], allowed_weights=(0.0,))
