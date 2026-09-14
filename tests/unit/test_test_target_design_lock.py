import copy

import pytest

from scripts.verify_test_target_design_lock import verify_target_design


def _split_lock() -> dict:
    return {
        "protocol": "test-chronological-split-v1",
        "source": {"archive_sha256": "abc"},
        "splits": {
            "final_holdout": {
                "matches": 91,
                "date_start": "2024-08-21",
                "date_end": "2026-08-27",
                "opened": False,
                "score_labels_inspected": False,
            }
        },
    }


def _design_lock() -> dict:
    return {
        "protocol": "test-target-design-v1",
        "source": {"archive_sha256": "abc"},
        "target": {
            "innings": 1,
            "name": "observed_terminal_first_innings_runs",
            "declaration_is_input_feature": False,
            "terminal_reason_is_input_feature": False,
        },
        "checkpoint_policy": {
            "checkpoints": {
                "after_20_overs": 120,
                "after_40_overs": 240,
                "after_60_overs": 360,
                "after_80_overs": 480,
                "after_100_overs": 600,
            },
            "fixed_length_innings_assumption_allowed": False,
            "balls_remaining_feature_allowed": False,
        },
        "feature_policy": {
            "future_information_allowed": False,
            "same_start_date_history_allowed": False,
            "initial_state_features": ["current_runs", "legal_balls"],
            "initial_history_features": ["global_prior_score"],
        },
        "evaluation_policy": {
            "primary_selection_metric": "macro_checkpoint_mae",
            "generic_accuracy_claim_allowed": False,
        },
        "model_training_allowed": True,
        "final_holdout": {
            "source_matches": 91,
            "date_start": "2024-08-21",
            "date_end": "2026-08-27",
            "opened": False,
            "score_labels_inspected": False,
            "predictions_generated": False,
        },
    }


def test_target_design_lock_accepts_frozen_contract() -> None:
    verify_target_design(split_lock=_split_lock(), design_lock=_design_lock())


def test_target_design_lock_rejects_fixed_length_feature() -> None:
    design = copy.deepcopy(_design_lock())
    design["feature_policy"]["initial_state_features"].append("balls_remaining")
    with pytest.raises(ValueError, match="forbidden"):
        verify_target_design(split_lock=_split_lock(), design_lock=design)


def test_target_design_lock_rejects_open_final_holdout() -> None:
    design = copy.deepcopy(_design_lock())
    design["final_holdout"]["opened"] = True
    with pytest.raises(ValueError, match="remain closed"):
        verify_target_design(split_lock=_split_lock(), design_lock=design)
