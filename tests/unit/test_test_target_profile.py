import pandas as pd
import pytest

from scripts.profile_test_targets import build_target_profile


def _lock() -> dict:
    return {
        "source": {"archive_sha256": "abc"},
        "splits": {
            "train": {"matches": 2, "date_start": "2020-01-01", "date_end": "2020-01-02"},
            "tuning": {"matches": 1, "date_start": "2020-01-03", "date_end": "2020-01-03"},
            "calibration": {"matches": 1, "date_start": "2020-01-04", "date_end": "2020-01-04"},
            "final_holdout": {"matches": 1, "date_start": "2020-01-05", "date_end": "2020-01-05"},
        },
    }


def _matches() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3", "m4", "m5"],
            "date": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"],
            "format": ["Test"] * 5,
        }
    )


def _innings(include_final: bool = False) -> pd.DataFrame:
    rows = [
        {"match_id": "m1", "innings_no": 1, "final_runs": 250, "final_wickets": 10, "legal_balls": 480, "declared": False, "forfeited": False},
        {"match_id": "m2", "innings_no": 1, "final_runs": 410, "final_wickets": 7, "legal_balls": 600, "declared": True, "forfeited": False},
        {"match_id": "m3", "innings_no": 1, "final_runs": 300, "final_wickets": 8, "legal_balls": 420, "declared": False, "forfeited": False},
        {"match_id": "m4", "innings_no": 1, "final_runs": 500, "final_wickets": 6, "legal_balls": 720, "declared": True, "forfeited": False},
    ]
    if include_final:
        rows.append({"match_id": "m5", "innings_no": 1, "final_runs": 275, "final_wickets": 10, "legal_balls": 390, "declared": False, "forfeited": False})
    return pd.DataFrame(rows)


def test_profile_uses_only_prefinal_first_innings() -> None:
    result = build_target_profile(_matches(), _innings(), _lock())
    assert result["prefinal_matches"] == 4
    assert result["final_holdout_opened"] is False
    assert result["final_holdout_score_labels_inspected"] is False
    assert result["model_training_performed"] is False
    assert result["overall"]["termination_counts"]["declared"] == 2
    assert result["overall"]["termination_counts"]["all_out"] == 1
    assert result["overall"]["termination_counts"]["other"] == 1
    assert result["overall"]["checkpoint_availability"]["100"]["eligible_matches"] == 2


def test_profile_rejects_final_holdout_innings() -> None:
    with pytest.raises(ValueError, match="final-holdout innings"):
        build_target_profile(_matches(), _innings(include_final=True), _lock())
