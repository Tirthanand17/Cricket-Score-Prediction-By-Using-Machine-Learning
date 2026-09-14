import pandas as pd
import pytest

from scripts.profile_test_targets import build_target_profile


def _lock() -> dict:
    return {
        "source": {"archive_sha256": "abc"},
        "splits": {
            "train": {
                "matches": 2,
                "date_start": "2020-01-01",
                "date_end": "2020-01-02",
            },
            "tuning": {
                "matches": 1,
                "date_start": "2020-01-03",
                "date_end": "2020-01-03",
            },
            "calibration": {
                "matches": 1,
                "date_start": "2020-01-04",
                "date_end": "2020-01-04",
            },
            "final_holdout": {
                "matches": 1,
                "date_start": "2020-01-05",
                "date_end": "2020-01-05",
            },
        },
    }


def _matches() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3", "m4", "m5"],
            "date": [
                "2020-01-01",
                "2020-01-02",
                "2020-01-03",
                "2020-01-04",
                "2020-01-05",
            ],
            "format": ["Test"] * 5,
        }
    )


def _row(
    match_id: str,
    final_runs: int,
    final_wickets: int,
    legal_balls: int,
    *,
    declared: bool = False,
) -> dict:
    return {
        "match_id": match_id,
        "innings_no": 1,
        "final_runs": final_runs,
        "final_wickets": final_wickets,
        "legal_balls": legal_balls,
        "declared": declared,
        "forfeited": False,
    }


def _innings(include_final: bool = False) -> pd.DataFrame:
    rows = [
        _row("m1", 250, 10, 480),
        _row("m2", 410, 7, 600, declared=True),
        _row("m3", 300, 8, 420),
        _row("m4", 500, 6, 720, declared=True),
    ]
    if include_final:
        rows.append(_row("m5", 275, 10, 390))
    return pd.DataFrame(rows)


def test_profile_uses_only_prefinal_first_innings() -> None:
    result = build_target_profile(_matches(), _innings(), _lock())
    assert result["protocol"] == "test-prefinal-target-profile-v2"
    assert result["prefinal_matches"] == 4
    assert result["final_holdout_opened"] is False
    assert result["final_holdout_score_labels_inspected"] is False
    assert result["model_training_performed"] is False
    assert result["overall"]["termination_counts"]["declared"] == 2
    assert result["overall"]["termination_counts"]["all_out"] == 1
    assert result["overall"]["termination_counts"]["other"] == 1

    candidate = result["model_candidate_population"]
    assert candidate["overall"]["matches"] == 3
    checkpoint = candidate["overall"]["checkpoint_availability"]["100"]
    assert checkpoint["reached_checkpoint_matches"] == 2
    assert checkpoint["active_after_checkpoint_matches"] == 1


def test_profile_rejects_final_holdout_innings() -> None:
    with pytest.raises(ValueError, match="final-holdout innings"):
        build_target_profile(_matches(), _innings(include_final=True), _lock())
