import pandas as pd
import pytest

from scripts.research_test_targets import build_target_research


def _split_lock() -> dict:
    return {
        "splits": {
            "calibration": {"date_end": "2024-08-15"},
            "final_holdout": {"date_start": "2024-08-21", "opened": False},
        }
    }


def _matches() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"match_id": "m1", "date": "2024-08-10", "format": "Test"},
            {"match_id": "m2", "date": "2024-08-15", "format": "Test"},
            {"match_id": "m3", "date": "2024-08-21", "format": "Test"},
        ]
    )


def _innings() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "match_id": "m1",
                "innings_no": 1,
                "final_runs": 300,
                "final_wickets": 10,
                "legal_balls": 500,
                "declared": False,
                "forfeited": False,
            },
            {
                "match_id": "m1",
                "innings_no": 2,
                "final_runs": 250,
                "final_wickets": 5,
                "legal_balls": 420,
                "declared": True,
                "forfeited": False,
            },
            {
                "match_id": "m2",
                "innings_no": 1,
                "final_runs": 420,
                "final_wickets": 6,
                "legal_balls": 650,
                "declared": True,
                "forfeited": False,
            },
        ]
    )


def _deliveries() -> pd.DataFrame:
    rows = []
    for match_id, legal_balls in (("m1", 500), ("m2", 650)):
        for ball in range(1, legal_balls + 1):
            rows.append(
                {
                    "match_id": match_id,
                    "innings_no": 1,
                    "legal_ball_no": ball,
                }
            )
    return pd.DataFrame(rows)


def test_target_research_profiles_only_pre_final_matches() -> None:
    report = build_target_research(
        matches=_matches(),
        innings=_innings(),
        deliveries=_deliveries(),
        split_lock=_split_lock(),
    )

    assert report["source_matches_pre_final"] == 2
    assert report["first_innings"] == 2
    assert report["first_innings_terminal_reason_counts"] == {
        "all_out": 1,
        "declared": 1,
    }
    assert report["first_innings_declaration_fraction"] == 0.5
    assert report["checkpoint_availability"]["after_80_overs"]["eligible_innings"] == 2
    assert report["checkpoint_availability"]["after_100_overs"]["eligible_innings"] == 1
    assert report["final_holdout_opened"] is False
    assert report["model_training_performed"] is False
    assert report["target_locked"] is False


def test_target_research_rejects_final_holdout_labels() -> None:
    innings = pd.concat(
        [
            _innings(),
            pd.DataFrame(
                [
                    {
                        "match_id": "m3",
                        "innings_no": 1,
                        "final_runs": 999,
                        "final_wickets": 10,
                        "legal_balls": 700,
                        "declared": False,
                        "forfeited": False,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    with pytest.raises(AssertionError, match="final-holdout"):
        build_target_research(
            matches=_matches(),
            innings=innings,
            deliveries=_deliveries(),
            split_lock=_split_lock(),
        )
