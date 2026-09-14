from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "profile_odi_dataset.py"
SPEC = importlib.util.spec_from_file_location("profile_odi_dataset", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
build_profile = MODULE.build_profile


def test_odi_profile_uses_metadata_only_and_keeps_dates_grouped() -> None:
    rows = []
    for index in range(20):
        day = index // 2 + 1
        rows.append(
            {
                "match_id": f"m{index:02d}",
                "date": f"2026-01-{day:02d}",
                "format": "ODI",
                "scheduled_overs": 40 if index == 0 else 50,
                "balls_per_over": 6,
                "gender": "male" if index % 2 == 0 else "female",
                "team_type": "international",
            }
        )

    profile = build_profile(pd.DataFrame(rows))

    assert profile["scope"].startswith("historical ODI metadata only")
    assert profile["matches"] == 20
    assert profile["standard_50_over_matches"] == 19
    assert profile["reduced_overs_matches"] == 1
    assert profile["missing_scheduled_overs"] == 0
    assert profile["split_policy"]["labels_used_to_choose_boundaries"] is False
    assert profile["future_model_scope"]["checkpoints_overs"] == [10, 20, 30, 40, 45]

    splits = profile["proposed_splits"]
    dates = [
        (name, values["date_start"], values["date_end"])
        for name, values in splits.items()
    ]
    assert len(dates) == 4
    assert sum(int(values["matches"]) for values in splits.values()) == 20


def test_odi_profile_rejects_mixed_formats() -> None:
    frame = pd.DataFrame(
        [
            {
                "match_id": "odi-1",
                "date": "2026-01-01",
                "format": "ODI",
                "scheduled_overs": 50,
                "balls_per_over": 6,
                "gender": "male",
                "team_type": "international",
            },
            {
                "match_id": "t20-1",
                "date": "2026-01-02",
                "format": "T20",
                "scheduled_overs": 20,
                "balls_per_over": 6,
                "gender": "male",
                "team_type": "international",
            },
        ]
    )

    try:
        build_profile(frame)
    except ValueError as exc:
        assert "expected only ODI rows" in str(exc)
    else:
        raise AssertionError("mixed formats must fail")
