from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cricket_predictor.features.history import (
    HISTORICAL_NUMERIC_FEATURES,
    build_first_innings_historical_priors,
)
from cricket_predictor.features.test_context_store import (
    build_test_serving_context_store,
    load_test_serving_context_store,
    save_test_serving_context_store,
)


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    matches = pd.DataFrame(
        [
            {"match_id": "m1", "date": "2026-01-01", "format": "Test", "venue": "A"},
            {"match_id": "m2", "date": "2026-01-02", "format": "Test", "venue": "B"},
            {"match_id": "m3", "date": "2026-01-03", "format": "Test", "venue": "A"},
        ]
    )
    innings = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "innings_no": 1,
                "batting_team": "Team A",
                "bowling_team": "Team B",
                "final_runs": 300,
                "super_over": False,
                "forfeited": False,
                "declared": True,
            },
            {
                "match_id": "m2",
                "innings_no": 1,
                "batting_team": "Team A",
                "bowling_team": "Team B",
                "final_runs": 400,
                "super_over": False,
                "forfeited": False,
                "declared": False,
            },
            {
                "match_id": "m3",
                "innings_no": 1,
                "batting_team": "Team A",
                "bowling_team": "Team B",
                "final_runs": 999,
                "super_over": False,
                "forfeited": False,
                "declared": False,
            },
        ]
    )
    return matches, innings


def test_context_store_matches_strict_before_date_research_features() -> None:
    matches, innings = _frames()
    context = build_test_serving_context_store(
        matches=matches,
        innings=innings,
        before_date="2026-01-03",
    )
    serving = context.features(
        batting_team="Team A",
        bowling_team="Team B",
        venue="A",
    )
    historical = build_first_innings_historical_priors(
        matches=matches,
        innings=innings,
        allowed_formats=("Test",),
        cold_start_score=300.0,
    )
    historical_row = historical.loc[historical["match_id"] == "m3"].iloc[0]

    assert context.before_date == "2026-01-03"
    for feature in HISTORICAL_NUMERIC_FEATURES:
        assert serving[feature] == pytest.approx(float(historical_row[feature]))


def test_context_store_includes_declared_prior_innings() -> None:
    matches, innings = _frames()
    context = build_test_serving_context_store(
        matches=matches,
        innings=innings,
        before_date="2026-01-02",
    )

    assert context.global_score == pytest.approx(300.0)
    assert context.batting["Team A"].count == 1


def test_context_store_round_trip(tmp_path: Path) -> None:
    matches, innings = _frames()
    context = build_test_serving_context_store(
        matches=matches,
        innings=innings,
        before_date="2026-01-03",
    )
    path = tmp_path / "test-context.joblib"

    save_test_serving_context_store(context, path)
    loaded = load_test_serving_context_store(path)

    assert loaded == context
