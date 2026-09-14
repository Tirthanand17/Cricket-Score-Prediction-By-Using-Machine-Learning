from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cricket_predictor.features.history import (
    HISTORICAL_NUMERIC_FEATURES,
    build_first_innings_historical_priors,
)
from cricket_predictor.features.odi_context_store import (
    build_odi_serving_context_store,
    load_odi_serving_context_store,
    save_odi_serving_context_store,
)
from cricket_predictor.features.odi_player_history import (
    ODI_PLAYER_HISTORY_NUMERIC_FEATURES,
    build_odi_delivery_player_priors,
)


def _frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    matches = pd.DataFrame(
        [
            {"match_id": "m1", "date": "2026-01-01", "format": "ODI", "venue": "A"},
            {"match_id": "m2", "date": "2026-01-02", "format": "ODI", "venue": "B"},
            {"match_id": "m3", "date": "2026-01-03", "format": "ODI", "venue": "A"},
        ]
    )
    innings = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "innings_no": 1,
                "batting_team": "Team A",
                "bowling_team": "Team B",
                "final_runs": 220,
                "super_over": False,
                "forfeited": False,
            },
            {
                "match_id": "m2",
                "innings_no": 1,
                "batting_team": "Team A",
                "bowling_team": "Team B",
                "final_runs": 280,
                "super_over": False,
                "forfeited": False,
            },
            {
                "match_id": "m3",
                "innings_no": 1,
                "batting_team": "Team A",
                "bowling_team": "Team B",
                "final_runs": 999,
                "super_over": False,
                "forfeited": False,
            },
        ]
    )
    deliveries = pd.DataFrame(
        [
            {
                "match_id": "m1",
                "innings_no": 1,
                "delivery_index": 1,
                "batter": "Player One",
                "batter_id": "p1",
                "non_striker": "Player Two",
                "non_striker_id": "p2",
                "bowler": "Bowler One",
                "bowler_id": "q1",
                "runs_batter": 4,
                "runs_total": 4,
                "wides": 0,
                "byes": 0,
                "legbyes": 0,
                "penalty": 0,
                "is_legal": True,
            },
            {
                "match_id": "m2",
                "innings_no": 1,
                "delivery_index": 1,
                "batter": "Player Three",
                "batter_id": "p3",
                "non_striker": "Player Two",
                "non_striker_id": "p2",
                "bowler": "Bowler One",
                "bowler_id": "q1",
                "runs_batter": 0,
                "runs_total": 0,
                "wides": 0,
                "byes": 0,
                "legbyes": 0,
                "penalty": 0,
                "is_legal": True,
            },
            {
                "match_id": "m3",
                "innings_no": 1,
                "delivery_index": 1,
                "batter": "Player One",
                "batter_id": "p1",
                "non_striker": "Player Two",
                "non_striker_id": "p2",
                "bowler": "Bowler One",
                "bowler_id": "q1",
                "runs_batter": 6,
                "runs_total": 6,
                "wides": 0,
                "byes": 0,
                "legbyes": 0,
                "penalty": 0,
                "is_legal": True,
            },
        ]
    )
    return matches, innings, deliveries


def test_context_store_matches_strict_before_date_research_features() -> None:
    matches, innings, deliveries = _frames()
    context = build_odi_serving_context_store(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
        before_date="2026-01-03",
    )
    serving = context.features(
        batting_team="Team A",
        bowling_team="Team B",
        venue="A",
        batter_id="p1",
        batter_name="Player One",
        non_striker_id="p2",
        non_striker_name="Player Two",
        bowler_id="q1",
        bowler_name="Bowler One",
    )

    historical = build_first_innings_historical_priors(
        matches=matches,
        innings=innings,
        allowed_formats=("ODI",),
        cold_start_score=250.0,
    )
    historical_row = historical.loc[historical["match_id"] == "m3"].iloc[0]

    player = build_odi_delivery_player_priors(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
    )
    player_row = player.loc[
        (player["match_id"] == "m3") & (player["delivery_index"] == 1)
    ].iloc[0]

    assert context.before_date == "2026-01-03"
    for feature in HISTORICAL_NUMERIC_FEATURES:
        assert serving[feature] == pytest.approx(float(historical_row[feature]))
    for feature in ODI_PLAYER_HISTORY_NUMERIC_FEATURES:
        assert serving[feature] == pytest.approx(float(player_row[feature]))


def test_context_store_round_trip(tmp_path: Path) -> None:
    matches, innings, deliveries = _frames()
    context = build_odi_serving_context_store(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
        before_date="2026-01-03",
    )
    path = tmp_path / "odi-context.joblib"

    save_odi_serving_context_store(context, path)
    loaded = load_odi_serving_context_store(path)

    assert loaded == context
