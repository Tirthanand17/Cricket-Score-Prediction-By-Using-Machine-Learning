from __future__ import annotations

import numpy as np
import pandas as pd

from cricket_predictor.features.player_history import (
    BATTER_PRIOR_BOUNDARY_RATE,
    BATTER_PRIOR_STRIKE_RATE,
    BOWLER_PRIOR_DOT_RATE,
    BOWLER_PRIOR_ECONOMY,
    BOWLER_PRIOR_WICKET_RATE,
    add_player_history_features,
    build_player_daily_priors,
    build_t20_player_context_store,
)


def _matches() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"match_id": "m1", "date": "2024-01-01", "format": "T20"},
            {"match_id": "m2a", "date": "2024-01-02", "format": "T20"},
            {"match_id": "m2b", "date": "2024-01-02", "format": "T20"},
            {"match_id": "m3", "date": "2024-01-03", "format": "T20"},
        ]
    )


def _deliveries(include_future: bool = True) -> pd.DataFrame:
    rows = [
        {
            "match_id": "m1",
            "batter_id": "p1",
            "bowler_id": "b1",
            "is_legal": True,
            "runs_batter": 4,
            "runs_total": 4,
            "byes": 0,
            "legbyes": 0,
            "dismissal_kinds": "",
        },
        {
            "match_id": "m1",
            "batter_id": "p1",
            "bowler_id": "b1",
            "is_legal": True,
            "runs_batter": 0,
            "runs_total": 0,
            "byes": 0,
            "legbyes": 0,
            "dismissal_kinds": "bowled",
        },
        {
            "match_id": "m2a",
            "batter_id": "p1",
            "bowler_id": "b1",
            "is_legal": True,
            "runs_batter": 6,
            "runs_total": 6,
            "byes": 0,
            "legbyes": 0,
            "dismissal_kinds": "",
        },
        {
            "match_id": "m2b",
            "batter_id": "p1",
            "bowler_id": "b1",
            "is_legal": True,
            "runs_batter": 6,
            "runs_total": 6,
            "byes": 0,
            "legbyes": 0,
            "dismissal_kinds": "run out",
        },
    ]
    if include_future:
        rows.append(
            {
                "match_id": "m3",
                "batter_id": "p1",
                "bowler_id": "b1",
                "is_legal": True,
                "runs_batter": 6,
                "runs_total": 6,
                "byes": 0,
                "legbyes": 0,
                "dismissal_kinds": "bowled",
            }
        )
    return pd.DataFrame(rows)


def _player_row(frame: pd.DataFrame, target_date: pd.Timestamp, player_id: str) -> pd.Series:
    mask = (frame["date"] == target_date) & (frame["player_id"] == player_id)
    return frame.loc[mask].iloc[0]


def test_player_priors_exclude_same_day_and_future_matches() -> None:
    with_future = build_player_daily_priors(
        matches=_matches(),
        deliveries=_deliveries(include_future=True),
    )
    without_future = build_player_daily_priors(
        matches=_matches().query("match_id != 'm3'"),
        deliveries=_deliveries(include_future=False),
    )

    target_date = pd.Timestamp("2024-01-02")
    batter = _player_row(with_future.batting, target_date, "p1")
    bowler = _player_row(with_future.bowling, target_date, "b1")
    batter_without_future = _player_row(without_future.batting, target_date, "p1")
    bowler_without_future = _player_row(without_future.bowling, target_date, "b1")

    expected_sr = 100.0 * (4.0 + 60.0 * BATTER_PRIOR_STRIKE_RATE / 100.0) / 62.0
    expected_boundary = (1.0 + 60.0 * BATTER_PRIOR_BOUNDARY_RATE) / 62.0
    expected_economy = (4.0 * 6.0 + 60.0 * BOWLER_PRIOR_ECONOMY) / 62.0
    expected_dot = (1.0 + 60.0 * BOWLER_PRIOR_DOT_RATE) / 62.0
    expected_wicket = (1.0 + 60.0 * BOWLER_PRIOR_WICKET_RATE) / 62.0

    assert np.isclose(batter["prior_strike_rate"], expected_sr)
    assert np.isclose(batter["prior_boundary_rate"], expected_boundary)
    assert np.isclose(batter["prior_experience"], np.log1p(2.0))
    assert np.isclose(bowler["prior_economy"], expected_economy)
    assert np.isclose(bowler["prior_dot_rate"], expected_dot)
    assert np.isclose(bowler["prior_wicket_rate"], expected_wicket)
    assert np.isclose(bowler["prior_experience"], np.log1p(2.0))

    # The second match on 2024-01-02 does not affect the first one because all
    # same-day statistics are excluded from that date's prior.
    assert np.isclose(batter["prior_strike_rate"], batter_without_future["prior_strike_rate"])
    assert np.isclose(bowler["prior_economy"], bowler_without_future["prior_economy"])


def test_player_context_store_matches_daily_prior_contract() -> None:
    priors = build_player_daily_priors(matches=_matches(), deliveries=_deliveries())
    target_date = pd.Timestamp("2024-01-02")
    daily_batter = _player_row(priors.batting, target_date, "p1")
    daily_bowler = _player_row(priors.bowling, target_date, "b1")

    store = build_t20_player_context_store(
        matches=_matches(),
        deliveries=_deliveries(),
        before_date=target_date,
    )
    features = store.features(
        batter_id="p1",
        non_striker_id="unknown-player",
        bowler_id="b1",
    )

    assert store.before_date == "2024-01-02"
    assert np.isclose(
        features["batter_prior_strike_rate"], daily_batter["prior_strike_rate"]
    )
    assert np.isclose(
        features["batter_prior_boundary_rate"], daily_batter["prior_boundary_rate"]
    )
    assert np.isclose(
        features["batter_prior_experience"], daily_batter["prior_experience"]
    )
    assert np.isclose(features["bowler_prior_economy"], daily_bowler["prior_economy"])
    assert np.isclose(features["bowler_prior_dot_rate"], daily_bowler["prior_dot_rate"])
    assert np.isclose(
        features["bowler_prior_wicket_rate"], daily_bowler["prior_wicket_rate"]
    )
    assert np.isclose(
        features["bowler_prior_experience"], daily_bowler["prior_experience"]
    )

    # Unknown players use exactly the same cold-start priors as offline feature
    # generation instead of failing or inventing identity-dependent defaults.
    assert features["non_striker_prior_strike_rate"] == BATTER_PRIOR_STRIKE_RATE
    assert features["non_striker_prior_boundary_rate"] == BATTER_PRIOR_BOUNDARY_RATE
    assert features["non_striker_prior_experience"] == 0.0


def test_non_striker_gets_prior_even_without_batting_on_current_date() -> None:
    matches = pd.DataFrame(
        [
            {"match_id": "old", "date": "2024-01-01", "format": "T20"},
            {"match_id": "current", "date": "2024-01-03", "format": "T20"},
        ]
    )
    deliveries = pd.DataFrame(
        [
            {
                "match_id": "old",
                "batter_id": "experienced",
                "bowler_id": "old-bowler",
                "is_legal": True,
                "runs_batter": 6,
                "runs_total": 6,
                "byes": 0,
                "legbyes": 0,
                "dismissal_kinds": "",
            },
            {
                "match_id": "old",
                "batter_id": "experienced",
                "bowler_id": "old-bowler",
                "is_legal": True,
                "runs_batter": 4,
                "runs_total": 4,
                "byes": 0,
                "legbyes": 0,
                "dismissal_kinds": "",
            },
            {
                "match_id": "current",
                "batter_id": "current-batter",
                "bowler_id": "current-bowler",
                "is_legal": True,
                "runs_batter": 1,
                "runs_total": 1,
                "byes": 0,
                "legbyes": 0,
                "dismissal_kinds": "",
            },
        ]
    )
    live = pd.DataFrame(
        [
            {
                "date": "2024-01-03",
                "batter_id": "current-batter",
                "non_striker_id": "experienced",
                "bowler_id": "current-bowler",
            }
        ]
    )

    featured = add_player_history_features(
        live,
        matches=matches,
        deliveries=deliveries,
    )
    store = build_t20_player_context_store(
        matches=matches,
        deliveries=deliveries,
        before_date="2024-01-03",
    )
    expected = store.features(
        batter_id="current-batter",
        non_striker_id="experienced",
        bowler_id="current-bowler",
    )

    assert featured.loc[0, "non_striker_prior_strike_rate"] != BATTER_PRIOR_STRIKE_RATE
    assert np.isclose(
        featured.loc[0, "non_striker_prior_strike_rate"],
        expected["non_striker_prior_strike_rate"],
    )
    assert np.isclose(
        featured.loc[0, "non_striker_prior_boundary_rate"],
        expected["non_striker_prior_boundary_rate"],
    )
    assert np.isclose(
        featured.loc[0, "non_striker_prior_experience"],
        expected["non_striker_prior_experience"],
    )
