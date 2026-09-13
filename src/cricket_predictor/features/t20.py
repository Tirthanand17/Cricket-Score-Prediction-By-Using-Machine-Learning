"""Leakage-safe T20 first-innings feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cricket_predictor.features.derived import (
    T20_DERIVED_FEATURES,
    T20_LIVE_DERIVED_FEATURES,
    add_t20_derived_features,
)
from cricket_predictor.features.history import (
    HISTORICAL_NUMERIC_FEATURES,
    build_first_innings_historical_priors,
)
from cricket_predictor.features.player_history import (
    PLAYER_NUMERIC_FEATURES,
    add_player_history_features,
)

T20_STATE_FEATURES = [
    "current_runs",
    "current_wickets",
    "wickets_in_hand",
    "legal_balls",
    "balls_remaining",
    "progress_fraction",
    "current_run_rate",
    "projected_score_current_rr",
    "runs_last_6",
    "runs_last_12",
    "runs_last_18",
    "wickets_last_12",
    "dot_rate_last_12",
    "boundary_rate_last_12",
    "phase_code",
]

# Frozen candidate selected by the tuning + calibration research gate. Keep this
# single definition shared by research, artifact training, and serving-parity tests.
T20_PLAYER_LIVE_FEATURES = [
    *T20_STATE_FEATURES,
    *T20_LIVE_DERIVED_FEATURES,
    *PLAYER_NUMERIC_FEATURES,
]

T20_NUMERIC_FEATURES = [
    *T20_STATE_FEATURES,
    *HISTORICAL_NUMERIC_FEATURES,
    *T20_DERIVED_FEATURES,
]

T20_CONTEXT_COLUMNS = [
    "match_id",
    "date",
    "batting_team",
    "bowling_team",
    "venue",
    "competition",
    "season",
]


def build_t20_first_innings_features(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    deliveries: pd.DataFrame,
    require_known_full_length: bool = True,
    include_player_priors: bool = False,
) -> pd.DataFrame:
    """Build live-score training rows using only information known at prediction time.

    The first model intentionally targets first-innings totals only. Chase innings
    have different censoring/termination behaviour and will be modeled separately.
    Terminal states are removed because no forecast is needed after an innings ends.

    Player priors are opt-in research features. They use archived statistics from
    dates strictly before the current match date and are not part of the serving
    contract until a chronological ablation proves they improve unseen performance.
    """
    match_cols = [
        "match_id",
        "date",
        "format",
        "venue",
        "competition",
        "season",
        "scheduled_balls",
        "balls_per_over",
    ]
    available_match_cols = [column for column in match_cols if column in matches.columns]
    match_meta = matches[available_match_cols].copy()
    match_meta = match_meta[match_meta["format"].isin(["T20", "IT20"])]

    first_innings = innings[innings["innings_no"] == 1].copy()
    first_innings = first_innings[
        ~first_innings["super_over"].fillna(False)
        & ~first_innings["forfeited"].fillna(False)
    ]
    first_innings = first_innings.merge(
        match_meta,
        on="match_id",
        how="inner",
        validate="many_to_one",
    )
    first_innings = first_innings[first_innings["scheduled_balls"].notna()]

    if require_known_full_length:
        first_innings = first_innings[
            (first_innings["legal_balls"] >= first_innings["scheduled_balls"])
            | (first_innings["final_wickets"] >= 10)
        ]

    labels = first_innings[
        [
            "match_id",
            "batting_team",
            "bowling_team",
            "final_runs",
            "scheduled_balls",
            "date",
            "venue",
            "competition",
            "season",
            "balls_per_over",
        ]
    ].rename(columns={"final_runs": "final_score"})

    frame = deliveries[
        (deliveries["innings_no"] == 1) & deliveries["is_legal"].astype(bool)
    ].copy()
    frame = frame.merge(
        labels,
        on=["match_id", "batting_team", "bowling_team"],
        how="inner",
    )
    frame = frame.sort_values(
        ["match_id", "legal_ball_no", "delivery_index"]
    ).reset_index(drop=True)

    frame["current_runs"] = frame["cumulative_runs"].astype(float)
    frame["current_wickets"] = frame["cumulative_wickets"].astype(float)
    frame["wickets_in_hand"] = 10.0 - frame["current_wickets"]
    frame["legal_balls"] = frame["legal_ball_no"].astype(float)
    frame["balls_remaining"] = frame["scheduled_balls"].astype(float) - frame["legal_balls"]
    frame["progress_fraction"] = frame["legal_balls"] / frame["scheduled_balls"].astype(float)
    frame["current_run_rate"] = np.where(
        frame["legal_balls"] > 0,
        frame["current_runs"] * frame["balls_per_over"].astype(float) / frame["legal_balls"],
        0.0,
    )
    frame["projected_score_current_rr"] = np.where(
        frame["legal_balls"] > 0,
        frame["current_runs"] * frame["scheduled_balls"].astype(float) / frame["legal_balls"],
        0.0,
    )

    grouped = frame.groupby("match_id", sort=False)
    for window in (6, 12, 18):
        prior_runs = grouped["cumulative_runs"].shift(window).fillna(0)
        frame[f"runs_last_{window}"] = frame["cumulative_runs"] - prior_runs

    prior_wickets_12 = grouped["cumulative_wickets"].shift(12).fillna(0)
    frame["wickets_last_12"] = frame["cumulative_wickets"] - prior_wickets_12

    frame["is_dot"] = (frame["runs_total"] == 0).astype(float)
    frame["is_boundary"] = (frame["runs_batter"] >= 4).astype(float)
    frame["dot_rate_last_12"] = (
        frame.groupby("match_id", sort=False)["is_dot"]
        .rolling(12, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    frame["boundary_rate_last_12"] = (
        frame.groupby("match_id", sort=False)["is_boundary"]
        .rolling(12, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    frame["phase_code"] = np.select(
        [frame["legal_balls"] <= 36, frame["legal_balls"] <= 90],
        [0.0, 1.0],
        default=2.0,
    )

    historical = build_first_innings_historical_priors(matches=matches, innings=innings)
    historical = historical.drop(columns=["date"])
    frame = frame.merge(historical, on="match_id", how="left", validate="many_to_one")
    frame = add_t20_derived_features(frame)

    player_features: list[str] = []
    if include_player_priors:
        frame = add_player_history_features(
            frame,
            matches=matches,
            deliveries=deliveries,
        )
        player_features = list(PLAYER_NUMERIC_FEATURES)

    # Terminal states make the final score known and would inflate evaluation metrics.
    frame = frame[(frame["balls_remaining"] > 0) & (frame["current_wickets"] < 10)].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["final_score"] = frame["final_score"].astype(float)

    output_columns = [
        *T20_CONTEXT_COLUMNS,
        "delivery_index",
        *T20_NUMERIC_FEATURES,
        *player_features,
        "final_score",
    ]
    return frame[output_columns].reset_index(drop=True)
