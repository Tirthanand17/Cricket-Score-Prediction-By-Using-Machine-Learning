"""Leakage-safe ODI first-innings feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cricket_predictor.features.history import (
    HISTORICAL_NUMERIC_FEATURES,
    build_first_innings_historical_priors,
)
from cricket_predictor.features.odi_player_history import (
    ODI_PLAYER_HISTORY_NUMERIC_FEATURES,
    build_odi_delivery_player_priors,
)

ODI_STATE_FEATURES = [
    "current_runs",
    "current_wickets",
    "wickets_in_hand",
    "legal_balls",
    "balls_remaining",
    "progress_fraction",
    "current_run_rate",
    "projected_score_current_rr",
    "runs_last_12",
    "runs_last_30",
    "runs_last_60",
    "wickets_last_30",
    "dot_rate_last_30",
    "boundary_rate_last_30",
    "phase_code",
]

ODI_NUMERIC_FEATURES = [*ODI_STATE_FEATURES, *HISTORICAL_NUMERIC_FEATURES]
ODI_AUGMENTED_NUMERIC_FEATURES = [
    *ODI_NUMERIC_FEATURES,
    *ODI_PLAYER_HISTORY_NUMERIC_FEATURES,
]

ODI_CONTEXT_COLUMNS = [
    "match_id",
    "date",
    "batting_team",
    "bowling_team",
    "venue",
    "competition",
    "season",
]


def build_odi_first_innings_features(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    deliveries: pd.DataFrame,
    require_known_full_length: bool = True,
) -> pd.DataFrame:
    """Build historical ODI first-innings score states without future leakage.

    The initial ODI model uses first innings only. Match-specific scheduled balls
    are carried into every row; no hard-coded 300-ball assumption is used inside
    the feature calculations. When ``require_known_full_length`` is true, innings
    that end before the scheduled length without being all out are conservatively
    excluded because their effective innings length is ambiguous for this baseline.

    Historical scorecards can contain a bounded number of post-schedule legal
    deliveries because of an umpire over miscount. Those post-schedule states are
    excluded while earlier states remain valid. An overrun larger than one nominal
    over fails closed as a likely data-contract problem.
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
    missing_match = sorted(set(match_cols) - set(matches.columns))
    if missing_match:
        raise ValueError(f"matches missing ODI feature columns: {missing_match}")

    required_innings = {
        "match_id",
        "innings_no",
        "batting_team",
        "bowling_team",
        "final_runs",
        "final_wickets",
        "legal_balls",
        "super_over",
        "forfeited",
        "declared",
    }
    missing_innings = sorted(required_innings - set(innings.columns))
    if missing_innings:
        raise ValueError(f"innings missing ODI feature columns: {missing_innings}")

    required_delivery = {
        "match_id",
        "innings_no",
        "delivery_index",
        "legal_ball_no",
        "is_legal",
        "batting_team",
        "bowling_team",
        "cumulative_runs",
        "cumulative_wickets",
        "runs_total",
        "runs_batter",
    }
    missing_delivery = sorted(required_delivery - set(deliveries.columns))
    if missing_delivery:
        raise ValueError(f"deliveries missing ODI feature columns: {missing_delivery}")

    match_meta = matches[match_cols].copy()
    match_meta = match_meta[match_meta["format"] == "ODI"]

    first_innings = innings[innings["innings_no"] == 1].copy()
    first_innings = first_innings[
        ~first_innings["super_over"].fillna(False)
        & ~first_innings["forfeited"].fillna(False)
        & ~first_innings["declared"].fillna(False)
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
    frame["balls_remaining"] = (
        frame["scheduled_balls"].astype(float) - frame["legal_balls"]
    )

    overrun = -frame["balls_remaining"]
    excessive_overrun = overrun > frame["balls_per_over"].astype(float)
    if excessive_overrun.any():
        bad_ids = sorted(frame.loc[excessive_overrun, "match_id"].astype(str).unique())
        raise ValueError(
            "ODI legal-ball count exceeds the schedule by more than one over: "
            f"{bad_ids[:10]}"
        )
    frame = frame[frame["balls_remaining"] >= 0].copy()

    frame["progress_fraction"] = (
        frame["legal_balls"] / frame["scheduled_balls"].astype(float)
    )
    frame["current_run_rate"] = np.where(
        frame["legal_balls"] > 0,
        frame["current_runs"]
        * frame["balls_per_over"].astype(float)
        / frame["legal_balls"],
        0.0,
    )
    frame["projected_score_current_rr"] = np.where(
        frame["legal_balls"] > 0,
        frame["current_runs"]
        * frame["scheduled_balls"].astype(float)
        / frame["legal_balls"],
        0.0,
    )

    grouped = frame.groupby("match_id", sort=False)
    for window in (12, 30, 60):
        prior_runs = grouped["cumulative_runs"].shift(window).fillna(0)
        frame[f"runs_last_{window}"] = frame["cumulative_runs"] - prior_runs

    prior_wickets_30 = grouped["cumulative_wickets"].shift(30).fillna(0)
    frame["wickets_last_30"] = frame["cumulative_wickets"] - prior_wickets_30

    frame["is_dot"] = (frame["runs_total"] == 0).astype(float)
    frame["is_boundary"] = (frame["runs_batter"] >= 4).astype(float)
    frame["dot_rate_last_30"] = (
        frame.groupby("match_id", sort=False)["is_dot"]
        .rolling(30, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    frame["boundary_rate_last_30"] = (
        frame.groupby("match_id", sort=False)["is_boundary"]
        .rolling(30, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # Progress-relative phases preserve meaning for any future reduced-overs ODI.
    frame["phase_code"] = np.select(
        [frame["progress_fraction"] <= 0.20, frame["progress_fraction"] <= 0.80],
        [0.0, 1.0],
        default=2.0,
    )

    historical = build_first_innings_historical_priors(
        matches=matches,
        innings=innings,
        allowed_formats=("ODI",),
        cold_start_score=250.0,
    ).drop(columns=["date"])
    frame = frame.merge(historical, on="match_id", how="left", validate="many_to_one")

    player_history = build_odi_delivery_player_priors(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
    )
    frame = frame.merge(
        player_history,
        on=["match_id", "innings_no", "delivery_index"],
        how="left",
        validate="one_to_one",
    )

    # Terminal states make the target known and would inflate evaluation metrics.
    frame = frame[(frame["balls_remaining"] > 0) & (frame["current_wickets"] < 10)].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["final_score"] = frame["final_score"].astype(float)

    numeric = frame[ODI_AUGMENTED_NUMERIC_FEATURES + ["final_score"]].to_numpy(
        dtype=float
    )
    if not np.isfinite(numeric).all():
        raise ValueError("ODI feature frame contains non-finite numeric values")

    output_columns = [
        *ODI_CONTEXT_COLUMNS,
        "delivery_index",
        *ODI_AUGMENTED_NUMERIC_FEATURES,
        "final_score",
    ]
    return frame[output_columns].reset_index(drop=True)
