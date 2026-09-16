"""Leakage-safe T20 second-innings terminal-score feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

T20_CHASE_NUMERIC_FEATURES = [
    "current_runs",
    "current_wickets",
    "wickets_in_hand",
    "legal_balls",
    "balls_remaining",
    "progress_fraction",
    "current_run_rate",
    "projected_score_current_rr",
    "target_runs",
    "runs_required",
    "required_run_rate",
    "target_progress_fraction",
    "required_rate_gap",
    "runs_last_6",
    "runs_last_12",
    "runs_last_18",
    "wickets_last_12",
    "dot_rate_last_12",
    "boundary_rate_last_12",
    "phase_code",
]

T20_CHASE_CONTEXT_COLUMNS = [
    "match_id",
    "date",
    "batting_team",
    "bowling_team",
    "venue",
    "competition",
    "season",
]


def build_t20_second_innings_features(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    deliveries: pd.DataFrame,
    standard_target_only: bool = True,
) -> pd.DataFrame:
    """Build target-aware T20 chase rows from information known at prediction time.

    The target is part of the observed second-innings state. By default, rows from
    matches whose chase target length differs from the match's scheduled length are
    excluded. This deliberately removes DLS/revised-target cases from the first
    research contract because Cricsheet stores the final target, not a timestamped
    history of every target revision.

    Terminal states are excluded: once the target is reached, ten wickets are lost,
    or the scheduled legal balls are exhausted, no terminal-score forecast is needed.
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

    chase = innings[innings["innings_no"] == 2].copy()
    chase = chase[
        ~chase["super_over"].fillna(False)
        & ~chase["forfeited"].fillna(False)
        & chase["target_runs"].notna()
    ]
    chase = chase.merge(match_meta, on="match_id", how="inner", validate="many_to_one")
    chase = chase[chase["scheduled_balls"].notna()].copy()
    chase["target_runs"] = pd.to_numeric(chase["target_runs"], errors="coerce")
    chase["target_balls"] = pd.to_numeric(chase["target_balls"], errors="coerce")
    chase = chase[chase["target_runs"] > 0].copy()

    if standard_target_only:
        revised = chase["target_balls"].notna() & (
            chase["target_balls"] != chase["scheduled_balls"]
        )
        chase = chase[~revised].copy()

    chase["chase_scheduled_balls"] = chase["target_balls"].fillna(
        chase["scheduled_balls"]
    )
    chase = chase[chase["chase_scheduled_balls"] > 0].copy()

    # Keep only innings that have an observed cricket terminal condition. This
    # rejects abandoned/incomplete chases whose recorded final total is censored.
    terminal = (
        (chase["final_wickets"] >= 10)
        | (chase["final_runs"] >= chase["target_runs"])
        | (chase["legal_balls"] >= chase["chase_scheduled_balls"])
    )
    chase = chase[terminal].copy()

    labels = chase[
        [
            "match_id",
            "batting_team",
            "bowling_team",
            "final_runs",
            "target_runs",
            "chase_scheduled_balls",
            "date",
            "venue",
            "competition",
            "season",
            "balls_per_over",
        ]
    ].rename(columns={"final_runs": "final_score"})

    frame = deliveries[
        (deliveries["innings_no"] == 2) & deliveries["is_legal"].astype(bool)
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
        frame["chase_scheduled_balls"].astype(float) - frame["legal_balls"]
    )
    frame["progress_fraction"] = (
        frame["legal_balls"] / frame["chase_scheduled_balls"].astype(float)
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
        * frame["chase_scheduled_balls"].astype(float)
        / frame["legal_balls"],
        0.0,
    )
    frame["target_runs"] = frame["target_runs"].astype(float)
    frame["runs_required"] = np.maximum(
        frame["target_runs"] - frame["current_runs"],
        0.0,
    )
    frame["required_run_rate"] = np.where(
        frame["balls_remaining"] > 0,
        frame["runs_required"]
        * frame["balls_per_over"].astype(float)
        / frame["balls_remaining"],
        0.0,
    )
    frame["target_progress_fraction"] = (
        frame["current_runs"] / frame["target_runs"]
    )
    frame["required_rate_gap"] = (
        frame["required_run_rate"] - frame["current_run_rate"]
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
        [frame["progress_fraction"] <= 0.30, frame["progress_fraction"] <= 0.75],
        [0.0, 1.0],
        default=2.0,
    )

    frame = frame[
        (frame["balls_remaining"] > 0)
        & (frame["current_wickets"] < 10)
        & (frame["current_runs"] < frame["target_runs"])
    ].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["final_score"] = frame["final_score"].astype(float)

    output_columns = [
        *T20_CHASE_CONTEXT_COLUMNS,
        "delivery_index",
        *T20_CHASE_NUMERIC_FEATURES,
        "final_score",
    ]
    return frame[output_columns].reset_index(drop=True)
