"""Leakage-safe fixed-checkpoint features for Test first-innings terminal totals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cricket_predictor.features.history import (
    HISTORICAL_NUMERIC_FEATURES,
    build_first_innings_historical_priors,
)

TEST_CHECKPOINTS = {
    "after_20_overs": 120,
    "after_40_overs": 240,
    "after_60_overs": 360,
    "after_80_overs": 480,
    "after_100_overs": 600,
}

TEST_STATE_FEATURES = [
    "current_runs",
    "current_wickets",
    "wickets_in_hand",
    "legal_balls",
    "current_run_rate",
    "runs_last_12",
    "runs_last_30",
    "runs_last_60",
    "wickets_last_30",
    "wickets_last_60",
    "dot_rate_last_30",
    "boundary_rate_last_30",
    "checkpoint_code",
]

TEST_NUMERIC_FEATURES = [*TEST_STATE_FEATURES, *HISTORICAL_NUMERIC_FEATURES]
TEST_CONTEXT_COLUMNS = [
    "match_id",
    "date",
    "batting_team",
    "bowling_team",
    "venue",
    "competition",
    "season",
    "checkpoint",
    "terminal_reason",
]


def _terminal_reason(frame: pd.DataFrame) -> pd.Series:
    forfeited = frame["forfeited"].fillna(False).astype(bool)
    declared = frame["declared"].fillna(False).astype(bool)
    all_out = frame["final_wickets"].astype(float) >= 10.0
    return pd.Series(
        np.select(
            [forfeited, declared, all_out],
            ["forfeited", "declared", "all_out"],
            default="other",
        ),
        index=frame.index,
        dtype="object",
    )


def build_test_first_innings_checkpoint_features(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    deliveries: pd.DataFrame,
) -> pd.DataFrame:
    """Build one non-terminal forecast row per match and frozen Test checkpoint.

    Test innings have no fixed ball budget, so this feature contract deliberately
    excludes balls-remaining, progress-to-schedule, and fixed-length score
    projections. Historical context uses only strictly earlier start dates.
    Declaration and terminal reason are retained only as diagnostic metadata and
    are never included in ``TEST_NUMERIC_FEATURES``.
    """
    match_cols = [
        "match_id",
        "date",
        "format",
        "venue",
        "competition",
        "season",
        "balls_per_over",
    ]
    missing_match = sorted(set(match_cols) - set(matches.columns))
    if missing_match:
        raise ValueError(f"matches missing Test feature columns: {missing_match}")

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
        raise ValueError(f"innings missing Test feature columns: {missing_innings}")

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
        raise ValueError(f"deliveries missing Test feature columns: {missing_delivery}")

    match_meta = matches[match_cols].copy()
    match_meta = match_meta[match_meta["format"] == "Test"]
    match_meta["date"] = pd.to_datetime(match_meta["date"], errors="raise").dt.normalize()
    if match_meta["match_id"].duplicated().any():
        raise ValueError("Test match_id must be unique")

    first = innings[innings["innings_no"] == 1].copy()
    first = first[~first["super_over"].fillna(False)]
    first["terminal_reason"] = _terminal_reason(first)
    first = first.merge(match_meta, on="match_id", how="inner", validate="many_to_one")
    labels = first[
        [
            "match_id",
            "batting_team",
            "bowling_team",
            "final_runs",
            "final_wickets",
            "legal_balls",
            "terminal_reason",
            "date",
            "venue",
            "competition",
            "season",
            "balls_per_over",
        ]
    ].rename(
        columns={
            "final_runs": "final_score",
            "final_wickets": "terminal_wickets",
            "legal_balls": "terminal_legal_balls",
        }
    )

    frame = deliveries[
        (deliveries["innings_no"] == 1) & deliveries["is_legal"].astype(bool)
    ].copy()
    frame = frame.merge(
        labels,
        on=["match_id", "batting_team", "bowling_team"],
        how="inner",
        validate="many_to_one",
    )
    frame = frame.sort_values(
        ["match_id", "legal_ball_no", "delivery_index"]
    ).reset_index(drop=True)

    frame["current_runs"] = frame["cumulative_runs"].astype(float)
    frame["current_wickets"] = frame["cumulative_wickets"].astype(float)
    frame["wickets_in_hand"] = 10.0 - frame["current_wickets"]
    frame["legal_balls"] = frame["legal_ball_no"].astype(float)
    frame["current_run_rate"] = np.where(
        frame["legal_balls"] > 0,
        frame["current_runs"]
        * frame["balls_per_over"].astype(float)
        / frame["legal_balls"],
        0.0,
    )

    grouped = frame.groupby("match_id", sort=False)
    for window in (12, 30, 60):
        prior_runs = grouped["cumulative_runs"].shift(window).fillna(0)
        frame[f"runs_last_{window}"] = frame["cumulative_runs"] - prior_runs
    for window in (30, 60):
        prior_wickets = grouped["cumulative_wickets"].shift(window).fillna(0)
        frame[f"wickets_last_{window}"] = frame["cumulative_wickets"] - prior_wickets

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

    checkpoint_by_balls = {balls: label for label, balls in TEST_CHECKPOINTS.items()}
    checkpoint_code = {balls: float(index) for index, balls in enumerate(TEST_CHECKPOINTS.values())}
    frame = frame[frame["legal_ball_no"].isin(checkpoint_by_balls)].copy()
    frame["checkpoint"] = frame["legal_ball_no"].map(checkpoint_by_balls)
    frame["checkpoint_code"] = frame["legal_ball_no"].map(checkpoint_code).astype(float)

    # Exclude terminal states: at least one legal ball must still follow the checkpoint.
    frame = frame[
        (frame["terminal_legal_balls"].astype(float) > frame["legal_balls"])
        & (frame["current_wickets"] < 10.0)
    ].copy()

    historical = build_first_innings_historical_priors(
        matches=matches,
        innings=innings,
        allowed_formats=("Test",),
        cold_start_score=300.0,
    ).drop(columns=["date"])
    frame = frame.merge(historical, on="match_id", how="left", validate="many_to_one")

    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    frame["final_score"] = frame["final_score"].astype(float)
    numeric = frame[TEST_NUMERIC_FEATURES + ["final_score"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Test feature frame contains non-finite numeric values")

    if frame.duplicated(["match_id", "checkpoint"]).any():
        raise AssertionError("duplicate Test match/checkpoint feature rows")

    return frame[
        [*TEST_CONTEXT_COLUMNS, *TEST_NUMERIC_FEATURES, "final_score"]
    ].reset_index(drop=True)
