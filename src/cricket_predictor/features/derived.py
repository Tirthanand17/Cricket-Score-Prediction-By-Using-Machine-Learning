"""Shared deterministic transforms used identically in training and serving."""

from __future__ import annotations

import numpy as np
import pandas as pd

T20_LIVE_DERIVED_FEATURES = [
    "recent_run_rate_6",
    "recent_run_rate_12",
    "recent_run_rate_18",
    "momentum_6_vs_current",
    "momentum_12_vs_current",
    "resource_index",
    "wicket_pressure",
]

T20_PRIOR_DERIVED_FEATURES = [
    "blended_context_prior",
    "projected_minus_global_prior",
    "projected_minus_batting_prior",
    "projected_minus_bowling_prior",
    "projected_minus_venue_prior",
    "projected_minus_blended_prior",
    "remaining_runs_to_blended_prior",
    "current_score_fraction_of_prior",
]

T20_DERIVED_FEATURES = [
    *T20_LIVE_DERIVED_FEATURES,
    *T20_PRIOR_DERIVED_FEATURES,
]


def add_t20_derived_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add higher-signal T20 features without introducing future information."""
    output = frame.copy()
    required = {
        "current_runs",
        "current_wickets",
        "wickets_in_hand",
        "legal_balls",
        "balls_remaining",
        "current_run_rate",
        "projected_score_current_rr",
        "runs_last_6",
        "runs_last_12",
        "runs_last_18",
        "global_prior_score",
        "batting_team_prior_score",
        "bowling_team_prior_conceded",
        "venue_prior_score",
    }
    missing = sorted(required - set(output.columns))
    if missing:
        raise ValueError(f"cannot derive T20 features; missing columns: {missing}")

    legal_balls = output["legal_balls"].astype(float)
    for window in (6, 12, 18):
        effective_balls = np.minimum(legal_balls, float(window)).clip(lower=1.0)
        output[f"recent_run_rate_{window}"] = (
            output[f"runs_last_{window}"].astype(float) * 6.0 / effective_balls
        )

    output["momentum_6_vs_current"] = (
        output["recent_run_rate_6"] - output["current_run_rate"].astype(float)
    )
    output["momentum_12_vs_current"] = (
        output["recent_run_rate_12"] - output["current_run_rate"].astype(float)
    )

    output["resource_index"] = (
        output["balls_remaining"].astype(float)
        * output["wickets_in_hand"].astype(float)
        / 1200.0
    )
    overs_elapsed = legal_balls / 6.0
    output["wicket_pressure"] = output["current_wickets"].astype(float) / (overs_elapsed + 1.0)

    prior_columns = [
        "global_prior_score",
        "batting_team_prior_score",
        "bowling_team_prior_conceded",
        "venue_prior_score",
    ]
    output["blended_context_prior"] = output[prior_columns].astype(float).mean(axis=1)

    projection = output["projected_score_current_rr"].astype(float)
    output["projected_minus_global_prior"] = projection - output["global_prior_score"]
    output["projected_minus_batting_prior"] = projection - output["batting_team_prior_score"]
    output["projected_minus_bowling_prior"] = projection - output["bowling_team_prior_conceded"]
    output["projected_minus_venue_prior"] = projection - output["venue_prior_score"]
    output["projected_minus_blended_prior"] = projection - output["blended_context_prior"]
    output["remaining_runs_to_blended_prior"] = (
        output["blended_context_prior"] - output["current_runs"].astype(float)
    )
    safe_prior = output["blended_context_prior"].astype(float).clip(lower=1.0)
    output["current_score_fraction_of_prior"] = output["current_runs"].astype(float) / safe_prior

    numeric = output[T20_DERIVED_FEATURES].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("derived T20 features contain non-finite values")
    return output
