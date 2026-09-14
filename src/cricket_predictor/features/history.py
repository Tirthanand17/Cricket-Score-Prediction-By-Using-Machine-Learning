"""Leakage-safe historical context features computed strictly from prior dates."""

from __future__ import annotations

import numpy as np
import pandas as pd

HISTORICAL_NUMERIC_FEATURES = [
    "global_prior_score",
    "batting_team_prior_score",
    "batting_team_prior_matches",
    "bowling_team_prior_conceded",
    "bowling_team_prior_matches",
    "venue_prior_score",
    "venue_prior_matches",
]


def build_first_innings_historical_priors(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    prior_strength: float = 8.0,
    cold_start_score: float = 160.0,
    allowed_formats: tuple[str, ...] = ("T20", "IT20"),
) -> pd.DataFrame:
    """Build priors for each first innings using only matches on earlier dates.

    Daily aggregation is deliberate: when start times are unavailable, matches on
    the same date must not leak information into each other. Entity means are
    shrunk toward the global historical mean to reduce small-sample instability.
    The fixed cold-start value is configuration, not a statistic computed from
    future matches. ``allowed_formats`` keeps format-specific histories isolated.
    """
    if prior_strength < 0:
        raise ValueError("prior_strength cannot be negative")
    if cold_start_score <= 0:
        raise ValueError("cold_start_score must be positive")
    if not allowed_formats:
        raise ValueError("allowed_formats cannot be empty")

    required_match = {"match_id", "date", "format", "venue"}
    required_innings = {
        "match_id",
        "innings_no",
        "batting_team",
        "bowling_team",
        "final_runs",
        "super_over",
        "forfeited",
    }
    _require_columns(matches, required_match, "matches")
    _require_columns(innings, required_innings, "innings")

    match_meta = matches[["match_id", "date", "format", "venue"]].copy()
    match_meta = match_meta[match_meta["format"].isin(allowed_formats)]
    match_meta["date"] = pd.to_datetime(match_meta["date"], errors="raise").dt.normalize()

    first = innings[innings["innings_no"] == 1].copy()
    first = first[
        ~first["super_over"].fillna(False) & ~first["forfeited"].fillna(False)
    ]
    first = first.merge(match_meta, on="match_id", how="inner", validate="many_to_one")
    first["final_runs"] = first["final_runs"].astype(float)

    if first.empty:
        return pd.DataFrame(columns=["match_id", "date", *HISTORICAL_NUMERIC_FEATURES])

    global_daily = (
        first.groupby("date", as_index=False)["final_runs"]
        .agg(["sum", "count"])
        .reset_index()
        .sort_values("date")
    )
    global_daily["prior_sum"] = global_daily["sum"].cumsum().shift(1, fill_value=0.0)
    global_daily["prior_count"] = global_daily["count"].cumsum().shift(1, fill_value=0)
    global_daily["global_prior_score"] = np.where(
        global_daily["prior_count"] > 0,
        global_daily["prior_sum"] / global_daily["prior_count"],
        float(cold_start_score),
    )
    global_by_date = global_daily[["date", "global_prior_score"]]

    output = first[["match_id", "date", "batting_team", "bowling_team", "venue"]].copy()
    output = output.merge(global_by_date, on="date", how="left", validate="many_to_one")

    batting_daily = _daily_entity_history(
        first,
        entity_column="batting_team",
        value_column="final_runs",
    ).rename(
        columns={
            "entity": "batting_team",
            "prior_sum": "batting_team_prior_sum",
            "prior_count": "batting_team_prior_matches",
        }
    )
    output = output.merge(
        batting_daily,
        on=["date", "batting_team"],
        how="left",
        validate="many_to_one",
    )
    output["batting_team_prior_matches"] = output[
        "batting_team_prior_matches"
    ].fillna(0.0)
    output["batting_team_prior_sum"] = output["batting_team_prior_sum"].fillna(0.0)
    output["batting_team_prior_score"] = _shrunk_mean(
        prior_sum=output["batting_team_prior_sum"],
        prior_count=output["batting_team_prior_matches"],
        global_prior=output["global_prior_score"],
        prior_strength=prior_strength,
    )

    bowling_daily = _daily_entity_history(
        first,
        entity_column="bowling_team",
        value_column="final_runs",
    ).rename(
        columns={
            "entity": "bowling_team",
            "prior_sum": "bowling_team_prior_sum",
            "prior_count": "bowling_team_prior_matches",
        }
    )
    output = output.merge(
        bowling_daily,
        on=["date", "bowling_team"],
        how="left",
        validate="many_to_one",
    )
    output["bowling_team_prior_matches"] = output[
        "bowling_team_prior_matches"
    ].fillna(0.0)
    output["bowling_team_prior_sum"] = output["bowling_team_prior_sum"].fillna(0.0)
    output["bowling_team_prior_conceded"] = _shrunk_mean(
        prior_sum=output["bowling_team_prior_sum"],
        prior_count=output["bowling_team_prior_matches"],
        global_prior=output["global_prior_score"],
        prior_strength=prior_strength,
    )

    venue_daily = _daily_entity_history(
        first[first["venue"].notna()],
        entity_column="venue",
        value_column="final_runs",
    ).rename(
        columns={
            "entity": "venue",
            "prior_sum": "venue_prior_sum",
            "prior_count": "venue_prior_matches",
        }
    )
    output = output.merge(
        venue_daily,
        on=["date", "venue"],
        how="left",
        validate="many_to_one",
    )
    output["venue_prior_matches"] = output["venue_prior_matches"].fillna(0.0)
    output["venue_prior_sum"] = output["venue_prior_sum"].fillna(0.0)
    output["venue_prior_score"] = _shrunk_mean(
        prior_sum=output["venue_prior_sum"],
        prior_count=output["venue_prior_matches"],
        global_prior=output["global_prior_score"],
        prior_strength=prior_strength,
    )

    return output[["match_id", "date", *HISTORICAL_NUMERIC_FEATURES]].copy()


def _daily_entity_history(
    frame: pd.DataFrame,
    *,
    entity_column: str,
    value_column: str,
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["date", "entity", "prior_sum", "prior_count"])

    daily = (
        frame.groupby([entity_column, "date"], as_index=False)[value_column]
        .agg(["sum", "count"])
        .reset_index()
        .rename(columns={entity_column: "entity"})
        .sort_values(["entity", "date"])
    )
    grouped = daily.groupby("entity", sort=False)
    daily["prior_sum"] = grouped["sum"].cumsum() - daily["sum"]
    daily["prior_count"] = grouped["count"].cumsum() - daily["count"]
    return daily[["date", "entity", "prior_sum", "prior_count"]]


def _shrunk_mean(
    *,
    prior_sum: pd.Series,
    prior_count: pd.Series,
    global_prior: pd.Series,
    prior_strength: float,
) -> pd.Series:
    count = prior_count.astype(float)
    if prior_strength == 0:
        result = global_prior.astype(float).copy()
        seen = count > 0
        result.loc[seen] = prior_sum.loc[seen] / count.loc[seen]
        return result
    return (prior_sum + global_prior * prior_strength) / (count + prior_strength)


def _require_columns(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")
