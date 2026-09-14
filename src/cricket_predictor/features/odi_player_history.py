"""Leakage-safe ODI player history features built strictly from prior dates."""

from __future__ import annotations

import numpy as np
import pandas as pd

ODI_PLAYER_HISTORY_NUMERIC_FEATURES = [
    "batter_prior_runs_per_nonwide_delivery",
    "batter_prior_nonwide_deliveries",
    "batter_prior_matches",
    "non_striker_prior_runs_per_nonwide_delivery",
    "non_striker_prior_nonwide_deliveries",
    "non_striker_prior_matches",
    "bowler_prior_conceded_per_legal_ball",
    "bowler_prior_legal_balls",
    "bowler_prior_matches",
]

_MISSING_PLAYER_KEY = "__missing_player__"


def build_odi_delivery_player_priors(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    deliveries: pd.DataFrame,
    batting_prior_strength: float = 30.0,
    bowling_prior_strength: float = 60.0,
    cold_start_rate: float = 0.75,
) -> pd.DataFrame:
    """Return strict-before-date ODI player priors for normal deliveries.

    Histories are aggregated by whole date. Target player/date pairs use an as-of
    lookup with exact-date matches disabled, so a player can use all information
    from earlier dates even if they do not record an event later on the current
    date. This is especially important for a non-striker who may never face a ball.
    """
    if batting_prior_strength < 0 or bowling_prior_strength < 0:
        raise ValueError("player prior strengths cannot be negative")
    if cold_start_rate <= 0:
        raise ValueError("cold_start_rate must be positive")

    required_match = {"match_id", "date", "format"}
    required_innings = {"match_id", "innings_no", "super_over", "forfeited"}
    required_delivery = {
        "match_id",
        "innings_no",
        "delivery_index",
        "batter",
        "batter_id",
        "non_striker",
        "non_striker_id",
        "bowler",
        "bowler_id",
        "runs_batter",
        "runs_total",
        "wides",
        "byes",
        "legbyes",
        "penalty",
        "is_legal",
    }
    _require_columns(matches, required_match, "matches")
    _require_columns(innings, required_innings, "innings")
    _require_columns(deliveries, required_delivery, "deliveries")

    match_meta = matches.loc[
        matches["format"] == "ODI", ["match_id", "date"]
    ].copy()
    match_meta["date"] = pd.to_datetime(match_meta["date"], errors="raise").dt.normalize()

    normal_innings = innings[
        ~innings["super_over"].fillna(False) & ~innings["forfeited"].fillna(False)
    ][["match_id", "innings_no"]].drop_duplicates()

    frame = deliveries.merge(
        normal_innings,
        on=["match_id", "innings_no"],
        how="inner",
        validate="many_to_one",
    )
    frame = frame.merge(match_meta, on="match_id", how="inner", validate="many_to_one")
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "match_id",
                "innings_no",
                "delivery_index",
                *ODI_PLAYER_HISTORY_NUMERIC_FEATURES,
            ]
        )

    frame["batter_key"] = _player_key(frame["batter_id"], frame["batter"])
    frame["non_striker_key"] = _player_key(
        frame["non_striker_id"], frame["non_striker"]
    )
    frame["bowler_key"] = _player_key(frame["bowler_id"], frame["bowler"])
    frame["nonwide_delivery"] = (
        frame["wides"].fillna(0).astype(float) == 0
    ).astype(float)
    frame["legal_delivery"] = frame["is_legal"].astype(bool).astype(float)
    frame["bowler_charged_runs"] = (
        frame["runs_total"].astype(float)
        - frame["byes"].fillna(0).astype(float)
        - frame["legbyes"].fillna(0).astype(float)
        - frame["penalty"].fillna(0).astype(float)
    ).clip(lower=0.0)

    global_batting = _global_prior_by_date(
        frame,
        value_column="runs_batter",
        exposure_column="nonwide_delivery",
        output_column="global_batting_rate",
        cold_start_rate=cold_start_rate,
    )
    global_bowling = _global_prior_by_date(
        frame,
        value_column="bowler_charged_runs",
        exposure_column="legal_delivery",
        output_column="global_bowling_rate",
        cold_start_rate=cold_start_rate,
    )

    batting_history = _player_cumulative_history(
        frame=frame[frame["batter_key"] != _MISSING_PLAYER_KEY].copy(),
        player_column="batter_key",
        value_column="runs_batter",
        exposure_column="nonwide_delivery",
    )
    bowling_history = _player_cumulative_history(
        frame=frame[frame["bowler_key"] != _MISSING_PLAYER_KEY].copy(),
        player_column="bowler_key",
        value_column="bowler_charged_runs",
        exposure_column="legal_delivery",
    )

    output = frame[
        [
            "match_id",
            "innings_no",
            "delivery_index",
            "date",
            "batter_key",
            "non_striker_key",
            "bowler_key",
        ]
    ].copy()
    output = output.merge(global_batting, on="date", how="left", validate="many_to_one")
    output = output.merge(global_bowling, on="date", how="left", validate="many_to_one")

    output = _attach_asof_player_prior(
        output,
        history=batting_history,
        player_column="batter_key",
        global_rate_column="global_batting_rate",
        prior_strength=batting_prior_strength,
        rate_output="batter_prior_runs_per_nonwide_delivery",
        exposure_output="batter_prior_nonwide_deliveries",
        matches_output="batter_prior_matches",
    )
    output = _attach_asof_player_prior(
        output,
        history=batting_history,
        player_column="non_striker_key",
        global_rate_column="global_batting_rate",
        prior_strength=batting_prior_strength,
        rate_output="non_striker_prior_runs_per_nonwide_delivery",
        exposure_output="non_striker_prior_nonwide_deliveries",
        matches_output="non_striker_prior_matches",
    )
    output = _attach_asof_player_prior(
        output,
        history=bowling_history,
        player_column="bowler_key",
        global_rate_column="global_bowling_rate",
        prior_strength=bowling_prior_strength,
        rate_output="bowler_prior_conceded_per_legal_ball",
        exposure_output="bowler_prior_legal_balls",
        matches_output="bowler_prior_matches",
    )

    numeric = output[ODI_PLAYER_HISTORY_NUMERIC_FEATURES].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("ODI player historical priors contain non-finite values")

    return output[
        [
            "match_id",
            "innings_no",
            "delivery_index",
            *ODI_PLAYER_HISTORY_NUMERIC_FEATURES,
        ]
    ].copy()


def _global_prior_by_date(
    frame: pd.DataFrame,
    *,
    value_column: str,
    exposure_column: str,
    output_column: str,
    cold_start_rate: float,
) -> pd.DataFrame:
    daily = (
        frame.groupby("date", as_index=False)
        .agg(value=(value_column, "sum"), exposure=(exposure_column, "sum"))
        .sort_values("date")
    )
    daily["prior_value"] = daily["value"].cumsum() - daily["value"]
    daily["prior_exposure"] = daily["exposure"].cumsum() - daily["exposure"]
    daily[output_column] = np.where(
        daily["prior_exposure"] > 0,
        daily["prior_value"] / daily["prior_exposure"],
        float(cold_start_rate),
    )
    return daily[["date", output_column]]


def _player_cumulative_history(
    *,
    frame: pd.DataFrame,
    player_column: str,
    value_column: str,
    exposure_column: str,
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "date",
                "player_key",
                "history_value",
                "history_exposure",
                "history_matches",
            ]
        )

    daily = (
        frame.groupby([player_column, "date"], as_index=False)
        .agg(
            value=(value_column, "sum"),
            exposure=(exposure_column, "sum"),
            matches=("match_id", "nunique"),
        )
        .rename(columns={player_column: "player_key"})
        .sort_values(["player_key", "date"])
    )
    grouped = daily.groupby("player_key", sort=False)
    daily["history_value"] = grouped["value"].cumsum().astype(float)
    daily["history_exposure"] = grouped["exposure"].cumsum().astype(float)
    daily["history_matches"] = grouped["matches"].cumsum().astype(float)
    return daily[
        [
            "date",
            "player_key",
            "history_value",
            "history_exposure",
            "history_matches",
        ]
    ]


def _attach_asof_player_prior(
    output: pd.DataFrame,
    *,
    history: pd.DataFrame,
    player_column: str,
    global_rate_column: str,
    prior_strength: float,
    rate_output: str,
    exposure_output: str,
    matches_output: str,
) -> pd.DataFrame:
    keys = output[["date", player_column, global_rate_column]].drop_duplicates().copy()
    keys["__lookup_order"] = np.arange(len(keys))
    known = keys[keys[player_column] != _MISSING_PLAYER_KEY].copy()
    missing = keys[keys[player_column] == _MISSING_PLAYER_KEY].copy()

    if not known.empty and not history.empty:
        right = history.rename(columns={"player_key": player_column})
        known = pd.merge_asof(
            known.sort_values(["date", player_column]),
            right.sort_values(["date", player_column]),
            on="date",
            by=player_column,
            direction="backward",
            allow_exact_matches=False,
        )
    else:
        known["history_value"] = np.nan
        known["history_exposure"] = np.nan
        known["history_matches"] = np.nan

    missing["history_value"] = np.nan
    missing["history_exposure"] = np.nan
    missing["history_matches"] = np.nan
    lookup = pd.concat([known, missing], ignore_index=True)
    lookup = lookup.sort_values("__lookup_order").drop(columns=["__lookup_order"])

    exposure = lookup["history_exposure"].fillna(0.0).astype(float)
    value = lookup["history_value"].fillna(0.0).astype(float)
    global_rate = lookup[global_rate_column].astype(float)
    if prior_strength == 0:
        lookup[rate_output] = global_rate
        seen = exposure > 0
        lookup.loc[seen, rate_output] = value.loc[seen] / exposure.loc[seen]
    else:
        lookup[rate_output] = (value + global_rate * prior_strength) / (
            exposure + prior_strength
        )
    lookup[exposure_output] = exposure
    lookup[matches_output] = lookup["history_matches"].fillna(0.0).astype(float)
    lookup = lookup[["date", player_column, rate_output, exposure_output, matches_output]]

    return output.merge(
        lookup,
        on=["date", player_column],
        how="left",
        validate="many_to_one",
        sort=False,
    )


def _player_key(ids: pd.Series, names: pd.Series) -> pd.Series:
    id_values = ids.astype("string").fillna("").str.strip()
    name_values = names.astype("string").fillna("").str.strip()
    result = pd.Series(_MISSING_PLAYER_KEY, index=ids.index, dtype="string")
    has_name = name_values.ne("")
    result.loc[has_name] = "name:" + name_values.loc[has_name]
    has_id = id_values.ne("")
    result.loc[has_id] = "id:" + id_values.loc[has_id]
    return result


def _require_columns(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")
