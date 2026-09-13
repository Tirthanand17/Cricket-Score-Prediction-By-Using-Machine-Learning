"""Leakage-safe player priors derived from earlier archived T20 matches only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

BATTER_PRIOR_STRIKE_RATE = 125.0
BATTER_PRIOR_BOUNDARY_RATE = 0.15
BOWLER_PRIOR_ECONOMY = 8.0
BOWLER_PRIOR_DOT_RATE = 0.35
BOWLER_PRIOR_WICKET_RATE = 0.04
BATTER_SHRINK_BALLS = 60.0
BOWLER_SHRINK_BALLS = 60.0

BOWLER_WICKET_KINDS = {
    "bowled",
    "caught",
    "caught and bowled",
    "lbw",
    "stumped",
    "hit wicket",
}

PLAYER_NUMERIC_FEATURES = [
    "batter_prior_strike_rate",
    "batter_prior_boundary_rate",
    "batter_prior_experience",
    "non_striker_prior_strike_rate",
    "non_striker_prior_boundary_rate",
    "non_striker_prior_experience",
    "bowler_prior_economy",
    "bowler_prior_dot_rate",
    "bowler_prior_wicket_rate",
    "bowler_prior_experience",
]


@dataclass(slots=True)
class PlayerPriorTables:
    batting: pd.DataFrame
    bowling: pd.DataFrame


@dataclass(frozen=True, slots=True)
class BatterAggregate:
    runs: float
    balls: int
    boundaries: int


@dataclass(frozen=True, slots=True)
class BowlerAggregate:
    runs_conceded: float
    balls: int
    dots: int
    wickets: int


@dataclass(frozen=True, slots=True)
class T20PlayerContextStore:
    """Deployable player aggregates containing only dates before ``before_date``."""

    before_date: str
    batting: dict[str, BatterAggregate]
    bowling: dict[str, BowlerAggregate]

    def features(
        self,
        *,
        batter_id: str | None,
        non_striker_id: str | None,
        bowler_id: str | None,
    ) -> dict[str, float]:
        batter_sr, batter_boundary, batter_experience = _batter_prior_values(
            self.batting.get(batter_id) if batter_id else None
        )
        non_striker_sr, non_striker_boundary, non_striker_experience = (
            _batter_prior_values(
                self.batting.get(non_striker_id) if non_striker_id else None
            )
        )
        bowler_economy, bowler_dot, bowler_wicket, bowler_experience = (
            _bowler_prior_values(self.bowling.get(bowler_id) if bowler_id else None)
        )
        return {
            "batter_prior_strike_rate": batter_sr,
            "batter_prior_boundary_rate": batter_boundary,
            "batter_prior_experience": batter_experience,
            "non_striker_prior_strike_rate": non_striker_sr,
            "non_striker_prior_boundary_rate": non_striker_boundary,
            "non_striker_prior_experience": non_striker_experience,
            "bowler_prior_economy": bowler_economy,
            "bowler_prior_dot_rate": bowler_dot,
            "bowler_prior_wicket_rate": bowler_wicket,
            "bowler_prior_experience": bowler_experience,
        }


def build_player_daily_priors(
    *,
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
) -> PlayerPriorTables:
    """Build per-date player priors using only statistics from earlier dates.

    Match-day statistics are aggregated before cumulative histories are shifted,
    so two matches played by the same player on one date cannot leak into one
    another. Future matches likewise cannot affect an earlier prior.
    """
    frame = _player_delivery_frame(matches=matches, deliveries=deliveries)
    batting = _build_batting_priors(frame)
    bowling = _build_bowling_priors(frame)
    return PlayerPriorTables(batting=batting, bowling=bowling)


def build_t20_player_context_store(
    *,
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
    before_date: pd.Timestamp | str,
) -> T20PlayerContextStore:
    """Freeze player history strictly before one prediction date.

    The strict cutoff mirrors ``build_player_daily_priors`` exactly: matches on
    ``before_date`` are excluded, preventing same-day leakage when more than one
    match is played by the same player.
    """
    cutoff = pd.Timestamp(before_date).normalize()
    frame = _player_delivery_frame(matches=matches, deliveries=deliveries)
    frame = frame[frame["date"] < cutoff].copy()
    return T20PlayerContextStore(
        before_date=str(cutoff.date()),
        batting=_aggregate_batting_context(frame),
        bowling=_aggregate_bowling_context(frame),
    )


def add_player_history_features(
    frame: pd.DataFrame,
    *,
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
) -> pd.DataFrame:
    """Attach batter/non-striker/bowler prior quality to live feature rows."""
    required = {"date", "batter_id", "non_striker_id", "bowler_id"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"live frame missing player identity columns: {missing}")

    priors = build_player_daily_priors(matches=matches, deliveries=deliveries)
    output = frame.copy()
    output["date"] = pd.to_datetime(output["date"], errors="raise").dt.normalize()

    batter = priors.batting.rename(
        columns={
            "player_id": "batter_id",
            "prior_strike_rate": "batter_prior_strike_rate",
            "prior_boundary_rate": "batter_prior_boundary_rate",
            "prior_experience": "batter_prior_experience",
        }
    )
    output = output.merge(
        batter,
        on=["date", "batter_id"],
        how="left",
        validate="many_to_one",
    )

    non_striker = priors.batting.rename(
        columns={
            "player_id": "non_striker_id",
            "prior_strike_rate": "non_striker_prior_strike_rate",
            "prior_boundary_rate": "non_striker_prior_boundary_rate",
            "prior_experience": "non_striker_prior_experience",
        }
    )
    output = output.merge(
        non_striker,
        on=["date", "non_striker_id"],
        how="left",
        validate="many_to_one",
    )

    bowler = priors.bowling.rename(
        columns={
            "player_id": "bowler_id",
            "prior_economy": "bowler_prior_economy",
            "prior_dot_rate": "bowler_prior_dot_rate",
            "prior_wicket_rate": "bowler_prior_wicket_rate",
            "prior_experience": "bowler_prior_experience",
        }
    )
    output = output.merge(
        bowler,
        on=["date", "bowler_id"],
        how="left",
        validate="many_to_one",
    )

    defaults = {
        "batter_prior_strike_rate": BATTER_PRIOR_STRIKE_RATE,
        "batter_prior_boundary_rate": BATTER_PRIOR_BOUNDARY_RATE,
        "batter_prior_experience": 0.0,
        "non_striker_prior_strike_rate": BATTER_PRIOR_STRIKE_RATE,
        "non_striker_prior_boundary_rate": BATTER_PRIOR_BOUNDARY_RATE,
        "non_striker_prior_experience": 0.0,
        "bowler_prior_economy": BOWLER_PRIOR_ECONOMY,
        "bowler_prior_dot_rate": BOWLER_PRIOR_DOT_RATE,
        "bowler_prior_wicket_rate": BOWLER_PRIOR_WICKET_RATE,
        "bowler_prior_experience": 0.0,
    }
    output[list(defaults)] = output[list(defaults)].fillna(defaults)

    numeric = output[PLAYER_NUMERIC_FEATURES].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("player prior features contain non-finite values")
    return output


def _player_delivery_frame(
    *,
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
) -> pd.DataFrame:
    required_match = {"match_id", "date", "format"}
    required_delivery = {
        "match_id",
        "batter_id",
        "bowler_id",
        "is_legal",
        "runs_batter",
        "runs_total",
        "byes",
        "legbyes",
        "dismissal_kinds",
    }
    missing_match = sorted(required_match - set(matches.columns))
    missing_delivery = sorted(required_delivery - set(deliveries.columns))
    if missing_match:
        raise ValueError(f"matches missing player-prior columns: {missing_match}")
    if missing_delivery:
        raise ValueError(f"deliveries missing player-prior columns: {missing_delivery}")

    match_dates = matches.loc[
        matches["format"].isin(["T20", "IT20"]),
        ["match_id", "date"],
    ].copy()
    match_dates["date"] = pd.to_datetime(match_dates["date"], errors="raise").dt.normalize()

    frame = deliveries.merge(match_dates, on="match_id", how="inner", validate="many_to_one")
    frame["is_legal"] = frame["is_legal"].astype(bool)
    return frame


def _build_batting_priors(frame: pd.DataFrame) -> pd.DataFrame:
    batting = frame[frame["batter_id"].notna()].copy()
    batting["balls"] = batting["is_legal"].astype(int)
    batting["boundaries"] = (batting["runs_batter"].astype(float) >= 4.0).astype(int)

    daily = (
        batting.groupby(["date", "batter_id"], as_index=False)
        .agg(
            runs=("runs_batter", "sum"),
            balls=("balls", "sum"),
            boundaries=("boundaries", "sum"),
        )
        .rename(columns={"batter_id": "player_id"})
        .sort_values(["player_id", "date"])
        .reset_index(drop=True)
    )

    grouped = daily.groupby("player_id", sort=False)
    prior_runs = grouped["runs"].cumsum() - daily["runs"]
    prior_balls = grouped["balls"].cumsum() - daily["balls"]
    prior_boundaries = grouped["boundaries"].cumsum() - daily["boundaries"]

    smoothed_balls = prior_balls.astype(float) + BATTER_SHRINK_BALLS
    daily["prior_strike_rate"] = 100.0 * (
        prior_runs.astype(float) + BATTER_SHRINK_BALLS * BATTER_PRIOR_STRIKE_RATE / 100.0
    ) / smoothed_balls
    daily["prior_boundary_rate"] = (
        prior_boundaries.astype(float) + BATTER_SHRINK_BALLS * BATTER_PRIOR_BOUNDARY_RATE
    ) / smoothed_balls
    daily["prior_experience"] = np.log1p(prior_balls.astype(float))

    return daily[
        [
            "date",
            "player_id",
            "prior_strike_rate",
            "prior_boundary_rate",
            "prior_experience",
        ]
    ]


def _build_bowling_priors(frame: pd.DataFrame) -> pd.DataFrame:
    bowling = frame[frame["bowler_id"].notna()].copy()
    bowling["balls"] = bowling["is_legal"].astype(int)
    bowling["runs_conceded"] = (
        bowling["runs_total"].astype(float)
        - bowling["byes"].astype(float)
        - bowling["legbyes"].astype(float)
    ).clip(lower=0.0)
    bowling["dots"] = (
        bowling["is_legal"] & (bowling["runs_total"].astype(float) == 0.0)
    ).astype(int)
    bowling["wickets"] = bowling["dismissal_kinds"].map(_credited_bowler_wickets)

    daily = (
        bowling.groupby(["date", "bowler_id"], as_index=False)
        .agg(
            runs_conceded=("runs_conceded", "sum"),
            balls=("balls", "sum"),
            dots=("dots", "sum"),
            wickets=("wickets", "sum"),
        )
        .rename(columns={"bowler_id": "player_id"})
        .sort_values(["player_id", "date"])
        .reset_index(drop=True)
    )

    grouped = daily.groupby("player_id", sort=False)
    prior_runs = grouped["runs_conceded"].cumsum() - daily["runs_conceded"]
    prior_balls = grouped["balls"].cumsum() - daily["balls"]
    prior_dots = grouped["dots"].cumsum() - daily["dots"]
    prior_wickets = grouped["wickets"].cumsum() - daily["wickets"]

    smoothed_balls = prior_balls.astype(float) + BOWLER_SHRINK_BALLS
    daily["prior_economy"] = (
        prior_runs.astype(float) * 6.0 + BOWLER_SHRINK_BALLS * BOWLER_PRIOR_ECONOMY
    ) / smoothed_balls
    daily["prior_dot_rate"] = (
        prior_dots.astype(float) + BOWLER_SHRINK_BALLS * BOWLER_PRIOR_DOT_RATE
    ) / smoothed_balls
    daily["prior_wicket_rate"] = (
        prior_wickets.astype(float) + BOWLER_SHRINK_BALLS * BOWLER_PRIOR_WICKET_RATE
    ) / smoothed_balls
    daily["prior_experience"] = np.log1p(prior_balls.astype(float))

    return daily[
        [
            "date",
            "player_id",
            "prior_economy",
            "prior_dot_rate",
            "prior_wicket_rate",
            "prior_experience",
        ]
    ]


def _aggregate_batting_context(frame: pd.DataFrame) -> dict[str, BatterAggregate]:
    batting = frame[frame["batter_id"].notna()].copy()
    if batting.empty:
        return {}
    batting["balls"] = batting["is_legal"].astype(int)
    batting["boundaries"] = (batting["runs_batter"].astype(float) >= 4.0).astype(int)
    grouped = batting.groupby("batter_id", dropna=True).agg(
        runs=("runs_batter", "sum"),
        balls=("balls", "sum"),
        boundaries=("boundaries", "sum"),
    )
    return {
        str(player_id): BatterAggregate(
            runs=float(row["runs"]),
            balls=int(row["balls"]),
            boundaries=int(row["boundaries"]),
        )
        for player_id, row in grouped.iterrows()
    }


def _aggregate_bowling_context(frame: pd.DataFrame) -> dict[str, BowlerAggregate]:
    bowling = frame[frame["bowler_id"].notna()].copy()
    if bowling.empty:
        return {}
    bowling["balls"] = bowling["is_legal"].astype(int)
    bowling["runs_conceded"] = (
        bowling["runs_total"].astype(float)
        - bowling["byes"].astype(float)
        - bowling["legbyes"].astype(float)
    ).clip(lower=0.0)
    bowling["dots"] = (
        bowling["is_legal"] & (bowling["runs_total"].astype(float) == 0.0)
    ).astype(int)
    bowling["wickets"] = bowling["dismissal_kinds"].map(_credited_bowler_wickets)
    grouped = bowling.groupby("bowler_id", dropna=True).agg(
        runs_conceded=("runs_conceded", "sum"),
        balls=("balls", "sum"),
        dots=("dots", "sum"),
        wickets=("wickets", "sum"),
    )
    return {
        str(player_id): BowlerAggregate(
            runs_conceded=float(row["runs_conceded"]),
            balls=int(row["balls"]),
            dots=int(row["dots"]),
            wickets=int(row["wickets"]),
        )
        for player_id, row in grouped.iterrows()
    }


def _batter_prior_values(
    aggregate: BatterAggregate | None,
) -> tuple[float, float, float]:
    if aggregate is None:
        return BATTER_PRIOR_STRIKE_RATE, BATTER_PRIOR_BOUNDARY_RATE, 0.0
    smoothed_balls = float(aggregate.balls) + BATTER_SHRINK_BALLS
    strike_rate = 100.0 * (
        aggregate.runs + BATTER_SHRINK_BALLS * BATTER_PRIOR_STRIKE_RATE / 100.0
    ) / smoothed_balls
    boundary_rate = (
        aggregate.boundaries + BATTER_SHRINK_BALLS * BATTER_PRIOR_BOUNDARY_RATE
    ) / smoothed_balls
    return strike_rate, boundary_rate, float(np.log1p(aggregate.balls))


def _bowler_prior_values(
    aggregate: BowlerAggregate | None,
) -> tuple[float, float, float, float]:
    if aggregate is None:
        return (
            BOWLER_PRIOR_ECONOMY,
            BOWLER_PRIOR_DOT_RATE,
            BOWLER_PRIOR_WICKET_RATE,
            0.0,
        )
    smoothed_balls = float(aggregate.balls) + BOWLER_SHRINK_BALLS
    economy = (
        aggregate.runs_conceded * 6.0 + BOWLER_SHRINK_BALLS * BOWLER_PRIOR_ECONOMY
    ) / smoothed_balls
    dot_rate = (
        aggregate.dots + BOWLER_SHRINK_BALLS * BOWLER_PRIOR_DOT_RATE
    ) / smoothed_balls
    wicket_rate = (
        aggregate.wickets + BOWLER_SHRINK_BALLS * BOWLER_PRIOR_WICKET_RATE
    ) / smoothed_balls
    return economy, dot_rate, wicket_rate, float(np.log1p(aggregate.balls))


def _credited_bowler_wickets(value: object) -> int:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0
    kinds = [part.strip().lower() for part in str(value).split("|") if part.strip()]
    return sum(kind in BOWLER_WICKET_KINDS for kind in kinds)
