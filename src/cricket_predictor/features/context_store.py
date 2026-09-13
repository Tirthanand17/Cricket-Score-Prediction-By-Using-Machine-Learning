"""Deployable historical priors frozen at a model training cutoff."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True, slots=True)
class EntityAggregate:
    total: float
    count: int


@dataclass(frozen=True, slots=True)
class T20HistoricalContextStore:
    as_of_date: str
    global_score: float
    prior_strength: float
    batting: dict[str, EntityAggregate]
    bowling: dict[str, EntityAggregate]
    venues: dict[str, EntityAggregate]

    def features(
        self,
        *,
        batting_team: str,
        bowling_team: str,
        venue: str | None,
    ) -> dict[str, float]:
        batting = self.batting.get(batting_team)
        bowling = self.bowling.get(bowling_team)
        venue_stats = self.venues.get(venue) if venue else None
        return {
            "global_prior_score": self.global_score,
            "batting_team_prior_score": self._shrunk(batting),
            "batting_team_prior_matches": float(batting.count if batting else 0),
            "bowling_team_prior_conceded": self._shrunk(bowling),
            "bowling_team_prior_matches": float(bowling.count if bowling else 0),
            "venue_prior_score": self._shrunk(venue_stats),
            "venue_prior_matches": float(venue_stats.count if venue_stats else 0),
        }

    def _shrunk(self, aggregate: EntityAggregate | None) -> float:
        if aggregate is None or aggregate.count == 0:
            return self.global_score
        if self.prior_strength == 0:
            return aggregate.total / aggregate.count
        return (
            aggregate.total + self.global_score * self.prior_strength
        ) / (aggregate.count + self.prior_strength)


def build_t20_context_store(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    as_of_date: pd.Timestamp | str,
    prior_strength: float = 8.0,
    cold_start_score: float = 160.0,
) -> T20HistoricalContextStore:
    """Freeze deployable first-innings priors at a chronological cutoff."""
    cutoff = pd.Timestamp(as_of_date).normalize()
    match_meta = matches[["match_id", "date", "format", "venue"]].copy()
    match_meta["date"] = pd.to_datetime(match_meta["date"], errors="raise").dt.normalize()
    match_meta = match_meta[
        match_meta["format"].isin(["T20", "IT20"]) & (match_meta["date"] <= cutoff)
    ]

    first = innings[innings["innings_no"] == 1].copy()
    first = first[
        ~first["super_over"].fillna(False) & ~first["forfeited"].fillna(False)
    ]
    first = first.merge(match_meta, on="match_id", how="inner", validate="many_to_one")
    first["final_runs"] = first["final_runs"].astype(float)

    global_score = float(first["final_runs"].mean()) if not first.empty else cold_start_score
    return T20HistoricalContextStore(
        as_of_date=str(cutoff.date()),
        global_score=global_score,
        prior_strength=prior_strength,
        batting=_aggregate(first, "batting_team"),
        bowling=_aggregate(first, "bowling_team"),
        venues=_aggregate(first[first["venue"].notna()], "venue"),
    )


def _aggregate(frame: pd.DataFrame, column: str) -> dict[str, EntityAggregate]:
    if frame.empty:
        return {}
    grouped = frame.groupby(column, dropna=True)["final_runs"].agg(["sum", "count"])
    return {
        str(key): EntityAggregate(total=float(row["sum"]), count=int(row["count"]))
        for key, row in grouped.iterrows()
    }
