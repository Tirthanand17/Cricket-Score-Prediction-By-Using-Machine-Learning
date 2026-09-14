"""Deployable Test team/venue priors frozen strictly before a prediction date."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd


@dataclass(frozen=True, slots=True)
class TestEntityAggregate:
    total: float
    count: int


@dataclass(frozen=True, slots=True)
class TestServingContextStore:
    """Test first-innings priors using only matches before ``before_date``."""

    before_date: str
    global_score: float
    prior_strength: float
    batting: dict[str, TestEntityAggregate]
    bowling: dict[str, TestEntityAggregate]
    venues: dict[str, TestEntityAggregate]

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

    def _shrunk(self, aggregate: TestEntityAggregate | None) -> float:
        if aggregate is None or aggregate.count == 0:
            return self.global_score
        if self.prior_strength == 0:
            return aggregate.total / aggregate.count
        return (
            aggregate.total + self.global_score * self.prior_strength
        ) / (aggregate.count + self.prior_strength)


def build_test_serving_context_store(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    before_date: pd.Timestamp | str,
    prior_strength: float = 8.0,
    cold_start_score: float = 300.0,
) -> TestServingContextStore:
    """Build the exact strict-before-date history contract used by Test research."""
    if prior_strength < 0:
        raise ValueError("prior_strength cannot be negative")
    if cold_start_score <= 0:
        raise ValueError("cold_start_score must be positive")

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

    cutoff = pd.Timestamp(before_date).normalize()
    match_meta = matches.loc[
        matches["format"] == "Test", ["match_id", "date", "venue"]
    ].copy()
    match_meta["date"] = pd.to_datetime(
        match_meta["date"], errors="raise"
    ).dt.normalize()
    match_meta = match_meta[match_meta["date"] < cutoff].copy()

    first = innings[innings["innings_no"] == 1].copy()
    first = first[
        ~first["super_over"].fillna(False) & ~first["forfeited"].fillna(False)
    ]
    first = first.merge(match_meta, on="match_id", how="inner", validate="many_to_one")
    first["final_runs"] = first["final_runs"].astype(float)

    global_score = (
        float(first["final_runs"].mean()) if not first.empty else float(cold_start_score)
    )
    return TestServingContextStore(
        before_date=cutoff.date().isoformat(),
        global_score=global_score,
        prior_strength=float(prior_strength),
        batting=_aggregate(first, "batting_team"),
        bowling=_aggregate(first, "bowling_team"),
        venues=_aggregate(first[first["venue"].notna()], "venue"),
    )


def save_test_serving_context_store(store: TestServingContextStore, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(store, path)


def load_test_serving_context_store(path: Path) -> TestServingContextStore:
    store = joblib.load(path)
    if not isinstance(store, TestServingContextStore):
        raise TypeError("context artifact is not a TestServingContextStore")
    return store


def _aggregate(frame: pd.DataFrame, column: str) -> dict[str, TestEntityAggregate]:
    if frame.empty:
        return {}
    grouped = frame.groupby(column, dropna=True)["final_runs"].agg(["sum", "count"])
    return {
        str(key): TestEntityAggregate(total=float(row["sum"]), count=int(row["count"]))
        for key, row in grouped.iterrows()
    }


def _require_columns(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")
