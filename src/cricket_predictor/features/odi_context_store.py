"""Deployable ODI team, venue, and player priors for one prediction date."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd


@dataclass(frozen=True, slots=True)
class ODIEntityAggregate:
    total: float
    count: int


@dataclass(frozen=True, slots=True)
class ODIPlayerAggregate:
    value: float
    exposure: float
    matches: int


@dataclass(frozen=True, slots=True)
class ODIServingContextStore:
    """ODI context built only from match dates strictly before ``before_date``."""

    before_date: str
    global_score: float
    prior_strength: float
    global_batting_rate: float
    global_bowling_rate: float
    batting_prior_strength: float
    bowling_prior_strength: float
    batting_teams: dict[str, ODIEntityAggregate]
    bowling_teams: dict[str, ODIEntityAggregate]
    venues: dict[str, ODIEntityAggregate]
    batting_players: dict[str, ODIPlayerAggregate]
    bowling_players: dict[str, ODIPlayerAggregate]

    def features(
        self,
        *,
        batting_team: str,
        bowling_team: str,
        venue: str | None,
        batter_id: str | None,
        batter_name: str | None,
        non_striker_id: str | None,
        non_striker_name: str | None,
        bowler_id: str | None,
        bowler_name: str | None,
    ) -> dict[str, float]:
        batter = self.batting_players.get(_player_key(batter_id, batter_name))
        non_striker = self.batting_players.get(
            _player_key(non_striker_id, non_striker_name)
        )
        bowler = self.bowling_players.get(_player_key(bowler_id, bowler_name))

        batter_rate, batter_exposure, batter_matches = self._player_values(
            batter,
            global_rate=self.global_batting_rate,
            prior_strength=self.batting_prior_strength,
        )
        non_striker_rate, non_striker_exposure, non_striker_matches = (
            self._player_values(
                non_striker,
                global_rate=self.global_batting_rate,
                prior_strength=self.batting_prior_strength,
            )
        )
        bowler_rate, bowler_exposure, bowler_matches = self._player_values(
            bowler,
            global_rate=self.global_bowling_rate,
            prior_strength=self.bowling_prior_strength,
        )

        return {
            "global_prior_score": self.global_score,
            "batting_team_prior_score": self._entity_mean(
                self.batting_teams.get(batting_team)
            ),
            "batting_team_prior_matches": float(
                self.batting_teams.get(batting_team).count
                if batting_team in self.batting_teams
                else 0
            ),
            "bowling_team_prior_conceded": self._entity_mean(
                self.bowling_teams.get(bowling_team)
            ),
            "bowling_team_prior_matches": float(
                self.bowling_teams.get(bowling_team).count
                if bowling_team in self.bowling_teams
                else 0
            ),
            "venue_prior_score": self._entity_mean(
                self.venues.get(venue) if venue else None
            ),
            "venue_prior_matches": float(
                self.venues.get(venue).count if venue and venue in self.venues else 0
            ),
            "batter_prior_runs_per_nonwide_delivery": batter_rate,
            "batter_prior_nonwide_deliveries": batter_exposure,
            "batter_prior_matches": batter_matches,
            "non_striker_prior_runs_per_nonwide_delivery": non_striker_rate,
            "non_striker_prior_nonwide_deliveries": non_striker_exposure,
            "non_striker_prior_matches": non_striker_matches,
            "bowler_prior_conceded_per_legal_ball": bowler_rate,
            "bowler_prior_legal_balls": bowler_exposure,
            "bowler_prior_matches": bowler_matches,
        }

    def _entity_mean(self, aggregate: ODIEntityAggregate | None) -> float:
        if aggregate is None or aggregate.count == 0:
            return self.global_score
        if self.prior_strength == 0:
            return aggregate.total / aggregate.count
        return (
            aggregate.total + self.global_score * self.prior_strength
        ) / (aggregate.count + self.prior_strength)

    @staticmethod
    def _player_values(
        aggregate: ODIPlayerAggregate | None,
        *,
        global_rate: float,
        prior_strength: float,
    ) -> tuple[float, float, float]:
        if aggregate is None:
            value = 0.0
            exposure = 0.0
            matches = 0.0
        else:
            value = aggregate.value
            exposure = aggregate.exposure
            matches = float(aggregate.matches)

        if prior_strength == 0:
            rate = value / exposure if exposure > 0 else global_rate
        else:
            rate = (value + global_rate * prior_strength) / (
                exposure + prior_strength
            )
        return float(rate), float(exposure), matches


def build_odi_serving_context_store(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    deliveries: pd.DataFrame,
    before_date: pd.Timestamp | str,
    prior_strength: float = 8.0,
    cold_start_score: float = 250.0,
    batting_prior_strength: float = 30.0,
    bowling_prior_strength: float = 60.0,
    cold_start_rate: float = 0.75,
) -> ODIServingContextStore:
    """Freeze ODI serving priors with exact strict-before-date semantics."""
    if prior_strength < 0:
        raise ValueError("prior_strength cannot be negative")
    if batting_prior_strength < 0 or bowling_prior_strength < 0:
        raise ValueError("player prior strengths cannot be negative")
    if cold_start_score <= 0 or cold_start_rate <= 0:
        raise ValueError("cold-start values must be positive")

    _require_columns(matches, {"match_id", "date", "format", "venue"}, "matches")
    _require_columns(
        innings,
        {
            "match_id",
            "innings_no",
            "batting_team",
            "bowling_team",
            "final_runs",
            "super_over",
            "forfeited",
        },
        "innings",
    )
    _require_columns(
        deliveries,
        {
            "match_id",
            "innings_no",
            "batter",
            "batter_id",
            "bowler",
            "bowler_id",
            "runs_batter",
            "runs_total",
            "wides",
            "byes",
            "legbyes",
            "penalty",
            "is_legal",
        },
        "deliveries",
    )

    cutoff = pd.Timestamp(before_date).normalize()
    match_meta = matches.loc[
        matches["format"] == "ODI", ["match_id", "date", "venue"]
    ].copy()
    match_meta["date"] = pd.to_datetime(
        match_meta["date"], errors="raise"
    ).dt.normalize()
    match_meta = match_meta[match_meta["date"] < cutoff].copy()

    normal_innings = innings[
        ~innings["super_over"].fillna(False) & ~innings["forfeited"].fillna(False)
    ].copy()
    first = normal_innings[normal_innings["innings_no"] == 1].merge(
        match_meta,
        on="match_id",
        how="inner",
        validate="many_to_one",
    )
    first["final_runs"] = first["final_runs"].astype(float)

    global_score = (
        float(first["final_runs"].mean()) if not first.empty else cold_start_score
    )

    normal_keys = normal_innings[["match_id", "innings_no"]].drop_duplicates()
    player_frame = deliveries.merge(
        normal_keys,
        on=["match_id", "innings_no"],
        how="inner",
        validate="many_to_one",
    ).merge(
        match_meta[["match_id", "date"]],
        on="match_id",
        how="inner",
        validate="many_to_one",
    )

    player_frame["batter_key"] = [
        _player_key(player_id, name)
        for player_id, name in zip(
            player_frame["batter_id"], player_frame["batter"], strict=True
        )
    ]
    player_frame["bowler_key"] = [
        _player_key(player_id, name)
        for player_id, name in zip(
            player_frame["bowler_id"], player_frame["bowler"], strict=True
        )
    ]
    player_frame["nonwide_delivery"] = (
        player_frame["wides"].fillna(0).astype(float) == 0
    ).astype(float)
    player_frame["legal_delivery"] = player_frame["is_legal"].astype(bool).astype(float)
    player_frame["bowler_charged_runs"] = (
        player_frame["runs_total"].astype(float)
        - player_frame["byes"].fillna(0).astype(float)
        - player_frame["legbyes"].fillna(0).astype(float)
        - player_frame["penalty"].fillna(0).astype(float)
    ).clip(lower=0.0)

    global_batting_rate = _global_rate(
        player_frame,
        value_column="runs_batter",
        exposure_column="nonwide_delivery",
        cold_start_rate=cold_start_rate,
    )
    global_bowling_rate = _global_rate(
        player_frame,
        value_column="bowler_charged_runs",
        exposure_column="legal_delivery",
        cold_start_rate=cold_start_rate,
    )

    return ODIServingContextStore(
        before_date=cutoff.date().isoformat(),
        global_score=global_score,
        prior_strength=float(prior_strength),
        global_batting_rate=global_batting_rate,
        global_bowling_rate=global_bowling_rate,
        batting_prior_strength=float(batting_prior_strength),
        bowling_prior_strength=float(bowling_prior_strength),
        batting_teams=_entity_aggregates(first, "batting_team"),
        bowling_teams=_entity_aggregates(first, "bowling_team"),
        venues=_entity_aggregates(first[first["venue"].notna()], "venue"),
        batting_players=_player_aggregates(
            player_frame,
            key_column="batter_key",
            value_column="runs_batter",
            exposure_column="nonwide_delivery",
        ),
        bowling_players=_player_aggregates(
            player_frame,
            key_column="bowler_key",
            value_column="bowler_charged_runs",
            exposure_column="legal_delivery",
        ),
    )


def save_odi_serving_context_store(store: ODIServingContextStore, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(store, path)


def load_odi_serving_context_store(path: Path) -> ODIServingContextStore:
    store = joblib.load(path)
    if not isinstance(store, ODIServingContextStore):
        raise TypeError("context artifact is not an ODIServingContextStore")
    return store


def _entity_aggregates(
    frame: pd.DataFrame,
    column: str,
) -> dict[str, ODIEntityAggregate]:
    if frame.empty:
        return {}
    grouped = frame.groupby(column, dropna=True)["final_runs"].agg(["sum", "count"])
    return {
        str(key): ODIEntityAggregate(total=float(row["sum"]), count=int(row["count"]))
        for key, row in grouped.iterrows()
    }


def _player_aggregates(
    frame: pd.DataFrame,
    *,
    key_column: str,
    value_column: str,
    exposure_column: str,
) -> dict[str, ODIPlayerAggregate]:
    valid = frame[frame[key_column].notna()].copy()
    if valid.empty:
        return {}
    grouped = valid.groupby(key_column, dropna=True).agg(
        value=(value_column, "sum"),
        exposure=(exposure_column, "sum"),
        matches=("match_id", "nunique"),
    )
    return {
        str(key): ODIPlayerAggregate(
            value=float(row["value"]),
            exposure=float(row["exposure"]),
            matches=int(row["matches"]),
        )
        for key, row in grouped.iterrows()
    }


def _global_rate(
    frame: pd.DataFrame,
    *,
    value_column: str,
    exposure_column: str,
    cold_start_rate: float,
) -> float:
    if frame.empty:
        return float(cold_start_rate)
    exposure = float(frame[exposure_column].sum())
    if exposure <= 0:
        return float(cold_start_rate)
    return float(frame[value_column].sum()) / exposure


def _player_key(player_id: object, player_name: object) -> str | None:
    id_value = "" if pd.isna(player_id) else str(player_id).strip()
    if id_value:
        return f"id:{id_value}"
    name_value = "" if pd.isna(player_name) else str(player_name).strip()
    if name_value:
        return f"name:{name_value}"
    return None


def _require_columns(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")
