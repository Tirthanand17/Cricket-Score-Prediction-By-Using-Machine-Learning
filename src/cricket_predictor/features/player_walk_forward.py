"""Strict date-by-date player-context refresh for leakage-safe T20 serving."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from cricket_predictor.features.player_history import (
    BatterAggregate,
    BowlerAggregate,
    T20PlayerContextStore,
    _credited_bowler_wickets,
    _player_delivery_frame,
)


class T20PlayerWalkForwardContext:
    """Incrementally expose only player history from dates already completed.

    The cursor may be constructed from an archive that also contains future dates.
    Those rows stay inert until a later prediction date is requested. For a request
    on date D, only source rows with match date strictly less than D are accumulated.
    Repeated requests on D therefore see identical context, which matches the
    offline training rule that excludes every match played on the prediction date.
    """

    def __init__(
        self,
        *,
        dates: list[pd.Timestamp],
        batting_by_date: dict[pd.Timestamp, dict[str, BatterAggregate]],
        bowling_by_date: dict[pd.Timestamp, dict[str, BowlerAggregate]],
    ) -> None:
        self._dates = dates
        self._batting_by_date = batting_by_date
        self._bowling_by_date = bowling_by_date
        self._next_date_index = 0
        self._batting: dict[str, BatterAggregate] = {}
        self._bowling: dict[str, BowlerAggregate] = {}
        self._last_prediction_date: pd.Timestamp | None = None
        self._latest_applied_date: pd.Timestamp | None = None

    @classmethod
    def from_frames(
        cls,
        *,
        matches: pd.DataFrame,
        deliveries: pd.DataFrame,
    ) -> "T20PlayerWalkForwardContext":
        """Build an incremental cursor from normalized T20/IT20 history."""
        frame = _player_delivery_frame(matches=matches, deliveries=deliveries)
        batting_by_date = _daily_batting_deltas(frame)
        bowling_by_date = _daily_bowling_deltas(frame)
        dates = sorted(set(batting_by_date) | set(bowling_by_date))
        return cls(
            dates=dates,
            batting_by_date=batting_by_date,
            bowling_by_date=bowling_by_date,
        )

    @property
    def latest_applied_date(self) -> str | None:
        """Return the latest history date already admitted to context."""
        if self._latest_applied_date is None:
            return None
        return str(self._latest_applied_date.date())

    def context_for(self, prediction_date: pd.Timestamp | str) -> T20PlayerContextStore:
        """Return the frozen player context available strictly before one date."""
        cutoff = pd.Timestamp(prediction_date).normalize()
        if pd.isna(cutoff):
            raise ValueError("prediction_date must be a valid date")
        if self._last_prediction_date is not None and cutoff < self._last_prediction_date:
            raise ValueError("walk-forward prediction dates must be nondecreasing")

        while self._next_date_index < len(self._dates):
            source_date = self._dates[self._next_date_index]
            if source_date >= cutoff:
                break
            self._apply_date(source_date)
            self._latest_applied_date = source_date
            self._next_date_index += 1

        self._last_prediction_date = cutoff
        return T20PlayerContextStore(
            before_date=str(cutoff.date()),
            batting=dict(self._batting),
            bowling=dict(self._bowling),
        )

    def _apply_date(self, source_date: pd.Timestamp) -> None:
        for player_id, delta in self._batting_by_date.get(source_date, {}).items():
            self._batting[player_id] = _merge_batter(self._batting.get(player_id), delta)
        for player_id, delta in self._bowling_by_date.get(source_date, {}).items():
            self._bowling[player_id] = _merge_bowler(self._bowling.get(player_id), delta)


def _daily_batting_deltas(
    frame: pd.DataFrame,
) -> dict[pd.Timestamp, dict[str, BatterAggregate]]:
    batting = frame[frame["batter_id"].notna()].copy()
    if batting.empty:
        return {}
    batting["balls"] = batting["is_legal"].astype(int)
    batting["boundaries"] = (batting["runs_batter"].astype(float) >= 4.0).astype(int)
    daily = batting.groupby(["date", "batter_id"], as_index=False).agg(
        runs=("runs_batter", "sum"),
        balls=("balls", "sum"),
        boundaries=("boundaries", "sum"),
    )

    output: dict[pd.Timestamp, dict[str, BatterAggregate]] = {}
    for row in daily.itertuples(index=False):
        date = pd.Timestamp(row.date).normalize()
        output.setdefault(date, {})[str(row.batter_id)] = BatterAggregate(
            runs=float(row.runs),
            balls=int(row.balls),
            boundaries=int(row.boundaries),
        )
    return output


def _daily_bowling_deltas(
    frame: pd.DataFrame,
) -> dict[pd.Timestamp, dict[str, BowlerAggregate]]:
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
    daily = bowling.groupby(["date", "bowler_id"], as_index=False).agg(
        runs_conceded=("runs_conceded", "sum"),
        balls=("balls", "sum"),
        dots=("dots", "sum"),
        wickets=("wickets", "sum"),
    )

    output: dict[pd.Timestamp, dict[str, BowlerAggregate]] = {}
    for row in daily.itertuples(index=False):
        date = pd.Timestamp(row.date).normalize()
        output.setdefault(date, {})[str(row.bowler_id)] = BowlerAggregate(
            runs_conceded=float(row.runs_conceded),
            balls=int(row.balls),
            dots=int(row.dots),
            wickets=int(row.wickets),
        )
    return output


def _merge_batter(
    existing: BatterAggregate | None,
    delta: BatterAggregate,
) -> BatterAggregate:
    if existing is None:
        return delta
    return BatterAggregate(
        runs=existing.runs + delta.runs,
        balls=existing.balls + delta.balls,
        boundaries=existing.boundaries + delta.boundaries,
    )


def _merge_bowler(
    existing: BowlerAggregate | None,
    delta: BowlerAggregate,
) -> BowlerAggregate:
    if existing is None:
        return delta
    return BowlerAggregate(
        runs_conceded=existing.runs_conceded + delta.runs_conceded,
        balls=existing.balls + delta.balls,
        dots=existing.dots + delta.dots,
        wickets=existing.wickets + delta.wickets,
    )


def walk_forward_contexts(
    *,
    cursor: T20PlayerWalkForwardContext,
    prediction_dates: Iterable[pd.Timestamp | str],
) -> Iterable[T20PlayerContextStore]:
    """Yield contexts for an already chronologically ordered date stream."""
    for prediction_date in prediction_dates:
        yield cursor.context_for(prediction_date)
