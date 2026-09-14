"""Leakage-safe helpers for next-generation chronological model research."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    """One expanding-window fold using whole, same-date-grouped matches."""

    fold_index: int
    train_start_date: pd.Timestamp
    train_end_date: pd.Timestamp
    validation_start_date: pd.Timestamp
    validation_end_date: pd.Timestamp
    train_positions: tuple[int, ...]
    validation_positions: tuple[int, ...]
    train_matches: int
    validation_matches: int


def filter_historical_development(
    frame: pd.DataFrame,
    *,
    max_date: str | pd.Timestamp,
    date_col: str = "date",
) -> pd.DataFrame:
    """Return only rows at or before the explicitly locked development cutoff."""
    if date_col not in frame:
        raise ValueError(f"frame must contain {date_col!r}")
    dates = pd.to_datetime(frame[date_col], errors="raise").dt.normalize()
    cutoff = pd.Timestamp(max_date).normalize()
    filtered = frame.loc[dates <= cutoff].copy()
    if filtered.empty:
        raise ValueError("development cutoff removed every row")
    return filtered.reset_index(drop=True)


def assert_no_spent_holdout_dates(
    frame: pd.DataFrame,
    *,
    spent_start: str | pd.Timestamp,
    spent_end: str | pd.Timestamp,
    date_col: str = "date",
) -> None:
    """Fail closed when any candidate-research row overlaps a consumed holdout."""
    if date_col not in frame:
        raise ValueError(f"frame must contain {date_col!r}")
    dates = pd.to_datetime(frame[date_col], errors="raise").dt.normalize()
    start = pd.Timestamp(spent_start).normalize()
    end = pd.Timestamp(spent_end).normalize()
    if end < start:
        raise ValueError("spent_end cannot be before spent_start")
    overlap = dates.between(start, end, inclusive="both")
    if bool(overlap.any()):
        first = dates.loc[overlap].min().date().isoformat()
        last = dates.loc[overlap].max().date().isoformat()
        raise ValueError(
            "candidate research overlaps consumed final-holdout dates: "
            f"{first}..{last}"
        )


def expanding_walk_forward_folds(
    frame: pd.DataFrame,
    *,
    min_train_matches: int,
    validation_matches: int,
    min_validation_matches: int | None = None,
    date_col: str = "date",
    match_col: str = "match_id",
    max_date: str | pd.Timestamp | None = None,
) -> list[WalkForwardFold]:
    """Build deterministic expanding folds without splitting a date or match.

    The initial training window expands until it contains at least
    ``min_train_matches`` whole matches. Each validation window then consumes
    successive whole date groups until it contains at least ``validation_matches``
    matches. After each fold, that validation window joins the training history.
    """
    if min_train_matches <= 0:
        raise ValueError("min_train_matches must be positive")
    if validation_matches <= 0:
        raise ValueError("validation_matches must be positive")
    if min_validation_matches is None:
        min_validation_matches = validation_matches
    if min_validation_matches <= 0:
        raise ValueError("min_validation_matches must be positive")
    missing = sorted({date_col, match_col} - set(frame.columns))
    if missing:
        raise ValueError(f"walk-forward frame missing columns: {missing}")
    if frame.empty:
        raise ValueError("walk-forward frame cannot be empty")

    dates = pd.to_datetime(frame[date_col], errors="raise").dt.normalize()
    work = pd.DataFrame(
        {
            "row_position": np.arange(len(frame), dtype=int),
            "date": dates,
            "match_id": frame[match_col].astype(str).to_numpy(),
        }
    )
    if max_date is not None:
        cutoff = pd.Timestamp(max_date).normalize()
        work = work.loc[work["date"] <= cutoff].copy()
    if work.empty:
        raise ValueError("walk-forward date cutoff removed every row")

    match_date_counts = work.groupby("match_id", sort=False)["date"].nunique()
    invalid_matches = match_date_counts[match_date_counts != 1]
    if not invalid_matches.empty:
        raise ValueError("each match_id must map to exactly one normalized match date")

    date_groups: list[tuple[pd.Timestamp, tuple[str, ...]]] = []
    for date, group in work.groupby("date", sort=True):
        match_ids = tuple(sorted(group["match_id"].unique().tolist()))
        date_groups.append((pd.Timestamp(date), match_ids))

    total_matches = sum(len(match_ids) for _, match_ids in date_groups)
    if total_matches < min_train_matches + min_validation_matches:
        raise ValueError("not enough whole matches to create a walk-forward fold")

    cumulative = 0
    train_end_group = -1
    for group_index, (_, match_ids) in enumerate(date_groups):
        cumulative += len(match_ids)
        if cumulative >= min_train_matches:
            train_end_group = group_index
            break
    if train_end_group < 0 or train_end_group >= len(date_groups) - 1:
        raise ValueError("initial training window leaves no validation dates")

    folds: list[WalkForwardFold] = []
    fold_index = 0
    while train_end_group < len(date_groups) - 1:
        validation_start_group = train_end_group + 1
        validation_end_group = validation_start_group - 1
        validation_count = 0
        while validation_end_group + 1 < len(date_groups) and (
            validation_count < validation_matches
        ):
            validation_end_group += 1
            validation_count += len(date_groups[validation_end_group][1])

        if validation_count < min_validation_matches:
            break

        train_start_date = date_groups[0][0]
        train_end_date = date_groups[train_end_group][0]
        validation_start_date = date_groups[validation_start_group][0]
        validation_end_date = date_groups[validation_end_group][0]

        train_mask = work["date"].between(
            train_start_date, train_end_date, inclusive="both"
        )
        validation_mask = work["date"].between(
            validation_start_date, validation_end_date, inclusive="both"
        )
        train_positions = tuple(work.loc[train_mask, "row_position"].astype(int))
        validation_positions = tuple(
            work.loc[validation_mask, "row_position"].astype(int)
        )
        train_match_ids = set(work.loc[train_mask, "match_id"])
        validation_match_ids = set(work.loc[validation_mask, "match_id"])
        if train_match_ids & validation_match_ids:
            raise AssertionError("walk-forward train and validation matches overlap")
        if train_end_date >= validation_start_date:
            raise AssertionError("walk-forward validation must be strictly later")

        folds.append(
            WalkForwardFold(
                fold_index=fold_index,
                train_start_date=train_start_date,
                train_end_date=train_end_date,
                validation_start_date=validation_start_date,
                validation_end_date=validation_end_date,
                train_positions=train_positions,
                validation_positions=validation_positions,
                train_matches=len(train_match_ids),
                validation_matches=len(validation_match_ids),
            )
        )
        fold_index += 1
        train_end_group = validation_end_group

    if not folds:
        raise ValueError("no complete walk-forward folds were available")
    return folds


def rank_walk_forward_candidates(
    candidate_fold_metrics: Mapping[str, Sequence[Mapping[str, float]]],
    *,
    primary_metric: str = "mae",
    secondary_metric: str = "rmse",
) -> list[dict[str, float | int | str]]:
    """Rank candidates by mean primary error, worst fold, then secondary error."""
    if not candidate_fold_metrics:
        raise ValueError("candidate metrics cannot be empty")

    summaries: list[dict[str, float | int | str]] = []
    for name, folds in candidate_fold_metrics.items():
        if not folds:
            raise ValueError(f"candidate {name!r} has no folds")
        primary = np.asarray([float(fold[primary_metric]) for fold in folds], dtype=float)
        secondary = np.asarray(
            [float(fold[secondary_metric]) for fold in folds], dtype=float
        )
        if not np.isfinite(primary).all() or not np.isfinite(secondary).all():
            raise ValueError(f"candidate {name!r} contains non-finite metrics")
        summaries.append(
            {
                "candidate": name,
                "folds": len(folds),
                "mean_primary": float(primary.mean()),
                "worst_primary": float(primary.max()),
                "std_primary": float(primary.std(ddof=0)),
                "mean_secondary": float(secondary.mean()),
            }
        )

    summaries.sort(
        key=lambda item: (
            float(item["mean_primary"]),
            float(item["worst_primary"]),
            float(item["mean_secondary"]),
            str(item["candidate"]),
        )
    )
    return summaries
