"""Fail-fast integrity checks for normalized cricket datasets."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class DataQualityError(ValueError):
    """Raised when a dataset violates a training-safety invariant."""


@dataclass(frozen=True, slots=True)
class DataQualityReport:
    match_count: int
    innings_count: int
    delivery_count: int


def validate_normalized_frames(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    deliveries: pd.DataFrame,
) -> DataQualityReport:
    """Validate keys, ranges, referential integrity, and ball progression."""
    _require_columns(matches, {"match_id", "date", "format", "team_a", "team_b"}, "matches")
    _require_columns(
        innings,
        {
            "match_id",
            "innings_no",
            "final_runs",
            "final_wickets",
            "legal_balls",
            "super_over",
        },
        "innings",
    )
    _require_columns(
        deliveries,
        {
            "match_id",
            "innings_no",
            "delivery_index",
            "legal_ball_no",
            "is_legal",
            "cumulative_runs",
            "cumulative_wickets",
        },
        "deliveries",
    )

    if matches["match_id"].duplicated().any():
        raise DataQualityError("duplicate match_id in matches")
    if innings.duplicated(["match_id", "innings_no"]).any():
        raise DataQualityError("duplicate match/innings key")
    if deliveries.duplicated(["match_id", "innings_no", "delivery_index"]).any():
        raise DataQualityError("duplicate delivery key")

    match_ids = set(matches["match_id"])
    orphan_innings = set(innings["match_id"]) - match_ids
    orphan_deliveries = set(deliveries["match_id"]) - match_ids
    if orphan_innings:
        raise DataQualityError(f"orphan innings match ids: {sorted(orphan_innings)[:5]}")
    if orphan_deliveries:
        raise DataQualityError(f"orphan delivery match ids: {sorted(orphan_deliveries)[:5]}")

    if (innings["final_runs"] < 0).any():
        raise DataQualityError("negative final innings score")
    if ((innings["final_wickets"] < 0) | (innings["final_wickets"] > 10)).any():
        raise DataQualityError("innings wickets outside 0..10")
    if (innings["legal_balls"] < 0).any():
        raise DataQualityError("negative innings legal-ball count")

    ordered = deliveries.sort_values(["match_id", "innings_no", "delivery_index"])
    for (_, _), group in ordered.groupby(["match_id", "innings_no"], sort=False):
        if not group["delivery_index"].is_monotonic_increasing:
            raise DataQualityError("delivery_index is not monotonic")
        if not group["legal_ball_no"].is_monotonic_increasing:
            raise DataQualityError("legal_ball_no is not monotonic")
        if not group["cumulative_runs"].is_monotonic_increasing:
            raise DataQualityError("cumulative runs decreased within an innings")
        if not group["cumulative_wickets"].is_monotonic_increasing:
            raise DataQualityError("cumulative wickets decreased within an innings")

    return DataQualityReport(
        match_count=len(matches),
        innings_count=len(innings),
        delivery_count=len(deliveries),
    )


def _require_columns(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise DataQualityError(f"{name} missing required columns: {missing}")
